//! Device-resident CUDA arena: persistent VRAM buffers + repeated kernel launches.
//!
//! ## Why this exists
//!
//! The v0.2.0 `three-cuda` dispatcher API ([`transform_instances_cuda`],
//! [`morph_blend_cuda`], ...) performs, **per call**:
//!
//! 1. `cuMemAlloc` for every input/output buffer,
//! 2. a host→device PCIe copy per input,
//! 3. the kernel launch,
//! 4. a device→host PCIe copy per output.
//!
//! For small/medium memory-bound batches the transfer + allocation overhead
//! (~2.4 ms/call on the RTX 4050) dwarfs the GPU compute time, so the
//! `rayon` CPU fallback was measured **13–28× faster** than CUDA
//! (see `BENCHMARKS.md` §4).
//!
//! ## The fix
//!
//! [`CudaDeviceArena`] keeps the CUDA context, stream, compiled kernels and a
//! free list of device buffers **resident for the lifetime of the arena**:
//!
//! * [`CudaDeviceArena::upload_once`] copies host data to VRAM **once**,
//! * [`CudaDeviceArena::launch_skinning`] / [`CudaDeviceArena::launch_morph`] /
//!   [`CudaDeviceArena::launch_transform`] (and their variants) launch the
//!   `sm_89` kernels on the resident buffers with **zero** per-launch
//!   allocation or transfer,
//! * [`CudaDeviceArena::download`] copies the result back **once** (for
//!   validation),
//! * [`CudaDeviceArena::time_gpu_ms`] brackets N launches with CUDA events and
//!   reports **GPU-only** milliseconds — the steady-state number the v0.2.0
//!   benchmark could not measure.
//!
//! ## Example
//!
//! ```no_run
//! use three_cuda::{CudaDeviceArena, IDENTITY_MAT4};
//!
//! # fn main() -> three_cuda::ComputeResult<()> {
//! let mut arena = CudaDeviceArena::new(0)?;
//!
//! // Upload once.
//! let mut positions = arena.upload_once(&[1.0f32, 2.0, 3.0])?;
//! let bones = arena.upload_once(&[1.0f32; 16])?;
//! let indices = arena.upload_once(&[0u32; 4])?;
//! let weights = arena.upload_once(&[1.0f32; 4])?;
//! let bind = arena.upload_once(&[IDENTITY_MAT4])?;
//! let bind_inv = arena.upload_once(&[IDENTITY_MAT4])?;
//!
//! // Launch N times on resident data; GPU-only timing via CUDA events.
//! let timing = arena.time_gpu_ms(10, 100, |a| {
//!     a.launch_skinning(
//!         &mut positions, &bones, &indices, &weights, &bind, &bind_inv,
//!         1, 1,
//!     )
//! })?;
//! println!("{} ms/launch (GPU only)", timing.per_launch_ms);
//!
//! // Download once for validation.
//! let mut out = [0.0f32; 3];
//! arena.download(&positions, &mut out)?;
//! # Ok(())
//! # }
//! ```
//!
//! # Thread safety
//!
//! [`CudaDeviceArena`] is `Send + Sync`. All operations are enqueued on the
//! arena's single stream, so launches go through `&mut self` (they are not
//! internally synchronised). Sharing `&CudaDeviceArena` across threads is
//! safe for the read-only accessors ([`CudaDeviceArena::sync`],
//! [`CudaDeviceArena::download`], ...).
//!
//! # Vulkan↔CUDA interop (stretch goal — not achievable via `wgpu`)
//!
//! The v0.3.0 stretch goal was to map a `wgpu` storage buffer into CUDA
//! zero-copy (`VK_KHR_external_memory_win32`). **This is not achievable
//! through `wgpu`'s public API**: `wgpu` 31 does not expose the underlying
//! `VkDeviceMemory` / Windows `HANDLE` of a `wgpu::Buffer`, so a wgpu
//! buffer cannot be handed to `cuImportExternalMemory`. No amount of
//! `BufferUsage` flags changes that — the handle is simply not exported.
//!
//! What *is* available:
//!
//! * `interop.rs` provides the complete **CUDA-side** import machinery for
//!   handles obtained elsewhere: [`interop::import_external_memory`] (Windows
//!   `HANDLE` → `cuImportExternalMemory`), [`interop::ExternalBufferConfig`],
//!   and [`interop::CudaExternalSemaphore`] for timeline-semaphore
//!   synchronisation. A raw-Vulkan (`ash`) allocator that exports
//!   `VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT` can therefore be
//!   imported and mapped.
//! * [`DeviceBuffer::device_ptr`] exposes the `CUdeviceptr` for the reverse
//!   direction (CUDA → Vulkan export via `cuExportExternalMemory`).
//!
//! The persistent arena already removes the dominant PCIe cost for the
//! compute path (see the benchmark below), which is the primary win; true
//! zero-copy would additionally remove the one-time upload/download.
//!
//! # Safety
//!
//! This module contains **no** `unsafe` code. Every kernel launch is wrapped
//! by the safe device-resident entry points added to
//! [`CudaSkinningKernel`], [`MorphKernel`] and [`InstancingKernels`] in
//! `kernels.rs`, each of which validates every buffer length before the
//! `cudarc` launch and carries a `// SAFETY:` comment enumerating the
//! invariants.

use std::fmt;
use std::mem::size_of;
use std::sync::Arc;
use std::time::Instant;

use cudarc::driver::sys::CUevent_flags;
use cudarc::driver::{
    CudaContext, CudaSlice, CudaStream, DevicePtr, DeviceRepr, ValidAsZeroBits,
};

use crate::backend::DeviceInfo;
use crate::kernels::{
    mat4_translation, CudaSkinningKernel, IDENTITY_MAT4, InstancingKernels, Mat4,
    MorphBlendBatchParams, MorphBlendParams, MorphKernel, MorphTargetMode,
};
use crate::{ComputeError, ComputeResult};

/// A device-resident buffer handle.
///
/// Owns a [`cudarc::driver::CudaSlice`] allocated from the arena's free list
/// plus the *logical* length of the upload (which may be smaller than the
/// allocation's capacity when an oversized free buffer was reused).
///
/// The buffer is **move-only** (no `Clone`): cloning a `CudaSlice` would
/// deep-copy the device allocation. Drop it to free the device memory, or pass
/// it to [`CudaDeviceArena::release`] to return the allocation to the arena's
/// free list for reuse.
pub struct DeviceBuffer<T> {
    slice: CudaSlice<T>,
    len: usize,
}

impl<T> DeviceBuffer<T> {
    /// The logical number of elements (the length of the original upload).
    ///
    /// This can be smaller than the underlying allocation's capacity when an
    /// oversized free buffer was reused.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// `true` when the logical length is zero.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The logical byte length (`len() * size_of::<T>()`).
    #[must_use]
    pub const fn num_bytes(&self) -> usize {
        self.len * size_of::<T>()
    }

    /// The underlying device allocation (capacity may exceed [`DeviceBuffer::len`]).
    ///
    /// Kernel launches accept the full allocation: they validate against the
    /// launch's element count, not the logical length.
    #[must_use]
    pub const fn as_slice(&self) -> &CudaSlice<T> {
        &self.slice
    }

    /// The underlying device allocation, mutably.
    #[must_use]
    pub const fn as_slice_mut(&mut self) -> &mut CudaSlice<T> {
        &mut self.slice
    }

    /// The raw CUDA device pointer (`CUdeviceptr`).
    ///
    /// Useful for zero-copy interop (e.g. mapping the buffer into Vulkan via
    /// `VK_KHR_external_memory_win32`). The pointer is valid while the buffer
    /// is alive and must not be dereferenced from the host.
    #[must_use]
    pub fn device_ptr(&self) -> u64 {
        let (ptr, _guard) = self.slice.device_ptr(self.slice.stream().as_ref());
        ptr
    }

    /// Consumes the buffer, returning the underlying device allocation.
    ///
    /// The returned [`cudarc::driver::CudaSlice`] keeps the full allocation
    /// capacity; the logical length is no longer tracked.
    #[must_use]
    pub fn into_slice(self) -> CudaSlice<T> {
        self.slice
    }
}

impl<T> fmt::Debug for DeviceBuffer<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeviceBuffer")
            .field("len", &self.len)
            .field("num_bytes", &self.num_bytes())
            .finish()
    }
}

/// Selects the device free list for a buffer element type.
///
/// Implemented for [`f32`], [`u32`] and [`Mat4`] — the three buffer kinds
/// [`CudaDeviceArena`] pools. The trait is effectively sealed: the only
/// meaningful implementations are the ones in this crate (an external
/// implementation cannot access the arena's private free lists).
pub trait BufferKind: Sized + DeviceRepr + ValidAsZeroBits {
    /// The arena's free list for `Self`.
    #[doc(hidden)]
    fn free_list(arena: &mut CudaDeviceArena) -> &mut Vec<CudaSlice<Self>>;
}

impl BufferKind for f32 {
    fn free_list(arena: &mut CudaDeviceArena) -> &mut Vec<CudaSlice<f32>> {
        &mut arena.free_f32
    }
}

impl BufferKind for u32 {
    fn free_list(arena: &mut CudaDeviceArena) -> &mut Vec<CudaSlice<u32>> {
        &mut arena.free_u32
    }
}

impl BufferKind for Mat4 {
    fn free_list(arena: &mut CudaDeviceArena) -> &mut Vec<CudaSlice<Mat4>> {
        &mut arena.free_mat4
    }
}

/// GPU-side timing of a steady-state launch loop (CUDA events).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuTiming {
    /// Number of measured launches.
    pub iterations: u32,
    /// Total GPU time across all measured launches, in milliseconds.
    pub total_ms: f64,
    /// Average GPU time per launch, in milliseconds.
    pub per_launch_ms: f64,
}

impl GpuTiming {
    /// Steady-state throughput in launches per second.
    #[must_use]
    pub fn launches_per_second(&self) -> f64 {
        if self.per_launch_ms > 0.0 {
            1000.0 / self.per_launch_ms
        } else {
            0.0
        }
    }
}

/// A persistent, device-resident CUDA arena.
///
/// Owns a CUDA context, a non-blocking stream, the three compiled `sm_89`
/// kernel families (skinning, morph, instancing) and a grow-on-demand free
/// list of `f32` / `u32` / `Mat4` device buffers. Create once, upload once,
/// launch many: steady-state code never calls `cuMemAlloc`.
///
/// See the [module documentation](self) for the motivation and an example.
pub struct CudaDeviceArena {
    context: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    skinning: CudaSkinningKernel,
    morph: MorphKernel,
    instancing: InstancingKernels,
    free_f32: Vec<CudaSlice<f32>>,
    free_u32: Vec<CudaSlice<u32>>,
    free_mat4: Vec<CudaSlice<Mat4>>,
    allocations: u64,
}

impl CudaDeviceArena {
    /// Creates an arena on the CUDA device `ordinal`.
    ///
    /// Compiles all three kernel families with NVRTC for `sm_89` (expensive:
    /// ~1–2 s) and creates a non-blocking stream. The arena is the sole owner
    /// of the stream; dropping it releases the context.
    ///
    /// # Errors
    /// * [`ComputeError::NoDevice`] — no CUDA driver/device at `ordinal`.
    /// * [`ComputeError::UnsupportedArch`] — the device is older than `sm_89`.
    /// * [`ComputeError::Kernel`] — NVRTC compilation or module/function
    ///   loading failed for any kernel family.
    pub fn new(ordinal: usize) -> ComputeResult<Self> {
        let context = CudaContext::new(ordinal)
            .map_err(|e| ComputeError::NoDevice(format!("CUDA device {ordinal}: {e}")))?;
        Self::from_context(context)
    }

    /// Creates an arena on an existing CUDA context.
    ///
    /// # Errors
    /// * [`ComputeError::UnsupportedArch`] — the device is older than `sm_89`.
    /// * [`ComputeError::Kernel`] — NVRTC compilation or module/function
    ///   loading failed for any kernel family.
    pub fn from_context(context: Arc<CudaContext>) -> ComputeResult<Self> {
        let (major, minor) = context
            .compute_capability()
            .map_err(|e| ComputeError::NoDevice(format!("CUDA compute capability: {e}")))?;
        if major < 8 || (major == 8 && minor < 9) {
            return Err(ComputeError::UnsupportedArch);
        }
        let stream = context
            .new_stream()
            .map_err(|e| ComputeError::NoDevice(format!("CUDA stream: {e}")))?;
        let skinning = CudaSkinningKernel::new(Arc::clone(&context))
            .map_err(|e| ComputeError::Kernel(format!("arena skinning kernel: {e}")))?;
        let morph = MorphKernel::from_context(Arc::clone(&context))
            .map_err(|e| ComputeError::Kernel(format!("arena morph kernel: {e}")))?;
        let instancing = InstancingKernels::from_context(&context)
            .map_err(|e| ComputeError::Kernel(format!("arena instancing kernel: {e}")))?;
        Ok(Self {
            context,
            stream,
            skinning,
            morph,
            instancing,
            free_f32: Vec::new(),
            free_u32: Vec::new(),
            free_mat4: Vec::new(),
            allocations: 0,
        })
    }

    /// The CUDA context the arena is bound to.
    #[must_use]
    pub fn context(&self) -> &Arc<CudaContext> {
        &self.context
    }

    /// The arena's non-blocking CUDA stream.
    #[must_use]
    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    /// The device the arena is bound to.
    ///
    /// # Errors
    /// * [`ComputeError::NoDevice`] — a device-property query failed.
    pub fn device_info(&self) -> ComputeResult<DeviceInfo> {
        DeviceInfo::from_cuda_context(&self.context)
    }

    /// The number of `cuMemAlloc` calls since the arena was created.
    ///
    /// In steady state (upload once, launch N times) this stays constant
    /// after the initial uploads; a growing counter means buffers are not
    /// being reused.
    #[must_use]
    pub const fn allocations(&self) -> u64 {
        self.allocations
    }

    /// Synchronises the arena's stream.
    ///
    /// # Errors
    /// * [`ComputeError::Kernel`] — the synchronisation failed.
    pub fn sync(&self) -> ComputeResult<()> {
        self.stream
            .synchronize()
            .map_err(|e| ComputeError::Kernel(format!("CUDA stream sync: {e}")))
    }

    /// Uploads `data` to a device buffer **once** and returns a handle.
    ///
    /// The buffer is drawn from the arena's free list when a large-enough
    /// allocation exists (no `cuMemAlloc`); otherwise a new zeroed allocation
    /// is made (grow-on-demand). The returned [`DeviceBuffer`] keeps the
    /// device memory alive; [`CudaDeviceArena::release`] returns it to the
    /// free list for reuse, and dropping it frees the allocation.
    ///
    /// # Errors
    /// * [`ComputeError::Kernel`] — `data` is empty, or the allocation /
    ///   host→device copy failed.
    pub fn upload_once<T>(&mut self, data: &[T]) -> ComputeResult<DeviceBuffer<T>>
    where
        T: BufferKind,
    {
        if data.is_empty() {
            return Err(ComputeError::Kernel(
                "arena upload requires a non-empty slice".into(),
            ));
        }
        let existing = T::free_list(self)
            .iter()
            .position(|s| s.len() >= data.len());
        let mut slice = match existing {
            Some(idx) => T::free_list(self).swap_remove(idx),
            None => {
                let slice = self.stream.alloc_zeros::<T>(data.len()).map_err(|e| {
                    ComputeError::Kernel(format!(
                        "arena alloc ({} x {}): {e}",
                        data.len(),
                        std::any::type_name::<T>()
                    ))
                })?;
                self.allocations = self.allocations.saturating_add(1);
                slice
            }
        };
        self.stream
            .memcpy_htod(data, &mut slice)
            .map_err(|e| ComputeError::Kernel(format!("arena upload h2d: {e}")))?;
        Ok(DeviceBuffer {
            slice,
            len: data.len(),
        })
    }

    /// Downloads a device buffer to host memory **once**.
    ///
    /// Synchronises the stream first, so the result is complete on return.
    /// `out` must hold at least [`DeviceBuffer::len`] elements.
    ///
    /// # Errors
    /// * [`ComputeError::Kernel`] — `out` is too small, or the
    ///   device→host copy / synchronisation failed.
    pub fn download<T>(&self, buffer: &DeviceBuffer<T>, out: &mut [T]) -> ComputeResult<()>
    where
        T: DeviceRepr,
    {
        if out.len() < buffer.len() {
            return Err(ComputeError::Kernel(format!(
                "arena download: output slice too small ({} < {})",
                out.len(),
                buffer.len()
            )));
        }
        let view = buffer.slice.slice(..buffer.len);
        self.stream
            .memcpy_dtoh(&view, out)
            .map_err(|e| ComputeError::Kernel(format!("arena download d2h: {e}")))?;
        self.stream
            .synchronize()
            .map_err(|e| ComputeError::Kernel(format!("arena download sync: {e}")))
    }

    /// Returns a device buffer to the arena's free list for reuse.
    ///
    /// The buffer's device memory is **not** freed; the next
    /// [`CudaDeviceArena::upload_once`] of a compatible size reuses it without
    /// `cuMemAlloc`. The handle is consumed and must not be used afterwards.
    pub fn release<T>(&mut self, buffer: DeviceBuffer<T>)
    where
        T: BufferKind,
    {
        let DeviceBuffer { slice, .. } = buffer;
        T::free_list(self).push(slice);
    }

    /// Pre-allocates free-list buffers of the given sizes (grow-on-demand).
    ///
    /// Useful to warm the arena before a steady-state loop so the first
    /// upload does not pay the `cuMemAlloc` cost. Existing free buffers that
    /// are large enough are reused.
    ///
    /// # Errors
    /// * [`ComputeError::Kernel`] — an allocation failed.
    pub fn preallocate(
        &mut self,
        f32_elems: usize,
        u32_elems: usize,
        mat4_count: usize,
    ) -> ComputeResult<()> {
        self.ensure_free::<f32>(f32_elems)?;
        self.ensure_free::<u32>(u32_elems)?;
        self.ensure_free::<Mat4>(mat4_count)?;
        Ok(())
    }

    /// Ensures the free list for `T` holds a buffer of at least `len` elements.
    fn ensure_free<T>(&mut self, len: usize) -> ComputeResult<()>
    where
        T: BufferKind,
    {
        if len == 0 {
            return Ok(());
        }
        if T::free_list(self).iter().any(|s| s.len() >= len) {
            return Ok(());
        }
        let slice = self.stream.alloc_zeros::<T>(len).map_err(|e| {
            ComputeError::Kernel(format!(
                "arena preallocate ({} x {}): {e}",
                len,
                std::any::type_name::<T>()
            ))
        })?;
        self.allocations = self.allocations.saturating_add(1);
        T::free_list(self).push(slice);
        Ok(())
    }

    /// Launches the `sm_89` batched-skinning **position** kernel on resident
    /// buffers (asynchronous).
    ///
    /// `vertices` is updated in place:
    /// `position = bindMatrixInverse * Σᵢ boneMatrices[skinIndexᵢ] * bindMatrix * vec4(position, 1) * skinWeightᵢ`.
    /// `bind_matrix` / `bind_matrix_inverse` hold at least one [`Mat4`] each;
    /// `bone_matrices` holds `bone_count * 16` `f32`; `bone_indices` /
    /// `weights` hold `vertex_count * 4` elements.
    ///
    /// The launch is enqueued on the arena's stream; call
    /// [`CudaDeviceArena::sync`] (or [`CudaDeviceArena::download`]) before
    /// reading the result.
    ///
    /// # Errors
    /// * [`ComputeError::Kernel`] — a buffer is too short, `vertex_count` or
    ///   `bone_count` exceeds `u32`, or the launch failed.
    pub fn launch_skinning(
        &mut self,
        vertices: &mut DeviceBuffer<f32>,
        bone_matrices: &DeviceBuffer<f32>,
        bone_indices: &DeviceBuffer<u32>,
        weights: &DeviceBuffer<f32>,
        bind_matrix: &DeviceBuffer<Mat4>,
        bind_matrix_inverse: &DeviceBuffer<Mat4>,
        vertex_count: usize,
        bone_count: usize,
    ) -> ComputeResult<()> {
        let vertex_count = u32::try_from(vertex_count)
            .map_err(|_| ComputeError::Kernel("vertex count exceeds u32".into()))?;
        let bone_count = u32::try_from(bone_count)
            .map_err(|_| ComputeError::Kernel("bone count exceeds u32".into()))?;
        self.skinning.launch_positions_mat4(
            &self.stream,
            &mut vertices.slice,
            &bone_matrices.slice,
            &bone_indices.slice,
            &weights.slice,
            &bind_matrix.slice,
            &bind_matrix_inverse.slice,
            vertex_count,
            bone_count,
        )
    }

    /// Launches the `sm_89` batched-skinning **normal** kernel on resident
    /// buffers (asynchronous).
    ///
    /// Same contract as [`CudaDeviceArena::launch_skinning`], but `normals`
    /// is transformed as a direction (`w = 0`), matching the three.js
    /// `skinnormal_vertex` chunk.
    ///
    /// # Errors
    /// * [`ComputeError::Kernel`] — a buffer is too short, `vertex_count` or
    ///   `bone_count` exceeds `u32`, or the launch failed.
    pub fn launch_skinning_normals(
        &mut self,
        normals: &mut DeviceBuffer<f32>,
        bone_matrices: &DeviceBuffer<f32>,
        bone_indices: &DeviceBuffer<u32>,
        weights: &DeviceBuffer<f32>,
        bind_matrix: &DeviceBuffer<Mat4>,
        bind_matrix_inverse: &DeviceBuffer<Mat4>,
        vertex_count: usize,
        bone_count: usize,
    ) -> ComputeResult<()> {
        let vertex_count = u32::try_from(vertex_count)
            .map_err(|_| ComputeError::Kernel("vertex count exceeds u32".into()))?;
        let bone_count = u32::try_from(bone_count)
            .map_err(|_| ComputeError::Kernel("bone count exceeds u32".into()))?;
        self.skinning.launch_normals_mat4(
            &self.stream,
            &mut normals.slice,
            &bone_matrices.slice,
            &bone_indices.slice,
            &weights.slice,
            &bind_matrix.slice,
            &bind_matrix_inverse.slice,
            vertex_count,
            bone_count,
        )
    }

    /// Launches the `sm_89` morph-target blend kernel on resident buffers
    /// (asynchronous).
    ///
    /// `base` and `out` hold `params.count` elements, `targets` holds
    /// `params.target_count * params.count`, and `influences` holds
    /// `params.target_count`. `out` is written, `base` is read. See
    /// [`MorphBlendParams`] for the parameter layout; `base_influence` must be
    /// precomputed on the host (see [`MorphTargetMode::base_influence`]).
    ///
    /// # Errors
    /// * [`ComputeError::Kernel`] — the buffer lengths are inconsistent, or
    ///   the launch failed.
    pub fn launch_morph(
        &mut self,
        base: &DeviceBuffer<f32>,
        targets: &DeviceBuffer<f32>,
        influences: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        params: &MorphBlendParams,
    ) -> ComputeResult<()> {
        self.morph.blend_device(
            &self.stream,
            &base.slice,
            &targets.slice,
            &influences.slice,
            &mut out.slice,
            params,
        )
    }

    /// Launches the `sm_89` **batched** morph-target blend kernel on resident
    /// buffers (asynchronous).
    ///
    /// See [`morph_blend_batch`] for the memory layout and
    /// [`CudaDeviceArena::launch_morph`] for the asynchronous contract.
    ///
    /// # Errors
    /// * [`ComputeError::Kernel`] — the buffer lengths are inconsistent, or
    ///   the launch failed.
    pub fn launch_morph_batch(
        &mut self,
        base: &DeviceBuffer<f32>,
        targets: &DeviceBuffer<f32>,
        influences: &DeviceBuffer<f32>,
        base_influences: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
        params: &MorphBlendBatchParams,
    ) -> ComputeResult<()> {
        self.morph.blend_batch_device(
            &self.stream,
            &base.slice,
            &targets.slice,
            &influences.slice,
            &base_influences.slice,
            &mut out.slice,
            params,
        )
    }

    /// Launches the `sm_89` single-model instance-transform kernel on
    /// resident buffers (asynchronous).
    ///
    /// `instances` holds `instance_count` column-major `mat4` blocks
    /// (`instance_count * 16` `f32`) and is updated in place to
    /// `model * instances[i]`. `model` holds at least one [`Mat4`].
    ///
    /// # Errors
    /// * [`ComputeError::Kernel`] — `instances` is too short, `model` does
    ///   not hold a full `mat4`, or the launch failed.
    pub fn launch_transform(
        &mut self,
        instances: &mut DeviceBuffer<f32>,
        model: &DeviceBuffer<Mat4>,
        instance_count: usize,
    ) -> ComputeResult<()> {
        self.instancing.launch_transform_instances(
            &self.stream,
            &mut instances.slice,
            &model.slice,
            instance_count,
        )
    }

    /// Launches the `sm_89` per-instance-matrix transform kernel on resident
    /// buffers (asynchronous).
    ///
    /// `instances` and `models` each hold `instance_count` column-major
    /// `mat4` blocks; `instances` is updated in place to
    /// `models[i] * instances[i]`.
    ///
    /// # Errors
    /// * [`ComputeError::Kernel`] — either buffer is too short, or the launch
    ///   failed.
    pub fn launch_transform_batched(
        &mut self,
        instances: &mut DeviceBuffer<f32>,
        models: &DeviceBuffer<Mat4>,
        instance_count: usize,
    ) -> ComputeResult<()> {
        self.instancing.launch_transform_instances_batched(
            &self.stream,
            &mut instances.slice,
            &models.slice,
            instance_count,
        )
    }

    /// Launches the `sm_89` per-point-matrix transform kernel on resident
    /// buffers (asynchronous).
    ///
    /// `points` holds `point_count` `xyz` triples (`point_count * 3` `f32`)
    /// and is updated in place to `matrices[i] * points[i]`; `matrices` holds
    /// `point_count` column-major `mat4` blocks.
    ///
    /// # Errors
    /// * [`ComputeError::Kernel`] — either buffer is too short, or the launch
    ///   failed.
    pub fn launch_transform_points(
        &mut self,
        points: &mut DeviceBuffer<f32>,
        matrices: &DeviceBuffer<Mat4>,
        point_count: usize,
    ) -> ComputeResult<()> {
        self.instancing.launch_transform_points(
            &self.stream,
            &mut points.slice,
            &matrices.slice,
            point_count,
        )
    }

    /// Launches the `sm_89` single-model point-transform kernel on resident
    /// buffers (asynchronous).
    ///
    /// `points` holds `point_count` `xyz` triples and is updated in place to
    /// `model * points[i]`; `model` holds at least one [`Mat4`].
    ///
    /// # Errors
    /// * [`ComputeError::Kernel`] — `points` is too short, `model` does not
    ///   hold a full `mat4`, or the launch failed.
    pub fn launch_transform_points_single(
        &mut self,
        points: &mut DeviceBuffer<f32>,
        model: &DeviceBuffer<Mat4>,
        point_count: usize,
    ) -> ComputeResult<()> {
        self.instancing.launch_transform_points_single(
            &self.stream,
            &mut points.slice,
            &model.slice,
            point_count,
        )
    }

    /// Measures steady-state **GPU-only** time for `iterations` launches.
    ///
    /// `warmup` launches are enqueued and synchronised first (pipeline warmup,
    /// not timed). The timed region is bracketed by CUDA events, so the
    /// reported time excludes host→device / device→host transfers and CPU
    /// launch overhead — it is the pure `sm_89` kernel time the v0.2.0
    /// benchmark could not measure.
    ///
    /// The closure is invoked with `&mut self` so it can enqueue launches on
    /// resident buffers. It must **not** synchronise the stream internally
    /// (that would serialise the timed region); call
    /// [`CudaDeviceArena::sync`] afterwards if the results are needed.
    ///
    /// # Errors
    /// * [`ComputeError::Kernel`] — event creation/recording, a launch inside
    ///   the closure, or the final synchronisation failed.
    pub fn time_gpu_ms<F>(
        &mut self,
        warmup: u32,
        iterations: u32,
        mut launch: F,
    ) -> ComputeResult<GpuTiming>
    where
        F: FnMut(&mut Self) -> ComputeResult<()>,
    {
        if iterations == 0 {
            return Ok(GpuTiming::default());
        }
        for _ in 0..warmup {
            launch(self)?;
        }
        self.stream
            .synchronize()
            .map_err(|e| ComputeError::Kernel(format!("arena warmup sync: {e}")))?;
        let start = self
            .context
            .new_event(Some(CUevent_flags::CU_EVENT_DEFAULT))
            .map_err(|e| ComputeError::Kernel(format!("arena start event: {e}")))?;
        let end = self
            .context
            .new_event(Some(CUevent_flags::CU_EVENT_DEFAULT))
            .map_err(|e| ComputeError::Kernel(format!("arena end event: {e}")))?;
        start
            .record(&self.stream)
            .map_err(|e| ComputeError::Kernel(format!("arena start record: {e}")))?;
        for _ in 0..iterations {
            launch(self)?;
        }
        end.record(&self.stream)
            .map_err(|e| ComputeError::Kernel(format!("arena end record: {e}")))?;
        end.synchronize()
            .map_err(|e| ComputeError::Kernel(format!("arena end sync: {e}")))?;
        let total_ms = f64::from(
            start
                .elapsed_ms(&end)
                .map_err(|e| ComputeError::Kernel(format!("arena event elapsed: {e}")))?,
        );
        Ok(GpuTiming {
            iterations,
            total_ms,
            per_launch_ms: total_ms / f64::from(iterations),
        })
    }

    /// Times `iterations` host-side closure calls with `std::time::Instant`.
    ///
    /// Used for the cold per-call round-trip and the `rayon` CPU baselines in
    /// [`CudaDeviceArena::benchmark`]. Returns the average milliseconds per
    /// call.
    fn time_host<F>(&self, warmup: u32, iterations: u32, mut f: F) -> ComputeResult<f64>
    where
        F: FnMut() -> ComputeResult<()>,
    {
        if iterations == 0 {
            return Ok(0.0);
        }
        for _ in 0..warmup {
            f()?;
        }
        let start = Instant::now();
        for _ in 0..iterations {
            f()?;
        }
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        Ok(elapsed_ms / f64::from(iterations))
    }

    /// Runs the full steady-state benchmark on this arena.
    ///
    /// Uploads each workload once, launches it `config.iterations` times
    /// (CUDA-event timed, GPU-only), then measures the cold per-call
    /// round-trip and the `rayon` CPU baseline for the same workload.
    ///
    /// See [`run_steady_state_benchmark`].
    ///
    /// # Errors
    /// * [`ComputeError::Kernel`] — a copy, a launch, or a timing operation
    ///   failed.
    pub fn benchmark(&mut self, config: &BenchmarkConfig) -> ComputeResult<SteadyStateReport> {
        let device = self.device_info()?;
        let kernels = vec![
            self.benchmark_skinning(config)?,
            self.benchmark_morph(config)?,
            self.benchmark_instancing(config)?,
        ];
        Ok(SteadyStateReport {
            device,
            warmup: config.warmup,
            iterations: config.iterations,
            kernels,
            total_allocations: self.allocations,
        })
    }

    /// Skinning benchmark: 100k-vertex batched LBS vs cold round-trip vs rayon.
    fn benchmark_skinning(&mut self, config: &BenchmarkConfig) -> ComputeResult<KernelBenchmark> {
        use crate::kernels::{skinning_batched, SkinningOptions};

        let vertices = config.skinning_vertices;
        let bones = config.skinning_bones;
        let positions_host: Vec<f32> = (0..vertices * 3)
            .map(|i| {
                let f = i as f32;
                (f * 0.001).sin() + (f * 0.0007).cos()
            })
            .collect();
        let bone_matrices_host: Vec<f32> = (0..bones * 16)
            .map(|i| {
                if i % 17 == 0 {
                    1.0
                } else {
                    0.001 * i as f32
                }
            })
            .collect();
        let bone_indices_host: Vec<u32> = (0..vertices * 4)
            .map(|i| (i % bones.max(1)) as u32)
            .collect();
        let weights_host: Vec<f32> = (0..vertices * 4)
            .map(|i| match i % 4 {
                0 => 0.4,
                1 => 0.35,
                2 => 0.25,
                _ => 0.0,
            })
            .collect();
        let bind_host = IDENTITY_MAT4;
        let bind_inv_host = IDENTITY_MAT4;

        // --- steady state: upload once, launch N times ---
        let mut pos_buf = self.upload_once(&positions_host)?;
        let bm_buf = self.upload_once(&bone_matrices_host)?;
        let bi_buf = self.upload_once(&bone_indices_host)?;
        let w_buf = self.upload_once(&weights_host)?;
        let bind_buf = self.upload_once(&[bind_host])?;
        let bind_inv_buf = self.upload_once(&[bind_inv_host])?;
        let alloc_before = self.allocations;
        let steady = self.time_gpu_ms(config.warmup, config.iterations, |arena| {
            arena.launch_skinning(
                &mut pos_buf,
                &bm_buf,
                &bi_buf,
                &w_buf,
                &bind_buf,
                &bind_inv_buf,
                vertices,
                bones,
            )
        })?;
        let steady_allocations = self.allocations.saturating_sub(alloc_before);

        // --- cold round-trip: alloc + h2d + launch + d2h per call ---
        let stream = Arc::clone(&self.stream);
        let skinning = &self.skinning;
        let mut cold_positions = positions_host.clone();
        let vertex_count_u32 = u32::try_from(vertices)
            .map_err(|_| ComputeError::Kernel("vertex count exceeds u32".into()))?;
        let bone_count_u32 = u32::try_from(bones)
            .map_err(|_| ComputeError::Kernel("bone count exceeds u32".into()))?;
        let mut cold_iter = || -> ComputeResult<()> {
            let mut v_dev = stream
                .clone_htod(&cold_positions)
                .map_err(|e| ComputeError::Kernel(format!("cold skinning h2d positions: {e}")))?;
            let bm_dev = stream
                .clone_htod(&bone_matrices_host)
                .map_err(|e| ComputeError::Kernel(format!("cold skinning h2d bones: {e}")))?;
            let bi_dev = stream
                .clone_htod(&bone_indices_host)
                .map_err(|e| ComputeError::Kernel(format!("cold skinning h2d indices: {e}")))?;
            let w_dev = stream
                .clone_htod(&weights_host)
                .map_err(|e| ComputeError::Kernel(format!("cold skinning h2d weights: {e}")))?;
            let bind_dev = stream
                .clone_htod(&bind_host)
                .map_err(|e| ComputeError::Kernel(format!("cold skinning h2d bind: {e}")))?;
            let bind_inv_dev = stream
                .clone_htod(&bind_inv_host)
                .map_err(|e| ComputeError::Kernel(format!("cold skinning h2d bind_inv: {e}")))?;
            skinning.launch_positions(
                &stream,
                &mut v_dev,
                &bm_dev,
                &bi_dev,
                &w_dev,
                &bind_dev,
                &bind_inv_dev,
                vertex_count_u32,
                bone_count_u32,
            )?;
            stream
                .synchronize()
                .map_err(|e| ComputeError::Kernel(format!("cold skinning sync: {e}")))?;
            stream
                .memcpy_dtoh(&v_dev, &mut cold_positions)
                .map_err(|e| ComputeError::Kernel(format!("cold skinning d2h: {e}")))?;
            Ok(())
        };
        let cold_ms = self.time_host(config.warmup, config.iterations, &mut cold_iter)?;

        // --- rayon CPU baseline ---
        let mut cpu_positions = positions_host.clone();
        let options = SkinningOptions::default();
        let mut cpu_iter = || -> ComputeResult<()> {
            skinning_batched(
                &mut cpu_positions,
                None,
                &bone_matrices_host,
                &bone_indices_host,
                &weights_host,
                options,
            )
            .map_err(|e| ComputeError::Kernel(format!("cpu skinning: {e}")))
        };
        let cpu_ms = self.time_host(config.warmup, config.iterations, &mut cpu_iter)?;

        Ok(KernelBenchmark {
            name: "skinning",
            workload: format!("{vertices} verts x {bones} bones, 4 influences"),
            elements: vertices,
            steady_ms: steady.per_launch_ms,
            cold_ms,
            cold_over_gpu: ratio(cold_ms, steady.per_launch_ms),
            cpu_ms,
            gpu_vs_cpu: ratio(cpu_ms, steady.per_launch_ms),
            steady_allocations,
        })
    }

    /// Morph benchmark: 1000×60-vert×8-target batched blend vs cold vs rayon.
    fn benchmark_morph(&mut self, config: &BenchmarkConfig) -> ComputeResult<KernelBenchmark> {
        use crate::kernels::morph_blend_batch_cpu;

        let batches = config.morph_batches;
        let verts = config.morph_vertices;
        let targets_count = config.morph_targets;
        let count = verts * 3; // scalar components per batch (xyz)
        let base_host = vec![1.0f32; batches * count];
        let targets_host = vec![0.5f32; batches * targets_count * count];
        let influences_host = vec![0.1f32; batches * targets_count];
        let base_influences_host: Vec<f32> = influences_host
            .chunks(targets_count)
            .map(|inf| MorphTargetMode::Absolute.base_influence(inf))
            .collect();
        let params = MorphBlendBatchParams {
            batch_count: u32::try_from(batches)
                .map_err(|_| ComputeError::Kernel("morph batch count exceeds u32".into()))?,
            count: u32::try_from(count)
                .map_err(|_| ComputeError::Kernel("morph count exceeds u32".into()))?,
            target_count: u32::try_from(targets_count)
                .map_err(|_| ComputeError::Kernel("morph target count exceeds u32".into()))?,
            components: 3,
        };

        // --- steady state ---
        let base_buf = self.upload_once(&base_host)?;
        let targets_buf = self.upload_once(&targets_host)?;
        let influences_buf = self.upload_once(&influences_host)?;
        let base_inf_buf = self.upload_once(&base_influences_host)?;
        let mut out_buf = self.upload_once(&base_host)?;
        let alloc_before = self.allocations;
        let steady = self.time_gpu_ms(config.warmup, config.iterations, |arena| {
            arena.launch_morph_batch(
                &base_buf,
                &targets_buf,
                &influences_buf,
                &base_inf_buf,
                &mut out_buf,
                &params,
            )
        })?;
        let steady_allocations = self.allocations.saturating_sub(alloc_before);

        // --- cold round-trip ---
        let stream = Arc::clone(&self.stream);
        let morph = &self.morph;
        let mut cold_out = vec![0.0f32; base_host.len()];
        let mut cold_iter = || -> ComputeResult<()> {
            let base_dev = stream
                .clone_htod(&base_host)
                .map_err(|e| ComputeError::Kernel(format!("cold morph h2d base: {e}")))?;
            let targets_dev = stream
                .clone_htod(&targets_host)
                .map_err(|e| ComputeError::Kernel(format!("cold morph h2d targets: {e}")))?;
            let influences_dev = stream
                .clone_htod(&influences_host)
                .map_err(|e| ComputeError::Kernel(format!("cold morph h2d influences: {e}")))?;
            let base_inf_dev = stream
                .clone_htod(&base_influences_host)
                .map_err(|e| ComputeError::Kernel(format!("cold morph h2d base influences: {e}")))?;
            let mut out_dev = stream
                .alloc_zeros::<f32>(base_host.len())
                .map_err(|e| ComputeError::Kernel(format!("cold morph alloc out: {e}")))?;
            morph.blend_batch_device(
                &stream,
                &base_dev,
                &targets_dev,
                &influences_dev,
                &base_inf_dev,
                &mut out_dev,
                &params,
            )?;
            stream
                .synchronize()
                .map_err(|e| ComputeError::Kernel(format!("cold morph sync: {e}")))?;
            stream
                .memcpy_dtoh(&out_dev, &mut cold_out)
                .map_err(|e| ComputeError::Kernel(format!("cold morph d2h: {e}")))?;
            Ok(())
        };
        let cold_ms = self.time_host(config.warmup, config.iterations, &mut cold_iter)?;

        // --- rayon CPU baseline ---
        let mut cpu_out = vec![0.0f32; base_host.len()];
        let mut cpu_iter = || -> ComputeResult<()> {
            morph_blend_batch_cpu(
                &base_host,
                &targets_host,
                &influences_host,
                batches,
                count,
                targets_count,
                crate::kernels::MorphBlendConfig::position(),
                &mut cpu_out,
            )
            .map_err(|e| ComputeError::Kernel(format!("cpu morph: {e}")))
        };
        let cpu_ms = self.time_host(config.warmup, config.iterations, &mut cpu_iter)?;

        Ok(KernelBenchmark {
            name: "morph",
            workload: format!("{batches} batch x {verts} verts x {targets_count} targets"),
            elements: batches * count,
            steady_ms: steady.per_launch_ms,
            cold_ms,
            cold_over_gpu: ratio(cold_ms, steady.per_launch_ms),
            cpu_ms,
            gpu_vs_cpu: ratio(cpu_ms, steady.per_launch_ms),
            steady_allocations,
        })
    }

    /// Instancing benchmark: 100k instance transforms vs cold vs rayon.
    fn benchmark_instancing(&mut self, config: &BenchmarkConfig) -> ComputeResult<KernelBenchmark> {
        use crate::kernels::transform_instances_cpu;

        let instances = config.instances;
        let model = mat4_translation(1.0, 2.0, 3.0);
        let instances_host = vec![1.0f32; instances * 16];

        // --- steady state ---
        let mut inst_buf = self.upload_once(&instances_host)?;
        let model_buf = self.upload_once(&[model])?;
        let alloc_before = self.allocations;
        let steady = self.time_gpu_ms(config.warmup, config.iterations, |arena| {
            arena.launch_transform(&mut inst_buf, &model_buf, instances)
        })?;
        let steady_allocations = self.allocations.saturating_sub(alloc_before);

        // --- cold round-trip ---
        let stream = Arc::clone(&self.stream);
        let instancing = &self.instancing;
        let mut cold_instances = instances_host.clone();
        let mut cold_iter = || -> ComputeResult<()> {
            let mut inst_dev = stream
                .clone_htod(&cold_instances)
                .map_err(|e| ComputeError::Kernel(format!("cold instancing h2d: {e}")))?;
            let model_dev = stream
                .clone_htod(&model)
                .map_err(|e| ComputeError::Kernel(format!("cold instancing h2d model: {e}")))?;
            instancing.launch_transform_instances(&stream, &mut inst_dev, &model_dev, instances)?;
            stream
                .synchronize()
                .map_err(|e| ComputeError::Kernel(format!("cold instancing sync: {e}")))?;
            stream
                .memcpy_dtoh(&inst_dev, &mut cold_instances)
                .map_err(|e| ComputeError::Kernel(format!("cold instancing d2h: {e}")))?;
            Ok(())
        };
        let cold_ms = self.time_host(config.warmup, config.iterations, &mut cold_iter)?;

        // --- rayon CPU baseline ---
        let mut cpu_instances = instances_host.clone();
        let mut cpu_iter = || -> ComputeResult<()> {
            transform_instances_cpu(&mut cpu_instances, &model)
                .map_err(|e| ComputeError::Kernel(format!("cpu instancing: {e}")))
        };
        let cpu_ms = self.time_host(config.warmup, config.iterations, &mut cpu_iter)?;

        Ok(KernelBenchmark {
            name: "instancing",
            workload: format!("{instances} instances, single model matrix"),
            elements: instances,
            steady_ms: steady.per_launch_ms,
            cold_ms,
            cold_over_gpu: ratio(cold_ms, steady.per_launch_ms),
            cpu_ms,
            gpu_vs_cpu: ratio(cpu_ms, steady.per_launch_ms),
            steady_allocations,
        })
    }
}

/// `numerator / denominator`, or `0.0` when the denominator is not positive.
fn ratio(numerator: f64, denominator: f64) -> f64 {
    if denominator > 0.0 {
        numerator / denominator
    } else {
        0.0
    }
}

/// Configuration for [`CudaDeviceArena::benchmark`] / [`run_steady_state_benchmark`].
#[derive(Clone, Copy, Debug)]
pub struct BenchmarkConfig {
    /// CUDA device ordinal.
    pub ordinal: usize,
    /// Warmup launches per kernel (not timed).
    pub warmup: u32,
    /// Measured launches per kernel.
    pub iterations: u32,
    /// Skinning vertex count.
    pub skinning_vertices: usize,
    /// Skinning bone count.
    pub skinning_bones: usize,
    /// Morph batch count (independent meshes).
    pub morph_batches: usize,
    /// Morph vertices per batch.
    pub morph_vertices: usize,
    /// Morph targets per batch.
    pub morph_targets: usize,
    /// Instance-transform count.
    pub instances: usize,
}

impl Default for BenchmarkConfig {
    /// The v0.2.0 benchmark workloads (100k skinning vertices, 1000×60×8
    /// morph, 100k instances), 20 warmup + 200 measured launches.
    fn default() -> Self {
        Self {
            ordinal: 0,
            warmup: 20,
            iterations: 200,
            skinning_vertices: 100_000,
            skinning_bones: 64,
            morph_batches: 1_000,
            morph_vertices: 60,
            morph_targets: 8,
            instances: 100_000,
        }
    }
}

/// Per-kernel steady-state vs cold-round-trip vs CPU timings.
#[derive(Clone, Debug, Default)]
pub struct KernelBenchmark {
    /// Kernel family name.
    pub name: &'static str,
    /// Human-readable workload description.
    pub workload: String,
    /// Elements processed per launch.
    pub elements: usize,
    /// Steady-state GPU-only time per launch, in milliseconds (CUDA events).
    pub steady_ms: f64,
    /// Cold per-call round-trip time, in milliseconds (alloc + h2d + launch + d2h).
    pub cold_ms: f64,
    /// `cold_ms / steady_ms` — the transfer-overhead multiplier.
    pub cold_over_gpu: f64,
    /// Rayon CPU time per iteration, in milliseconds (same workload).
    pub cpu_ms: f64,
    /// `cpu_ms / steady_ms` — the steady-state GPU speedup over rayon.
    pub gpu_vs_cpu: f64,
    /// `cuMemAlloc` calls during the steady-state phase (expected: 0).
    pub steady_allocations: u64,
}

/// A complete steady-state benchmark report.
#[derive(Clone, Debug, Default)]
pub struct SteadyStateReport {
    /// The device the benchmark ran on.
    pub device: DeviceInfo,
    /// Warmup launches per kernel.
    pub warmup: u32,
    /// Measured launches per kernel.
    pub iterations: u32,
    /// Per-kernel results (skinning, morph, instancing).
    pub kernels: Vec<KernelBenchmark>,
    /// Total `cuMemAlloc` calls during the whole run.
    pub total_allocations: u64,
}

impl fmt::Display for SteadyStateReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "CUDA steady-state benchmark — {} (sm_{}.{})",
            self.device.name, self.device.major, self.device.minor
        )?;
        writeln!(
            f,
            "warmup={} iterations={} total_cuMemAlloc={}",
            self.warmup, self.iterations, self.total_allocations
        )?;
        writeln!(f)?;
        writeln!(
            f,
            "| Kernel | Workload | Elements | GPU steady ms | Cold round-trip ms | Rayon CPU ms | GPU vs CPU | Cold/GPU |"
        )?;
        writeln!(
            f,
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"
        )?;
        for k in &self.kernels {
            writeln!(
                f,
                "| {} | {} | {} | {:.4} | {:.4} | {:.4} | {:.2}x | {:.1}x |",
                k.name,
                k.workload,
                k.elements,
                k.steady_ms,
                k.cold_ms,
                k.cpu_ms,
                k.gpu_vs_cpu,
                k.cold_over_gpu,
            )?;
        }
        Ok(())
    }
}

/// Runs the full steady-state benchmark on `config.ordinal`.
///
/// Creates a [`CudaDeviceArena`], uploads each workload once, launches it
/// `config.iterations` times (CUDA-event timed, GPU-only), then measures the
/// cold per-call round-trip and the `rayon` CPU baseline for the same
/// workload. Returns a [`SteadyStateReport`] (also [`fmt::Display`]).
///
/// This is the function the bench harness calls to answer "does `sm_89` beat
/// `rayon` on device-resident data?".
///
/// # Errors
/// * [`ComputeError::NoDevice`] / [`ComputeError::UnsupportedArch`] — no
///   usable `sm_89` device.
/// * [`ComputeError::Kernel`] — NVRTC compilation, a copy, or a launch
///   failed.
pub fn run_steady_state_benchmark(config: BenchmarkConfig) -> ComputeResult<SteadyStateReport> {
    let mut arena = CudaDeviceArena::new(config.ordinal)?;
    arena.benchmark(&config)
}

#[cfg(test)]
mod tests {
    use std::sync::{Mutex, MutexGuard, OnceLock};

    use super::*;
    use crate::kernels::{
        morph_blend_batch_cpu, skinning_batched, transform_instances_batched_cpu,
        transform_instances_cpu, transform_points_cpu, transform_points_single_cpu,
        MorphBlendConfig, SkinningOptions,
    };

    /// The tests share one arena: NVRTC compilation is expensive, and the
    /// mutex serialises the `&mut` launches.
    static SHARED_ARENA: OnceLock<Mutex<Option<CudaDeviceArena>>> = OnceLock::new();

    /// Locks the shared arena, or returns `None` when no CUDA device / NVRTC
    /// is available (the test skips).
    fn arena() -> Option<MutexGuard<'static, Option<CudaDeviceArena>>> {
        if CudaContext::device_count().ok()? == 0 {
            return None;
        }
        let mutex = SHARED_ARENA.get_or_init(|| Mutex::new(CudaDeviceArena::new(0).ok()));
        let guard = mutex.lock().unwrap_or_else(|e| e.into_inner());
        guard.is_some().then_some(guard)
    }

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn all_kernels_compile_for_sm_89() {
        // Regression test: NVRTC (pip `nvidia-cuda-nvrtc-cu12`) only provides
        // the *primitive* make_floatN constructors — the compound
        // `make_float4(float3, float)` overloads are absent, which silently
        // broke the skinning kernel (every v0.2.0 GPU test fell back to CPU).
        if CudaContext::device_count()
            .map(|count| count == 0)
            .unwrap_or(true)
        {
            return;
        }
        let arena = CudaDeviceArena::new(0).expect("all three kernel families must compile for sm_89");
        assert_eq!(arena.allocations(), 0);
        let info = arena.device_info().expect("device info");
        assert!(info.supports_sm_89(), "device must be sm_89+");
    }

    #[test]
    fn arena_and_buffers_are_send_sync() {
        assert_send_sync::<CudaDeviceArena>();
        assert_send_sync::<DeviceBuffer<f32>>();
        assert_send_sync::<DeviceBuffer<u32>>();
        assert_send_sync::<DeviceBuffer<Mat4>>();
        assert_send_sync::<GpuTiming>();
        assert_send_sync::<SteadyStateReport>();
        assert_send_sync::<KernelBenchmark>();
    }

    #[test]
    fn upload_download_roundtrip() {
        let Some(mut guard) = arena() else { return };
        let arena = guard.as_mut().expect("arena");
        let host: Vec<f32> = (0..1000).map(|i| i as f32 * 0.5 - 250.0).collect();
        let buf = arena.upload_once(&host).expect("upload");
        assert_eq!(buf.len(), host.len());
        assert_eq!(buf.num_bytes(), host.len() * 4);
        let mut out = vec![0.0f32; host.len()];
        arena.download(&buf, &mut out).expect("download");
        assert_eq!(out, host);
    }

    #[test]
    fn upload_download_u32_and_mat4() {
        let Some(mut guard) = arena() else { return };
        let arena = guard.as_mut().expect("arena");
        let indices: Vec<u32> = (0..256).map(|i| i as u32 * 3).collect();
        let idx_buf = arena.upload_once(&indices).expect("upload u32");
        let mut idx_out = vec![0u32; 256];
        arena.download(&idx_buf, &mut idx_out).expect("download u32");
        assert_eq!(idx_out, indices);

        let matrices: Vec<Mat4> = (0..8)
            .map(|i| mat4_translation(i as f32, 0.0, 0.0))
            .collect();
        let mat_buf = arena.upload_once(&matrices).expect("upload mat4");
        assert_eq!(mat_buf.len(), 8);
        let mut mat_out = vec![[0.0f32; 16]; 8];
        arena.download(&mat_buf, &mut mat_out).expect("download mat4");
        assert_eq!(mat_out, matrices);
    }

    #[test]
    fn buffer_reuse_avoids_allocation() {
        let Some(mut guard) = arena() else { return };
        let arena = guard.as_mut().expect("arena");
        let host = vec![1.0f32; 4096];
        let first = arena.upload_once(&host).expect("upload 1");
        let after_first = arena.allocations();
        arena.release(first);
        let second = arena.upload_once(&host).expect("upload 2");
        assert_eq!(
            arena.allocations(),
            after_first,
            "reusing a released buffer must not cuMemAlloc"
        );
        let mut out = vec![0.0f32; 4096];
        arena.download(&second, &mut out).expect("download");
        assert_eq!(out, host);
    }

    #[test]
    fn oversized_reuse_tracks_logical_length() {
        let Some(mut guard) = arena() else { return };
        let arena = guard.as_mut().expect("arena");
        let big = vec![1.0f32; 1024];
        let big_buf = arena.upload_once(&big).expect("upload big");
        arena.release(big_buf);
        let small = vec![2.0f32; 128];
        let small_buf = arena.upload_once(&small).expect("upload small");
        assert_eq!(
            small_buf.len(),
            128,
            "logical length must be the upload length, not the capacity"
        );
        let mut out = vec![0.0f32; 128];
        arena.download(&small_buf, &mut out).expect("download");
        assert_eq!(out, small);
    }

    #[test]
    fn preallocate_warms_free_list() {
        let Some(mut guard) = arena() else { return };
        let arena = guard.as_mut().expect("arena");
        arena.preallocate(1024, 256, 16).expect("preallocate");
        let before = arena.allocations();
        let f32_buf = arena
            .upload_once(&vec![1.0f32; 512])
            .expect("upload f32");
        let u32_buf = arena.upload_once(&vec![1u32; 128]).expect("upload u32");
        let mat_buf = arena
            .upload_once(&vec![IDENTITY_MAT4; 4])
            .expect("upload mat4");
        assert_eq!(
            arena.allocations(),
            before,
            "preallocate must cover the uploads"
        );
        drop((f32_buf, u32_buf, mat_buf));
    }

    #[test]
    fn upload_rejects_empty_and_download_rejects_small_output() {
        let Some(mut guard) = arena() else { return };
        let arena = guard.as_mut().expect("arena");
        let empty: [f32; 0] = [];
        assert!(arena.upload_once(&empty).is_err());
        let buf = arena.upload_once(&[1.0f32; 16]).expect("upload");
        let mut out = [0.0f32; 8];
        assert!(arena.download(&buf, &mut out).is_err());
    }

    #[test]
    fn skinning_matches_cpu_reference() {
        let Some(mut guard) = arena() else { return };
        let arena = guard.as_mut().expect("arena");
        let vertices = 4096usize;
        let bones = 8usize;
        let mut positions: Vec<f32> = (0..vertices * 3)
            .map(|i| {
                let f = i as f32;
                (f * 0.01).sin() * 2.0
            })
            .collect();
        let bone_matrices: Vec<f32> = (0..bones * 16)
            .map(|i| {
                if i % 17 == 0 {
                    1.0
                } else {
                    0.01 * i as f32
                }
            })
            .collect();
        let bone_indices: Vec<u32> = (0..vertices * 4)
            .map(|i| (i % bones) as u32)
            .collect();
        let weights: Vec<f32> = (0..vertices * 4)
            .map(|i| match i % 4 {
                0 => 0.4,
                1 => 0.35,
                2 => 0.25,
                _ => 0.0,
            })
            .collect();
        let bind = mat4_translation(0.5, -0.25, 1.0);
        let bind_inv = mat4_translation(-0.5, 0.25, -1.0);

        let mut expected = positions.clone();
        skinning_batched(
            &mut expected,
            None,
            &bone_matrices,
            &bone_indices,
            &weights,
            SkinningOptions::default().with_bind_matrices(bind, bind_inv),
        )
        .expect("cpu skinning");

        let mut pos_buf = arena.upload_once(&positions).expect("upload positions");
        let bm_buf = arena.upload_once(&bone_matrices).expect("upload bones");
        let bi_buf = arena.upload_once(&bone_indices).expect("upload indices");
        let w_buf = arena.upload_once(&weights).expect("upload weights");
        let bind_buf = arena.upload_once(&[bind]).expect("upload bind");
        let bind_inv_buf = arena.upload_once(&[bind_inv]).expect("upload bind_inv");
        arena
            .launch_skinning(
                &mut pos_buf,
                &bm_buf,
                &bi_buf,
                &w_buf,
                &bind_buf,
                &bind_inv_buf,
                vertices,
                bones,
            )
            .expect("launch skinning");
        arena.sync().expect("sync");
        arena.download(&pos_buf, &mut positions).expect("download");

        for (i, (a, e)) in positions.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - e).abs() <= 1e-4,
                "component {i}: gpu {a}, cpu {e}"
            );
        }
    }

    #[test]
    fn skinning_normals_match_cpu_reference() {
        let Some(mut guard) = arena() else { return };
        let arena = guard.as_mut().expect("arena");
        let vertices = 1024usize;
        let bones = 4usize;
        let mut normals: Vec<f32> = (0..vertices * 3)
            .map(|i| (i as f32 * 0.01).cos())
            .collect();
        let bone_matrices: Vec<f32> = (0..bones * 16)
            .map(|i| {
                if i % 17 == 0 {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        let bone_indices: Vec<u32> = (0..vertices * 4)
            .map(|i| (i % bones) as u32)
            .collect();
        let weights: Vec<f32> = (0..vertices * 4)
            .map(|i| match i % 4 {
                0 => 0.5,
                1 => 0.5,
                _ => 0.0,
            })
            .collect();
        let bind = mat4_translation(1.0, 2.0, 3.0);
        let bind_inv = mat4_translation(-1.0, -2.0, -3.0);

        let mut dummy_positions = vec![0.0f32; vertices * 3];
        let mut expected = normals.clone();
        skinning_batched(
            &mut dummy_positions,
            Some(&mut expected),
            &bone_matrices,
            &bone_indices,
            &weights,
            SkinningOptions::default().with_bind_matrices(bind, bind_inv),
        )
        .expect("cpu skinning normals");

        let mut n_buf = arena.upload_once(&normals).expect("upload normals");
        let bm_buf = arena.upload_once(&bone_matrices).expect("upload bones");
        let bi_buf = arena.upload_once(&bone_indices).expect("upload indices");
        let w_buf = arena.upload_once(&weights).expect("upload weights");
        let bind_buf = arena.upload_once(&[bind]).expect("upload bind");
        let bind_inv_buf = arena.upload_once(&[bind_inv]).expect("upload bind_inv");
        arena
            .launch_skinning_normals(
                &mut n_buf,
                &bm_buf,
                &bi_buf,
                &w_buf,
                &bind_buf,
                &bind_inv_buf,
                vertices,
                bones,
            )
            .expect("launch skinning normals");
        arena.sync().expect("sync");
        arena.download(&n_buf, &mut normals).expect("download");

        for (i, (a, e)) in normals.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - e).abs() <= 1e-4,
                "normal component {i}: gpu {a}, cpu {e}"
            );
        }
    }

    #[test]
    fn morph_batch_matches_cpu_reference() {
        let Some(mut guard) = arena() else { return };
        let arena = guard.as_mut().expect("arena");
        let batches = 4usize;
        let count = 30usize; // 10 verts x 3
        let targets_count = 3usize;
        let base_host: Vec<f32> = (0..batches * count).map(|i| i as f32 * 0.1).collect();
        let targets_host: Vec<f32> = (0..batches * targets_count * count)
            .map(|i| (i as f32 * 0.05).sin())
            .collect();
        let influences_host: Vec<f32> = (0..batches * targets_count)
            .map(|i| 0.1 + 0.05 * (i % 3) as f32)
            .collect();
        let base_influences_host: Vec<f32> = influences_host
            .chunks(targets_count)
            .map(|inf| MorphTargetMode::Absolute.base_influence(inf))
            .collect();
        let params = MorphBlendBatchParams {
            batch_count: batches as u32,
            count: count as u32,
            target_count: targets_count as u32,
            components: 3,
        };

        let mut expected = vec![0.0f32; batches * count];
        morph_blend_batch_cpu(
            &base_host,
            &targets_host,
            &influences_host,
            batches,
            count,
            targets_count,
            MorphBlendConfig::position(),
            &mut expected,
        )
        .expect("cpu morph");

        let base_buf = arena.upload_once(&base_host).expect("upload base");
        let targets_buf = arena.upload_once(&targets_host).expect("upload targets");
        let influences_buf = arena.upload_once(&influences_host).expect("upload influences");
        let base_inf_buf = arena
            .upload_once(&base_influences_host)
            .expect("upload base influences");
        let mut out_buf = arena.upload_once(&base_host).expect("upload out");
        arena
            .launch_morph_batch(
                &base_buf,
                &targets_buf,
                &influences_buf,
                &base_inf_buf,
                &mut out_buf,
                &params,
            )
            .expect("launch morph");
        arena.sync().expect("sync");
        let mut actual = vec![0.0f32; batches * count];
        arena.download(&out_buf, &mut actual).expect("download");

        for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!((a - e).abs() <= 1e-6, "component {i}: gpu {a}, cpu {e}");
        }
    }

    #[test]
    fn morph_single_matches_cpu_reference() {
        let Some(mut guard) = arena() else { return };
        let arena = guard.as_mut().expect("arena");
        let count = 300usize;
        let targets_count = 4usize;
        let base_host: Vec<f32> = (0..count).map(|i| i as f32 * 0.1).collect();
        let targets_host: Vec<f32> = (0..targets_count * count)
            .map(|i| (i as f32 * 0.05).cos())
            .collect();
        let influences_host: Vec<f32> = vec![0.2; targets_count];
        let params = MorphBlendParams {
            count: count as u32,
            target_count: targets_count as u32,
            base_influence: MorphTargetMode::Absolute.base_influence(&influences_host),
            components: 3,
        };

        let mut expected = vec![0.0f32; count];
        morph_blend_batch_cpu(
            &base_host,
            &targets_host,
            &influences_host,
            1,
            count,
            targets_count,
            MorphBlendConfig::position(),
            &mut expected,
        )
        .expect("cpu morph single");

        let base_buf = arena.upload_once(&base_host).expect("upload base");
        let targets_buf = arena.upload_once(&targets_host).expect("upload targets");
        let influences_buf = arena.upload_once(&influences_host).expect("upload influences");
        let mut out_buf = arena.upload_once(&base_host).expect("upload out");
        arena
            .launch_morph(&base_buf, &targets_buf, &influences_buf, &mut out_buf, &params)
            .expect("launch morph single");
        arena.sync().expect("sync");
        let mut actual = vec![0.0f32; count];
        arena.download(&out_buf, &mut actual).expect("download");

        for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!((a - e).abs() <= 1e-6, "component {i}: gpu {a}, cpu {e}");
        }
    }

    #[test]
    fn instancing_matches_cpu_reference() {
        let Some(mut guard) = arena() else { return };
        let arena = guard.as_mut().expect("arena");
        let instances = 4096usize;
        let model = mat4_translation(1.0, 2.0, 3.0);
        let mut host: Vec<f32> = (0..instances * 16)
            .map(|i| {
                let f = i as f32;
                if i % 17 == 0 {
                    1.0
                } else {
                    f * 0.001
                }
            })
            .collect();
        let mut expected = host.clone();
        transform_instances_cpu(&mut expected, &model).expect("cpu transform");

        let mut inst_buf = arena.upload_once(&host).expect("upload instances");
        let model_buf = arena.upload_once(&[model]).expect("upload model");
        arena
            .launch_transform(&mut inst_buf, &model_buf, instances)
            .expect("launch transform");
        arena.sync().expect("sync");
        arena.download(&inst_buf, &mut host).expect("download");

        for (i, (a, e)) in host.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - e).abs() <= 1e-4,
                "element {i}: gpu {a}, cpu {e}"
            );
        }
    }

    #[test]
    fn instancing_batched_and_points_match_cpu_reference() {
        let Some(mut guard) = arena() else { return };
        let arena = guard.as_mut().expect("arena");
        let count = 1024usize;

        // --- batched: instances[i] = models[i] * instances[i] ---
        let mut instances: Vec<f32> = (0..count * 16)
            .map(|i| {
                let f = i as f32;
                if i % 17 == 0 {
                    1.0
                } else {
                    f * 0.001
                }
            })
            .collect();
        let models: Vec<Mat4> = (0..count)
            .map(|i| mat4_translation(i as f32 * 0.01, 0.0, 0.0))
            .collect();
        let mut models_flat = Vec::with_capacity(count * 16);
        for m in &models {
            models_flat.extend_from_slice(m);
        }
        let mut expected = instances.clone();
        transform_instances_batched_cpu(&mut expected, &models_flat).expect("cpu batched");

        let mut inst_buf = arena.upload_once(&instances).expect("upload instances");
        let models_buf = arena.upload_once(&models).expect("upload models");
        arena
            .launch_transform_batched(&mut inst_buf, &models_buf, count)
            .expect("launch batched");
        arena.sync().expect("sync");
        arena.download(&inst_buf, &mut instances).expect("download batched");
        for (i, (a, e)) in instances.iter().zip(expected.iter()).enumerate() {
            assert!((a - e).abs() <= 1e-4, "batched element {i}: gpu {a}, cpu {e}");
        }

        // --- points: points[i] = matrices[i] * points[i] ---
        let mut points: Vec<f32> = (0..count * 3)
            .map(|i| (i as f32 * 0.01).sin())
            .collect();
        let matrices_flat = models_flat.clone();
        let mut expected_points = points.clone();
        transform_points_cpu(&mut expected_points, &matrices_flat).expect("cpu points");

        let mut points_buf = arena.upload_once(&points).expect("upload points");
        let matrices_buf = arena.upload_once(&models).expect("upload matrices");
        arena
            .launch_transform_points(&mut points_buf, &matrices_buf, count)
            .expect("launch points");
        arena.sync().expect("sync");
        arena.download(&points_buf, &mut points).expect("download points");
        for (i, (a, e)) in points.iter().zip(expected_points.iter()).enumerate() {
            assert!((a - e).abs() <= 1e-4, "point {i}: gpu {a}, cpu {e}");
        }

        // --- points single: points[i] = model * points[i] ---
        let model = mat4_translation(2.0, -1.0, 0.5);
        let mut single_points = points.clone();
        let mut expected_single = single_points.clone();
        transform_points_single_cpu(&mut expected_single, &model).expect("cpu points single");
        let model_buf = arena.upload_once(&[model]).expect("upload single model");
        arena
            .launch_transform_points_single(&mut points_buf, &model_buf, count)
            .expect("launch points single");
        arena.sync().expect("sync");
        arena
            .download(&points_buf, &mut single_points)
            .expect("download points single");
        for (i, (a, e)) in single_points.iter().zip(expected_single.iter()).enumerate() {
            assert!((a - e).abs() <= 1e-4, "single point {i}: gpu {a}, cpu {e}");
        }
    }

    #[test]
    fn steady_state_launches_and_times() {
        let Some(mut guard) = arena() else { return };
        let arena = guard.as_mut().expect("arena");
        let vertices = 1024usize;
        let bones = 4usize;
        let positions_host: Vec<f32> = (0..vertices * 3)
            .map(|i| (i as f32 * 0.01).sin())
            .collect();
        let bone_matrices_host: Vec<f32> = (0..bones * 16)
            .map(|i| {
                if i % 17 == 0 {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        let bone_indices_host: Vec<u32> = (0..vertices * 4)
            .map(|i| (i % bones) as u32)
            .collect();
        let weights_host: Vec<f32> = (0..vertices * 4)
            .map(|i| match i % 4 {
                0 => 0.5,
                1 => 0.5,
                _ => 0.0,
            })
            .collect();

        let mut pos_buf = arena.upload_once(&positions_host).expect("upload positions");
        let bm_buf = arena.upload_once(&bone_matrices_host).expect("upload bones");
        let bi_buf = arena.upload_once(&bone_indices_host).expect("upload indices");
        let w_buf = arena.upload_once(&weights_host).expect("upload weights");
        let bind_buf = arena.upload_once(&[IDENTITY_MAT4]).expect("upload bind");
        let bind_inv_buf = arena.upload_once(&[IDENTITY_MAT4]).expect("upload bind_inv");

        let before = arena.allocations();
        let timing = arena
            .time_gpu_ms(2, 16, |arena| {
                arena.launch_skinning(
                    &mut pos_buf,
                    &bm_buf,
                    &bi_buf,
                    &w_buf,
                    &bind_buf,
                    &bind_inv_buf,
                    vertices,
                    bones,
                )
            })
            .expect("time_gpu_ms");
        assert_eq!(timing.iterations, 16);
        assert!(timing.total_ms >= 0.0);
        assert!(timing.per_launch_ms >= 0.0);
        assert!(timing.launches_per_second() >= 0.0);
        assert_eq!(
            arena.allocations(),
            before,
            "steady state must not cuMemAlloc"
        );

        let mut out = vec![0.0f32; vertices * 3];
        arena.download(&pos_buf, &mut out).expect("download");
        assert!(out.iter().all(|v| v.is_finite()), "kernel output must be finite");
    }

    #[test]
    fn steady_state_benchmark_report() {
        let Some(mut guard) = arena() else { return };
        let arena = guard.as_mut().expect("arena");
        let config = BenchmarkConfig {
            warmup: 2,
            iterations: 8,
            skinning_vertices: 4096,
            skinning_bones: 8,
            morph_batches: 8,
            morph_vertices: 16,
            morph_targets: 4,
            instances: 4096,
            ..Default::default()
        };
        let report = arena.benchmark(&config).expect("benchmark");
        assert_eq!(report.kernels.len(), 3);
        assert_eq!(report.iterations, 8);
        for k in &report.kernels {
            assert!(k.steady_ms >= 0.0, "{} steady_ms", k.name);
            assert!(k.cold_ms >= 0.0, "{} cold_ms", k.name);
            assert!(k.cpu_ms >= 0.0, "{} cpu_ms", k.name);
            assert_eq!(
                k.steady_allocations, 0,
                "{} steady state must not cuMemAlloc",
                k.name
            );
        }
        let display = report.to_string();
        assert!(display.contains("skinning"));
        assert!(display.contains("morph"));
        assert!(display.contains("instancing"));
    }

    #[test]
    fn run_steady_state_benchmark_free_function() {
        if CudaContext::device_count()
            .map(|count| count == 0)
            .unwrap_or(true)
        {
            return;
        }
        let config = BenchmarkConfig {
            warmup: 1,
            iterations: 4,
            skinning_vertices: 1024,
            skinning_bones: 4,
            morph_batches: 2,
            morph_vertices: 8,
            morph_targets: 2,
            instances: 1024,
            ..Default::default()
        };
        let report = run_steady_state_benchmark(config).expect("free-function benchmark");
        assert_eq!(report.kernels.len(), 3);
    }
}
