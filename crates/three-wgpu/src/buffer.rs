//! `Buffer` — a 1:1 Rust port of Three.js r188's
//! [`src/renderers/common/Buffer.js`](https://github.com/mrdoob/three.js/blob/dev/src/renderers/common/Buffer.js),
//! [`StorageBuffer.js`](https://github.com/mrdoob/three.js/blob/dev/src/renderers/common/StorageBuffer.js)
//! and
//! [`BufferUtils.js`](https://github.com/mrdoob/three.js/blob/dev/src/renderers/common/BufferUtils.js),
//! plus the GPU-side [`GpuBuffer`] wrapper used by the renderer. The
//! uniform-buffer half of the port (`UniformBuffer.js`) lives in
//! [`uniform`](crate::uniform).
//!
//! # Layers
//!
//! | Rust | Upstream | Role |
//! | --- | --- | --- |
//! | [`Buffer`] | `Binding` + `Buffer` | binding-level buffer descriptor: name, shader-stage visibility, update ranges |
//! | [`StorageBuffer`] | `StorageBuffer` | CPU-side snapshot of a [`BufferAttribute`] for storage bindings |
//! | [`GpuBuffer`] | `device.createBuffer` / `queue.writeBuffer` | GPU-side [`wgpu::Buffer`] wrapper |
//! | [`GpuBufferDescriptor`] | `GPUBufferDescriptor` | builder for [`GpuBuffer`] |
//! | [`get_float_length`] & friends | `BufferUtils` | STD140 chunk-alignment helpers |
//!
//! # 256-byte alignment
//!
//! WebGPU requires uniform-buffer offsets (and, on most backends, uniform-buffer
//! sizes) to be multiples of 256 bytes. [`UNIFORM_BUFFER_ALIGNMENT`] freezes
//! that value; every uniform buffer allocated by this crate is padded to it
//! with zero bytes ([`bytemuck::Zeroable`] semantics), so a
//! [`uniform::UniformBuffer`](crate::uniform::UniformBuffer) can be uploaded
//! with a single [`Queue::write_buffer`](wgpu::Queue::write_buffer) call.
//!
//! # Rust-specific notes
//!
//! * Upstream `Buffer._buffer` is a `TypedArray` shared by reference with the
//!   owning `BufferAttribute`. Rust has no shared mutable ownership, so
//!   [`StorageBuffer`] holds an owned snapshot of the attribute bytes; refresh
//!   it with [`StorageBuffer::write_attribute`] after mutating the attribute.
//! * Upstream `Buffer.update()` returns `true` unconditionally; the Rust port
//!   keeps that behaviour ([`Buffer::update`]).
//! * The upstream `isBuffer` / `isUniformBuffer` / `isStorageBuffer` type-test
//!   flags become [`Buffer::is_buffer`], [`Buffer::is_uniform_buffer`] and
//!   [`Buffer::is_storage_buffer`].
//!
//! ```
//! use three_wgpu::{Buffer, GpuBufferDescriptor, StorageBuffer, get_float_length};
//! use three_geometries::BufferAttribute;
//! use wgpu::BufferUsages;
//!
//! let attribute = BufferAttribute::new(vec![1.0f32, 2.0, 3.0, 4.0], 1);
//! let storage = StorageBuffer::from_attribute("positions", &attribute);
//! assert_eq!(storage.byte_length(), 16);
//!
//! let descriptor = GpuBufferDescriptor::new(256, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
//! assert_eq!(descriptor.size, 256);
//!
//! assert_eq!(get_float_length(17), 32); // STD140 chunk alignment
//! ```

use std::any::Any;
use std::num::NonZeroU64;
use std::ops::RangeBounds;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

use bytemuck::{Pod, bytes_of, cast_slice};
use three_geometries::BufferAttribute;
use wgpu::{
    BufferAddress, BufferBinding, BufferUsages, Device, MapMode, PollType, Queue, ShaderStages,
};

/// Size of a chunk in bytes (STD140 layout).
///
/// Upstream `BufferUtils.GPU_CHUNK_BYTES = 16`.
pub const GPU_CHUNK_BYTES: u64 = 16;

/// WebGPU uniform-buffer offset alignment, in bytes.
///
/// The WebGPU specification requires uniform-buffer offsets to be multiples of
/// 256 bytes; most native backends also require the buffer *size* to be a
/// multiple of 256. The task contract freezes this value, so every uniform
/// buffer allocated by this module is padded to it.
pub const UNIFORM_BUFFER_ALIGNMENT: u64 = 256;

/// Returns `size` rounded up to the next multiple of `alignment`.
///
/// `alignment` must be a power of two. Returns `size` unchanged when
/// `alignment` is zero.
///
/// ```
/// use three_wgpu::pad_to_alignment;
/// assert_eq!(pad_to_alignment(1, 256), 256);
/// assert_eq!(pad_to_alignment(256, 256), 256);
/// assert_eq!(pad_to_alignment(257, 256), 512);
/// ```
#[must_use]
pub const fn pad_to_alignment(size: u64, alignment: u64) -> u64 {
    if alignment == 0 {
        return size;
    }
    let remainder = size % alignment;
    if remainder == 0 {
        size
    } else {
        size + (alignment - remainder)
    }
}

/// Returns the padded length in bytes for a buffer of `float_length` bytes
/// (upstream `getFloatLength`).
///
/// Ensures chunk-size alignment according to STD140 layout:
///
/// ```js
/// floatLength + ((GPU_CHUNK_BYTES - (floatLength % GPU_CHUNK_BYTES)) % GPU_CHUNK_BYTES)
/// ```
///
/// ```
/// use three_wgpu::get_float_length;
/// assert_eq!(get_float_length(0), 0);
/// assert_eq!(get_float_length(1), 16);
/// assert_eq!(get_float_length(16), 16);
/// assert_eq!(get_float_length(17), 32);
/// ```
#[must_use]
pub const fn get_float_length(float_length: u64) -> u64 {
    float_length + ((GPU_CHUNK_BYTES - (float_length % GPU_CHUNK_BYTES)) % GPU_CHUNK_BYTES)
}

/// Returns the total padded length in bytes for `count` vectors of
/// `vector_length` components (upstream `getVectorLength`).
///
/// ```
/// use three_wgpu::get_vector_length;
/// // Upstream quirk: getVectorLength treats the float count as a byte count,
/// // so getVectorLength(4, 4) is 16 (not 64). 1:1 parity is required.
/// assert_eq!(get_vector_length(3, 3), 16);
/// assert_eq!(get_vector_length(4, 4), 16);
/// ```
#[must_use]
pub const fn get_vector_length(count: u64, vector_length: u64) -> u64 {
    let stride_length = get_stride_length(vector_length);
    get_float_length(stride_length * count)
}

/// Returns the stride length in bytes for a vector of `vector_length`
/// components (upstream `getStrideLength`).
///
/// The stride is always a multiple of 4 (one `vec4`).
///
/// ```
/// use three_wgpu::get_stride_length;
/// assert_eq!(get_stride_length(1), 4);
/// assert_eq!(get_stride_length(3), 4);
/// assert_eq!(get_stride_length(4), 4);
/// ```
#[must_use]
pub const fn get_stride_length(vector_length: u64) -> u64 {
    const STRIDE: u64 = 4;
    vector_length + ((STRIDE - (vector_length % STRIDE)) % STRIDE)
}

/// A buffer binding (upstream `Binding` + `Buffer`).
///
/// This trait merges the upstream abstract `Binding` base class (name +
/// shader-stage visibility) with the abstract `Buffer` class (byte length,
/// update ranges, `update` / `release`). Concrete bindings are
/// [`uniform::UniformBuffer`](crate::uniform::UniformBuffer) and
/// [`StorageBuffer`]; the GPU-side counterpart is [`GpuBuffer`].
///
/// Implementors must be `'static` so the renderer can downcast them with
/// [`Buffer::as_any`].
pub trait Buffer: Any {
    /// Returns the binding's name (upstream `Binding.name`).
    fn name(&self) -> &str;

    /// Returns the shader stages this binding is visible in
    /// (upstream `Binding.visibility`).
    fn visibility(&self) -> ShaderStages;

    /// Adds `visibility` to the binding's stage mask (upstream `setVisibility`).
    fn set_visibility(&mut self, visibility: ShaderStages);

    /// The buffer's byte length, padded to [`GPU_CHUNK_BYTES`]
    /// (upstream `Buffer.byteLength`).
    fn byte_length(&self) -> u64;

    /// Updates the binding.
    ///
    /// Upstream `Buffer.update()` returns `true` unconditionally: a buffer
    /// binding always has to be (re-)uploaded. Returns `true` when the buffer
    /// has been updated and must be uploaded to the GPU.
    fn update(&mut self) -> bool;

    /// Releases the CPU-side data (upstream `Buffer.release`).
    fn release(&mut self);

    /// The pending update ranges (upstream `Buffer.updateRanges`).
    ///
    /// Each tuple is `(start, count)` in bytes.
    fn update_ranges(&self) -> &[(u32, u32)];

    /// Adds an update range (upstream `addUpdateRange`).
    ///
    /// `start` and `count` are in bytes.
    fn add_update_range(&mut self, start: u32, count: u32);

    /// Clears all update ranges (upstream `clearUpdateRanges`).
    fn clear_update_ranges(&mut self);

    /// Type-testing flag (upstream `isBuffer`). Always `true`.
    fn is_buffer(&self) -> bool {
        true
    }

    /// Type-testing flag (upstream `isUniformBuffer`).
    fn is_uniform_buffer(&self) -> bool {
        false
    }

    /// Type-testing flag (upstream `isStorageBuffer`).
    fn is_storage_buffer(&self) -> bool {
        false
    }

    /// Downcast support (upstream `instanceof` checks).
    fn as_any(&self) -> &dyn Any;

    /// Downcast support (upstream `instanceof` checks).
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

/// A CPU-side storage buffer (upstream `StorageBuffer`).
///
/// Snapshots the bytes of a [`BufferAttribute`] so they can be uploaded to a
/// [`GpuBuffer`] with [`BufferUsages::STORAGE`]. Upstream shares the attribute
/// array by reference; Rust owns a copy, so call
/// [`StorageBuffer::write_attribute`] after mutating the attribute.
///
/// ```
/// use three_wgpu::StorageBuffer;
/// use three_geometries::BufferAttribute;
///
/// let attribute = BufferAttribute::new(vec![1.0f32, 2.0, 3.0, 4.0], 1);
/// let buffer = StorageBuffer::from_attribute("positions", &attribute);
/// assert_eq!(buffer.count(), 4);
/// assert_eq!(buffer.item_size(), 1);
/// assert_eq!(&buffer.data()[..4], &1.0f32.to_le_bytes());
/// ```
pub struct StorageBuffer {
    name: String,
    data: Vec<u8>,
    item_size: u32,
    count: u32,
    visibility: ShaderStages,
    update_ranges: Vec<(u32, u32)>,
}

impl StorageBuffer {
    /// Creates an empty storage buffer named `name`.
    #[must_use]
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_string(),
            data: Vec::new(),
            item_size: 0,
            count: 0,
            visibility: ShaderStages::empty(),
            update_ranges: Vec::new(),
        }
    }

    /// Creates a storage buffer named `name` from a [`BufferAttribute`]
    /// (upstream `new StorageBuffer(name, attribute)`).
    ///
    /// The attribute bytes are copied into the binding.
    #[must_use]
    pub fn from_attribute<T: Pod>(name: &str, attribute: &BufferAttribute<T>) -> Self {
        let mut buffer = Self::new(name);
        buffer.write_attribute(attribute);
        buffer
    }

    /// Creates a storage buffer named `name` from a Pod slice.
    #[must_use]
    pub fn from_slice<T: Pod>(name: &str, values: &[T]) -> Self {
        let mut buffer = Self::new(name);
        buffer.write_slice(values);
        buffer
    }

    /// Returns the staged bytes.
    #[must_use]
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// Returns an exclusive reference to the staged bytes.
    #[must_use]
    pub fn data_mut(&mut self) -> &mut [u8] {
        &mut self.data
    }

    /// The number of components per vertex (upstream `attribute.itemSize`).
    #[must_use]
    pub fn item_size(&self) -> u32 {
        self.item_size
    }

    /// The number of elements (upstream `attribute.count`).
    #[must_use]
    pub fn count(&self) -> u32 {
        self.count
    }

    /// Re-snapshots the bytes of `attribute`.
    ///
    /// Call this after mutating the attribute so the next upload sees the new
    /// data.
    pub fn write_attribute<T: Pod>(&mut self, attribute: &BufferAttribute<T>) {
        self.data = attribute.as_bytes().to_vec();
        self.item_size = attribute.item_size;
        self.count = attribute.count();
    }

    /// Replaces the staged bytes with `values`.
    pub fn write_slice<T: Pod>(&mut self, values: &[T]) {
        self.data = cast_slice(values).to_vec();
        self.item_size = 1;
        self.count = values.len() as u32;
    }

    /// Clears the staged bytes and metadata.
    pub fn clear(&mut self) {
        self.data.clear();
        self.item_size = 0;
        self.count = 0;
    }
}

impl Buffer for StorageBuffer {
    fn name(&self) -> &str {
        &self.name
    }

    fn visibility(&self) -> ShaderStages {
        self.visibility
    }

    fn set_visibility(&mut self, visibility: ShaderStages) {
        self.visibility |= visibility;
    }

    fn byte_length(&self) -> u64 {
        get_float_length(self.data.len() as u64)
    }

    fn update(&mut self) -> bool {
        true
    }

    fn release(&mut self) {
        self.data = Vec::new();
        self.update_ranges.clear();
    }

    fn update_ranges(&self) -> &[(u32, u32)] {
        &self.update_ranges
    }

    fn add_update_range(&mut self, start: u32, count: u32) {
        self.update_ranges.push((start, count));
    }

    fn clear_update_ranges(&mut self) {
        self.update_ranges.clear();
    }

    fn is_storage_buffer(&self) -> bool {
        true
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

#[allow(clippy::missing_fields_in_debug, reason = "the byte buffer is intentionally omitted")]
impl std::fmt::Debug for StorageBuffer {
    /// Formats the storage buffer without dumping its byte contents.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StorageBuffer")
            .field("name", &self.name)
            .field("size", &self.data.len())
            .field("item_size", &self.item_size)
            .field("count", &self.count)
            .field("visibility", &self.visibility)
            .finish()
    }
}

/// Builder for [`GpuBuffer`] (upstream `GPUBufferDescriptor`).
///
/// ```
/// use three_wgpu::GpuBufferDescriptor;
/// use wgpu::BufferUsages;
///
/// let descriptor = GpuBufferDescriptor::new(1024, BufferUsages::VERTEX | BufferUsages::COPY_DST)
///     .with_label("positions")
///     .mapped_at_creation(false);
/// assert_eq!(descriptor.label, "positions");
/// assert!(!descriptor.mapped_at_creation);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuBufferDescriptor {
    /// Debug label (upstream `GPUBufferDescriptor.label`).
    pub label: String,
    /// Size of the buffer in bytes (upstream `GPUBufferDescriptor.size`).
    pub size: BufferAddress,
    /// Allowed usages (upstream `GPUBufferDescriptor.usage`).
    pub usage: BufferUsages,
    /// Whether the buffer may be mapped immediately after creation
    /// (upstream `GPUBufferDescriptor.mappedAtCreation`).
    pub mapped_at_creation: bool,
}

impl GpuBufferDescriptor {
    /// Creates a descriptor for a buffer of `size` bytes with `usage`.
    ///
    /// The label is empty and `mapped_at_creation` is `false`.
    #[must_use]
    pub fn new(size: BufferAddress, usage: BufferUsages) -> Self {
        Self {
            label: String::new(),
            size,
            usage,
            mapped_at_creation: false,
        }
    }

    /// Sets the debug label (builder).
    #[must_use]
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = label.into();
        self
    }

    /// Sets `mapped_at_creation` (builder).
    #[must_use]
    pub fn mapped_at_creation(mut self, mapped_at_creation: bool) -> Self {
        self.mapped_at_creation = mapped_at_creation;
        self
    }

    /// Converts the descriptor into a [`wgpu::BufferDescriptor`].
    #[must_use]
    pub fn to_wgpu(&self) -> wgpu::BufferDescriptor<'_> {
        wgpu::BufferDescriptor {
            label: Some(&self.label),
            size: self.size,
            usage: self.usage,
            mapped_at_creation: self.mapped_at_creation,
        }
    }
}

/// A GPU-side buffer (upstream `device.createBuffer` + `queue.writeBuffer`).
///
/// Thin wrapper around [`wgpu::Buffer`] that adds the Three.js-shaped
/// helpers: [`GpuBuffer::write_pod`] (zero-copy `bytemuck` upload),
/// [`GpuBuffer::write_slice`], [`GpuBuffer::write_bytes`],
/// [`GpuBuffer::read_bytes`] (synchronous readback),
/// [`GpuBuffer::read_bytes_staged`] (readback through a staging buffer) and
/// [`GpuBuffer::resize`].
///
/// ```no_run
/// # use three_wgpu::GpuBuffer;
/// # use wgpu::{BufferUsages, Device, Queue};
/// fn upload(device: &Device, queue: &Queue) {
///     let buffer = GpuBuffer::new(
///         device,
///         &three_wgpu::GpuBufferDescriptor::new(256, BufferUsages::UNIFORM | BufferUsages::COPY_DST),
///     );
///     buffer.write_pod(&queue, 0, &1.0f32);
///     let _ = &buffer;
/// }
/// ```
pub struct GpuBuffer {
    /// The underlying wgpu buffer.
    pub buffer: wgpu::Buffer,
    /// The buffer size in bytes (upstream `GPUBuffer.size`).
    pub size: BufferAddress,
    /// The buffer usage flags.
    pub usage: BufferUsages,
    /// The debug label.
    pub label: String,
    /// Whether the buffer was created mapped at creation time.
    pub mapped_at_creation: bool,
}

impl GpuBuffer {
    /// Creates a GPU buffer from `descriptor`.
    #[must_use]
    pub fn new(device: &Device, descriptor: &GpuBufferDescriptor) -> Self {
        let buffer = device.create_buffer(&descriptor.to_wgpu());
        Self {
            buffer,
            size: descriptor.size,
            usage: descriptor.usage,
            label: descriptor.label.clone(),
            mapped_at_creation: descriptor.mapped_at_creation,
        }
    }

    /// Wraps an existing [`wgpu::Buffer`] (e.g. one created by another
    /// subsystem) with a debug `label`.
    #[must_use]
    pub fn from_wgpu(buffer: wgpu::Buffer, label: &str) -> Self {
        let size = buffer.size();
        let usage = buffer.usage();
        Self {
            buffer,
            size,
            usage,
            label: label.to_string(),
            mapped_at_creation: false,
        }
    }

    /// Returns the underlying [`wgpu::Buffer`] reference.
    #[must_use]
    pub fn as_wgpu(&self) -> &wgpu::Buffer {
        &self.buffer
    }

    /// Writes a `bytemuck::Pod` value at byte `offset`.
    ///
    /// Implementation: [`bytemuck::bytes_of`] + [`Queue::write_buffer`]
    /// (task contract).
    pub fn write_pod<T: Pod>(&self, queue: &Queue, offset: BufferAddress, value: &T) {
        queue.write_buffer(&self.buffer, offset, bytes_of(value));
    }

    /// Writes a slice of `bytemuck::Pod` values at byte `offset`.
    ///
    /// Implementation: [`bytemuck::cast_slice`] + [`Queue::write_buffer`].
    pub fn write_slice<T: Pod>(&self, queue: &Queue, offset: BufferAddress, values: &[T]) {
        queue.write_buffer(&self.buffer, offset, cast_slice(values));
    }

    /// Writes raw `data` at byte `offset`.
    ///
    /// Implementation: [`Queue::write_buffer`].
    pub fn write_bytes(&self, queue: &Queue, offset: BufferAddress, data: &[u8]) {
        queue.write_buffer(&self.buffer, offset, data);
    }

    /// Reads the whole buffer back to the CPU.
    ///
    /// The buffer must have been created with [`BufferUsages::MAP_READ`]
    /// (a readback buffer). Submits an empty command buffer first so pending
    /// [`Queue::write_buffer`] writes are flushed, then maps the buffer,
    /// copies the bytes and unmaps it.
    ///
    /// Only the first `size` bytes rounded *down* to a multiple of 4 are
    /// returned (WebGPU mapping requires a 4-byte-aligned length).
    ///
    /// # Errors
    ///
    /// * [`BufferError::NotMapped`] when the buffer lacks
    ///   [`BufferUsages::MAP_READ`].
    /// * [`BufferError::MapFailed`] when the async map fails.
    /// * [`BufferError::PollFailed`] when the device poll fails.
    pub fn read_bytes(&self, device: &Device, queue: &Queue) -> Result<Vec<u8>, BufferError> {
        if !self.usage.contains(BufferUsages::MAP_READ) {
            return Err(BufferError::NotMapped);
        }
        // Flush pending writes so the map observes them.
        queue.submit(std::iter::empty::<wgpu::CommandBuffer>());
        self.map_read(device)
    }

    /// Reads the whole buffer back to the CPU through a staging buffer.
    ///
    /// Works for any buffer with [`BufferUsages::COPY_SRC`]: a
    /// `COPY_DST | MAP_READ` staging buffer is created, the contents are
    /// copied with `copy_buffer_to_buffer`, and the staging buffer is mapped
    /// and read. The staging buffer is destroyed afterwards.
    ///
    /// # Errors
    ///
    /// * [`BufferError::NotMapped`] when the buffer lacks
    ///   [`BufferUsages::COPY_SRC`].
    /// * [`BufferError::MapFailed`] when the async map fails.
    /// * [`BufferError::PollFailed`] when the device poll fails.
    pub fn read_bytes_staged(
        &self,
        device: &Device,
        queue: &Queue,
    ) -> Result<Vec<u8>, BufferError> {
        if !self.usage.contains(BufferUsages::COPY_SRC) {
            return Err(BufferError::NotMapped);
        }
        let readback_size = pad_to_alignment(self.size, 4);
        let readback_size = usize::try_from(readback_size).map_err(|_| BufferError::Overflow {
            offset: 0,
            length: 0,
        })?;
        let staging = GpuBuffer::new(
            device,
            &GpuBufferDescriptor::new(readback_size as u64, BufferUsages::COPY_DST | BufferUsages::MAP_READ)
                .with_label(format!("{}-readback", self.label)),
        );
        let copy_size = self.size.min(staging.size);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("three-wgpu-buffer-readback"),
        });
        encoder.copy_buffer_to_buffer(&self.buffer, 0, &staging.buffer, 0, copy_size);
        queue.submit(Some(encoder.finish()));
        let bytes = staging.map_read(device)?;
        staging.buffer.destroy();
        Ok(bytes)
    }

    /// Maps the buffer for reading and copies its bytes (internal helper).
    fn map_read(&self, device: &Device) -> Result<Vec<u8>, BufferError> {
        let mapped_len = self.size - (self.size % 4);
        let state = Arc::new(AtomicU8::new(0));
        let callback_state = Arc::clone(&state);
        self.buffer.map_async(MapMode::Read, 0..mapped_len, move |result| {
            callback_state.store(if result.is_ok() { 1 } else { 2 }, Ordering::SeqCst);
        });
        device
            .poll(PollType::wait_indefinitely())
            .map_err(|error| BufferError::PollFailed(error.to_string()))?;
        if state.load(Ordering::SeqCst) != 1 {
            return Err(BufferError::MapFailed(
                "async map did not complete successfully".to_string(),
            ));
        }
        let view = self
            .buffer
            .get_mapped_range(0..mapped_len)
            .map_err(|error| BufferError::MapFailed(error.to_string()))?;
        // Copy the bytes out and drop the view *before* unmapping: wgpu
        // refuses to unmap a buffer that still has accessible mapped views.
        let bytes = view.to_vec();
        drop(view);
        self.buffer.unmap();
        Ok(bytes)
    }

    /// Returns a slice of the buffer (upstream `buffer.slice`).
    #[must_use]
    pub fn slice(&self, bounds: impl RangeBounds<BufferAddress>) -> wgpu::BufferSlice<'_> {
        self.buffer.slice(bounds)
    }

    /// Returns a [`BufferBinding`] covering the whole buffer, for use in a
    /// [`wgpu::BindGroupEntry`].
    #[must_use]
    pub fn as_binding(&self) -> BufferBinding<'_> {
        self.as_binding_range(0, self.size)
    }

    /// Returns a [`BufferBinding`] covering `size` bytes at `offset`.
    #[must_use]
    pub fn as_binding_range(
        &self,
        offset: BufferAddress,
        size: BufferAddress,
    ) -> BufferBinding<'_> {
        BufferBinding {
            buffer: &self.buffer,
            offset,
            size: NonZeroU64::new(size),
        }
    }

    /// Destroys the GPU buffer (upstream `buffer.destroy`).
    ///
    /// After this call the buffer must not be used again; the wrapper is
    /// typically dropped immediately afterwards.
    pub fn destroy(&self) {
        self.buffer.destroy();
    }

    /// Resizes the buffer to `new_size`, preserving the contents.
    ///
    /// Creates a replacement buffer with the same usage plus
    /// `COPY_SRC | COPY_DST`, copies `min(old, new)` bytes, submits the copy
    /// and destroys the old buffer.
    ///
    /// # Errors
    ///
    /// Returns [`BufferError::PollFailed`] when the device poll fails.
    pub fn resize(
        &mut self,
        device: &Device,
        queue: &Queue,
        new_size: BufferAddress,
    ) -> Result<(), BufferError> {
        if new_size == self.size {
            return Ok(());
        }
        let replacement = GpuBuffer::new(
            device,
            &GpuBufferDescriptor::new(
                new_size,
                self.usage | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            )
            .with_label(format!("{}-resize", self.label)),
        );
        let copy_size = self.size.min(new_size);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("three-wgpu-buffer-resize"),
        });
        encoder.copy_buffer_to_buffer(&self.buffer, 0, &replacement.buffer, 0, copy_size);
        queue.submit(Some(encoder.finish()));
        device
            .poll(PollType::wait_indefinitely())
            .map_err(|error| BufferError::PollFailed(error.to_string()))?;
        self.buffer.destroy();
        self.buffer = replacement.buffer;
        self.size = new_size;
        Ok(())
    }
}

#[allow(clippy::missing_fields_in_debug, reason = "wgpu handles are opaque; the metadata fields are the useful ones")]
impl std::fmt::Debug for GpuBuffer {
    /// Formats the GPU buffer without the wgpu handle.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuBuffer")
            .field("label", &self.label)
            .field("size", &self.size)
            .field("usage", &self.usage)
            .field("mapped_at_creation", &self.mapped_at_creation)
            .finish()
    }
}

/// Errors produced by the buffer helpers.
#[derive(Debug, thiserror::Error)]
pub enum BufferError {
    /// Byte-range arithmetic overflowed the address space.
    #[error("buffer overflow: offset {offset} + length {length} exceeds the address space")]
    Overflow {
        /// The byte offset that overflowed.
        offset: u64,
        /// The length that overflowed.
        length: usize,
    },
    /// The buffer does not have the usage flag required for the operation.
    #[error("buffer is not mappable (required usage flag is missing)")]
    NotMapped,
    /// The asynchronous map operation failed.
    #[error("buffer map failed: {0}")]
    MapFailed(String),
    /// The device poll failed.
    #[error("device poll failed: {0}")]
    PollFailed(String),
    /// The requested byte range is outside the buffer.
    #[error("invalid buffer range: {0}")]
    InvalidRange(String),
    /// Packing a [`UniformsGroup`](three_materials::UniformsGroup) failed.
    #[error("uniforms group: {0}")]
    UniformsGroup(#[from] three_materials::UniformsGroupError),
}

#[cfg(test)]
pub(crate) mod test_utils {
    //! Shared helpers for the `three-wgpu` unit tests.

    /// Creates a headless wgpu device and queue.
    ///
    /// Returns `None` when no adapter is available (e.g. a CI machine without
    /// a GPU or software rasterizer). GPU tests call this first and skip
    /// themselves when it returns `None`.
    pub(crate) fn test_device() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(
            &wgpu::RequestAdapterOptions::default(),
        ))
        .ok()?;
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("three-wgpu-test"),
                ..Default::default()
            },
        ))
        .ok()?;
        Some((device, queue))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffer::test_utils::test_device;
    use three_geometries::BufferAttribute;

    #[test]
    fn get_float_length_parity() {
        // Upstream: floatLength + ((16 - (floatLength % 16)) % 16)
        assert_eq!(get_float_length(0), 0);
        assert_eq!(get_float_length(1), 16);
        assert_eq!(get_float_length(15), 16);
        assert_eq!(get_float_length(16), 16);
        assert_eq!(get_float_length(17), 32);
        assert_eq!(get_float_length(255), 256);
        assert_eq!(get_float_length(256), 256);
        assert_eq!(get_float_length(257), 272);
    }

    #[test]
    fn get_vector_length_parity() {
        // Upstream quirk: getVectorLength treats the float count as a byte
        // count (getFloatLength(stride * count)), so getVectorLength(4, 4) is
        // 16, not 64. 1:1 parity is required.
        assert_eq!(get_vector_length(0, 4), 0);
        assert_eq!(get_vector_length(1, 4), 16);
        assert_eq!(get_vector_length(3, 3), 16);
        assert_eq!(get_vector_length(4, 4), 16);
        assert_eq!(get_vector_length(2, 2), 16);
        assert_eq!(get_vector_length(5, 4), 32);
    }

    #[test]
    fn get_stride_length_parity() {
        assert_eq!(get_stride_length(0), 0);
        assert_eq!(get_stride_length(1), 4);
        assert_eq!(get_stride_length(2), 4);
        assert_eq!(get_stride_length(3), 4);
        assert_eq!(get_stride_length(4), 4);
        assert_eq!(get_stride_length(5), 8);
    }

    #[test]
    fn pad_to_alignment_parity() {
        assert_eq!(pad_to_alignment(0, 256), 0);
        assert_eq!(pad_to_alignment(1, 256), 256);
        assert_eq!(pad_to_alignment(255, 256), 256);
        assert_eq!(pad_to_alignment(256, 256), 256);
        assert_eq!(pad_to_alignment(257, 256), 512);
        assert_eq!(pad_to_alignment(1, 0), 1);
    }

    #[test]
    fn storage_buffer_from_attribute() {
        let attribute = BufferAttribute::new(vec![1.0f32, 2.0, 3.0, 4.0], 1);
        let buffer = StorageBuffer::from_attribute("positions", &attribute);
        assert_eq!(buffer.name(), "positions");
        assert_eq!(buffer.count(), 4);
        assert_eq!(buffer.item_size(), 1);
        assert_eq!(buffer.data().len(), 16);
        assert!(buffer.is_storage_buffer());
        assert!(!buffer.is_uniform_buffer());
        assert_eq!(buffer.byte_length(), 16);
    }

    #[test]
    fn storage_buffer_from_slice() {
        let buffer = StorageBuffer::from_slice("indices", &[0u32, 1, 2, 3, 4, 5]);
        assert_eq!(buffer.count(), 6);
        assert_eq!(buffer.data().len(), 24);
        assert_eq!(buffer.byte_length(), 32); // padded to 16-byte chunks
    }

    #[test]
    fn storage_buffer_write_attribute_refreshes() {
        let mut attribute = BufferAttribute::new(vec![1.0f32, 2.0], 1);
        let mut buffer = StorageBuffer::from_attribute("positions", &attribute);
        assert_eq!(buffer.data().len(), 8);
        attribute.array = vec![3.0f32, 4.0, 5.0];
        buffer.write_attribute(&attribute);
        assert_eq!(buffer.data().len(), 12);
        assert_eq!(buffer.count(), 3);
    }

    #[test]
    fn storage_buffer_update_ranges_and_visibility() {
        let mut buffer = StorageBuffer::new("s");
        buffer.add_update_range(0, 4);
        assert_eq!(buffer.update_ranges(), &[(0, 4)]);
        buffer.set_visibility(ShaderStages::COMPUTE);
        assert_eq!(buffer.visibility(), ShaderStages::COMPUTE);
        buffer.clear_update_ranges();
        assert_eq!(buffer.update_ranges().len(), 0);
    }

    #[test]
    fn gpu_buffer_descriptor_builder() {
        let descriptor = GpuBufferDescriptor::new(128, BufferUsages::VERTEX)
            .with_label("verts")
            .mapped_at_creation(true);
        assert_eq!(descriptor.label, "verts");
        assert_eq!(descriptor.size, 128);
        assert_eq!(descriptor.usage, BufferUsages::VERTEX);
        assert!(descriptor.mapped_at_creation);
        let wgpu_descriptor = descriptor.to_wgpu();
        assert_eq!(wgpu_descriptor.size, 128);
        assert_eq!(wgpu_descriptor.label, Some("verts"));
    }

    #[test]
    fn buffer_create_write() {
        // Acceptance test: buffer_create_write
        let Some((device, queue)) = test_device() else {
            eprintln!("buffer_create_write: no wgpu adapter available, skipping");
            return;
        };
        let buffer = GpuBuffer::new(
            &device,
            &GpuBufferDescriptor::new(
                256,
                BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            )
            .with_label("readback"),
        );
        assert_eq!(buffer.size, 256);
        assert!(buffer.usage.contains(BufferUsages::MAP_READ));
        buffer.write_pod(&queue, 0, &42.0f32);
        buffer.write_bytes(&queue, 4, &[1u8, 2, 3, 4]);
        let bytes = buffer.read_bytes(&device, &queue).unwrap();
        assert_eq!(&bytes[..4], &42.0f32.to_le_bytes());
        assert_eq!(&bytes[4..8], &[1u8, 2, 3, 4]);
    }

    #[test]
    fn buffer_update() {
        // Acceptance test: buffer_update
        let Some((device, queue)) = test_device() else {
            eprintln!("buffer_update: no wgpu adapter available, skipping");
            return;
        };
        let buffer = GpuBuffer::new(
            &device,
            &GpuBufferDescriptor::new(
                256,
                BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            )
            .with_label("update"),
        );
        buffer.write_slice(&queue, 0, &[1.0f32, 2.0, 3.0, 4.0]);
        // Partial update: overwrite elements 2 and 3.
        buffer.write_slice(&queue, 8, &[30.0f32, 40.0]);
        let bytes = buffer.read_bytes(&device, &queue).unwrap();
        let floats: Vec<f32> = bytes[..16]
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();
        assert_eq!(floats, vec![1.0, 2.0, 30.0, 40.0]);
    }

    #[test]
    fn buffer_destroy() {
        // Acceptance test: buffer_destroy
        let Some((device, _queue)) = test_device() else {
            eprintln!("buffer_destroy: no wgpu adapter available, skipping");
            return;
        };
        let buffer = GpuBuffer::new(
            &device,
            &GpuBufferDescriptor::new(64, BufferUsages::COPY_DST).with_label("destroy"),
        );
        // Destroying a live buffer is legal; it must not panic.
        buffer.destroy();
        drop(buffer);
    }

    #[test]
    fn storage_buffer_read() {
        // Acceptance test: storage_buffer_read
        let Some((device, queue)) = test_device() else {
            eprintln!("storage_buffer_read: no wgpu adapter available, skipping");
            return;
        };
        let values: Vec<u32> = (0..64).collect();
        let storage = StorageBuffer::from_slice("storage", &values);
        let buffer = GpuBuffer::new(
            &device,
            &GpuBufferDescriptor::new(
                storage.byte_length(),
                BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            )
            .with_label("storage"),
        );
        buffer.write_bytes(&queue, 0, storage.data());
        let readback = buffer.read_bytes_staged(&device, &queue).unwrap();
        let read_values: Vec<u32> = readback
            .chunks_exact(4)
            .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();
        assert_eq!(read_values, values);
    }

    #[test]
    fn gpu_buffer_binding_range() {
        let Some((device, _queue)) = test_device() else {
            eprintln!("gpu_buffer_binding_range: no wgpu adapter available, skipping");
            return;
        };
        let buffer = GpuBuffer::new(
            &device,
            &GpuBufferDescriptor::new(512, BufferUsages::UNIFORM | BufferUsages::COPY_DST),
        );
        let binding = buffer.as_binding();
        assert_eq!(binding.offset, 0);
        assert_eq!(binding.size.map(NonZeroU64::get), Some(512));
        let sub = buffer.as_binding_range(256, 128);
        assert_eq!(sub.offset, 256);
        assert_eq!(sub.size.map(NonZeroU64::get), Some(128));
    }

    #[test]
    fn gpu_buffer_resize() {
        let Some((device, queue)) = test_device() else {
            eprintln!("gpu_buffer_resize: no wgpu adapter available, skipping");
            return;
        };
        let mut buffer = GpuBuffer::new(
            &device,
            &GpuBufferDescriptor::new(
                256,
                BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            )
            .with_label("resize"),
        );
        buffer.write_slice(&queue, 0, &[1.0f32, 2.0, 3.0, 4.0]);
        buffer.resize(&device, &queue, 512).unwrap();
        assert_eq!(buffer.size, 512);
        let readback = buffer.read_bytes_staged(&device, &queue).unwrap();
        let floats: Vec<f32> = readback[..16]
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();
        assert_eq!(floats, vec![1.0, 2.0, 3.0, 4.0]);
        assert!(readback[16..].iter().all(|byte| *byte == 0));
    }

    #[test]
    fn gpu_buffer_read_requires_map_read() {
        let Some((device, queue)) = test_device() else {
            eprintln!("gpu_buffer_read_requires_map_read: no wgpu adapter available, skipping");
            return;
        };
        let buffer = GpuBuffer::new(
            &device,
            &GpuBufferDescriptor::new(64, BufferUsages::COPY_DST),
        );
        assert!(matches!(
            buffer.read_bytes(&device, &queue),
            Err(BufferError::NotMapped)
        ));
        let staging = GpuBuffer::new(
            &device,
            &GpuBufferDescriptor::new(64, BufferUsages::MAP_READ | BufferUsages::COPY_DST),
        );
        assert!(matches!(
            staging.read_bytes_staged(&device, &queue),
            Err(BufferError::NotMapped)
        ));
    }
}
