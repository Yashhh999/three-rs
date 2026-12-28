//! `Uniform` — GPU-side uniform-buffer management for `three-wgpu`.
//!
//! The CPU-side uniform data model (`Uniform`, `UniformValue`,
//! [`UniformsGroup`]) is owned by `three-materials` (a 1:1 port of
//! [`src/renderers/common/Uniform.js`](https://github.com/mrdoob/three.js/blob/dev/src/renderers/common/Uniform.js)
//! and
//! [`UniformsGroup.js`](https://github.com/mrdoob/three.js/blob/dev/src/renderers/common/UniformsGroup.js));
//! this module **re-exports** those types and adds the GPU half of the port:
//!
//! | Rust | Upstream | Role |
//! | --- | --- | --- |
//! | [`Uniform`] | `Uniform` | re-export of the CPU-side uniform (name, value, STD140 boundary) |
//! | [`UniformValue`] | `NumberUniform` … `Matrix4Uniform` | re-export of the uniform value enum |
//! | [`UniformsGroup`] | `UniformsGroup` | re-export of the CPU-side STD140 layout manager |
//! | [`UniformBuffer`] | `UniformBuffer` | CPU-side uniform-buffer staging area, always 256-byte aligned |
//! | [`GpuUniformBuffer`] | `device.createBuffer(UNIFORM)` | GPU uniform buffer + staging + dirty tracking |
//! | [`UniformBufferCache`] | renderer uniform-buffer pool | named GPU uniform buffers for bind group 0 |
//! | [`UniformBinding`] | bind group 0 slots | the six frozen uniform bindings (camera … shadow) |
//!
//! # 256-byte alignment
//!
//! WebGPU requires uniform-buffer offsets to be multiples of 256 bytes. Every
//! [`UniformBuffer`] is padded to [`UNIFORM_BUFFER_ALIGNMENT`] with zero bytes
//! ([`bytemuck::Zeroable`] semantics) and every [`GpuUniformBuffer`] is
//! allocated at a multiple of 256 bytes, so a whole uniform buffer can be
//! uploaded with one [`Queue::write_buffer`](wgpu::Queue::write_buffer) call.
//!
//! # Bind group 0
//!
//! [`UniformBinding`] freezes the six uniform slots of the renderer's bind
//! group 0 (`.three-rs/CONTRACTS.md` §9.4):
//!
//! ```text
//! @binding(0) @group(0) var<uniform> camera:   CameraUniform;
//! @binding(1) @group(0) var<uniform> object:   ObjectUniform;
//! @binding(2) @group(0) var<uniform> material: MaterialUniform;
//! @binding(3) @group(0) var<uniform> lights:   LightsUniform;
//! @binding(4) @group(0) var<uniform> fog:      FogUniform;
//! @binding(5) @group(0) var<uniform> shadow:   ShadowUniform;
//! ```
//!
//! [`UniformBufferCache`] owns one [`GpuUniformBuffer`] per slot and writes
//! them with [`UniformBufferCache::write_pod`] /
//! [`UniformBufferCache::upload`].
//!
//! ```
//! use three_wgpu::{Uniform, UniformBinding, UniformBuffer, UniformsGroup};
//! use three_math::Vector3;
//!
//! let mut buffer = UniformBuffer::new("camera");
//! buffer.write_pod(&1.0f32).unwrap();
//! assert_eq!(buffer.byte_length(), 256); // 256-byte aligned
//!
//! let mut group = UniformsGroup::new("object");
//! group.add_uniform(Uniform::vec3("position", Vector3::new(1.0, 2.0, 3.0)));
//! assert_eq!(group.update_layout(), 256);
//!
//! assert_eq!(UniformBinding::Camera.binding(), 0);
//! assert_eq!(UniformBinding::Shadow.binding(), 5);
//! ```

use std::any::Any;
use std::collections::HashMap;

use bytemuck::{Pod, bytes_of, cast_slice_mut};
use wgpu::{BindGroupEntry, BindingResource, BufferBinding, Device, Queue, ShaderStages};

use crate::buffer::{
    Buffer, BufferError, GpuBuffer, GpuBufferDescriptor, UNIFORM_BUFFER_ALIGNMENT,
    pad_to_alignment,
};

pub use three_materials::{Uniform, UniformsGroup, UniformsGroupError, UniformValue};

/// The STD140 base alignment of a type occupying `size` bytes.
///
/// STD140 base alignment rules: scalars are 4-byte aligned, `vec2` / `mat2`
/// columns are 8-byte aligned, and `vec3` / `vec4` / `mat3` / `mat4` are
/// 16-byte aligned. This helper maps a byte size onto that rule:
///
/// | `size` | alignment |
/// | --- | --- |
/// | `0 ..= 4` | 4 |
/// | `5 ..= 8` | 8 |
/// | `> 8` | 16 |
///
/// ```
/// use three_wgpu::std140_align;
/// assert_eq!(std140_align(4), 4);
/// assert_eq!(std140_align(8), 8);
/// assert_eq!(std140_align(12), 16);
/// assert_eq!(std140_align(64), 16);
/// ```
#[must_use]
pub const fn std140_align(size: u64) -> u64 {
    if size <= 4 {
        4
    } else if size <= 8 {
        8
    } else {
        16
    }
}

/// Returns `size` rounded up to its STD140 base alignment.
///
/// ```
/// use three_wgpu::std140_pad;
/// assert_eq!(std140_pad(3), 4);
/// assert_eq!(std140_pad(12), 16);
/// assert_eq!(std140_pad(16), 16);
/// assert_eq!(std140_pad(17), 32);
/// ```
#[must_use]
pub const fn std140_pad(size: u64) -> u64 {
    pad_to_alignment(size, std140_align(size))
}

/// Returns the next STD140 offset at or after `offset` for `alignment`.
///
/// ```
/// use three_wgpu::std140_next_offset;
/// assert_eq!(std140_next_offset(5, 16), 16);
/// assert_eq!(std140_next_offset(16, 16), 16);
/// ```
#[must_use]
pub const fn std140_next_offset(offset: u64, alignment: u64) -> u64 {
    pad_to_alignment(offset, alignment)
}

/// Computes the STD140 offsets (in bytes) of consecutive fields with the
/// given byte `sizes`.
///
/// Each field is placed at the next offset that is a multiple of its own
/// STD140 base alignment ([`std140_align`]). The returned vector has one
/// entry per field; the total struct size is the last offset plus the last
/// field's padded size.
///
/// ```
/// use three_wgpu::std140_offsets;
/// // float, vec3, float -> 0, 16, 32 (vec3 forces 16-byte alignment)
/// assert_eq!(std140_offsets(&[4, 12, 4]), vec![0, 16, 32]);
/// ```
#[must_use]
pub fn std140_offsets(sizes: &[u64]) -> Vec<u64> {
    let mut offsets = Vec::with_capacity(sizes.len());
    let mut offset = 0u64;
    for size in sizes {
        offset = std140_next_offset(offset, std140_align(*size));
        offsets.push(offset);
        offset = offset.saturating_add(*size);
    }
    offsets
}

/// A CPU-side uniform buffer (upstream `UniformBuffer`).
///
/// Holds the staged bytes that will be uploaded to a [`GpuBuffer`] with
/// [`wgpu::BufferUsages::UNIFORM`]. The internal buffer is always padded to
/// [`UNIFORM_BUFFER_ALIGNMENT`] (256 bytes) with zeros, so
/// [`UniformBuffer::byte_length`] is always a multiple of 256.
///
/// ```
/// use three_wgpu::UniformBuffer;
///
/// let mut buffer = UniformBuffer::new("object");
/// buffer.write_pod(&1.0f32).unwrap();
/// buffer.write_pod_at(4, &2.0f32).unwrap();
/// assert_eq!(buffer.byte_length(), 256);
/// let bytes = buffer.data();
/// assert_eq!(&bytes[..4], &1.0f32.to_le_bytes());
/// assert_eq!(&bytes[4..8], &2.0f32.to_le_bytes());
/// assert!(bytes[8..].iter().all(|byte| *byte == 0));
/// ```
pub struct UniformBuffer {
    name: String,
    data: Vec<u8>,
    visibility: ShaderStages,
    update_ranges: Vec<(u32, u32)>,
}

impl UniformBuffer {
    /// Creates an empty uniform buffer named `name` (upstream
    /// `new UniformBuffer(name)`).
    ///
    /// The internal byte vector is empty until the first [`UniformBuffer::write_pod`]
    /// / [`UniformBuffer::write_bytes`] call, at which point it grows to a
    /// multiple of [`UNIFORM_BUFFER_ALIGNMENT`].
    #[must_use]
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_string(),
            data: Vec::new(),
            visibility: ShaderStages::empty(),
            update_ranges: Vec::new(),
        }
    }

    /// Creates a uniform buffer named `name` holding `data`.
    ///
    /// The data is copied and padded to [`UNIFORM_BUFFER_ALIGNMENT`].
    #[must_use]
    pub fn with_data(name: &str, data: &[u8]) -> Self {
        let padded = pad_to_alignment(data.len() as u64, UNIFORM_BUFFER_ALIGNMENT);
        let mut bytes = Vec::new();
        if let Ok(padded) = usize::try_from(padded) {
            bytes.resize(padded, 0);
            bytes[..data.len()].copy_from_slice(data);
        }
        Self {
            name: name.to_string(),
            data: bytes,
            visibility: ShaderStages::empty(),
            update_ranges: Vec::new(),
        }
    }

    /// Creates a uniform buffer named `name` with capacity for `size` bytes.
    ///
    /// The capacity is rounded up to [`UNIFORM_BUFFER_ALIGNMENT`]; the logical
    /// length is still zero until data is written.
    #[must_use]
    pub fn with_capacity(name: &str, size: u64) -> Self {
        let capacity = usize::try_from(pad_to_alignment(size, UNIFORM_BUFFER_ALIGNMENT))
            .unwrap_or(usize::MAX);
        Self {
            name: name.to_string(),
            data: Vec::with_capacity(capacity),
            visibility: ShaderStages::empty(),
            update_ranges: Vec::new(),
        }
    }

    /// Returns the staged bytes (padded to [`UNIFORM_BUFFER_ALIGNMENT`]).
    #[must_use]
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// Returns an exclusive reference to the staged bytes.
    ///
    /// Write through this reference only when you know the buffer is already
    /// large enough; prefer [`UniformBuffer::write_bytes`] /
    /// [`UniformBuffer::write_pod`] which maintain the alignment invariant.
    #[must_use]
    pub fn data_mut(&mut self) -> &mut [u8] {
        &mut self.data
    }

    /// The staged byte length, always a multiple of [`UNIFORM_BUFFER_ALIGNMENT`].
    #[must_use]
    pub fn size(&self) -> u64 {
        self.data.len() as u64
    }

    /// Grows (or shrinks) the staged buffer to `size` bytes, zero-filling new
    /// bytes and rounding the length up to [`UNIFORM_BUFFER_ALIGNMENT`].
    ///
    /// # Errors
    ///
    /// Returns [`BufferError::Overflow`] when `size` does not fit in `usize`.
    pub fn resize(&mut self, size: u64) -> Result<(), BufferError> {
        let padded = pad_to_alignment(size, UNIFORM_BUFFER_ALIGNMENT);
        let padded_usize = usize::try_from(padded).map_err(|_| BufferError::Overflow {
            offset: 0,
            length: 0,
        })?;
        self.data.resize(padded_usize, 0);
        Ok(())
    }

    /// Overwrites the buffer with `bytes`, padding to [`UNIFORM_BUFFER_ALIGNMENT`].
    ///
    /// Equivalent to [`UniformBuffer::write_bytes_at`] with offset `0`.
    pub fn write_bytes(&mut self, bytes: &[u8]) -> Result<(), BufferError> {
        self.write_bytes_at(0, bytes)
    }

    /// Writes `bytes` at byte `offset`, growing and zero-padding the buffer to
    /// [`UNIFORM_BUFFER_ALIGNMENT`] as needed.
    ///
    /// # Errors
    ///
    /// Returns [`BufferError::Overflow`] when `offset + bytes.len()` overflows
    /// `u64` or `usize`.
    pub fn write_bytes_at(&mut self, offset: u64, bytes: &[u8]) -> Result<(), BufferError> {
        let end = offset
            .checked_add(bytes.len() as u64)
            .ok_or(BufferError::Overflow {
                offset,
                length: bytes.len(),
            })?;
        let padded = pad_to_alignment(end, UNIFORM_BUFFER_ALIGNMENT);
        let padded_usize = usize::try_from(padded).map_err(|_| BufferError::Overflow {
            offset,
            length: bytes.len(),
        })?;
        if self.data.len() < padded_usize {
            self.data.resize(padded_usize, 0);
        }
        let start = usize::try_from(offset).map_err(|_| BufferError::Overflow {
            offset,
            length: bytes.len(),
        })?;
        self.data[start..start + bytes.len()].copy_from_slice(bytes);
        Ok(())
    }

    /// Writes a `bytemuck::Pod` value at byte `offset`
    /// (upstream uniform-buffer packing).
    ///
    /// Uses [`bytemuck::bytes_of`] for a zero-copy view of `value`.
    ///
    /// # Errors
    ///
    /// Returns [`BufferError::Overflow`] on address-space overflow.
    pub fn write_pod_at<T: Pod>(&mut self, offset: u64, value: &T) -> Result<(), BufferError> {
        self.write_bytes_at(offset, bytes_of(value))
    }

    /// Writes a `bytemuck::Pod` value at offset `0`.
    ///
    /// Uses [`bytemuck::bytes_of`] for a zero-copy view of `value`.
    ///
    /// # Errors
    ///
    /// Returns [`BufferError::Overflow`] on address-space overflow.
    pub fn write_pod<T: Pod>(&mut self, value: &T) -> Result<(), BufferError> {
        self.write_pod_at(0, value)
    }

    /// Packs a [`UniformsGroup`] into the staged bytes using the upstream
    /// chunked STD140 layout.
    ///
    /// The staging buffer is grown to the group's
    /// [`UniformsGroup::compute_byte_length`] (rounded up to
    /// [`UNIFORM_BUFFER_ALIGNMENT`]) and zero-filled before packing.
    ///
    /// # Errors
    ///
    /// * [`BufferError::Overflow`] on address-space overflow.
    /// * [`BufferError::UniformsGroup`] when the group contains a texture
    ///   uniform (textures are bound in bind group 1, never packed).
    pub fn write_uniforms_group(
        &mut self,
        group: &UniformsGroup,
    ) -> Result<usize, BufferError> {
        let byte_length = group.compute_byte_length();
        self.resize(u64::try_from(byte_length).map_err(|_| BufferError::Overflow {
            offset: 0,
            length: byte_length,
        })?)?;
        let floats = cast_slice_mut(&mut self.data[..byte_length]);
        group.write_to(floats)?;
        Ok(byte_length)
    }

    /// Zeroes the staged bytes (keeps the allocated capacity).
    pub fn clear(&mut self) {
        self.data.fill(0);
    }
}

impl Buffer for UniformBuffer {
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
        self.size()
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

    fn is_uniform_buffer(&self) -> bool {
        true
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl std::fmt::Debug for UniformBuffer {
    /// Formats the uniform buffer without dumping its byte contents.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UniformBuffer")
            .field("name", &self.name)
            .field("size", &self.size())
            .field("visibility", &self.visibility)
            .field("update_ranges", &self.update_ranges)
            .finish()
    }
}

/// The six uniform bindings of bind group 0 (`.three-rs/CONTRACTS.md` §9.4).
///
/// ```text
/// @binding(0) @group(0) var<uniform> camera:   CameraUniform;
/// @binding(1) @group(0) var<uniform> object:   ObjectUniform;
/// @binding(2) @group(0) var<uniform> material: MaterialUniform;
/// @binding(3) @group(0) var<uniform> lights:   LightsUniform;
/// @binding(4) @group(0) var<uniform> fog:      FogUniform;
/// @binding(5) @group(0) var<uniform> shadow:   ShadowUniform;
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum UniformBinding {
    /// `camera` — view/projection matrices and camera position (binding 0).
    #[default]
    Camera,
    /// `object` — model / model-view / normal matrices (binding 1).
    Object,
    /// `material` — color, emissive, roughness, metalness, opacity (binding 2).
    Material,
    /// `lights` — the light array (binding 3).
    Lights,
    /// `fog` — fog color / density / near / far (binding 4).
    Fog,
    /// `shadow` — shadow matrices and parameters (binding 5).
    Shadow,
}

impl UniformBinding {
    /// Every binding, in bind-group order.
    pub const ALL: [UniformBinding; 6] = [
        UniformBinding::Camera,
        UniformBinding::Object,
        UniformBinding::Material,
        UniformBinding::Lights,
        UniformBinding::Fog,
        UniformBinding::Shadow,
    ];

    /// The `@binding(n)` index of this uniform (0 … 5).
    #[must_use]
    pub const fn binding(self) -> u32 {
        match self {
            Self::Camera => 0,
            Self::Object => 1,
            Self::Material => 2,
            Self::Lights => 3,
            Self::Fog => 4,
            Self::Shadow => 5,
        }
    }

    /// The WGSL uniform variable name (`"camera"`, `"object"`, ...).
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Camera => "camera",
            Self::Object => "object",
            Self::Material => "material",
            Self::Lights => "lights",
            Self::Fog => "fog",
            Self::Shadow => "shadow",
        }
    }

    /// The default GPU buffer size in bytes.
    ///
    /// `CameraUniform` (224), `ObjectUniform` (216) and `MaterialUniform` (56)
    /// are the frozen layouts of `.three-rs/CONTRACTS.md` §9.4. `LightsUniform`,
    /// `FogUniform` and `ShadowUniform` are renderer-defined starting sizes;
    /// [`GpuUniformBuffer`] grows automatically when more bytes are written.
    #[must_use]
    pub const fn default_size(self) -> u64 {
        match self {
            Self::Camera => 224,
            Self::Object => 216,
            Self::Material => 56,
            Self::Lights => 4096,
            Self::Fog => 64,
            Self::Shadow => 256,
        }
    }

    /// Returns the binding for a `@binding(n)` index, or `None` when `index`
    /// is outside `0 ..= 5`.
    #[must_use]
    pub const fn from_binding(index: u32) -> Option<Self> {
        match index {
            0 => Some(Self::Camera),
            1 => Some(Self::Object),
            2 => Some(Self::Material),
            3 => Some(Self::Lights),
            4 => Some(Self::Fog),
            5 => Some(Self::Shadow),
            _ => None,
        }
    }
}

/// A GPU uniform buffer with CPU-side staging and dirty tracking.
///
/// Wraps a [`GpuBuffer`] created with
/// [`wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST`] plus a
/// [`UniformBuffer`] staging area. Writes go to the staging area
/// ([`GpuUniformBuffer::write_pod`], [`GpuUniformBuffer::write_uniforms_group`])
/// and are flushed to the GPU with [`GpuUniformBuffer::upload`].
///
/// The GPU buffer is always allocated at a multiple of
/// [`UNIFORM_BUFFER_ALIGNMENT`] and grows automatically when the staging area
/// outgrows it.
pub struct GpuUniformBuffer {
    binding: UniformBinding,
    gpu: GpuBuffer,
    staging: UniformBuffer,
    version: u32,
    dirty: bool,
}

impl GpuUniformBuffer {
    /// Creates a GPU uniform buffer for `binding` with at least `size` bytes.
    ///
    /// `size` is rounded up to [`UNIFORM_BUFFER_ALIGNMENT`].
    #[must_use]
    pub fn new(device: &Device, binding: UniformBinding, size: u64) -> Self {
        let size = pad_to_alignment(size, UNIFORM_BUFFER_ALIGNMENT);
        let gpu = GpuBuffer::new(
            device,
            &GpuBufferDescriptor::new(
                size,
                wgpu::BufferUsages::UNIFORM
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
            )
            .with_label(binding.name()),
        );
        Self {
            binding,
            gpu,
            staging: UniformBuffer::new(binding.name()),
            version: 0,
            dirty: false,
        }
    }

    /// The uniform binding this buffer backs.
    #[must_use]
    pub const fn binding(&self) -> UniformBinding {
        self.binding
    }

    /// The GPU buffer size in bytes (a multiple of [`UNIFORM_BUFFER_ALIGNMENT`]).
    #[must_use]
    pub const fn size(&self) -> u64 {
        // `GpuBuffer::size` is a plain field read; `const fn` is not possible
        // through the wgpu handle, so this is a normal method in practice.
        self.gpu.size
    }

    /// The staging version, incremented on every write.
    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }

    /// Whether the staging area has writes that have not been uploaded yet.
    #[must_use]
    pub const fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// The CPU-side staging buffer.
    #[must_use]
    pub const fn staging(&self) -> &UniformBuffer {
        &self.staging
    }

    /// The CPU-side staging buffer (mutable).
    ///
    /// Prefer the writing methods ([`GpuUniformBuffer::write_pod`],
    /// [`GpuUniformBuffer::write_uniforms_group`]) which maintain the dirty
    /// flag and version.
    #[must_use]
    pub fn staging_mut(&mut self) -> &mut UniformBuffer {
        &mut self.staging
    }

    /// The underlying GPU buffer.
    #[must_use]
    pub const fn gpu(&self) -> &GpuBuffer {
        &self.gpu
    }

    /// Writes a `bytemuck::Pod` value at offset `0` of the staging area and
    /// marks the buffer dirty.
    ///
    /// # Errors
    ///
    /// Returns [`BufferError::Overflow`] on address-space overflow.
    pub fn write_pod<T: Pod>(&mut self, value: &T) -> Result<(), BufferError> {
        self.staging.write_pod(value)?;
        self.mark_dirty();
        Ok(())
    }

    /// Writes a `bytemuck::Pod` value at byte `offset` of the staging area and
    /// marks the buffer dirty.
    ///
    /// # Errors
    ///
    /// Returns [`BufferError::Overflow`] on address-space overflow.
    pub fn write_pod_at<T: Pod>(
        &mut self,
        offset: u64,
        value: &T,
    ) -> Result<(), BufferError> {
        self.staging.write_pod_at(offset, value)?;
        self.mark_dirty();
        Ok(())
    }

    /// Writes raw `bytes` at offset `0` of the staging area and marks the
    /// buffer dirty.
    ///
    /// # Errors
    ///
    /// Returns [`BufferError::Overflow`] on address-space overflow.
    pub fn write_bytes(&mut self, bytes: &[u8]) -> Result<(), BufferError> {
        self.staging.write_bytes(bytes)?;
        self.mark_dirty();
        Ok(())
    }

    /// Packs a [`UniformsGroup`] into the staging area and marks the buffer
    /// dirty.
    ///
    /// # Errors
    ///
    /// See [`UniformBuffer::write_uniforms_group`].
    pub fn write_uniforms_group(
        &mut self,
        group: &UniformsGroup,
    ) -> Result<usize, BufferError> {
        let byte_length = self.staging.write_uniforms_group(group)?;
        self.mark_dirty();
        Ok(byte_length)
    }

    /// Uploads the staging area to the GPU when dirty.
    ///
    /// Grows the GPU buffer first when the staging area outgrew it. Returns
    /// immediately when the buffer is clean.
    ///
    /// # Errors
    ///
    /// Returns [`BufferError::PollFailed`] when the device poll fails during a
    /// resize.
    pub fn upload(&mut self, device: &Device, queue: &Queue) -> Result<(), BufferError> {
        if !self.dirty {
            return Ok(());
        }
        let staging_size = self.staging.size();
        if staging_size > self.gpu.size {
            self.gpu.resize(device, queue, staging_size)?;
        }
        if !self.staging.data().is_empty() {
            self.gpu.write_bytes(queue, 0, self.staging.data());
        }
        self.dirty = false;
        Ok(())
    }

    /// Returns a [`BufferBinding`] covering the whole GPU buffer.
    #[must_use]
    pub fn as_binding(&self) -> BufferBinding<'_> {
        self.gpu.as_binding()
    }

    /// Returns a [`BindGroupEntry`] for this buffer at `binding`.
    #[must_use]
    pub fn bind_group_entry(&self, binding: u32) -> BindGroupEntry<'_> {
        BindGroupEntry {
            binding,
            resource: BindingResource::Buffer(self.as_binding()),
        }
    }

    /// Marks the buffer dirty and bumps the version.
    fn mark_dirty(&mut self) {
        self.dirty = true;
        self.version = self.version.wrapping_add(1);
    }
}

impl std::fmt::Debug for GpuUniformBuffer {
    /// Formats the GPU uniform buffer without the wgpu handle.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuUniformBuffer")
            .field("binding", &self.binding)
            .field("size", &self.gpu.size)
            .field("version", &self.version)
            .field("dirty", &self.dirty)
            .finish()
    }
}

/// A cache of named GPU uniform buffers (one per [`UniformBinding`]).
///
/// Owns the [`Device`] and [`Queue`] so callers can write and upload uniforms
/// without threading the device through every call:
///
/// ```no_run
/// # use three_wgpu::{UniformBinding, UniformBufferCache};
/// # fn example(device: wgpu::Device, queue: wgpu::Queue) {
/// let mut cache = UniformBufferCache::new(device, queue);
/// cache.write_pod(UniformBinding::Camera, &1.0f32).unwrap();
/// cache.upload().unwrap();
/// let entries = cache.bind_group_entries();
/// assert_eq!(entries.len(), 1);
/// # }
/// ```
pub struct UniformBufferCache {
    device: Device,
    queue: Queue,
    buffers: HashMap<UniformBinding, GpuUniformBuffer>,
}

impl UniformBufferCache {
    /// Creates an empty cache owning `device` and `queue`.
    #[must_use]
    pub fn new(device: Device, queue: Queue) -> Self {
        Self {
            device,
            queue,
            buffers: HashMap::new(),
        }
    }

    /// Returns the device owned by the cache.
    #[must_use]
    pub const fn device(&self) -> &Device {
        &self.device
    }

    /// Returns the queue owned by the cache.
    #[must_use]
    pub const fn queue(&self) -> &Queue {
        &self.queue
    }

    /// Returns the GPU uniform buffer for `binding`, creating it with
    /// [`UniformBinding::default_size`] when absent.
    ///
    /// # Panics
    ///
    /// Panics when the buffer cannot be allocated (wgpu panics on invalid
    /// descriptors; the sizes used here are always valid).
    pub fn get_or_create(
        &mut self,
        binding: UniformBinding,
        size: u64,
    ) -> &mut GpuUniformBuffer {
        self.buffers
            .entry(binding)
            .or_insert_with(|| GpuUniformBuffer::new(&self.device, binding, size))
    }

    /// Writes a `bytemuck::Pod` value to the buffer for `binding`, creating
    /// the buffer with `size` bytes when absent.
    ///
    /// # Errors
    ///
    /// Returns [`BufferError::Overflow`] on address-space overflow.
    pub fn write_pod_with_size<T: Pod>(
        &mut self,
        binding: UniformBinding,
        size: u64,
        value: &T,
    ) -> Result<(), BufferError> {
        let buffer = self.get_or_create(binding, size);
        buffer.write_pod(value)
    }

    /// Writes a `bytemuck::Pod` value to the buffer for `binding`, creating
    /// the buffer with [`UniformBinding::default_size`] when absent.
    ///
    /// # Errors
    ///
    /// Returns [`BufferError::Overflow`] on address-space overflow.
    pub fn write_pod<T: Pod>(
        &mut self,
        binding: UniformBinding,
        value: &T,
    ) -> Result<(), BufferError> {
        self.write_pod_with_size(binding, binding.default_size(), value)
    }

    /// Uploads every dirty buffer.
    ///
    /// # Errors
    ///
    /// Returns the first [`BufferError`] raised by an underlying
    /// [`GpuUniformBuffer::upload`].
    pub fn upload(&mut self) -> Result<(), BufferError> {
        for buffer in self.buffers.values_mut() {
            buffer.upload(&self.device, &self.queue)?;
        }
        Ok(())
    }

    /// Returns the GPU uniform buffer for `binding`, or `None` when it has not
    /// been created yet.
    #[must_use]
    pub fn get(&self, binding: UniformBinding) -> Option<&GpuUniformBuffer> {
        self.buffers.get(&binding)
    }

    /// Returns an exclusive reference to the GPU uniform buffer for `binding`,
    /// or `None` when it has not been created yet.
    #[must_use]
    pub fn get_mut(&mut self, binding: UniformBinding) -> Option<&mut GpuUniformBuffer> {
        self.buffers.get_mut(&binding)
    }

    /// The number of cached buffers.
    #[must_use]
    pub fn len(&self) -> usize {
        self.buffers.len()
    }

    /// Whether the cache holds no buffers.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.buffers.is_empty()
    }

    /// Removes every cached buffer.
    pub fn clear(&mut self) {
        self.buffers.clear();
    }

    /// Returns one [`BindGroupEntry`] per cached buffer, in binding order.
    ///
    /// The entries borrow the cache; drop them before mutating it.
    #[must_use]
    pub fn bind_group_entries(&self) -> Vec<BindGroupEntry<'_>> {
        let mut entries = Vec::with_capacity(self.buffers.len());
        for binding in UniformBinding::ALL {
            if let Some(buffer) = self.buffers.get(&binding) {
                entries.push(buffer.bind_group_entry(binding.binding()));
            }
        }
        entries
    }
}

impl std::fmt::Debug for UniformBufferCache {
    /// Formats the cache without the wgpu handles.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UniformBufferCache")
            .field("buffers", &self.buffers.len())
            .finish()
    }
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
    use three_math::Vector3;

    #[test]
    fn uniform_buffer_new_defaults() {
        let mut buffer = UniformBuffer::new("camera");
        assert_eq!(buffer.name(), "camera");
        assert_eq!(buffer.data().len(), 0);
        assert_eq!(buffer.byte_length(), 0);
        assert_eq!(buffer.visibility(), ShaderStages::empty());
        assert!(buffer.is_buffer());
        assert!(buffer.is_uniform_buffer());
        assert!(!buffer.is_storage_buffer());
        assert!(buffer.update());
        assert!(buffer.update_ranges().is_empty());
    }

    #[test]
    fn uniform_buffer_write_pod() {
        // Acceptance test: uniform_buffer_write_pod
        let mut buffer = UniformBuffer::new("object");
        buffer.write_pod(&1.0f32).unwrap();
        buffer.write_pod(&[2.0f32, 3.0, 4.0]).unwrap();
        let bytes = buffer.data();
        assert_eq!(bytes.len(), 256); // padded to UNIFORM_BUFFER_ALIGNMENT
        let mut expected = Vec::new();
        expected.extend_from_slice(&1.0f32.to_le_bytes());
        expected.extend_from_slice(&2.0f32.to_le_bytes());
        expected.extend_from_slice(&3.0f32.to_le_bytes());
        expected.extend_from_slice(&4.0f32.to_le_bytes());
        assert_eq!(&bytes[..16], &expected[..]);
        assert!(bytes[16..].iter().all(|byte| *byte == 0));
    }

    #[test]
    fn uniform_buffer_write_pod_at_offset() {
        let mut buffer = UniformBuffer::new("object");
        buffer.write_pod_at(256, &7.0f32).unwrap();
        assert_eq!(buffer.size(), 512);
        assert_eq!(&buffer.data()[256..260], &7.0f32.to_le_bytes());
        // The gap is zero-filled.
        assert!(buffer.data()[..256].iter().all(|byte| *byte == 0));
    }

    #[test]
    fn uniform_buffer_size_aligned() {
        // Acceptance test: uniform_buffer_size_aligned
        for length in [0usize, 1, 3, 4, 16, 17, 64, 255, 256, 257, 1000, 4096] {
            let mut buffer = UniformBuffer::new("aligned");
            buffer.write_bytes(&vec![0u8; length]).unwrap();
            assert_eq!(
                buffer.byte_length() % UNIFORM_BUFFER_ALIGNMENT,
                0,
                "length {length} must pad to a multiple of {UNIFORM_BUFFER_ALIGNMENT}"
            );
            assert!(buffer.byte_length() >= length as u64);
        }
    }

    #[test]
    fn uniform_buffer_resize() {
        let mut buffer = UniformBuffer::new("resize");
        buffer.resize(100).unwrap();
        assert_eq!(buffer.size(), 256);
        buffer.resize(300).unwrap();
        assert_eq!(buffer.size(), 512);
        buffer.resize(10).unwrap();
        assert_eq!(buffer.size(), 256);
        assert!(buffer.data().iter().all(|byte| *byte == 0));
    }

    #[test]
    fn uniform_buffer_update_ranges() {
        let mut buffer = UniformBuffer::new("ranges");
        buffer.add_update_range(0, 16);
        buffer.add_update_range(16, 32);
        assert_eq!(buffer.update_ranges(), &[(0, 16), (16, 32)]);
        buffer.clear_update_ranges();
        assert!(buffer.update_ranges().is_empty());
        buffer.set_visibility(ShaderStages::VERTEX);
        assert_eq!(buffer.visibility(), ShaderStages::VERTEX);
        buffer.set_visibility(ShaderStages::FRAGMENT);
        assert_eq!(
            buffer.visibility(),
            ShaderStages::VERTEX | ShaderStages::FRAGMENT
        );
    }

    #[test]
    fn uniform_buffer_release_clears_data() {
        let mut buffer = UniformBuffer::with_data("x", &[1u8, 2, 3]);
        assert!(!buffer.data().is_empty());
        buffer.release();
        assert!(buffer.data().is_empty());
        assert_eq!(buffer.byte_length(), 0);
    }

    #[test]
    fn uniform_buffer_clear_zeroes() {
        let mut buffer = UniformBuffer::with_data("x", &[1u8, 2, 3]);
        buffer.clear();
        assert!(buffer.data().iter().all(|byte| *byte == 0));
        assert_eq!(buffer.data().len(), 256);
    }

    #[test]
    fn uniform_buffer_downcast() {
        let mut buffer = UniformBuffer::new("x");
        let trait_object: &mut dyn Buffer = &mut buffer;
        assert!(trait_object.as_any().is::<UniformBuffer>());
        assert!(!trait_object.as_any().is::<crate::buffer::StorageBuffer>());
        let _ = trait_object.as_any_mut().downcast_mut::<UniformBuffer>();
    }

    #[test]
    fn uniform_buffer_write_uniforms_group() {
        let mut group = UniformsGroup::new("object");
        group.add_uniform(Uniform::vec3("position", Vector3::new(1.0, 2.0, 3.0)));
        group.add_uniform(Uniform::float("scale", 2.0));
        let mut buffer = UniformBuffer::new("object");
        let byte_length = buffer.write_uniforms_group(&group).unwrap();
        assert_eq!(byte_length, 256);
        assert_eq!(buffer.size(), 256);
        let bytes = buffer.data();
        assert_eq!(&bytes[..4], &1.0f32.to_le_bytes());
        assert_eq!(&bytes[4..8], &2.0f32.to_le_bytes());
        assert_eq!(&bytes[8..12], &3.0f32.to_le_bytes());
        assert_eq!(&bytes[12..16], &2.0f32.to_le_bytes());
    }

    #[test]
    fn uniform_binding_slots() {
        assert_eq!(UniformBinding::Camera.binding(), 0);
        assert_eq!(UniformBinding::Object.binding(), 1);
        assert_eq!(UniformBinding::Material.binding(), 2);
        assert_eq!(UniformBinding::Lights.binding(), 3);
        assert_eq!(UniformBinding::Fog.binding(), 4);
        assert_eq!(UniformBinding::Shadow.binding(), 5);
        assert_eq!(UniformBinding::ALL.len(), 6);
        assert_eq!(UniformBinding::Camera.name(), "camera");
        assert_eq!(UniformBinding::Object.name(), "object");
        assert_eq!(UniformBinding::Material.name(), "material");
        assert_eq!(UniformBinding::Lights.name(), "lights");
        assert_eq!(UniformBinding::Fog.name(), "fog");
        assert_eq!(UniformBinding::Shadow.name(), "shadow");
        // Frozen CONTRACTS.md §9.4 layouts.
        assert_eq!(UniformBinding::Camera.default_size(), 224);
        assert_eq!(UniformBinding::Object.default_size(), 216);
        assert_eq!(UniformBinding::Material.default_size(), 56);
        for index in 0..6 {
            assert_eq!(
                UniformBinding::from_binding(index),
                Some(UniformBinding::ALL[index as usize])
            );
        }
        assert_eq!(UniformBinding::from_binding(6), None);
        assert_eq!(UniformBinding::default(), UniformBinding::Camera);
    }

    #[test]
    fn std140_align_parity() {
        assert_eq!(std140_align(0), 4);
        assert_eq!(std140_align(1), 4);
        assert_eq!(std140_align(4), 4);
        assert_eq!(std140_align(5), 8);
        assert_eq!(std140_align(8), 8);
        assert_eq!(std140_align(9), 16);
        assert_eq!(std140_align(12), 16);
        assert_eq!(std140_align(16), 16);
        assert_eq!(std140_align(64), 16);
    }

    #[test]
    fn std140_pad_parity() {
        assert_eq!(std140_pad(0), 0);
        assert_eq!(std140_pad(3), 4);
        assert_eq!(std140_pad(4), 4);
        assert_eq!(std140_pad(5), 8);
        assert_eq!(std140_pad(8), 8);
        assert_eq!(std140_pad(9), 16);
        assert_eq!(std140_pad(12), 16);
        assert_eq!(std140_pad(16), 16);
        assert_eq!(std140_pad(17), 32);
    }

    #[test]
    fn std140_next_offset_parity() {
        assert_eq!(std140_next_offset(0, 16), 0);
        assert_eq!(std140_next_offset(5, 16), 16);
        assert_eq!(std140_next_offset(16, 16), 16);
        assert_eq!(std140_next_offset(17, 16), 32);
        assert_eq!(std140_next_offset(3, 8), 8);
    }

    #[test]
    fn std140_offsets_parity() {
        // float, vec3, float -> 0, 16, 32
        assert_eq!(std140_offsets(&[4, 12, 4]), vec![0, 16, 32]);
        // vec2, vec2 -> 0, 8
        assert_eq!(std140_offsets(&[8, 8]), vec![0, 8]);
        // mat4 (64 bytes) -> 0
        assert_eq!(std140_offsets(&[64]), vec![0]);
        // empty
        assert!(std140_offsets(&[]).is_empty());
    }

    #[test]
    fn gpu_uniform_buffer_write_upload() {
        let Some((device, queue)) = test_device() else {
            eprintln!("gpu_uniform_buffer_write_upload: no wgpu adapter available, skipping");
            return;
        };
        let mut buffer = GpuUniformBuffer::new(&device, UniformBinding::Camera, 64);
        assert_eq!(buffer.size(), 256); // rounded up to UNIFORM_BUFFER_ALIGNMENT
        assert!(!buffer.is_dirty());
        assert_eq!(buffer.version(), 0);
        buffer.write_pod(&1.0f32).unwrap();
        assert!(buffer.is_dirty());
        assert_eq!(buffer.version(), 1);
        buffer.upload(&device, &queue).unwrap();
        assert!(!buffer.is_dirty());
        assert_eq!(buffer.version(), 1);
        // Upload is a no-op when clean.
        buffer.upload(&device, &queue).unwrap();
        // Read the GPU buffer back through a staging copy.
        let readback = buffer.gpu().read_bytes_staged(&device, &queue).unwrap();
        assert_eq!(&readback[..4], &1.0f32.to_le_bytes());
        assert!(readback[4..].iter().all(|byte| *byte == 0));
    }

    #[test]
    fn gpu_uniform_buffer_grows() {
        let Some((device, queue)) = test_device() else {
            eprintln!("gpu_uniform_buffer_grows: no wgpu adapter available, skipping");
            return;
        };
        let mut buffer = GpuUniformBuffer::new(&device, UniformBinding::Material, 56);
        assert_eq!(buffer.size(), 256);
        // Write beyond the initial size: the staging area and GPU buffer grow.
        buffer.write_pod_at(512, &9.0f32).unwrap();
        buffer.upload(&device, &queue).unwrap();
        assert!(buffer.size() >= 768);
        let readback = buffer.gpu().read_bytes_staged(&device, &queue).unwrap();
        assert_eq!(&readback[512..516], &9.0f32.to_le_bytes());
    }

    #[test]
    fn gpu_uniform_buffer_bind_group_entry() {
        let Some((device, _queue)) = test_device() else {
            eprintln!("gpu_uniform_buffer_bind_group_entry: no wgpu adapter available, skipping");
            return;
        };
        let buffer = GpuUniformBuffer::new(&device, UniformBinding::Object, 216);
        let entry = buffer.bind_group_entry(1);
        assert_eq!(entry.binding, 1);
        match entry.resource {
            BindingResource::Buffer(binding) => {
                assert_eq!(binding.offset, 0);
                assert_eq!(binding.size.map(|size| size.get()), Some(256));
            }
            other => panic!("expected a buffer binding, got {other:?}"),
        }
    }

    #[test]
    fn uniform_buffer_cache_write_upload() {
        let Some((device, queue)) = test_device() else {
            eprintln!("uniform_buffer_cache_write_upload: no wgpu adapter available, skipping");
            return;
        };
        let mut cache = UniformBufferCache::new(device, queue);
        assert!(cache.is_empty());
        cache.write_pod(UniformBinding::Camera, &1.0f32).unwrap();
        cache.write_pod(UniformBinding::Material, &2.0f32).unwrap();
        assert_eq!(cache.len(), 2);
        assert!(cache.get(UniformBinding::Camera).is_some());
        assert!(cache.get(UniformBinding::Object).is_none());
        cache.upload().unwrap();
        let camera = cache.get(UniformBinding::Camera).unwrap();
        assert!(!camera.is_dirty());
        let entries = cache.bind_group_entries();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].binding, 0);
        assert_eq!(entries[1].binding, 2);
    }

    #[test]
    fn uniform_buffer_cache_write_pod_with_size() {
        let Some((device, queue)) = test_device() else {
            eprintln!("uniform_buffer_cache_write_pod_with_size: no wgpu adapter available, skipping");
            return;
        };
        let mut cache = UniformBufferCache::new(device, queue);
        cache
            .write_pod_with_size(UniformBinding::Lights, 1024, &[3.0f32; 256])
            .unwrap();
        cache.upload().unwrap();
        let lights = cache.get(UniformBinding::Lights).unwrap();
        assert!(lights.size() >= 1024);
        let readback = lights.gpu().read_bytes_staged(cache.device(), cache.queue()).unwrap();
        let floats: Vec<f32> = readback[..1024]
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();
        assert!(floats.iter().all(|value| *value == 3.0));
    }

    #[test]
    fn uniform_buffer_cache_clear() {
        let Some((device, queue)) = test_device() else {
            eprintln!("uniform_buffer_cache_clear: no wgpu adapter available, skipping");
            return;
        };
        let mut cache = UniformBufferCache::new(device, queue);
        cache.write_pod(UniformBinding::Fog, &1.0f32).unwrap();
        assert_eq!(cache.len(), 1);
        cache.clear();
        assert!(cache.is_empty());
        assert!(cache.bind_group_entries().is_empty());
    }

    #[test]
    fn uniform_value_reexport_parity() {
        // The CPU-side uniform model is re-exported, not re-implemented.
        let value = UniformValue::Vec3(Vector3::new(1.0, 2.0, 3.0));
        assert_eq!(value.boundary_and_item_size(), (16, 3));
        let uniform = Uniform::new("position", value);
        assert_eq!(uniform.boundary, 16);
        assert_eq!(uniform.item_size, 3);
        assert_eq!(uniform.get_value(), &UniformValue::Vec3(Vector3::new(1.0, 2.0, 3.0)));
        // The re-export is the same type as three_materials::Uniform.
        let _: Uniform = uniform;
    }
}
