//! Bind group layouts and entries — the frozen CONTRACTS.md §9.4 layout.
//!
//! This module is a 1:1 Rust port of Three.js r188
//! [`BindGroup.js`](https://github.com/mrdoob/three.js/blob/dev/src/renderers/common/BindGroup.js),
//! [`Bindings.js`](https://github.com/mrdoob/three.js/blob/dev/src/renderers/common/Bindings.js)
//! and
//! [`WebGPUBindingUtils.js`](https://github.com/mrdoob/three.js/blob/dev/src/renderers/webgpu/utils/WebGPUBindingUtils.js)
//! (`createBindingsLayout` / `createBindGroup` / `_createLayoutEntries`).
//!
//! # Frozen layout (CONTRACTS.md §9.4)
//!
//! ```wgsl
//! // ---- BindGroup 0: uniforms (all stages) ----
//! @binding(0) @group(0) var<uniform> camera: CameraUniform;
//! @binding(1) @group(0) var<uniform> object: ObjectUniform;
//! @binding(2) @group(0) var<uniform> material: MaterialUniform;
//! @binding(3) @group(0) var<uniform> lights: LightsUniform;
//! @binding(4) @group(0) var<uniform> fog: FogUniform;
//! @binding(5) @group(0) var<uniform> shadow: ShadowUniform;
//!
//! // ---- BindGroup 1: textures + samplers ----
//! @binding(0) @group(1) var base_color: texture_2d<f32>;
//! @binding(1) @group(1) var base_color_sampler: sampler;
//! @binding(2) @group(1) var normal_map: texture_2d<f32>;
//! @binding(3) @group(1) var normal_sampler: sampler;
//! @binding(4) @group(1) var roughness_map: texture_2d<f32>;
//! @binding(5) @group(1) var metalness_map: texture_2d<f32>;
//! @binding(6) @group(1) var ao_map: texture_2d<f32>;
//! @binding(7) @group(1) var emissive_map: texture_2d<f32>;
//! @binding(8) @group(1) var env_map: texture_cube<f32>;
//! @binding(9) @group(1) var env_sampler: sampler;
//! @binding(10) @group(1) var shadow_map: texture_depth_2d_array;
//!
//! // ---- BindGroup 2: storage (vertex/index/instance data) ----
//! @binding(0) @group(2) var<storage, read> vertices: array<Vertex>;
//! @binding(1) @group(2) var<storage, read> indices: array<u32>;
//! @binding(2) @group(2) var<storage, read> instances: array<Instance>;
//! @binding(3) @group(2) var<storage, read> bone_matrices: array<mat4x4<f32>>;
//! @binding(4) @group(2) var<storage, read> morph_targets: array<vec4<f32>>;
//! ```
//!
//! [`BindGroupLayouts::new`] (and therefore [`BindGroupLayouts::default`])
//! builds exactly this layout. The binding-index constants
//! ([`BINDING_CAMERA`], [`BINDING_BASE_COLOR`], [`BINDING_VERTICES`], ...)
//! are the single source of truth for the numeric slots.
//!
//! # Upstream parity
//!
//! | Rust | Upstream | Notes |
//! | --- | --- | --- |
//! | [`BindGroupLayout`] | `GPUBindGroupLayout` + `BindGroupLayout` | device-independent descriptor |
//! | [`BindGroupLayouts`] | the three layout groups | §9.4 frozen |
//! | [`BindGroupLayoutSet`] | `GPUBindGroupLayout[]` | GPU-side handles |
//! | [`BindGroupEntries`] | `BindGroup` | name + bindings |
//! | [`BindGroupEntry`] | `Binding` | one resource binding |
//! | [`BindGroupResource`] | `GPUBindingResource` | buffer / sampler / texture view |
//! | [`hash_string`] | `WebGPUBindingUtils` layout key | cyrb53 of the canonical entries |
//!
//! # Uniform structs
//!
//! The CPU mirrors of the three WGSL uniform structs whose layout CONTRACTS.md
//! §9.4 freezes are [`CameraUniform`] (224 bytes), [`ObjectUniform`] (216
//! bytes) and [`MaterialUniform`] (56 bytes). All are `#[repr(C, align(16))]`,
//! `Copy`, [`bytemuck::Pod`] and [`bytemuck::Zeroable`], so they upload with
//! zero copies. `LightsUniform`, `FogUniform` and `ShadowUniform` are opaque
//! here (their layout is owned by the lights / fog / shadow modules); their
//! bindings use `min_binding_size: None`.

use std::fmt;
use std::hash::Hash;

use thiserror::Error;
use three_math::{Matrix4, Vector2, Vector4};
use wgpu::{Device, ShaderStages};

use crate::shader::hash_string;

/// Bind group 0 (uniforms) binding indices — CONTRACTS.md §9.4.
pub const BINDING_CAMERA: u32 = 0;
/// Bind group 0 (uniforms) binding indices — CONTRACTS.md §9.4.
pub const BINDING_OBJECT: u32 = 1;
/// Bind group 0 (uniforms) binding indices — CONTRACTS.md §9.4.
pub const BINDING_MATERIAL: u32 = 2;
/// Bind group 0 (uniforms) binding indices — CONTRACTS.md §9.4.
pub const BINDING_LIGHTS: u32 = 3;
/// Bind group 0 (uniforms) binding indices — CONTRACTS.md §9.4.
pub const BINDING_FOG: u32 = 4;
/// Bind group 0 (uniforms) binding indices — CONTRACTS.md §9.4.
pub const BINDING_SHADOW: u32 = 5;

/// Bind group 1 (textures + samplers) binding indices — CONTRACTS.md §9.4.
pub const BINDING_BASE_COLOR: u32 = 0;
/// Bind group 1 (textures + samplers) binding indices — CONTRACTS.md §9.4.
pub const BINDING_BASE_COLOR_SAMPLER: u32 = 1;
/// Bind group 1 (textures + samplers) binding indices — CONTRACTS.md §9.4.
pub const BINDING_NORMAL_MAP: u32 = 2;
/// Bind group 1 (textures + samplers) binding indices — CONTRACTS.md §9.4.
pub const BINDING_NORMAL_SAMPLER: u32 = 3;
/// Bind group 1 (textures + samplers) binding indices — CONTRACTS.md §9.4.
pub const BINDING_ROUGHNESS_MAP: u32 = 4;
/// Bind group 1 (textures + samplers) binding indices — CONTRACTS.md §9.4.
pub const BINDING_METALNESS_MAP: u32 = 5;
/// Bind group 1 (textures + samplers) binding indices — CONTRACTS.md §9.4.
pub const BINDING_AO_MAP: u32 = 6;
/// Bind group 1 (textures + samplers) binding indices — CONTRACTS.md §9.4.
pub const BINDING_EMISSIVE_MAP: u32 = 7;
/// Bind group 1 (textures + samplers) binding indices — CONTRACTS.md §9.4.
pub const BINDING_ENV_MAP: u32 = 8;
/// Bind group 1 (textures + samplers) binding indices — CONTRACTS.md §9.4.
pub const BINDING_ENV_SAMPLER: u32 = 9;
/// Bind group 1 (textures + samplers) binding indices — CONTRACTS.md §9.4.
pub const BINDING_SHADOW_MAP: u32 = 10;

/// Bind group 2 (storage) binding indices — CONTRACTS.md §9.4.
pub const BINDING_VERTICES: u32 = 0;
/// Bind group 2 (storage) binding indices — CONTRACTS.md §9.4.
pub const BINDING_INDICES: u32 = 1;
/// Bind group 2 (storage) binding indices — CONTRACTS.md §9.4.
pub const BINDING_INSTANCES: u32 = 2;
/// Bind group 2 (storage) binding indices — CONTRACTS.md §9.4.
pub const BINDING_BONE_MATRICES: u32 = 3;
/// Bind group 2 (storage) binding indices — CONTRACTS.md §9.4.
pub const BINDING_MORPH_TARGETS: u32 = 4;

/// Returns the visibility mask for "all shader stages"
/// (upstream `GPUShaderStage.VERTEX | FRAGMENT | COMPUTE`).
#[must_use]
pub const fn all_stages() -> ShaderStages {
    ShaderStages::VERTEX
        .union(ShaderStages::FRAGMENT)
        .union(ShaderStages::COMPUTE)
}

/// A single bind group layout: a group index, a debug label and the ordered
/// list of [`wgpu::BindGroupLayoutEntry`] descriptors.
///
/// This is the device-independent description. Use [`BindGroupLayout::create`]
/// to turn it into a [`wgpu::BindGroupLayout`].
///
/// Entries are sorted by binding index on construction so that two layouts
/// with the same bindings always compare and hash equal regardless of the
/// order the caller supplied them in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BindGroupLayout {
    /// The bind group index (`@group(N)`).
    pub group: u32,
    /// Debug label (shows up in graphics debuggers).
    pub label: String,
    /// The layout entries, sorted by binding index.
    pub entries: Vec<wgpu::BindGroupLayoutEntry>,
}

impl Hash for BindGroupLayout {
    /// Hashes with [`BindGroupLayout::hash`] (cyrb53) so `Hash` and the cache
    /// key agree.
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_u64(self.hash());
    }
}

impl BindGroupLayout {
    /// Creates a layout, sorting `entries` by binding index.
    #[must_use]
    pub fn new(
        group: u32,
        label: impl Into<String>,
        mut entries: Vec<wgpu::BindGroupLayoutEntry>,
    ) -> Self {
        entries.sort_by_key(|entry| entry.binding);
        Self {
            group,
            label: label.into(),
            entries,
        }
    }

    /// Creates an empty layout.
    #[must_use]
    pub fn empty(group: u32, label: impl Into<String>) -> Self {
        Self::new(group, label, Vec::new())
    }

    /// A uniform-buffer binding (upstream `GPUBufferBindingType.Uniform`).
    #[must_use]
    pub fn uniform_buffer(
        binding: u32,
        visibility: ShaderStages,
        min_binding_size: Option<wgpu::BufferSize>,
    ) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size,
            },
            count: None,
        }
    }

    /// A read-only storage-buffer binding
    /// (upstream `GPUBufferBindingType.ReadOnlyStorage`).
    #[must_use]
    pub fn read_only_storage(binding: u32, visibility: ShaderStages) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }
    }

    /// A read-write storage-buffer binding
    /// (upstream `GPUBufferBindingType.Storage`).
    #[must_use]
    pub fn storage_buffer(binding: u32, visibility: ShaderStages) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }
    }

    /// A 2D float-texture binding (upstream `texture_2d<f32>`).
    #[must_use]
    pub fn texture_2d(
        binding: u32,
        visibility: ShaderStages,
        filterable: bool,
    ) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        }
    }

    /// A cube float-texture binding (upstream `texture_cube<f32>`).
    #[must_use]
    pub fn texture_cube(
        binding: u32,
        visibility: ShaderStages,
        filterable: bool,
    ) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable },
                view_dimension: wgpu::TextureViewDimension::Cube,
                multisampled: false,
            },
            count: None,
        }
    }

    /// A 2D-array depth-texture binding (upstream `texture_depth_2d_array`).
    #[must_use]
    pub fn texture_depth_2d_array(
        binding: u32,
        visibility: ShaderStages,
    ) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            },
            count: None,
        }
    }

    /// A sampler binding with an explicit [`wgpu::SamplerBindingType`].
    #[must_use]
    pub fn sampler(
        binding: u32,
        visibility: ShaderStages,
        ty: wgpu::SamplerBindingType,
    ) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Sampler(ty),
            count: None,
        }
    }

    /// A filtering-sampler binding (upstream `sampler`).
    #[must_use]
    pub fn filtering_sampler(binding: u32, visibility: ShaderStages) -> wgpu::BindGroupLayoutEntry {
        Self::sampler(binding, visibility, wgpu::SamplerBindingType::Filtering)
    }

    /// Returns the entry for `binding`, or `None`.
    #[must_use]
    pub fn get(&self, binding: u32) -> Option<&wgpu::BindGroupLayoutEntry> {
        self.entries.iter().find(|entry| entry.binding == binding)
    }

    /// Iterates over the binding indices in ascending order.
    pub fn binding_indices(&self) -> impl Iterator<Item = u32> + '_ {
        self.entries.iter().map(|entry| entry.binding)
    }

    /// Returns the number of bindings.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when the layout has no bindings.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Validates the structural invariants of the layout.
    ///
    /// # Errors
    ///
    /// * [`BindGroupError::NonDenseBindings`] when the binding indices are not
    ///   exactly `0..N` (the WebGPU spec requires dense, unique indices).
    /// * [`BindGroupError::EmptyVisibility`] when a binding is visible from no
    ///   shader stage.
    pub fn validate(&self) -> Result<(), BindGroupError> {
        for (index, entry) in self.entries.iter().enumerate() {
            let expected = u32::try_from(index).unwrap_or(u32::MAX);
            if entry.binding != expected {
                return Err(BindGroupError::NonDenseBindings {
                    label: self.label.clone(),
                    expected,
                    found: entry.binding,
                });
            }
            if entry.visibility.is_empty() {
                return Err(BindGroupError::EmptyVisibility {
                    label: self.label.clone(),
                    binding: entry.binding,
                });
            }
        }
        Ok(())
    }

    /// Creates the GPU-side [`wgpu::BindGroupLayout`].
    #[must_use]
    pub fn create(&self, device: &Device) -> wgpu::BindGroupLayout {
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(self.label.as_str()),
            entries: &self.entries,
        })
    }

    /// Returns the canonical string used for layout hashing.
    ///
    /// This is the Rust analogue of upstream's
    /// `hashString(JSON.stringify(entries))`: a deterministic, human-readable
    /// serialization of the group, label and every entry.
    #[must_use]
    pub fn canonical_string(&self) -> String {
        use fmt::Write as _;

        let mut out = String::with_capacity(128 + self.entries.len() * 96);
        let _ = write!(out, "group({}) \"{}\" {{", self.group, self.label);
        for entry in &self.entries {
            let _ = write!(
                out,
                " binding({}) visibility={} ty={} count={:?};",
                entry.binding,
                entry.visibility,
                binding_type_string(&entry.ty),
                entry.count,
            );
        }
        out.push_str(" }");
        out
    }

    /// Returns the 64-bit cyrb53 hash of [`BindGroupLayout::canonical_string`].
    ///
    /// Two layouts with the same bindings hash equal, which is what
    /// [`crate::bind_group_cache::BindGroupCache`] uses to share GPU layouts.
    #[must_use]
    pub fn hash(&self) -> u64 {
        hash_string(&self.canonical_string())
    }
}

impl fmt::Display for BindGroupLayout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.canonical_string())
    }
}

/// The three bind group layouts of the renderer (CONTRACTS.md §9.4, FROZEN).
///
/// ```text
/// BindGroupLayouts
///    ├── uniforms  (group 0)  6 uniform buffers
///    ├── textures  (group 1)  8 textures + 3 samplers
///    └── storage   (group 2)  5 read-only storage buffers
/// ```
///
/// [`BindGroupLayouts::default`] is identical to [`BindGroupLayouts::new`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BindGroupLayouts {
    /// Bind group 0: `camera`, `object`, `material`, `lights`, `fog`, `shadow`.
    pub uniforms: BindGroupLayout,
    /// Bind group 1: material textures and their samplers.
    pub textures: BindGroupLayout,
    /// Bind group 2: vertex / index / instance / skinning / morph storage.
    pub storage: BindGroupLayout,
}

impl Hash for BindGroupLayouts {
    /// Hashes with [`BindGroupLayouts::hash`] (cyrb53) so `Hash` and the
    /// cache key agree.
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_u64(self.hash());
    }
}

impl BindGroupLayouts {
    /// Bind group index for uniforms.
    pub const GROUP_UNIFORMS: u32 = 0;
    /// Bind group index for textures + samplers.
    pub const GROUP_TEXTURES: u32 = 1;
    /// Bind group index for storage buffers.
    pub const GROUP_STORAGE: u32 = 2;
    /// The number of bind groups in the renderer.
    pub const GROUP_COUNT: usize = 3;

    /// Builds the frozen CONTRACTS.md §9.4 layout.
    #[must_use]
    pub fn new() -> Self {
        let all = all_stages();

        // `min_binding_size` uses the real WGSL sizes (224 / 224 / 64), i.e.
        // the contract's raw sums rounded up to the 16-byte struct alignment.
        let uniforms = BindGroupLayout::new(
            Self::GROUP_UNIFORMS,
            "three-rs/uniforms",
            vec![
                BindGroupLayout::uniform_buffer(BINDING_CAMERA, all, wgpu::BufferSize::new(224)),
                BindGroupLayout::uniform_buffer(BINDING_OBJECT, all, wgpu::BufferSize::new(224)),
                BindGroupLayout::uniform_buffer(BINDING_MATERIAL, all, wgpu::BufferSize::new(64)),
                BindGroupLayout::uniform_buffer(BINDING_LIGHTS, all, None),
                BindGroupLayout::uniform_buffer(BINDING_FOG, all, None),
                BindGroupLayout::uniform_buffer(BINDING_SHADOW, all, None),
            ],
        );

        let textures = BindGroupLayout::new(
            Self::GROUP_TEXTURES,
            "three-rs/textures",
            vec![
                BindGroupLayout::texture_2d(BINDING_BASE_COLOR, all, true),
                BindGroupLayout::filtering_sampler(BINDING_BASE_COLOR_SAMPLER, all),
                BindGroupLayout::texture_2d(BINDING_NORMAL_MAP, all, true),
                BindGroupLayout::filtering_sampler(BINDING_NORMAL_SAMPLER, all),
                BindGroupLayout::texture_2d(BINDING_ROUGHNESS_MAP, all, true),
                BindGroupLayout::texture_2d(BINDING_METALNESS_MAP, all, true),
                BindGroupLayout::texture_2d(BINDING_AO_MAP, all, true),
                BindGroupLayout::texture_2d(BINDING_EMISSIVE_MAP, all, true),
                BindGroupLayout::texture_cube(BINDING_ENV_MAP, all, true),
                BindGroupLayout::filtering_sampler(BINDING_ENV_SAMPLER, all),
                BindGroupLayout::texture_depth_2d_array(BINDING_SHADOW_MAP, all),
            ],
        );

        let storage = BindGroupLayout::new(
            Self::GROUP_STORAGE,
            "three-rs/storage",
            vec![
                BindGroupLayout::read_only_storage(BINDING_VERTICES, all),
                BindGroupLayout::read_only_storage(BINDING_INDICES, all),
                BindGroupLayout::read_only_storage(BINDING_INSTANCES, all),
                BindGroupLayout::read_only_storage(BINDING_BONE_MATRICES, all),
                BindGroupLayout::read_only_storage(BINDING_MORPH_TARGETS, all),
            ],
        );

        Self {
            uniforms,
            textures,
            storage,
        }
    }

    /// Returns the three layouts as an array.
    #[must_use]
    pub fn as_array(&self) -> [&BindGroupLayout; Self::GROUP_COUNT] {
        [&self.uniforms, &self.textures, &self.storage]
    }

    /// Iterates over the three layouts in group order.
    pub fn iter(&self) -> impl Iterator<Item = &BindGroupLayout> {
        self.as_array().into_iter()
    }

    /// Returns the layout for `group`, or `None`.
    #[must_use]
    pub fn get(&self, group: u32) -> Option<&BindGroupLayout> {
        match group {
            Self::GROUP_UNIFORMS => Some(&self.uniforms),
            Self::GROUP_TEXTURES => Some(&self.textures),
            Self::GROUP_STORAGE => Some(&self.storage),
            _ => None,
        }
    }

    /// Validates all three layouts and their group indices.
    ///
    /// # Errors
    ///
    /// See [`BindGroupLayout::validate`] plus [`BindGroupError::Invalid`] when
    /// a layout is stored under the wrong group index.
    pub fn validate(&self) -> Result<(), BindGroupError> {
        self.uniforms.validate()?;
        self.textures.validate()?;
        self.storage.validate()?;

        if self.uniforms.group != Self::GROUP_UNIFORMS {
            return Err(BindGroupError::Invalid {
                label: self.uniforms.label.clone(),
                message: format!(
                    "expected group {}, found {}",
                    Self::GROUP_UNIFORMS,
                    self.uniforms.group
                ),
            });
        }
        if self.textures.group != Self::GROUP_TEXTURES {
            return Err(BindGroupError::Invalid {
                label: self.textures.label.clone(),
                message: format!(
                    "expected group {}, found {}",
                    Self::GROUP_TEXTURES,
                    self.textures.group
                ),
            });
        }
        if self.storage.group != Self::GROUP_STORAGE {
            return Err(BindGroupError::Invalid {
                label: self.storage.label.clone(),
                message: format!(
                    "expected group {}, found {}",
                    Self::GROUP_STORAGE,
                    self.storage.group
                ),
            });
        }
        Ok(())
    }

    /// Creates the GPU-side layouts.
    #[must_use]
    pub fn create(&self, device: &Device) -> BindGroupLayoutSet {
        BindGroupLayoutSet {
            layouts: [
                self.uniforms.create(device),
                self.textures.create(device),
                self.storage.create(device),
            ],
        }
    }

    /// Returns the 64-bit cyrb53 hash of the whole layout set.
    #[must_use]
    pub fn hash(&self) -> u64 {
        let mut canonical = String::new();
        for layout in self.iter() {
            canonical.push_str(&layout.canonical_string());
        }
        hash_string(&canonical)
    }
}

impl Default for BindGroupLayouts {
    fn default() -> Self {
        Self::new()
    }
}

/// The GPU-side counterpart of [`BindGroupLayouts`].
///
/// Created by [`BindGroupLayouts::create`]; owns the three
/// [`wgpu::BindGroupLayout`] handles and can produce a
/// [`wgpu::PipelineLayout`] from them.
#[derive(Clone, Debug)]
pub struct BindGroupLayoutSet {
    /// The three GPU layouts, indexed by bind group.
    pub layouts: [wgpu::BindGroupLayout; BindGroupLayouts::GROUP_COUNT],
}

impl BindGroupLayoutSet {
    /// Returns the three GPU layouts as a slice.
    #[must_use]
    pub fn as_slice(&self) -> &[wgpu::BindGroupLayout] {
        &self.layouts
    }

    /// Returns the GPU layout for `group`, or `None`.
    #[must_use]
    pub fn get(&self, group: u32) -> Option<&wgpu::BindGroupLayout> {
        usize::try_from(group)
            .ok()
            .filter(|index| *index < self.layouts.len())
            .map(|index| &self.layouts[index])
    }

    /// Iterates over the three GPU layouts.
    pub fn iter(&self) -> impl Iterator<Item = &wgpu::BindGroupLayout> {
        self.layouts.iter()
    }

    /// Creates a [`wgpu::PipelineLayout`] that uses all three bind groups.
    #[must_use]
    pub fn pipeline_layout(&self, device: &Device, label: &str) -> wgpu::PipelineLayout {
        let bind_group_layouts: [Option<&wgpu::BindGroupLayout>; BindGroupLayouts::GROUP_COUNT] = [
            Some(&self.layouts[0]),
            Some(&self.layouts[1]),
            Some(&self.layouts[2]),
        ];
        device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &bind_group_layouts,
            immediate_size: 0,
        })
    }
}

/// A resource bound at a single binding point (device-independent description).
///
/// This is the Rust analogue of the WebGPU `GPUBindingResource` union. The
/// owned handles are cheap `Arc` clones, so a [`BindGroupEntries`] can be
/// cloned without touching the GPU.
#[derive(Clone, Debug)]
pub enum BindGroupResource {
    /// A buffer binding (uniform or storage).
    Buffer {
        /// The GPU buffer.
        buffer: wgpu::Buffer,
        /// Byte offset into `buffer`.
        offset: wgpu::BufferAddress,
        /// Optional binding size in bytes (`None` = rest of the buffer).
        size: Option<wgpu::BufferSize>,
    },
    /// A sampler.
    Sampler(wgpu::Sampler),
    /// A texture view.
    TextureView(wgpu::TextureView),
}

impl BindGroupResource {
    /// Converts to the borrowed `wgpu::BindingResource`.
    #[must_use]
    pub fn as_wgpu(&self) -> wgpu::BindingResource<'_> {
        match self {
            Self::Buffer {
                buffer,
                offset,
                size,
            } => wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer,
                offset: *offset,
                size: *size,
            }),
            Self::Sampler(sampler) => wgpu::BindingResource::Sampler(sampler),
            Self::TextureView(view) => wgpu::BindingResource::TextureView(view),
        }
    }
}

/// A single resource binding (upstream `Binding`).
#[derive(Clone, Debug)]
pub struct BindGroupEntry {
    /// The binding index (`@binding(N)`).
    pub binding: u32,
    /// The resource to bind.
    pub resource: BindGroupResource,
}

impl BindGroupEntry {
    /// Creates a buffer binding.
    #[must_use]
    pub fn buffer(
        binding: u32,
        buffer: wgpu::Buffer,
        offset: wgpu::BufferAddress,
        size: Option<wgpu::BufferSize>,
    ) -> Self {
        Self {
            binding,
            resource: BindGroupResource::Buffer {
                buffer,
                offset,
                size,
            },
        }
    }

    /// Creates a sampler binding.
    #[must_use]
    pub fn sampler(binding: u32, sampler: wgpu::Sampler) -> Self {
        Self {
            binding,
            resource: BindGroupResource::Sampler(sampler),
        }
    }

    /// Creates a texture-view binding.
    #[must_use]
    pub fn texture_view(binding: u32, view: wgpu::TextureView) -> Self {
        Self {
            binding,
            resource: BindGroupResource::TextureView(view),
        }
    }
}

/// A named bind group: a collection of resource bindings.
///
/// This is the 1:1 Rust port of upstream `BindGroup`:
///
/// | Rust | Upstream |
/// | --- | --- |
/// | [`BindGroupEntries::name`] | `BindGroup.name` |
/// | [`BindGroupEntries::entries`] | `BindGroup.bindings` |
/// | [`BindGroupEntries::group`] | the `@group(N)` the entries belong to |
///
/// ```
/// use three_wgpu::BindGroupEntries;
///
/// let entries = BindGroupEntries::new("material", 1);
/// assert_eq!(entries.name, "material");
/// assert_eq!(entries.group, 1);
/// assert!(entries.is_empty());
/// ```
#[derive(Clone, Debug, Default)]
pub struct BindGroupEntries {
    /// The bind group's name (upstream `BindGroup.name`).
    pub name: String,
    /// The bind group index (`@group(N)`).
    pub group: u32,
    /// The resource bindings (upstream `BindGroup.bindings`).
    pub entries: Vec<BindGroupEntry>,
}

impl BindGroupEntries {
    /// Creates an empty bind group.
    #[must_use]
    pub fn new(name: impl Into<String>, group: u32) -> Self {
        Self {
            name: name.into(),
            group,
            entries: Vec::new(),
        }
    }

    /// Creates an empty bind group matching `layout`'s group and label.
    #[must_use]
    pub fn from_layout(layout: &BindGroupLayout) -> Self {
        Self::new(layout.label.clone(), layout.group)
    }

    /// Appends a buffer binding (builder-style).
    #[must_use]
    pub fn with_buffer(
        mut self,
        binding: u32,
        buffer: wgpu::Buffer,
        offset: wgpu::BufferAddress,
        size: Option<wgpu::BufferSize>,
    ) -> Self {
        self.push(BindGroupEntry::buffer(binding, buffer, offset, size));
        self
    }

    /// Appends a sampler binding (builder-style).
    #[must_use]
    pub fn with_sampler(mut self, binding: u32, sampler: wgpu::Sampler) -> Self {
        self.push(BindGroupEntry::sampler(binding, sampler));
        self
    }

    /// Appends a texture-view binding (builder-style).
    #[must_use]
    pub fn with_texture_view(mut self, binding: u32, view: wgpu::TextureView) -> Self {
        self.push(BindGroupEntry::texture_view(binding, view));
        self
    }

    /// Appends a binding.
    pub fn push(&mut self, entry: BindGroupEntry) {
        self.entries.push(entry);
    }

    /// Appends a binding from its parts.
    pub fn push_resource(&mut self, binding: u32, resource: BindGroupResource) {
        self.entries.push(BindGroupEntry { binding, resource });
    }

    /// Removes and returns the binding at `index`.
    pub fn remove(&mut self, index: usize) -> Option<BindGroupEntry> {
        if index < self.entries.len() {
            Some(self.entries.remove(index))
        } else {
            None
        }
    }

    /// Returns the number of bindings.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when the bind group has no bindings.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns the binding at `index`, or `None`.
    #[must_use]
    pub fn get(&self, index: usize) -> Option<&BindGroupEntry> {
        self.entries.get(index)
    }

    /// Converts to the borrowed `wgpu::BindGroupEntry` list.
    #[must_use]
    pub fn to_wgpu_entries(&self) -> Vec<wgpu::BindGroupEntry<'_>> {
        self.entries
            .iter()
            .map(|entry| wgpu::BindGroupEntry {
                binding: entry.binding,
                resource: entry.resource.as_wgpu(),
            })
            .collect()
    }

    /// Returns the `wgpu::BindGroupDescriptor` for these entries.
    #[must_use]
    pub fn descriptor<'a>(
        &'a self,
        layout: &'a wgpu::BindGroupLayout,
        entries: &'a [wgpu::BindGroupEntry<'a>],
    ) -> wgpu::BindGroupDescriptor<'a> {
        wgpu::BindGroupDescriptor {
            label: Some(self.name.as_str()),
            layout,
            entries,
        }
    }

    /// Creates the GPU-side [`wgpu::BindGroup`].
    #[must_use]
    pub fn create(&self, device: &Device, layout: &wgpu::BindGroupLayout) -> wgpu::BindGroup {
        let entries = self.to_wgpu_entries();
        device.create_bind_group(&self.descriptor(layout, &entries))
    }

    /// Validates that every binding exists in `layout` and that the resource
    /// kind matches the layout's binding type.
    ///
    /// # Errors
    ///
    /// * [`BindGroupError::UnknownBinding`] when a binding is not in the layout.
    /// * [`BindGroupError::ResourceMismatch`] when the resource kind does not
    ///   match the layout's [`wgpu::BindingType`].
    pub fn validate(&self, layout: &BindGroupLayout) -> Result<(), BindGroupError> {
        for entry in &self.entries {
            let layout_entry =
                layout
                    .get(entry.binding)
                    .ok_or_else(|| BindGroupError::UnknownBinding {
                        name: self.name.clone(),
                        layout: layout.label.clone(),
                        binding: entry.binding,
                    })?;

            let matches = matches!(
                (&entry.resource, &layout_entry.ty),
                (
                    BindGroupResource::Buffer { .. },
                    wgpu::BindingType::Buffer { .. }
                ) | (BindGroupResource::Sampler(_), wgpu::BindingType::Sampler(_))
                    | (
                        BindGroupResource::TextureView(_),
                        wgpu::BindingType::Texture { .. }
                            | wgpu::BindingType::StorageTexture { .. },
                    )
            );

            if !matches {
                return Err(BindGroupError::ResourceMismatch {
                    name: self.name.clone(),
                    binding: entry.binding,
                });
            }
        }
        Ok(())
    }
}

/// CPU mirror of the WGSL `CameraUniform` struct (CONTRACTS.md §9.4).
///
/// ```wgsl
/// struct CameraUniform {
///   view_proj: mat4x4<f32>,   // 64 bytes
///   view: mat4x4<f32>,        // 64
///   proj: mat4x4<f32>,        // 64
///   position: vec4<f32>,      // 16
///   near_far: vec2<f32>,      // 8
///   _pad: vec2<f32>,          // 8  => 224 bytes
/// }
/// ```
///
/// # Layout notes (CONTRACT ISSUE)
///
/// CONTRACTS.md §9.4 states the sizes as 224 / 216 / 56 bytes, but those are
/// the *raw member sums*. WGSL (and naga, the reference layout engine) rounds
/// a struct's size **up to its alignment** (16 for a struct containing
/// `mat4x4<f32>`), so the real GPU sizes are **224 / 224 / 64**. This module
/// matches the GPU: `ObjectUniform` names the alignment rounding
/// `morph_influences` (the four morph-target weights) and `MaterialUniform`
/// carries an extra `pad2` field that absorbs the rounding its contract
/// `_pad` does not cover. The field offsets of the contract's members are
/// unchanged. See `uniform_struct_sizes_match_naga_layout` for the proof.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CameraUniform {
    /// `view_proj` — the combined view-projection matrix.
    pub view_proj: Matrix4,
    /// `view` — the camera view matrix.
    pub view: Matrix4,
    /// `proj` — the camera projection matrix.
    pub proj: Matrix4,
    /// `position` — the camera world position (xyz) + padding (w).
    pub position: Vector4,
    /// `near_far` — near plane distance (x) and far plane distance (y).
    pub near_far: Vector2,
    /// `_pad` — explicit padding to 224 bytes.
    pub pad: Vector2,
}

impl CameraUniform {
    /// The WGSL struct size in bytes (224).
    pub const SIZE: usize = 224;
}

/// CPU mirror of the WGSL `ObjectUniform` struct (CONTRACTS.md §9.4).
///
/// ```wgsl
/// struct ObjectUniform {
///   model: mat4x4<f32>,       // 64
///   model_view: mat4x4<f32>,  // 64
///   normal: mat4x4<f32>,      // 64
///   color: vec4<f32>,         // 16
///   morph_influences: vec4<f32>, // 16  (the contract's `_pad` + rounding)
/// }
/// ```
///
/// The contract's trailing `_pad: vec2<f32>` plus the 8 bytes of WGSL
/// alignment rounding are reused as the four morph-target influences
/// (zero-padded past the fourth target), so the struct size and every
/// contract field offset are unchanged.
///
/// See [`CameraUniform`] for the contract-size discrepancy.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ObjectUniform {
    /// `model` — the object's world matrix.
    pub model: Matrix4,
    /// `model_view` — `view * model`.
    pub model_view: Matrix4,
    /// `normal` — the normal matrix (stored as a full `mat4x4` per §9.4).
    pub normal: Matrix4,
    /// `color` — the object's tint (rgb) + opacity (a).
    pub color: Vector4,
    /// `morph_influences` — the first four morph-target weights (xyzw),
    /// zero-padded when the mesh has fewer than four targets. Occupies the
    /// contract's `_pad` (208..216) plus the alignment rounding (216..224).
    pub morph_influences: Vector4,
}

impl ObjectUniform {
    /// The WGSL struct size in bytes (224, after alignment rounding).
    pub const SIZE: usize = 224;
}

/// CPU mirror of the WGSL `MaterialUniform` struct.
///
/// ```wgsl
/// struct MaterialUniform {
///   color: vec4<f32>,               // 16  rgb = base colour, a = opacity
///   emissive: vec4<f32>,            // 16  rgb = emissive radiance (already * intensity)
///   roughness_metalness: vec2<f32>, // 8   x = roughness, y = metalness
///   opacity_alpha_test: vec2<f32>,  // 8   x = opacity, y = alpha test
///   shading: vec4<f32>,             // 16  x = unlit flag, y = env map intensity, z/w = 0
///   // => 64 bytes
/// }
/// ```
///
/// The metallic-roughness shading parameters replace the historical
/// `_pad` / `pad2` fields (CONTRACTS.md §9.4); the 64-byte size and 16-byte
/// alignment are unchanged. See [`CameraUniform`] for the contract-size
/// discrepancy on the other uniforms.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MaterialUniform {
    /// `color` — the base color (rgb) + opacity (a).
    pub color: Vector4,
    /// `emissive` — the emissive color (rgb) + intensity (a).
    pub emissive: Vector4,
    /// `roughness_metalness` — roughness (x) and metalness (y).
    pub roughness_metalness: Vector2,
    /// `opacity_alpha_test` — opacity (x) and alpha test (y).
    pub opacity_alpha_test: Vector2,
    /// `shading` — x = unlit flag (1 = `MeshBasicMaterial`), y = environment
    /// map intensity, z/w reserved (0).
    pub shading: Vector4,
}

impl MaterialUniform {
    /// The WGSL struct size in bytes (64, after alignment rounding).
    pub const SIZE: usize = 64;
}

/// Errors produced while validating bind group layouts or entries.
#[derive(Debug, Error)]
pub enum BindGroupError {
    /// Binding indices must be dense and unique (`0..N`).
    #[error(
        "bind group layout '{label}': binding indices must be dense 0..N (expected {expected}, found {found})"
    )]
    NonDenseBindings {
        /// The layout's debug label.
        label: String,
        /// The expected binding index.
        expected: u32,
        /// The binding index actually found.
        found: u32,
    },
    /// A binding must be visible from at least one shader stage.
    #[error("bind group layout '{label}': binding {binding} has no shader-stage visibility")]
    EmptyVisibility {
        /// The layout's debug label.
        label: String,
        /// The offending binding index.
        binding: u32,
    },
    /// A bind group entry refers to a binding the layout does not declare.
    #[error("bind group entries '{name}': binding {binding} is not present in layout '{layout}'")]
    UnknownBinding {
        /// The bind group's name.
        name: String,
        /// The layout's debug label.
        layout: String,
        /// The unknown binding index.
        binding: u32,
    },
    /// A bind group entry's resource kind does not match the layout.
    #[error(
        "bind group entries '{name}': resource at binding {binding} does not match the layout's binding type"
    )]
    ResourceMismatch {
        /// The bind group's name.
        name: String,
        /// The offending binding index.
        binding: u32,
    },
    /// A generic layout invariant was violated.
    #[error("bind group layout '{label}': {message}")]
    Invalid {
        /// The layout's debug label.
        label: String,
        /// A human-readable description.
        message: String,
    },
}

/// Formats a [`wgpu::BindingType`] for [`BindGroupLayout::canonical_string`].
fn binding_type_string(ty: &wgpu::BindingType) -> String {
    match ty {
        wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset,
            min_binding_size,
        } => format!("buffer({ty:?}, dynamic={has_dynamic_offset}, min={min_binding_size:?})"),
        wgpu::BindingType::Sampler(ty) => format!("sampler({ty:?})"),
        wgpu::BindingType::Texture {
            sample_type,
            view_dimension,
            multisampled,
        } => format!("texture({sample_type:?}, {view_dimension:?}, multisampled={multisampled})"),
        wgpu::BindingType::StorageTexture {
            access,
            format,
            view_dimension,
        } => format!("storage_texture({access:?}, {format:?}, {view_dimension:?})"),
        wgpu::BindingType::AccelerationStructure { vertex_return } => {
            format!("acceleration_structure({vertex_return})")
        }
        wgpu::BindingType::ExternalTexture => "external_texture".to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use std::mem::{align_of, size_of};

    use bytemuck::Zeroable;

    use super::*;

    // ------------------------------------------------------------------
    // Constants
    // ------------------------------------------------------------------

    #[test]
    fn binding_constants_match_frozen_layout() {
        assert_eq!(
            [
                BINDING_CAMERA,
                BINDING_OBJECT,
                BINDING_MATERIAL,
                BINDING_LIGHTS,
                BINDING_FOG,
                BINDING_SHADOW,
            ],
            [0, 1, 2, 3, 4, 5]
        );
        assert_eq!(
            [
                BINDING_BASE_COLOR,
                BINDING_BASE_COLOR_SAMPLER,
                BINDING_NORMAL_MAP,
                BINDING_NORMAL_SAMPLER,
                BINDING_ROUGHNESS_MAP,
                BINDING_METALNESS_MAP,
                BINDING_AO_MAP,
                BINDING_EMISSIVE_MAP,
                BINDING_ENV_MAP,
                BINDING_ENV_SAMPLER,
                BINDING_SHADOW_MAP,
            ],
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        );
        assert_eq!(
            [
                BINDING_VERTICES,
                BINDING_INDICES,
                BINDING_INSTANCES,
                BINDING_BONE_MATRICES,
                BINDING_MORPH_TARGETS,
            ],
            [0, 1, 2, 3, 4]
        );
    }

    #[test]
    fn all_stages_covers_vertex_fragment_compute() {
        let all = all_stages();
        assert!(all.contains(ShaderStages::VERTEX));
        assert!(all.contains(ShaderStages::FRAGMENT));
        assert!(all.contains(ShaderStages::COMPUTE));
        assert!(!all.is_empty());
    }

    // ------------------------------------------------------------------
    // BindGroupLayout — construction helpers
    // ------------------------------------------------------------------

    #[test]
    fn bind_group_layout_uniform_buffer_entry() {
        let entry = BindGroupLayout::uniform_buffer(3, all_stages(), wgpu::BufferSize::new(64));
        assert_eq!(entry.binding, 3);
        assert_eq!(entry.visibility, all_stages());
        assert_eq!(entry.count, None);
        assert!(matches!(
            entry.ty,
            wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size,
            } if min_binding_size == wgpu::BufferSize::new(64)
        ));
    }

    #[test]
    fn bind_group_layout_storage_entries() {
        let read_only = BindGroupLayout::read_only_storage(0, all_stages());
        assert!(matches!(
            read_only.ty,
            wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                ..
            }
        ));

        let read_write = BindGroupLayout::storage_buffer(0, all_stages());
        assert!(matches!(
            read_write.ty,
            wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                ..
            }
        ));
    }

    #[test]
    fn bind_group_layout_texture_entries() {
        let tex = BindGroupLayout::texture_2d(0, all_stages(), true);
        assert!(matches!(
            tex.ty,
            wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            }
        ));

        let cube = BindGroupLayout::texture_cube(8, all_stages(), true);
        assert!(matches!(
            cube.ty,
            wgpu::BindingType::Texture {
                view_dimension: wgpu::TextureViewDimension::Cube,
                ..
            }
        ));

        let depth = BindGroupLayout::texture_depth_2d_array(10, all_stages());
        assert!(matches!(
            depth.ty,
            wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            }
        ));

        let sampler = BindGroupLayout::filtering_sampler(1, all_stages());
        assert!(matches!(
            sampler.ty,
            wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)
        ));
    }

    #[test]
    fn bind_group_layout_sorts_entries_by_binding() {
        let layout = BindGroupLayout::new(
            0,
            "sorted",
            vec![
                BindGroupLayout::uniform_buffer(2, all_stages(), None),
                BindGroupLayout::uniform_buffer(0, all_stages(), None),
                BindGroupLayout::uniform_buffer(1, all_stages(), None),
            ],
        );
        assert_eq!(layout.binding_indices().collect::<Vec<_>>(), vec![0, 1, 2]);
    }

    #[test]
    fn bind_group_layout_accessors() {
        let layout = BindGroupLayout::new(
            0,
            "accessors",
            vec![BindGroupLayout::uniform_buffer(0, all_stages(), None)],
        );
        assert_eq!(layout.len(), 1);
        assert!(!layout.is_empty());
        assert!(layout.get(0).is_some());
        assert!(layout.get(1).is_none());
        assert_eq!(layout.binding_indices().next(), Some(0));

        let empty = BindGroupLayout::empty(0, "empty");
        assert!(empty.is_empty());
        assert_eq!(empty.len(), 0);
    }

    // ------------------------------------------------------------------
    // BindGroupLayout — validation
    // ------------------------------------------------------------------

    #[test]
    fn bind_group_layout_validate_accepts_dense_layout() {
        let layout = BindGroupLayout::new(
            0,
            "valid",
            vec![
                BindGroupLayout::uniform_buffer(0, all_stages(), None),
                BindGroupLayout::uniform_buffer(1, all_stages(), None),
            ],
        );
        assert!(layout.validate().is_ok());
    }

    #[test]
    fn bind_group_layout_validate_rejects_non_dense_bindings() {
        let layout = BindGroupLayout::new(
            0,
            "non-dense",
            vec![
                BindGroupLayout::uniform_buffer(0, all_stages(), None),
                BindGroupLayout::uniform_buffer(2, all_stages(), None),
            ],
        );
        let error = layout.validate().expect_err("must reject");
        assert!(matches!(
            error,
            BindGroupError::NonDenseBindings {
                ref expected,
                ref found,
                ..
            } if *expected == 1 && *found == 2
        ));
    }

    #[test]
    fn bind_group_layout_validate_rejects_duplicate_bindings() {
        let layout = BindGroupLayout::new(
            0,
            "duplicate",
            vec![
                BindGroupLayout::uniform_buffer(0, all_stages(), None),
                BindGroupLayout::uniform_buffer(0, all_stages(), None),
            ],
        );
        assert!(matches!(
            layout.validate(),
            Err(BindGroupError::NonDenseBindings { .. })
        ));
    }

    #[test]
    fn bind_group_layout_validate_rejects_empty_visibility() {
        let layout = BindGroupLayout::new(
            0,
            "no-visibility",
            vec![BindGroupLayout::uniform_buffer(
                0,
                ShaderStages::empty(),
                None,
            )],
        );
        assert!(matches!(
            layout.validate(),
            Err(BindGroupError::EmptyVisibility { .. })
        ));
    }

    // ------------------------------------------------------------------
    // BindGroupLayout — hashing / display
    // ------------------------------------------------------------------

    #[test]
    fn bind_group_layout_hash_is_deterministic() {
        let a = BindGroupLayout::new(
            0,
            "hash",
            vec![BindGroupLayout::uniform_buffer(0, all_stages(), None)],
        );
        let b = BindGroupLayout::new(
            0,
            "hash",
            vec![BindGroupLayout::uniform_buffer(0, all_stages(), None)],
        );
        assert_eq!(a.hash(), b.hash());
        assert_eq!(a.canonical_string(), b.canonical_string());
        assert_eq!(a.to_string(), a.canonical_string());
    }

    #[test]
    fn bind_group_layout_hash_distinguishes_layouts() {
        let a = BindGroupLayout::new(
            0,
            "hash",
            vec![BindGroupLayout::uniform_buffer(0, all_stages(), None)],
        );
        let b = BindGroupLayout::new(
            0,
            "hash",
            vec![BindGroupLayout::uniform_buffer(1, all_stages(), None)],
        );
        let c = BindGroupLayout::new(
            1,
            "hash",
            vec![BindGroupLayout::uniform_buffer(0, all_stages(), None)],
        );
        assert_ne!(a.hash(), b.hash());
        assert_ne!(a.hash(), c.hash());
    }

    #[test]
    fn bind_group_layout_canonical_string_is_stable() {
        let layout = BindGroupLayout::new(
            0,
            "canonical",
            vec![BindGroupLayout::uniform_buffer(0, all_stages(), None)],
        );
        let canonical = layout.canonical_string();
        assert!(canonical.starts_with("group(0) \"canonical\" {"));
        assert!(canonical.contains("binding(0)"));
        assert!(canonical.contains("visibility=VERTEX | FRAGMENT | COMPUTE"));
        assert!(canonical.contains("ty=buffer(Uniform"));
        assert!(canonical.ends_with(" }"));
    }

    // ------------------------------------------------------------------
    // BindGroupLayouts — the frozen §9.4 layout
    // ------------------------------------------------------------------

    #[test]
    fn bind_group_layout_uniforms() {
        let layouts = BindGroupLayouts::new();
        let uniforms = &layouts.uniforms;

        assert_eq!(uniforms.group, BindGroupLayouts::GROUP_UNIFORMS);
        assert_eq!(uniforms.len(), 6);
        assert_eq!(
            uniforms.binding_indices().collect::<Vec<_>>(),
            vec![0, 1, 2, 3, 4, 5]
        );

        for entry in &uniforms.entries {
            assert!(matches!(
                entry.ty,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    ..
                }
            ));
            assert_eq!(entry.visibility, all_stages());
        }

        // §9.4 freezes the three known uniform structs; the sizes are the
        // WGSL-aligned values (224 / 224 / 64).
        let min = |binding: u32| -> Option<wgpu::BufferSize> {
            match uniforms.get(binding).unwrap().ty {
                wgpu::BindingType::Buffer {
                    min_binding_size, ..
                } => min_binding_size,
                _ => None,
            }
        };
        assert_eq!(min(BINDING_CAMERA), wgpu::BufferSize::new(224));
        assert_eq!(min(BINDING_OBJECT), wgpu::BufferSize::new(224));
        assert_eq!(min(BINDING_MATERIAL), wgpu::BufferSize::new(64));
        assert_eq!(min(BINDING_LIGHTS), None);
        assert_eq!(min(BINDING_FOG), None);
        assert_eq!(min(BINDING_SHADOW), None);
    }

    #[test]
    fn bind_group_layout_textures() {
        let layouts = BindGroupLayouts::new();
        let textures = &layouts.textures;

        assert_eq!(textures.group, BindGroupLayouts::GROUP_TEXTURES);
        assert_eq!(textures.len(), 11);
        assert_eq!(
            textures.binding_indices().collect::<Vec<_>>(),
            vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        );

        let ty = |binding: u32| textures.get(binding).unwrap().ty;

        // 2D float textures: base_color, normal, roughness, metalness, ao, emissive.
        for binding in [
            BINDING_BASE_COLOR,
            BINDING_NORMAL_MAP,
            BINDING_ROUGHNESS_MAP,
            BINDING_METALNESS_MAP,
            BINDING_AO_MAP,
            BINDING_EMISSIVE_MAP,
        ] {
            assert!(
                matches!(
                    ty(binding),
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    }
                ),
                "binding {binding}"
            );
        }

        // Cube env map.
        assert!(matches!(
            ty(BINDING_ENV_MAP),
            wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { .. },
                view_dimension: wgpu::TextureViewDimension::Cube,
                ..
            }
        ));

        // Depth 2D array shadow map.
        assert!(matches!(
            ty(BINDING_SHADOW_MAP),
            wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: wgpu::TextureViewDimension::D2Array,
                ..
            }
        ));

        // Samplers: base_color, normal, env.
        for binding in [
            BINDING_BASE_COLOR_SAMPLER,
            BINDING_NORMAL_SAMPLER,
            BINDING_ENV_SAMPLER,
        ] {
            assert!(
                matches!(
                    ty(binding),
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)
                ),
                "binding {binding}"
            );
        }

        for entry in &textures.entries {
            assert_eq!(entry.visibility, all_stages());
        }
    }

    #[test]
    fn bind_group_layout_storage() {
        let layouts = BindGroupLayouts::new();
        let storage = &layouts.storage;

        assert_eq!(storage.group, BindGroupLayouts::GROUP_STORAGE);
        assert_eq!(storage.len(), 5);
        assert_eq!(
            storage.binding_indices().collect::<Vec<_>>(),
            vec![0, 1, 2, 3, 4]
        );

        for entry in &storage.entries {
            assert!(matches!(
                entry.ty,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                }
            ));
            assert_eq!(entry.visibility, all_stages());
            assert_eq!(entry.count, None);
        }
    }

    #[test]
    fn bind_group_layouts_default() {
        let default = BindGroupLayouts::default();
        let new = BindGroupLayouts::new();
        assert_eq!(default, new);
        assert_eq!(default.uniforms.group, 0);
        assert_eq!(default.textures.group, 1);
        assert_eq!(default.storage.group, 2);
        assert_eq!(BindGroupLayouts::GROUP_COUNT, 3);
        assert_eq!(default.as_array().len(), 3);
        assert_eq!(default.iter().count(), 3);
        assert_eq!(default.get(0), Some(&default.uniforms));
        assert_eq!(default.get(1), Some(&default.textures));
        assert_eq!(default.get(2), Some(&default.storage));
        assert_eq!(default.get(3), None);
    }

    #[test]
    fn bind_group_layouts_validate() {
        let layouts = BindGroupLayouts::new();
        assert!(layouts.validate().is_ok());
        assert!(BindGroupLayouts::default().validate().is_ok());
    }

    #[test]
    fn bind_group_layouts_validate_rejects_wrong_group() {
        let mut layouts = BindGroupLayouts::new();
        layouts.uniforms.group = 7;
        assert!(matches!(
            layouts.validate(),
            Err(BindGroupError::Invalid { .. })
        ));
    }

    #[test]
    fn bind_group_layouts_hash_is_deterministic() {
        let a = BindGroupLayouts::new();
        let b = BindGroupLayouts::new();
        assert_eq!(a.hash(), b.hash());
        assert_ne!(a.hash(), 0);
    }

    // ------------------------------------------------------------------
    // BindGroupEntries
    // ------------------------------------------------------------------

    #[test]
    fn bind_group_entries_construct() {
        let entries = BindGroupEntries::new("material", 1);
        assert_eq!(entries.name, "material");
        assert_eq!(entries.group, 1);
        assert!(entries.is_empty());
        assert_eq!(entries.len(), 0);
        assert!(entries.get(0).is_none());
        assert!(entries.to_wgpu_entries().is_empty());

        let from_layout = BindGroupEntries::from_layout(&BindGroupLayouts::new().uniforms);
        assert_eq!(from_layout.name, "three-rs/uniforms");
        assert_eq!(from_layout.group, 0);
    }

    #[test]
    fn bind_group_entries_default() {
        let entries = BindGroupEntries::default();
        assert_eq!(entries.name, "");
        assert_eq!(entries.group, 0);
        assert!(entries.is_empty());
    }

    // ------------------------------------------------------------------
    // Uniform structs
    // ------------------------------------------------------------------

    #[test]
    fn uniform_struct_sizes_match_wgsl() {
        // WGSL rounds struct sizes up to the struct alignment (16).
        assert_eq!(size_of::<CameraUniform>(), 224);
        assert_eq!(size_of::<ObjectUniform>(), 224);
        assert_eq!(size_of::<MaterialUniform>(), 64);
        assert_eq!(CameraUniform::SIZE, 224);
        assert_eq!(ObjectUniform::SIZE, 224);
        assert_eq!(MaterialUniform::SIZE, 64);
    }

    #[test]
    fn uniform_struct_sizes_match_naga_layout() {
        // Parse the §9.4 WGSL structs with naga and check the computed sizes.
        // This proves the Rust mirrors agree with the GPU layout engine.
        let source = r"
struct CameraUniform {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    position: vec4<f32>,
    near_far: vec2<f32>,
    _pad: vec2<f32>,
}
struct ObjectUniform {
    model: mat4x4<f32>,
    model_view: mat4x4<f32>,
    normal: mat4x4<f32>,
    color: vec4<f32>,
    morph_influences: vec4<f32>,
}
struct MaterialUniform {
    color: vec4<f32>,
    emissive: vec4<f32>,
    roughness_metalness: vec2<f32>,
    opacity_alpha_test: vec2<f32>,
    shading: vec4<f32>,
}
";
        let module = naga::front::wgsl::parse_str(source).expect("parse §9.4 structs");
        let mut layouter = naga::proc::Layouter::default();
        layouter
            .update(module.to_ctx())
            .expect("lay out §9.4 structs");

        let layouts: Vec<(String, u32, bool)> = module
            .types
            .iter()
            .filter_map(|(handle, ty)| {
                ty.name.as_ref().map(|name| {
                    let layout = layouter[handle];
                    (
                        name.clone(),
                        layout.size,
                        layout.alignment == naga::proc::Alignment::SIXTEEN,
                    )
                })
            })
            .collect();

        // Naga rounds the struct size up to the struct alignment (16), so the
        // real GPU sizes are 224 / 224 / 64 — not the contract's raw sums
        // (224 / 216 / 56). The Rust mirrors match naga.
        assert_eq!(
            layouts,
            vec![
                ("CameraUniform".to_owned(), 224, true),
                ("ObjectUniform".to_owned(), 224, true),
                ("MaterialUniform".to_owned(), 64, true),
            ]
        );
    }

    #[test]
    fn uniform_struct_alignments_match_wgsl() {
        // mat4x4<f32> has alignment 16 in WGSL; the Rust mirrors use
        // `#[repr(C, align(16))]` to match.
        assert_eq!(align_of::<CameraUniform>(), 16);
        assert_eq!(align_of::<ObjectUniform>(), 16);
        assert_eq!(align_of::<MaterialUniform>(), 16);
    }

    #[test]
    fn uniform_struct_field_offsets_match_std140() {
        // CameraUniform: view_proj@0, view@64, proj@128, position@192, near_far@208, pad@216.
        assert_eq!(bytemuck::offset_of!(CameraUniform, view_proj), 0);
        assert_eq!(bytemuck::offset_of!(CameraUniform, view), 64);
        assert_eq!(bytemuck::offset_of!(CameraUniform, proj), 128);
        assert_eq!(bytemuck::offset_of!(CameraUniform, position), 192);
        assert_eq!(bytemuck::offset_of!(CameraUniform, near_far), 208);
        assert_eq!(bytemuck::offset_of!(CameraUniform, pad), 216);

        // ObjectUniform: model@0, model_view@64, normal@128, color@192, morph_influences@208.
        assert_eq!(bytemuck::offset_of!(ObjectUniform, model), 0);
        assert_eq!(bytemuck::offset_of!(ObjectUniform, model_view), 64);
        assert_eq!(bytemuck::offset_of!(ObjectUniform, normal), 128);
        assert_eq!(bytemuck::offset_of!(ObjectUniform, color), 192);
        assert_eq!(bytemuck::offset_of!(ObjectUniform, morph_influences), 208);

        // MaterialUniform: color@0, emissive@16, roughness_metalness@32, opacity_alpha_test@40, shading@48.
        assert_eq!(bytemuck::offset_of!(MaterialUniform, color), 0);
        assert_eq!(bytemuck::offset_of!(MaterialUniform, emissive), 16);
        assert_eq!(
            bytemuck::offset_of!(MaterialUniform, roughness_metalness),
            32
        );
        assert_eq!(
            bytemuck::offset_of!(MaterialUniform, opacity_alpha_test),
            40
        );
        assert_eq!(bytemuck::offset_of!(MaterialUniform, shading), 48);
    }

    #[test]
    fn uniform_structs_are_pod_and_zeroable() {
        fn assert_pod<T: bytemuck::Pod + Zeroable + Copy>() {}
        assert_pod::<CameraUniform>();
        assert_pod::<ObjectUniform>();
        assert_pod::<MaterialUniform>();

        let camera = CameraUniform::zeroed();
        let bytes = bytemuck::bytes_of(&camera);
        assert_eq!(bytes.len(), 224);
        assert!(bytes.iter().all(|byte| *byte == 0));

        let object = ObjectUniform::zeroed();
        assert_eq!(bytemuck::bytes_of(&object).len(), 224);

        let material = MaterialUniform::zeroed();
        assert_eq!(bytemuck::bytes_of(&material).len(), 64);
    }

    #[test]
    fn uniform_structs_default_to_identity_matrices() {
        let camera = CameraUniform::default();
        assert_eq!(camera.view_proj, Matrix4::IDENTITY);
        assert_eq!(camera.view, Matrix4::IDENTITY);
        assert_eq!(camera.proj, Matrix4::IDENTITY);
        assert_eq!(camera.position, Vector4::default());
        assert_eq!(camera.near_far, Vector2::default());
        assert_eq!(camera.pad, Vector2::default());

        let object = ObjectUniform::default();
        assert_eq!(object.model, Matrix4::IDENTITY);
        assert_eq!(object.model_view, Matrix4::IDENTITY);
        assert_eq!(object.normal, Matrix4::IDENTITY);
        assert_eq!(object.morph_influences, Vector4::default());

        let material = MaterialUniform::default();
        assert_eq!(material.color, Vector4::default());
        assert_eq!(material.emissive, Vector4::default());
        assert_eq!(material.shading, Vector4::default());
    }

    #[test]
    fn uniform_structs_roundtrip_through_bytes() {
        let camera = CameraUniform {
            near_far: Vector2::new(0.1, 2000.0),
            position: Vector4::new(1.0, 2.0, 3.0, 1.0),
            ..Default::default()
        };

        let bytes = bytemuck::bytes_of(&camera).to_vec();
        let restored: CameraUniform = bytemuck::pod_read_unaligned(&bytes);
        assert_eq!(restored.near_far, Vector2::new(0.1, 2000.0));
        assert_eq!(restored.position, Vector4::new(1.0, 2.0, 3.0, 1.0));
        assert_eq!(restored.view_proj, Matrix4::IDENTITY);
    }

    // ------------------------------------------------------------------
    // Device-dependent tests
    // ------------------------------------------------------------------

    /// Creates a headless wgpu device for the device-dependent tests.
    ///
    /// Returns `None` when no adapter is available (CI without a GPU or
    /// software rasterizer). Tests that need a device skip themselves in that
    /// case.
    fn headless_device() -> Option<Device> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            force_fallback_adapter: true,
            compatible_surface: None,
            apply_limit_buckets: false,
        }))
        .ok()?;
        let (device, _queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("three-wgpu bind group test"),
                ..Default::default()
            }))
            .ok()?;
        Some(device)
    }

    /// Creates a uniform buffer for the device-dependent tests.
    fn test_buffer(device: &Device, label: &str) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: 256,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    #[test]
    fn bind_group_layout_set_create_and_pipeline_layout() {
        let Some(device) = headless_device() else {
            eprintln!("bind_group_layout_set_create: no wgpu adapter, skipping");
            return;
        };

        let layouts = BindGroupLayouts::new();
        let set = layouts.create(&device);
        assert_eq!(set.as_slice().len(), 3);
        assert_eq!(set.iter().count(), 3);
        assert!(set.get(0).is_some());
        assert!(set.get(1).is_some());
        assert!(set.get(2).is_some());
        assert!(set.get(3).is_none());

        let pipeline_layout = set.pipeline_layout(&device, "three-rs/test");

        // A compute pipeline that uses the layout exposes the three bind group
        // layouts, proving the layout set is well-formed.
        let shader = crate::shader::ShaderCache::compile(
            &device,
            &crate::shader::ShaderSource::wgsl("@compute @workgroup_size(1) fn main() {}"),
            crate::shader::ShaderStage::Compute,
            "layout_test",
        )
        .expect("compile compute shader");
        let pipeline = device
            .create_compute_pipeline(&shader.compute_pipeline_descriptor(Some(&pipeline_layout)));
        let _ = pipeline.get_bind_group_layout(0);
        let _ = pipeline.get_bind_group_layout(1);
        let _ = pipeline.get_bind_group_layout(2);
    }

    #[test]
    fn bind_group_entries_create() {
        let Some(device) = headless_device() else {
            eprintln!("bind_group_entries_create: no wgpu adapter, skipping");
            return;
        };

        let layouts = BindGroupLayouts::new();
        let set = layouts.create(&device);

        // wgpu requires a bind group to provide *every* binding its layout
        // declares, so allocate all six uniform buffers.
        let mut entries = BindGroupEntries::new("camera", 0);
        for binding in 0..6 {
            let buffer = test_buffer(&device, "camera uniform");
            entries.push(BindGroupEntry::buffer(binding, buffer, 0, None));
        }
        assert!(entries.validate(&layouts.uniforms).is_ok());

        let bind_group = entries.create(&device, &set.layouts[0]);
        // The bind group is a valid GPU handle; dropping it is the only check
        // we can make without a render pass.
        drop(bind_group);
    }

    #[test]
    fn bind_group_entries_descriptor() {
        let Some(device) = headless_device() else {
            eprintln!("bind_group_entries_descriptor: no wgpu adapter, skipping");
            return;
        };

        let layouts = BindGroupLayouts::new();
        let set = layouts.create(&device);
        let buffer = test_buffer(&device, "object uniform");

        let entries = BindGroupEntries::new("object", 0).with_buffer(1, buffer, 0, None);
        let wgpu_entries = entries.to_wgpu_entries();
        let descriptor = entries.descriptor(&set.layouts[0], &wgpu_entries);
        assert_eq!(descriptor.label, Some("object"));
        assert_eq!(descriptor.entries.len(), 1);
        assert_eq!(descriptor.entries[0].binding, 1);
    }

    #[test]
    fn bind_group_entries_push_remove() {
        let Some(device) = headless_device() else {
            eprintln!("bind_group_entries_push_remove: no wgpu adapter, skipping");
            return;
        };

        let buffer = test_buffer(&device, "push-remove");
        let mut entries = BindGroupEntries::new("test", 0);
        entries.push(BindGroupEntry::buffer(0, buffer, 0, None));
        assert_eq!(entries.len(), 1);
        assert!(matches!(
            entries.get(0).expect("entry").resource,
            BindGroupResource::Buffer {
                offset: 0,
                size: None,
                ..
            }
        ));

        let removed = entries.remove(0).expect("remove");
        assert_eq!(removed.binding, 0);
        assert!(entries.is_empty());
        assert!(entries.remove(0).is_none());
    }

    #[test]
    fn bind_group_entries_builder() {
        let Some(device) = headless_device() else {
            eprintln!("bind_group_entries_builder: no wgpu adapter, skipping");
            return;
        };

        let buffer = test_buffer(&device, "builder");
        let entries = BindGroupEntries::new("builder", 0)
            .with_buffer(0, buffer.clone(), 0, None)
            .with_buffer(1, buffer, 256, wgpu::BufferSize::new(64));
        assert_eq!(entries.len(), 2);
        assert_eq!(entries.name, "builder");
        assert_eq!(entries.group, 0);
    }

    #[test]
    fn bind_group_entries_validate_resource_kinds() {
        let Some(device) = headless_device() else {
            eprintln!("bind_group_entries_validate_resource_kinds: no wgpu adapter, skipping");
            return;
        };

        let layouts = BindGroupLayouts::new();
        let buffer = test_buffer(&device, "validate");

        // A buffer resource at a buffer binding is valid.
        let entries = BindGroupEntries::new("valid", 0).with_buffer(0, buffer.clone(), 0, None);
        assert!(entries.validate(&layouts.uniforms).is_ok());

        // A buffer resource at a texture binding is a mismatch.
        let mismatch = BindGroupEntries::new("mismatch", 1).with_buffer(0, buffer.clone(), 0, None);
        assert!(matches!(
            mismatch.validate(&layouts.textures),
            Err(BindGroupError::ResourceMismatch { .. })
        ));

        // A binding the layout does not declare is unknown.
        let unknown = BindGroupEntries::new("unknown", 0).with_buffer(99, buffer, 0, None);
        assert!(matches!(
            unknown.validate(&layouts.uniforms),
            Err(BindGroupError::UnknownBinding { .. })
        ));
    }
}
