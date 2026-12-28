//! Pipeline cache — Rust port of Three.js r188's render-pipeline management.
//!
//! Upstream references (1:1 behavioral parity):
//!
//! * `src/renderers/common/Pipelines.js` — the pipeline cache: keyed by
//!   `stageVertex.id,stageFragment.id,backend.getRenderCacheKey(renderObject)`,
//!   with a per-stage program cache and refcounted release.
//! * `src/renderers/common/Pipeline.js` — the `cacheKey` + `usedTimes` base.
//! * `src/renderers/webgpu/WebGPUBackend.js::getRenderCacheKey` — the render
//!   pipeline cache-key composition (material state, formats, topology,
//!   vertex buffer layout, ...).
//! * `src/renderers/webgpu/utils/WebGPUAttributeUtils.js::getVertexBufferLayout`
//!   and `getVertexBufferLayoutCacheKey` — the vertex buffer layout and its
//!   deterministic cache key.
//! * `src/nodes/core/NodeUtils.js::hashString` — the `cyrb53` string hash,
//!   ported verbatim (including its `hashArray` sibling).
//!
//! ## Design
//!
//! [`PipelineCache`] owns four maps:
//!
//! * `pipelines: HashMap<PipelineKey, wgpu::RenderPipeline>` — the frozen
//!   contract map. A `wgpu::RenderPipeline` is immutable once created, so a
//!   cache hit can never be *stale* as long as [`PipelineKey`] captures every
//!   descriptor field that affects the compiled pipeline. The key therefore
//!   contains the material hash (which stands in for upstream's programmable
//!   stage ids), the full vertex layout, the color/depth formats, the MSAA
//!   sample count, the primitive topology, the cull mode and the blend state.
//! * `layouts: HashMap<LayoutKey, wgpu::PipelineLayout>` — shared pipeline
//!   layouts, keyed structurally by their ordered bind-group layouts.
//! * `programs: HashMap<u64, Program>` — shader stages registered per material
//!   hash. Upstream keys the cache by the two stage ids; here the material
//!   hash plays that role (it is derived from the shader source, so equal
//!   hashes imply equal stages).
//! * `memo: Vec<Option<(PipelineKey, wgpu::RenderPipeline)>>` — a 16-slot
//!   direct-mapped last-hit memo. A renderer draws many objects with the same
//!   pipeline in a row; the memo short-circuits both the key hash and the
//!   hash-table probe for those hits.
//!
//! ## v0.2.0 optimizations
//!
//! * **Direct-mapped memo.** [`PipelineCache::get_or_create`] checks a
//!   16-slot memo keyed by [`PipelineKey::fnv_hash`] before touching the
//!   `HashMap`. A memo hit is a single key comparison (no hashing, no probe).
//! * **Allocation-free key hashing.** [`PipelineKey::fnv_hash`] hashes the
//!   key with FNV-1a without building the `hash_key()` string; the latter
//!   remains available for labels and cross-process identification.
//! * **Pre-sizing.** [`PipelineCache::with_capacity`] /
//!   [`PipelineCache::reserve`] let the renderer size the maps up front.
//! * **Allocation-free layout comparison.** [`LayoutKey::bind_group_eq`]
//!   compares a [`LayoutKey::BindGroup`] against an entry slice without
//!   allocating a temporary `Vec` (used by [`crate::bind_group_cache`]).
//!
//! ## Determinism
//!
//! Every hash is computed with [`cyrb53`] (the exact upstream `hashString`
//! algorithm) or with a fixed FNV-1a pass over `Hash` impls; no `HashMap`
//! iteration order is observable through the public API, and no randomness,
//! addresses or process ids enter a key. `wgpu` handle identity (used inside
//! [`LayoutKey::Pipeline`] and `BindGroupKey`) is a process-local atomic
//! counter, which is all a cache key needs.
//!
//! ## Refcounting deviation
//!
//! Upstream refcounts pipelines/programs with `usedTimes` and destroys them
//! at zero. `wgpu` handles are `Arc`-backed, so dropping the cache entry
//! releases the underlying GPU object; explicit refcounting is unnecessary.
//! The frozen contract also fixes the map value type to `wgpu::RenderPipeline`,
//! so no entry struct is possible.

use std::fmt::Write as _;
use std::hash::{Hash, Hasher};

use hashbrown::HashMap;
use wgpu::{
    BindGroupLayout, BindGroupLayoutEntry, BlendState, BufferAddress, ColorTargetState,
    ColorWrites, CompareFunction, DepthBiasState, DepthStencilState, Face, FragmentState,
    MultisampleState, PipelineCompilationOptions, PipelineLayout, PipelineLayoutDescriptor,
    PrimitiveState, PrimitiveTopology, RenderPipeline, RenderPipelineDescriptor, ShaderModule,
    StencilState, TextureFormat, VertexBufferLayout as WgpuVertexBufferLayout, VertexStepMode,
};

use crate::device::RendererError;

// `RendererError` is the crate-level error type (CONTRACTS.md §13). Its
// canonical definition lives in [`crate::device`] (the first five variants are
// the frozen §13 shape; the rest are renderer-specific extensions). This
// module re-uses it rather than defining a duplicate, so every cache error
// surfaces through the same enum the rest of `three-wgpu` matches on.

// ---------------------------------------------------------------------------
// cyrb53 — verbatim port of `src/nodes/core/NodeUtils.js`
// ---------------------------------------------------------------------------

/// The final mixing step shared by [`cyrb53`] and [`hash_array`].
///
/// Uses `as u64` casts because `u64::from(u32)` is not yet a const fn
/// (rust-lang/rust#143874); `clippy::cast_lossless` is allowed workspace-wide.
const fn cyrb53_finalize(h1: u32, h2: u32) -> u64 {
    let h1 = (h1 ^ (h1 >> 16)).wrapping_mul(2_246_822_507);
    let h1 = h1 ^ (h2 ^ (h2 >> 13)).wrapping_mul(3_266_489_909);
    let h2 = (h2 ^ (h2 >> 16)).wrapping_mul(2_246_822_507);
    let h2 = h2 ^ (h1 ^ (h1 >> 13)).wrapping_mul(3_266_489_909);
    4_294_967_296_u64 * (h2 & 0x1f_ffff) as u64 + h1 as u64
}

/// cyrb53 (c) 2018 bryc (github.com/bryc). License: public domain.
///
/// A fast 53-bit string hash with decent collision resistance, largely
/// inspired by MurmurHash2/3. This is a **bit-exact port** of Three.js
/// `NodeUtils.js::hashString`: JS `charCodeAt` iterates UTF-16 code units, so
/// we iterate [`str::encode_utf16`] to match surrogate-pair behavior exactly.
///
/// ```ignore
/// // JS:  cyrb53("abc") === 5059922895146125
/// assert_eq!(cyrb53("abc", 0), 5_059_922_895_146_125);
/// ```
#[must_use]
pub fn cyrb53(value: &str, seed: u32) -> u64 {
    let mut h1: u32 = 0xdead_beef ^ seed;
    let mut h2: u32 = 0x41c6_ce57 ^ seed;
    for unit in value.encode_utf16() {
        let ch = u32::from(unit);
        h1 = (h1 ^ ch).wrapping_mul(2_654_435_761);
        h2 = (h2 ^ ch).wrapping_mul(1_597_334_677);
    }
    cyrb53_finalize(h1, h2)
}

/// Port of `NodeUtils.js::hashString` — `cyrb53` with the default seed `0`.
///
/// **Canonical home:** [`crate::shader::hash_string`] (which carries the
/// golden-value doctest). Re-exported here so both glob re-exports resolve to
/// the *same* item (no `ambiguous_glob_reexports`).
pub use crate::shader::hash_string;

/// Port of `NodeUtils.js::hashArray` — `cyrb53` over an array of `u32`
/// values (JS `Math.imul` truncates each element to int32, which matches the
/// `u32` bit pattern).
#[must_use]
pub fn hash_array(values: &[u32]) -> u64 {
    let mut h1: u32 = 0xdead_beef;
    let mut h2: u32 = 0x41c6_ce57;
    for &val in values {
        h1 = (h1 ^ val).wrapping_mul(2_654_435_761);
        h2 = (h2 ^ val).wrapping_mul(1_597_334_677);
    }
    cyrb53_finalize(h1, h2)
}

// ---------------------------------------------------------------------------
// FNV-1a — deterministic hashing of `wgpu` handle graphs
// ---------------------------------------------------------------------------

/// A minimal FNV-1a 64-bit hasher (offset basis `0xcbf29ce484222325`, prime
/// `0x100000001b3`). Used to hash `wgpu` handle graphs deterministically
/// without depending on `std`'s `SipHasher` keys.
#[derive(Default)]
pub(crate) struct FnvHasher {
    state: u64,
}

impl FnvHasher {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            state: Self::OFFSET_BASIS,
        }
    }

    #[must_use]
    pub(crate) const fn finish(self) -> u64 {
        self.state
    }
}

impl Hasher for FnvHasher {
    fn finish(&self) -> u64 {
        self.state
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.state ^= u64::from(byte);
            self.state = self.state.wrapping_mul(Self::PRIME);
        }
    }
}

/// FNV-1a hash of any [`Hash`] value. Deterministic for a given `Hash` impl
/// and target endianness.
pub(crate) fn fnv1a<T: Hash + ?Sized>(value: &T) -> u64 {
    let mut hasher = FnvHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

// ---------------------------------------------------------------------------
// Vertex layout — port of `WebGPUAttributeUtils.getVertexBufferLayout`
// ---------------------------------------------------------------------------

/// A single vertex buffer binding: the stride, the step mode and the
/// attributes inside the buffer.
///
/// This mirrors the `{ arrayStride, stepMode, attributes }` objects produced
/// by `WebGPUAttributeUtils.getVertexBufferLayout()`. Attributes use
/// [`wgpu::VertexAttribute`] directly so conversion to
/// [`wgpu::VertexBufferLayout`] is a zero-copy borrow.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct VertexBufferLayout {
    /// Byte stride between consecutive vertices (or instances).
    pub array_stride: BufferAddress,
    /// Whether the buffer is indexed per vertex or per instance.
    pub step_mode: VertexStepMode,
    /// The attributes stored in this buffer, in `@location` order.
    pub attributes: Vec<wgpu::VertexAttribute>,
}

impl VertexBufferLayout {
    /// Creates an empty layout with the given stride and step mode.
    #[must_use]
    pub const fn new(array_stride: BufferAddress, step_mode: VertexStepMode) -> Self {
        Self {
            array_stride,
            step_mode,
            attributes: Vec::new(),
        }
    }

    /// Appends an attribute (builder style).
    #[must_use]
    pub fn with_attribute(mut self, attribute: wgpu::VertexAttribute) -> Self {
        self.attributes.push(attribute);
        self
    }

    /// Appends an attribute in place.
    pub fn push_attribute(&mut self, attribute: wgpu::VertexAttribute) {
        self.attributes.push(attribute);
    }

    /// The WebGPU enum string for [`VertexStepMode`] (`"vertex"` / `"instance"`),
    /// matching the `GPUInputStepMode` stringification used by upstream's
    /// cache key.
    #[must_use]
    pub fn step_mode_name(&self) -> &'static str {
        match self.step_mode {
            VertexStepMode::Vertex => "vertex",
            VertexStepMode::Instance => "instance",
        }
    }

    /// Converts to a borrowed [`wgpu::VertexBufferLayout`].
    #[must_use]
    pub fn to_wgpu(&self) -> WgpuVertexBufferLayout<'_> {
        WgpuVertexBufferLayout {
            array_stride: self.array_stride,
            step_mode: self.step_mode,
            attributes: &self.attributes,
        }
    }
}

/// The complete vertex input state of a pipeline: an ordered list of vertex
/// buffer layouts (one per GPU buffer, interleaved or not).
///
/// This is the value stored in [`PipelineKey::vertex_layout`] and, per
/// CONTRACTS.md §9.3, in `three-tsl`'s `Shader`. It is the Rust port of the
/// array returned by `WebGPUAttributeUtils.getVertexBufferLayout()`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct VertexLayout {
    /// The vertex buffers, in bind order.
    pub buffers: Vec<VertexBufferLayout>,
}

impl VertexLayout {
    /// Creates an empty vertex layout (no vertex buffers).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            buffers: Vec::new(),
        }
    }

    /// Creates an empty vertex layout with pre-allocated buffer storage.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            buffers: Vec::with_capacity(capacity),
        }
    }

    /// Appends a vertex buffer (builder style).
    #[must_use]
    pub fn with_buffer(mut self, buffer: VertexBufferLayout) -> Self {
        self.buffers.push(buffer);
        self
    }

    /// Appends a vertex buffer in place.
    pub fn push_buffer(&mut self, buffer: VertexBufferLayout) {
        self.buffers.push(buffer);
    }

    /// The number of vertex buffers.
    #[must_use]
    pub fn len(&self) -> usize {
        self.buffers.len()
    }

    /// `true` when there are no vertex buffers.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.buffers.is_empty()
    }

    /// The total number of vertex attributes across all buffers.
    #[must_use]
    pub fn attribute_count(&self) -> usize {
        self.buffers.iter().map(|b| b.attributes.len()).sum()
    }

    /// The upstream-shaped cache-key string:
    /// `"{arrayStride},{stepMode},"` per buffer followed by
    /// `"{shaderLocation},{offset},{format},"` per attribute.
    ///
    /// This is the exact field order of
    /// `WebGPUAttributeUtils.getVertexBufferLayoutCacheKey()`. The step mode
    /// uses the WebGPU enum strings; the format uses Rust's `Debug` name
    /// (upstream uses the `GPUVertexFormat` strings — the engine-internal key
    /// only needs to be deterministic).
    #[must_use]
    pub fn cache_key_string(&self) -> String {
        let mut key = String::new();
        for buffer in &self.buffers {
            let stride = buffer.array_stride;
            let step = buffer.step_mode_name();
            let _ = write!(key, "{stride},{step},");
            for attribute in &buffer.attributes {
                let location = attribute.shader_location;
                let offset = attribute.offset;
                let format = &attribute.format;
                let _ = write!(key, "{location},{offset},{format:?},");
            }
        }
        key
    }

    /// A deterministic, portable 53-bit hash of [`Self::cache_key_string`],
    /// computed with [`hash_string`] (upstream `hashString`).
    #[must_use]
    pub fn hash_key(&self) -> u64 {
        hash_string(&self.cache_key_string())
    }

    /// Converts to borrowed [`wgpu::VertexBufferLayout`] slices.
    #[must_use]
    pub fn to_wgpu(&self) -> Vec<WgpuVertexBufferLayout<'_>> {
        self.buffers
            .iter()
            .map(VertexBufferLayout::to_wgpu)
            .collect()
    }

    /// Converts to the `Option`-wrapped layout slice expected by
    /// [`wgpu::VertexState::buffers`] (wgpu 31 makes every buffer optional).
    #[must_use]
    pub fn to_wgpu_options(&self) -> Vec<Option<WgpuVertexBufferLayout<'_>>> {
        self.to_wgpu().into_iter().map(Some).collect()
    }

    /// Builds a [`VertexLayout`] from borrowed [`wgpu::VertexBufferLayout`]s.
    #[must_use]
    pub fn from_wgpu(buffers: &[WgpuVertexBufferLayout<'_>]) -> Self {
        Self {
            buffers: buffers
                .iter()
                .map(|buffer| VertexBufferLayout {
                    array_stride: buffer.array_stride,
                    step_mode: buffer.step_mode,
                    attributes: buffer.attributes.to_vec(),
                })
                .collect(),
        }
    }
}

// ---------------------------------------------------------------------------
// LayoutKey — shared key for the pipeline-layout and bind-group-layout caches
// ---------------------------------------------------------------------------

/// Key for the shared layout caches: [`PipelineCache::layouts`] (pipeline
/// layouts) and `BindGroupCache::layouts` (bind group layouts).
///
/// The two caches share one key type (CONTRACTS.md §10.2/§10.3) but store
/// different `wgpu` objects, so the key is tagged:
///
/// * [`LayoutKey::BindGroup`] — the structural entry list of a
///   [`wgpu::BindGroupLayout`]. Structurally equal entries map to one shared
///   layout handle.
/// * [`LayoutKey::Pipeline`] — the ordered bind-group layout handles plus the
///   `var<immediate>` size of a [`wgpu::PipelineLayout`]. Handles are used
///   (not structural entries) because wgpu requires the exact layout handles
///   for bind-group compatibility.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum LayoutKey {
    /// A bind group layout, identified by its structural entries.
    BindGroup(Vec<BindGroupLayoutEntry>),
    /// A pipeline layout, identified by its ordered bind group layouts and
    /// immediate-data size.
    Pipeline {
        /// The bind group layouts, in bind-group index order.
        bind_group_layouts: Vec<BindGroupLayout>,
        /// The `var<immediate>` byte size (`PipelineLayoutDescriptor::immediate_size`).
        immediate_size: u32,
    },
}

impl LayoutKey {
    /// A bind-group-layout key from structural entries.
    #[must_use]
    pub fn bind_group(entries: Vec<BindGroupLayoutEntry>) -> Self {
        Self::BindGroup(entries)
    }

    /// A pipeline-layout key from ordered bind group layouts.
    #[must_use]
    pub fn pipeline(bind_group_layouts: Vec<BindGroupLayout>, immediate_size: u32) -> Self {
        Self::Pipeline {
            bind_group_layouts,
            immediate_size,
        }
    }

    /// A deterministic FNV-1a hash of the key structure.
    #[must_use]
    pub fn hash_key(&self) -> u64 {
        fnv1a(self)
    }

    /// `true` when `self` is [`LayoutKey::BindGroup`] and its entry list
    /// equals `entries`.
    ///
    /// This is the allocation-free verification step of the bind-group
    /// layout cache: it lets
    /// [`crate::bind_group_cache::BindGroupCache::get_or_create_layout`]
    /// confirm a hash-index hit without building a temporary
    /// `Vec<BindGroupLayoutEntry>`.
    #[must_use]
    pub fn bind_group_eq(&self, entries: &[BindGroupLayoutEntry]) -> bool {
        match self {
            Self::BindGroup(key) => key.as_slice() == entries,
            Self::Pipeline { .. } => false,
        }
    }
}

// ---------------------------------------------------------------------------
// PipelineKey — the frozen CONTRACTS.md §10.2 key
// ---------------------------------------------------------------------------

/// The render-pipeline cache key (CONTRACTS.md §10.2).
///
/// Every field that influences the compiled `wgpu::RenderPipeline` is part of
/// the key, so a cache hit can never return a stale pipeline:
///
/// * `material_hash` — stands in for upstream's `stageVertex.id,stageFragment.id`
///   pair; derived from the shader source by the renderer.
/// * `vertex_layout` — the full vertex input state.
/// * `target_format` / `depth_format` — color and depth/stencil attachments.
///   Depth testing is enabled iff `depth_format.is_depth_stencil_format()`;
///   any non-depth format means "no depth attachment" (wgpu 31 removed the
///   old `TextureFormat::Undefined` sentinel). `target_format` is used when
///   the program has a fragment stage and ignored otherwise.
/// * `msaa_samples` — the multisample count.
/// * `primitive_topology`, `cull_mode`, `blend` — rasterization state.
#[derive(Hash, Eq, PartialEq, Clone, Debug)]
pub struct PipelineKey {
    /// Hash of the material's shader source (upstream stage ids).
    pub material_hash: u64,
    /// The vertex input state.
    pub vertex_layout: VertexLayout,
    /// The color target format.
    pub target_format: TextureFormat,
    /// The MSAA sample count (1 = no MSAA).
    pub msaa_samples: u32,
    /// The depth/stencil format. Depth testing is enabled iff this is a
    /// depth/stencil format; any other value means "no depth attachment".
    pub depth_format: TextureFormat,
    /// The primitive topology.
    pub primitive_topology: PrimitiveTopology,
    /// The face cull mode, or `None` for no culling.
    pub cull_mode: Option<Face>,
    /// The blend state, or `None` for opaque (replace) output.
    pub blend: Option<BlendState>,
}

impl PipelineKey {
    /// Creates a pipeline key from its eight components.
    #[must_use]
    pub const fn new(
        material_hash: u64,
        vertex_layout: VertexLayout,
        target_format: TextureFormat,
        msaa_samples: u32,
        depth_format: TextureFormat,
        primitive_topology: PrimitiveTopology,
        cull_mode: Option<Face>,
        blend: Option<BlendState>,
    ) -> Self {
        Self {
            material_hash,
            vertex_layout,
            target_format,
            msaa_samples,
            depth_format,
            primitive_topology,
            cull_mode,
            blend,
        }
    }

    /// A deterministic, portable 53-bit hash of the key, computed with
    /// [`hash_string`] over a canonical comma-separated string. Useful for
    /// logging, metrics and cross-process pipeline identification.
    #[must_use]
    pub fn hash_key(&self) -> u64 {
        let material_hash = self.material_hash;
        let vertex_hash = self.vertex_layout.hash_key();
        let target_format = self.target_format;
        let msaa_samples = self.msaa_samples;
        let depth_format = self.depth_format;
        let primitive_topology = self.primitive_topology;
        let cull_mode = self.cull_mode;
        let blend = self.blend;
        let key = format!(
            "{material_hash},{vertex_hash},{target_format:?},{msaa_samples},{depth_format:?},{primitive_topology:?},{cull_mode:?},{blend:?}"
        );
        hash_string(&key)
    }

    /// FNV-1a hash of the key structure. Allocation-free.
    ///
    /// Used to select the direct-mapped memo slot in
    /// [`PipelineCache::get_or_create`]; unlike [`Self::hash_key`] it does
    /// not build a `String`.
    #[must_use]
    pub fn fnv_hash(&self) -> u64 {
        fnv1a(self)
    }

    /// `true` when the key requests a depth/stencil attachment.
    ///
    /// This is the wgpu-31 replacement for the old
    /// `depth_format != TextureFormat::Undefined` test: depth testing is
    /// enabled iff [`PipelineKey::depth_format`] is a depth/stencil format.
    #[must_use]
    pub fn depth_enabled(&self) -> bool {
        self.depth_format.is_depth_stencil_format()
    }
}

impl Default for PipelineKey {
    fn default() -> Self {
        Self {
            material_hash: 0,
            vertex_layout: VertexLayout::new(),
            target_format: TextureFormat::Rgba8Unorm,
            msaa_samples: 1,
            // A non-depth format: depth testing disabled by default.
            depth_format: TextureFormat::Rgba8Unorm,
            primitive_topology: PrimitiveTopology::TriangleList,
            cull_mode: None,
            blend: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Program — the shader stages registered per material hash
// ---------------------------------------------------------------------------

/// A compiled shader stage (port of upstream `ProgrammableStage`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgrammableStage {
    /// The compiled shader module.
    pub module: ShaderModule,
    /// The entry point name, or `None` to select the stage's single entry point.
    pub entry_point: Option<String>,
}

impl ProgrammableStage {
    /// Creates a stage with an explicit entry point.
    #[must_use]
    pub fn new(module: ShaderModule, entry_point: Option<&str>) -> Self {
        Self {
            module,
            entry_point: entry_point.map(str::to_owned),
        }
    }

    /// Creates a stage that uses the conventional `"main"` entry point.
    #[must_use]
    pub fn main(module: ShaderModule) -> Self {
        Self::new(module, Some("main"))
    }
}

/// The shader stages of one material (port of upstream's per-stage program
/// cache + `RenderObjectPipeline`).
///
/// Registered with [`PipelineCache::register_program`] under the material
/// hash; [`PipelineCache::get_or_create`] then builds the
/// `wgpu::RenderPipelineDescriptor` from the key + program.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Program {
    /// The vertex stage.
    pub vertex: ProgrammableStage,
    /// The fragment stage, or `None` for a vertex-only (e.g. shadow) pipeline.
    pub fragment: Option<ProgrammableStage>,
    /// The pipeline layout to use, or `None` for wgpu's default layout
    /// (deduced from the shader modules).
    pub layout: Option<PipelineLayout>,
}

impl Program {
    /// Creates a program from its stages and optional layout.
    #[must_use]
    pub fn new(
        vertex: ProgrammableStage,
        fragment: Option<ProgrammableStage>,
        layout: Option<PipelineLayout>,
    ) -> Self {
        Self {
            vertex,
            fragment,
            layout,
        }
    }

    /// Creates a two-stage program whose stages both use the `"main"` entry
    /// point (the Three.js WGSL convention).
    #[must_use]
    pub fn render(
        vertex: ShaderModule,
        fragment: ShaderModule,
        layout: Option<PipelineLayout>,
    ) -> Self {
        Self::new(
            ProgrammableStage::main(vertex),
            Some(ProgrammableStage::main(fragment)),
            layout,
        )
    }

    /// Creates a vertex-only program (e.g. for the shadow pass).
    #[must_use]
    pub fn vertex_only(vertex: ShaderModule, layout: Option<PipelineLayout>) -> Self {
        Self::new(ProgrammableStage::main(vertex), None, layout)
    }
}

// ---------------------------------------------------------------------------
// PipelineCache — the frozen CONTRACTS.md §10.2 cache
// ---------------------------------------------------------------------------

/// Cache of `wgpu::RenderPipeline`s, shared `wgpu::PipelineLayout`s and
/// per-material shader [`Program`]s.
///
/// Port of `src/renderers/common/Pipelines.js`. See the module docs for the
/// determinism and refcounting notes.
///
/// ## Typical renderer workflow
///
/// ```ignore
/// // once, when a material's shader is compiled:
/// let material_hash = hash_string(&wgsl_source);
/// pipelines.register_program(
///     material_hash,
///     Program::render(vertex_module, fragment_module, Some(pipeline_layout)),
/// );
///
/// // per draw:
/// let key = PipelineKey::new(material_hash, vertex_layout, target_format,
///     msaa_samples, depth_format, topology, cull_mode, blend);
/// let pipeline = pipelines.get_or_create(&device, &key, "mesh")?;
/// ```
///
/// `device` is `&wgpu::Device`; a `&crate::device::Device` (the renderer's
/// device bundle) coerces via its `Deref<Target = wgpu::Device>` impl.
pub struct PipelineCache {
    pipelines: HashMap<PipelineKey, RenderPipeline>,
    layouts: HashMap<LayoutKey, PipelineLayout>,
    programs: HashMap<u64, Program>,
    /// Direct-mapped last-hit memo: `fnv_hash(key) % MEMO_SLOTS` -> the
    /// canonical `(key, pipeline)` pair. See the module docs.
    memo: Vec<Option<(PipelineKey, RenderPipeline)>>,
}

/// Number of slots in the direct-mapped last-hit memo. 16 is enough to hold
/// the handful of pipelines a typical frame touches (opaque, transparent,
/// shadow, post-process) while keeping the footprint small.
const MEMO_SLOTS: usize = 16;

impl PipelineCache {
    /// Creates an empty cache.
    #[must_use]
    pub fn new() -> Self {
        Self {
            pipelines: HashMap::new(),
            layouts: HashMap::new(),
            programs: HashMap::new(),
            memo: vec![None; MEMO_SLOTS],
        }
    }

    /// Creates an empty cache with room for `pipelines` render pipelines,
    /// `layouts` pipeline layouts and `programs` shader programs.
    ///
    /// Pre-sizing avoids the incremental rehash cost when the renderer knows
    /// the working set up front. The memo is always `MEMO_SLOTS` slots.
    #[must_use]
    pub fn with_capacity(pipelines: usize, layouts: usize, programs: usize) -> Self {
        Self {
            pipelines: HashMap::with_capacity(pipelines),
            layouts: HashMap::with_capacity(layouts),
            programs: HashMap::with_capacity(programs),
            memo: vec![None; MEMO_SLOTS],
        }
    }

    /// Returns the cached pipeline for `key`, creating it on a miss.
    ///
    /// On a miss the material's [`Program`] is looked up by
    /// `key.material_hash`; if it was never registered the error is
    /// [`RendererError::PipelineMiss`]. The pipeline descriptor is built from
    /// the key + program and validated synchronously (formats, MSAA count).
    ///
    /// The lookup is three-tiered: (1) the direct-mapped memo, (2) the full
    /// `HashMap`, (3) pipeline creation. A memo hit is a single key
    /// comparison with no hashing.
    ///
    /// # Errors
    ///
    /// * [`RendererError::PipelineMiss`] — no program registered for
    ///   `key.material_hash`.
    /// * [`RendererError::NotSupported`] — the key describes an invalid
    ///   pipeline (zero/non-power-of-two MSAA, or a depth/stencil
    ///   `target_format` with a fragment stage).
    pub fn get_or_create(
        &mut self,
        device: &wgpu::Device,
        key: &PipelineKey,
        label: &str,
    ) -> Result<RenderPipeline, RendererError> {
        // 1. Direct-mapped memo: a single key comparison, no hashing.
        let slot = (key.fnv_hash() % MEMO_SLOTS as u64) as usize;
        let memo_hit = self
            .memo
            .get(slot)
            .and_then(Option::as_ref)
            .filter(|(memo_key, _)| memo_key == key);
        if let Some((_, pipeline)) = memo_hit {
            return Ok(pipeline.clone());
        }

        // 2. Full cache: hash the key once and probe the table.
        if let Some(pipeline) = self.pipelines.get(key) {
            let pipeline = pipeline.clone();
            self.memo[slot] = Some((key.clone(), pipeline.clone()));
            return Ok(pipeline);
        }

        // 3. Miss: validate, create, and populate both caches.
        let program = self.programs.get(&key.material_hash).ok_or_else(|| {
            RendererError::PipelineMiss(format!(
                "no program registered for material_hash 0x{:016x} (label `{label}`)",
                key.material_hash
            ))
        })?;
        validate_key(key, program)?;

        let pipeline = create_render_pipeline(device, key, program, label);
        self.pipelines.insert(key.clone(), pipeline.clone());
        self.memo[slot] = Some((key.clone(), pipeline.clone()));
        Ok(pipeline)
    }

    /// Returns the cached pipeline for `key`, if any.
    #[must_use]
    pub fn get(&self, key: &PipelineKey) -> Option<&RenderPipeline> {
        self.pipelines.get(key)
    }

    /// `true` when a pipeline is cached for `key`.
    #[must_use]
    pub fn contains(&self, key: &PipelineKey) -> bool {
        self.pipelines.contains_key(key)
    }

    /// The number of cached pipelines.
    #[must_use]
    pub fn len(&self) -> usize {
        self.pipelines.len()
    }

    /// `true` when no pipeline is cached.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pipelines.is_empty()
    }

    /// `true` when a pipeline is cached for `key` and therefore ready to
    /// draw.
    ///
    /// Port of upstream `Pipelines.isReady`: wgpu creates pipelines
    /// synchronously, so a cached pipeline is always ready (upstream returns
    /// `false` while an async-compiled pipeline is still pending).
    #[must_use]
    pub fn is_ready(&self, key: &PipelineKey) -> bool {
        self.pipelines.contains_key(key)
    }

    /// Reserves capacity for `pipelines` additional render pipelines,
    /// `layouts` additional pipeline layouts and `programs` additional shader
    /// programs.
    pub fn reserve(&mut self, pipelines: usize, layouts: usize, programs: usize) {
        self.pipelines.reserve(pipelines);
        self.layouts.reserve(layouts);
        self.programs.reserve(programs);
    }

    /// Shrinks the capacity of all maps to their length.
    pub fn shrink_to_fit(&mut self) {
        self.pipelines.shrink_to_fit();
        self.layouts.shrink_to_fit();
        self.programs.shrink_to_fit();
        self.memo.shrink_to_fit();
    }

    /// Drops every cached pipeline, layout and program (port of upstream
    /// `Pipelines.dispose()`).
    pub fn clear(&mut self) {
        self.pipelines.clear();
        self.layouts.clear();
        self.programs.clear();
        self.clear_memo();
    }

    /// Drops every cached pipeline but keeps layouts and programs. Useful
    /// when render-target formats change (resize) and pipelines must be
    /// rebuilt while shader modules stay valid.
    pub fn clear_pipelines(&mut self) {
        self.pipelines.clear();
        self.clear_memo();
    }

    /// Drops every memo entry. Shared by [`Self::clear`] and
    /// [`Self::clear_pipelines`].
    fn clear_memo(&mut self) {
        for slot in &mut self.memo {
            *slot = None;
        }
    }

    /// Returns the cached pipeline layout for `key`, if any.
    #[must_use]
    pub fn layout(&self, key: &LayoutKey) -> Option<&PipelineLayout> {
        self.layouts.get(key)
    }

    /// The number of cached pipeline layouts.
    #[must_use]
    pub fn layout_len(&self) -> usize {
        self.layouts.len()
    }

    /// Returns the cached pipeline layout for the given ordered bind-group
    /// layouts, creating it on a miss.
    ///
    /// The cache assumes dense bind-group indices `0..N` (Three.js always
    /// uses dense layouts). `immediate_size` is the `var<immediate>` byte
    /// size (wgpu 31 replaced push constants with immediates).
    #[must_use]
    pub fn get_or_create_layout(
        &mut self,
        device: &wgpu::Device,
        bind_group_layouts: &[BindGroupLayout],
        immediate_size: u32,
        label: &str,
    ) -> PipelineLayout {
        let key = LayoutKey::pipeline(bind_group_layouts.to_vec(), immediate_size);
        if let Some(layout) = self.layouts.get(&key) {
            return layout.clone();
        }
        let descriptor_layouts: Vec<Option<&BindGroupLayout>> =
            bind_group_layouts.iter().map(Some).collect();
        let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &descriptor_layouts,
            immediate_size,
        });
        self.layouts.insert(key, layout.clone());
        layout
    }

    /// Registers the shader [`Program`] for `material_hash`, returning the
    /// previous program if one was registered.
    ///
    /// The renderer calls this once when a material's shader is compiled;
    /// [`PipelineCache::get_or_create`] then finds it by `key.material_hash`.
    pub fn register_program(&mut self, material_hash: u64, program: Program) -> Option<Program> {
        self.programs.insert(material_hash, program)
    }

    /// Returns the program registered for `material_hash`, if any.
    #[must_use]
    pub fn program(&self, material_hash: u64) -> Option<&Program> {
        self.programs.get(&material_hash)
    }

    /// Removes and returns the program registered for `material_hash`.
    pub fn remove_program(&mut self, material_hash: u64) -> Option<Program> {
        self.programs.remove(&material_hash)
    }

    /// The number of registered programs.
    #[must_use]
    pub fn program_len(&self) -> usize {
        self.programs.len()
    }
}

impl Default for PipelineCache {
    fn default() -> Self {
        Self::new()
    }
}

/// Synchronous validation of a pipeline key against its program.
///
/// `depth_format` is only checked for being a *usable* depth format when it
/// claims to be one (see [`PipelineKey::depth_enabled`]); a non-depth format
/// simply means "no depth attachment".
fn validate_key(key: &PipelineKey, program: &Program) -> Result<(), RendererError> {
    if key.msaa_samples == 0 || !key.msaa_samples.is_power_of_two() {
        return Err(RendererError::NotSupported(format!(
            "msaa_samples must be a non-zero power of two, got {}",
            key.msaa_samples
        )));
    }
    if program.fragment.is_some() && key.target_format.is_depth_stencil_format() {
        return Err(RendererError::NotSupported(format!(
            "target_format {:?} is a depth/stencil format",
            key.target_format
        )));
    }
    Ok(())
}

/// Builds the `wgpu::RenderPipelineDescriptor` from a key + program and
/// creates the pipeline. `wgpu` 31's `create_render_pipeline` is infallible;
/// descriptor validation errors are reported asynchronously through wgpu's
/// error scopes (the tests assert on those).
fn create_render_pipeline(
    device: &wgpu::Device,
    key: &PipelineKey,
    program: &Program,
    label: &str,
) -> RenderPipeline {
    let vertex_layouts = key.vertex_layout.to_wgpu_options();
    let depth_stencil = key
        .depth_format
        .is_depth_stencil_format()
        .then(|| DepthStencilState {
            format: key.depth_format,
            depth_write_enabled: Some(true),
            depth_compare: Some(CompareFunction::Less),
            stencil: StencilState::default(),
            bias: DepthBiasState::default(),
        });
    // Hoisted so `fragment` can borrow it (the descriptor outlives both).
    let color_target = ColorTargetState {
        format: key.target_format,
        blend: key.blend,
        write_mask: ColorWrites::ALL,
    };
    let targets = [Some(color_target)];
    let fragment = program.fragment.as_ref().map(|stage| FragmentState {
        module: &stage.module,
        entry_point: stage.entry_point.as_deref(),
        compilation_options: PipelineCompilationOptions::default(),
        targets: &targets,
    });

    device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some(label),
        layout: program.layout.as_ref(),
        vertex: wgpu::VertexState {
            module: &program.vertex.module,
            entry_point: program.vertex.entry_point.as_deref(),
            compilation_options: PipelineCompilationOptions::default(),
            buffers: &vertex_layouts,
        },
        fragment,
        primitive: PrimitiveState {
            topology: key.primitive_topology,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: key.cull_mode,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil,
        multisample: MultisampleState {
            count: key.msaa_samples,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        multiview_mask: None,
        cache: None,
    })
}

/// Creates a headless `wgpu` device for GPU-backed unit tests.
///
/// Tries the fallback (software) adapter first — D3D12 WARP / Vulkan
/// llvmpipe — then any adapter. Returns `None` when no adapter is available
/// (e.g. a CI runner without a GPU or software rasterizer); tests that need a
/// device skip themselves in that case, mirroring the headless-first policy
/// of `three-wgpu`.
#[cfg(test)]
pub(crate) fn test_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    for force_fallback in [true, false] {
        let options = wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            force_fallback_adapter: force_fallback,
            compatible_surface: None,
            apply_limit_buckets: false,
        };
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&options)) else {
            continue;
        };
        let descriptor = wgpu::DeviceDescriptor {
            label: Some("three-wgpu-test"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_webgl2_defaults(),
            ..Default::default()
        };
        if let Ok((device, queue)) = pollster::block_on(adapter.request_device(&descriptor)) {
            return Some((device, queue));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::{BindGroupLayoutEntry, BindingType, BufferBindingType, ShaderStages, VertexFormat};

    // -----------------------------------------------------------------------
    // cyrb53 / hashString parity
    // -----------------------------------------------------------------------

    #[test]
    fn cyrb53_known_values() {
        // Golden values computed with the reference JS implementation.
        assert_eq!(cyrb53("", 0), 3_338_908_027_751_811);
        assert_eq!(cyrb53("a", 0), 7_929_297_801_672_961);
        assert_eq!(cyrb53("abc", 0), 5_059_922_895_146_125);
        assert_eq!(cyrb53("hello", 0), 4_625_896_200_565_286);
        assert_eq!(cyrb53("three-rs", 0), 5_146_730_832_989_661);
    }

    #[test]
    fn cyrb53_seed_changes_hash() {
        let base = cyrb53("three-rs", 0);
        assert_ne!(cyrb53("three-rs", 1), base);
        assert_ne!(cyrb53("three-rs", 0xdead_beef), base);
        // The same seed is reproducible.
        assert_eq!(cyrb53("three-rs", 42), cyrb53("three-rs", 42));
    }

    #[test]
    fn hash_string_matches_cyrb53() {
        for value in ["", "a", "abc", "hello", "vertex_layout", "bind_group"] {
            assert_eq!(hash_string(value), cyrb53(value, 0));
        }
    }

    #[test]
    fn hash_array_known_values() {
        // Golden values computed with the reference JS cyrb53 over arrays.
        assert_eq!(hash_array(&[]), 3_338_908_027_751_811);
        assert_eq!(hash_array(&[1, 2, 3]), 4_235_446_385_759_781);
        assert_eq!(hash_array(&[0]), 4_446_763_975_410_778);
        assert_eq!(hash_array(&[3, 2, 1]), 7_158_587_756_967_224);
        assert_ne!(hash_array(&[1, 2, 3]), hash_array(&[3, 2, 1]));
    }

    #[test]
    fn cyrb53_utf16_parity() {
        // JS charCodeAt iterates UTF-16 code units; a non-BMP character must
        // hash as its surrogate pair, not as a single scalar value.
        fn cyrb53_u16(units: &[u16], seed: u32) -> u64 {
            let mut h1: u32 = 0xdead_beef ^ seed;
            let mut h2: u32 = 0x41c6_ce57 ^ seed;
            for &ch in units {
                h1 = (h1 ^ u32::from(ch)).wrapping_mul(2_654_435_761);
                h2 = (h2 ^ u32::from(ch)).wrapping_mul(1_597_334_677);
            }
            let h1 = (h1 ^ (h1 >> 16)).wrapping_mul(2_246_822_507);
            let h1 = h1 ^ (h2 ^ (h2 >> 13)).wrapping_mul(3_266_489_909);
            let h2 = (h2 ^ (h2 >> 16)).wrapping_mul(2_246_822_507);
            let h2 = h2 ^ (h1 ^ (h1 >> 13)).wrapping_mul(3_266_489_909);
            4_294_967_296_u64 * u64::from(h2 & 0x1f_ffff) + u64::from(h1)
        }
        let astral = "\u{1F600}"; // 😀 = U+1F600 -> UTF-16 [D83D, DE00]
        assert_eq!(cyrb53(astral, 0), cyrb53_u16(&[0xD83D, 0xDE00], 0));
        assert_eq!(cyrb53(astral, 0), 4_725_715_722_941_614);
    }

    // -----------------------------------------------------------------------
    // VertexLayout
    // -----------------------------------------------------------------------

    fn sample_layout() -> VertexLayout {
        VertexLayout::new().with_buffer(
            VertexBufferLayout::new(8, VertexStepMode::Vertex).with_attribute(
                wgpu::VertexAttribute {
                    format: VertexFormat::Float32x2,
                    offset: 0,
                    shader_location: 0,
                },
            ),
        )
    }

    #[test]
    fn vertex_layout_hash() {
        let layout = sample_layout();
        // Golden value: cyrb53("8,vertex,0,0,Float32x2,").
        assert_eq!(layout.hash_key(), 5_298_122_809_494_983);
        assert_eq!(layout.hash_key(), sample_layout().hash_key());

        let empty = VertexLayout::new();
        assert_eq!(empty.hash_key(), cyrb53("", 0));

        let two = VertexLayout::new()
            .with_buffer(
                VertexBufferLayout::new(16, VertexStepMode::Vertex).with_attribute(
                    wgpu::VertexAttribute {
                        format: VertexFormat::Float32x4,
                        offset: 0,
                        shader_location: 0,
                    },
                ),
            )
            .with_buffer(
                VertexBufferLayout::new(16, VertexStepMode::Vertex).with_attribute(
                    wgpu::VertexAttribute {
                        format: VertexFormat::Float32x4,
                        offset: 16,
                        shader_location: 1,
                    },
                ),
            );
        // Golden value: cyrb53("16,vertex,0,0,Float32x4,16,vertex,1,16,Float32x4,").
        assert_eq!(two.hash_key(), 5_613_633_423_291_707);
    }

    #[test]
    fn vertex_layout_empty() {
        let layout = VertexLayout::new();
        assert!(layout.is_empty());
        assert_eq!(layout.len(), 0);
        assert_eq!(layout.attribute_count(), 0);
        assert_eq!(layout.cache_key_string(), "");
        assert_eq!(layout.buffers.len(), 0);
        assert_eq!(VertexLayout::with_capacity(4).len(), 0);
    }

    #[test]
    fn vertex_layout_cache_key_string() {
        assert_eq!(
            sample_layout().cache_key_string(),
            "8,vertex,0,0,Float32x2,"
        );
        let instanced = VertexLayout::new().with_buffer(
            VertexBufferLayout::new(16, VertexStepMode::Instance).with_attribute(
                wgpu::VertexAttribute {
                    format: VertexFormat::Float32x4,
                    offset: 0,
                    shader_location: 2,
                },
            ),
        );
        assert_eq!(instanced.cache_key_string(), "16,instance,2,0,Float32x4,");
    }

    #[test]
    fn vertex_layout_order_sensitivity() {
        // Attribute order is part of the key (upstream concatenates in order).
        let a = VertexBufferLayout::new(8, VertexStepMode::Vertex)
            .with_attribute(wgpu::VertexAttribute {
                format: VertexFormat::Float32x2,
                offset: 0,
                shader_location: 0,
            })
            .with_attribute(wgpu::VertexAttribute {
                format: VertexFormat::Float32x2,
                offset: 8,
                shader_location: 1,
            });
        let b = VertexBufferLayout::new(8, VertexStepMode::Vertex)
            .with_attribute(wgpu::VertexAttribute {
                format: VertexFormat::Float32x2,
                offset: 8,
                shader_location: 1,
            })
            .with_attribute(wgpu::VertexAttribute {
                format: VertexFormat::Float32x2,
                offset: 0,
                shader_location: 0,
            });
        assert_ne!(
            VertexLayout::new().with_buffer(a.clone()).hash_key(),
            VertexLayout::new().with_buffer(b.clone()).hash_key()
        );
        assert_ne!(a, b);
    }

    #[test]
    fn vertex_layout_to_wgpu_roundtrip() {
        let layout = sample_layout();
        let wgpu_layouts = layout.to_wgpu();
        assert_eq!(wgpu_layouts.len(), 1);
        assert_eq!(wgpu_layouts[0].array_stride, 8);
        assert_eq!(wgpu_layouts[0].step_mode, VertexStepMode::Vertex);
        assert_eq!(wgpu_layouts[0].attributes.len(), 1);
        assert_eq!(
            wgpu_layouts[0].attributes[0].format,
            VertexFormat::Float32x2
        );

        let options = layout.to_wgpu_options();
        assert_eq!(options.len(), 1);
        assert!(options[0].is_some());

        let roundtrip = VertexLayout::from_wgpu(&wgpu_layouts);
        assert_eq!(roundtrip, layout);

        let empty = VertexLayout::new();
        assert_eq!(empty.to_wgpu().len(), 0);
        assert_eq!(VertexLayout::from_wgpu(&[]), empty);
    }

    #[test]
    fn vertex_buffer_layout_builder() {
        let mut buffer = VertexBufferLayout::new(12, VertexStepMode::Vertex);
        assert_eq!(buffer.attributes.len(), 0);
        assert_eq!(buffer.step_mode_name(), "vertex");
        buffer.push_attribute(wgpu::VertexAttribute {
            format: VertexFormat::Uint32,
            offset: 0,
            shader_location: 0,
        });
        assert_eq!(buffer.attributes.len(), 1);

        let instanced = VertexBufferLayout::new(4, VertexStepMode::Instance);
        assert_eq!(instanced.step_mode_name(), "instance");
        let built = VertexBufferLayout::new(4, VertexStepMode::Vertex).with_attribute(
            wgpu::VertexAttribute {
                format: VertexFormat::Float32,
                offset: 0,
                shader_location: 0,
            },
        );
        assert_eq!(built.attributes.len(), 1);
        assert_eq!(built.to_wgpu().attributes.len(), 1);
    }

    // -----------------------------------------------------------------------
    // PipelineKey
    // -----------------------------------------------------------------------

    fn sample_key() -> PipelineKey {
        PipelineKey::new(
            42,
            sample_layout(),
            TextureFormat::Rgba8Unorm,
            1,
            TextureFormat::Depth24Plus,
            PrimitiveTopology::TriangleList,
            None,
            None,
        )
    }

    #[test]
    fn pipeline_cache_key_hash() {
        let key = sample_key();
        // Golden value: cyrb53("42,5298122809494983,Rgba8Unorm,1,Depth24Plus,TriangleList,None,None").
        assert_eq!(key.hash_key(), 760_962_187_434_745);
        assert_eq!(key.hash_key(), sample_key().hash_key());

        // Every component participates in the hash.
        let mut changed = sample_key();
        changed.material_hash = 43;
        assert_ne!(changed.hash_key(), key.hash_key());
        changed = sample_key();
        changed.msaa_samples = 4;
        assert_ne!(changed.hash_key(), key.hash_key());
        changed = sample_key();
        changed.target_format = TextureFormat::Bgra8Unorm;
        assert_ne!(changed.hash_key(), key.hash_key());
        changed = sample_key();
        changed.depth_format = TextureFormat::Depth32Float;
        assert_ne!(changed.hash_key(), key.hash_key());
        changed = sample_key();
        changed.primitive_topology = PrimitiveTopology::LineList;
        assert_ne!(changed.hash_key(), key.hash_key());
        changed = sample_key();
        changed.cull_mode = Some(Face::Back);
        assert_ne!(changed.hash_key(), key.hash_key());
        changed = sample_key();
        changed.blend = Some(BlendState::ALPHA_BLENDING);
        assert_ne!(changed.hash_key(), key.hash_key());
        changed = sample_key();
        changed.vertex_layout = VertexLayout::new();
        assert_ne!(changed.hash_key(), key.hash_key());
    }

    #[test]
    fn pipeline_key_construction() {
        let key = sample_key();
        assert_eq!(key.material_hash, 42);
        assert_eq!(key.vertex_layout, sample_layout());
        assert_eq!(key.target_format, TextureFormat::Rgba8Unorm);
        assert_eq!(key.msaa_samples, 1);
        assert_eq!(key.depth_format, TextureFormat::Depth24Plus);
        assert!(key.depth_enabled());
        assert_eq!(key.primitive_topology, PrimitiveTopology::TriangleList);
        assert_eq!(key.cull_mode, None);
        assert_eq!(key.blend, None);
        assert_eq!(key, sample_key());
        assert_ne!(key, PipelineKey::default());
    }

    #[test]
    fn pipeline_key_default() {
        let key = PipelineKey::default();
        assert_eq!(key.material_hash, 0);
        assert!(key.vertex_layout.is_empty());
        assert_eq!(key.target_format, TextureFormat::Rgba8Unorm);
        assert_eq!(key.msaa_samples, 1);
        // A non-depth format: depth testing disabled.
        assert_eq!(key.depth_format, TextureFormat::Rgba8Unorm);
        assert!(!key.depth_enabled());
        assert_eq!(key.primitive_topology, PrimitiveTopology::TriangleList);
        assert_eq!(key.cull_mode, None);
        assert_eq!(key.blend, None);
    }

    #[test]
    fn pipeline_key_std_hash_deterministic() {
        use std::collections::hash_map::DefaultHasher;

        let hash = |key: &PipelineKey| {
            let mut hasher = DefaultHasher::new();
            key.hash(&mut hasher);
            hasher.finish()
        };
        assert_eq!(hash(&sample_key()), hash(&sample_key()));
        assert_ne!(hash(&sample_key()), hash(&PipelineKey::default()));
    }

    // -----------------------------------------------------------------------
    // LayoutKey
    // -----------------------------------------------------------------------

    fn uniform_entry(binding: u32) -> BindGroupLayoutEntry {
        BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::VERTEX | ShaderStages::FRAGMENT,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }
    }

    #[test]
    fn layout_key_bind_group() {
        let a = LayoutKey::bind_group(vec![uniform_entry(0)]);
        let b = LayoutKey::bind_group(vec![uniform_entry(0)]);
        assert_eq!(a, b);
        assert_eq!(a.hash_key(), b.hash_key());

        let other = LayoutKey::bind_group(vec![uniform_entry(1)]);
        assert_ne!(a, other);
        assert_ne!(a.hash_key(), other.hash_key());

        // Allocation-free structural comparison against an entry slice.
        assert!(a.bind_group_eq(&[uniform_entry(0)]));
        assert!(!a.bind_group_eq(&[uniform_entry(1)]));
        assert!(!a.bind_group_eq(&[]));
        assert!(!a.bind_group_eq(&[uniform_entry(0), uniform_entry(1)]));
        assert!(!LayoutKey::pipeline(vec![], 0).bind_group_eq(&[uniform_entry(0)]));
    }

    #[test]
    fn layout_key_pipeline() {
        let a = LayoutKey::pipeline(vec![], 0);
        let b = LayoutKey::pipeline(vec![], 0);
        assert_eq!(a, b);
        assert_eq!(a.hash_key(), b.hash_key());
        assert_ne!(a, LayoutKey::pipeline(vec![], 16));
        assert_ne!(a, LayoutKey::bind_group(vec![]));
        assert_ne!(a.hash_key(), LayoutKey::pipeline(vec![], 16).hash_key());
    }

    // -----------------------------------------------------------------------
    // PipelineCache — pure logic (no GPU)
    // -----------------------------------------------------------------------

    #[test]
    fn pipeline_cache_new_empty() {
        let cache = PipelineCache::new();
        assert!(cache.is_empty());
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.layout_len(), 0);
        assert_eq!(cache.program_len(), 0);
        assert!(cache.get(&sample_key()).is_none());
        assert!(!cache.contains(&sample_key()));
        assert!(cache.layout(&LayoutKey::pipeline(vec![], 0)).is_none());
        assert!(cache.program(0).is_none());
    }

    #[test]
    fn pipeline_cache_default() {
        let cache = PipelineCache::default();
        assert_eq!(cache.len(), 0);
    }

    #[test]
    fn pipeline_cache_clear_empty() {
        let mut cache = PipelineCache::new();
        cache.clear();
        cache.clear_pipelines();
        assert!(cache.is_empty());
        assert_eq!(cache.layout_len(), 0);
        assert_eq!(cache.program_len(), 0);
    }

    #[test]
    fn pipeline_cache_remove_program_missing() {
        let mut cache = PipelineCache::new();
        assert!(cache.remove_program(123).is_none());
        assert_eq!(cache.program_len(), 0);
    }

    // -----------------------------------------------------------------------
    // PipelineCache — GPU-backed
    // -----------------------------------------------------------------------

    /// A minimal vertex shader used by the GPU tests. It reads
    /// `@location(0) vec2<f32>` and a uniform buffer at group 0 / binding 0,
    /// so the tests exercise vertex-layout conversion and bind groups end to
    /// end. Entry point is `main` (the Three.js WGSL convention).
    const TEST_VERTEX_WGSL: &str = r"
struct Uniforms { value: vec4<f32> };
@group(0) @binding(0) var<uniform> u: Uniforms;

struct VertexInput { @location(0) position: vec2<f32> };
@vertex fn main(input: VertexInput) -> @builtin(position) vec4<f32> {
    return vec4<f32>(input.position, 0.0, 1.0) + u.value;
}
";

    /// The matching fragment shader (entry point `main`).
    const TEST_FRAGMENT_WGSL: &str = r"
@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0, 0.0, 0.0, 1.0); }
";

    /// The material hash used by the GPU tests (the vertex source stands in
    /// for the whole material).
    fn test_material_hash() -> u64 {
        hash_string(TEST_VERTEX_WGSL)
    }

    fn test_vertex_shader(device: &wgpu::Device) -> ShaderModule {
        device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("three-wgpu-test-vertex"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(TEST_VERTEX_WGSL)),
        })
    }

    fn test_fragment_shader(device: &wgpu::Device) -> ShaderModule {
        device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("three-wgpu-test-fragment"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(TEST_FRAGMENT_WGSL)),
        })
    }

    /// A two-stage [`Program`] for the test shaders.
    fn test_program(device: &wgpu::Device, layout: Option<PipelineLayout>) -> Program {
        Program::render(
            test_vertex_shader(device),
            test_fragment_shader(device),
            layout,
        )
    }

    fn test_uniform_layout(device: &wgpu::Device) -> BindGroupLayout {
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("three-wgpu-test-bgl"),
            entries: &[uniform_entry(0)],
        })
    }

    fn test_pipeline_layout(
        cache: &mut PipelineCache,
        device: &wgpu::Device,
        bgl: &BindGroupLayout,
    ) -> PipelineLayout {
        cache.get_or_create_layout(device, std::slice::from_ref(bgl), 0, "test-layout")
    }

    fn test_key(layout: VertexLayout) -> PipelineKey {
        PipelineKey::new(
            test_material_hash(),
            layout,
            TextureFormat::Rgba8Unorm,
            1,
            TextureFormat::Depth24Plus,
            PrimitiveTopology::TriangleList,
            Some(Face::Back),
            None,
        )
    }

    fn test_vertex_layout() -> VertexLayout {
        VertexLayout::new().with_buffer(
            VertexBufferLayout::new(8, VertexStepMode::Vertex).with_attribute(
                wgpu::VertexAttribute {
                    format: VertexFormat::Float32x2,
                    offset: 0,
                    shader_location: 0,
                },
            ),
        )
    }

    #[test]
    fn pipeline_cache_hit() {
        let Some((device, _queue)) = test_device() else {
            eprintln!("pipeline_cache_hit: skipped (no wgpu adapter)");
            return;
        };
        let bgl = test_uniform_layout(&device);
        let mut cache = PipelineCache::new();
        let layout = test_pipeline_layout(&mut cache, &device, &bgl);
        cache.register_program(test_material_hash(), test_program(&device, Some(layout)));

        let key = test_key(test_vertex_layout());
        let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let first = cache
            .get_or_create(&device, &key, "test-pipeline")
            .expect("first get_or_create must succeed");
        let second = cache
            .get_or_create(&device, &key, "test-pipeline")
            .expect("second get_or_create must succeed");
        let err = pollster::block_on(guard.pop());
        assert!(err.is_none(), "validation error: {err:?}");

        // Cache hit: the same handle comes back and the map is not grown.
        assert_eq!(first, second, "cache hit must return the same pipeline");
        assert_eq!(cache.len(), 1);
        assert!(cache.contains(&key));
        assert_eq!(cache.get(&key), Some(&first));
        assert!(cache.is_ready(&key));

        // The direct-mapped memo holds exactly one canonical entry.
        assert_eq!(cache.memo.iter().flatten().count(), 1);
        assert!(
            cache
                .memo
                .iter()
                .flatten()
                .any(|(memo_key, memo_pipeline)| memo_key == &key && *memo_pipeline == first)
        );

        // A different key -> a different pipeline.
        let mut other_key = key.clone();
        other_key.msaa_samples = 4;
        let other = cache
            .get_or_create(&device, &other_key, "test-pipeline-2")
            .expect("second pipeline must succeed");
        assert_ne!(first, other);
        assert_eq!(cache.len(), 2);
        assert!(!cache.is_ready(&PipelineKey::default()));
    }

    #[test]
    fn pipeline_cache_memo() {
        let Some((device, _queue)) = test_device() else {
            eprintln!("pipeline_cache_memo: skipped (no wgpu adapter)");
            return;
        };
        let mut cache = PipelineCache::new();
        cache.register_program(test_material_hash(), test_program(&device, None));
        let key = test_key(test_vertex_layout());

        // Miss populates both the map and the memo.
        let first = cache
            .get_or_create(&device, &key, "memo")
            .expect("memo pipeline");
        assert_eq!(cache.memo.iter().flatten().count(), 1);

        // Hit is served from the memo.
        let second = cache
            .get_or_create(&device, &key, "memo")
            .expect("memo hit");
        assert_eq!(first, second);
        assert_eq!(cache.memo.iter().flatten().count(), 1);

        // clear_pipelines drops the memo but keeps layouts/programs.
        cache.clear_pipelines();
        assert!(cache.memo.iter().all(Option::is_none));
        assert_eq!(cache.program_len(), 1);

        // clear drops everything.
        cache.clear();
        assert!(cache.memo.iter().all(Option::is_none));
        assert_eq!(cache.program_len(), 0);
    }

    #[test]
    fn pipeline_cache_stress() {
        let Some((device, _queue)) = test_device() else {
            eprintln!("pipeline_cache_stress: skipped (no wgpu adapter)");
            return;
        };
        let mut cache = PipelineCache::with_capacity(32, 1, 32);

        let mut keys = Vec::new();
        let mut pipelines = Vec::new();
        let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
        for index in 0..32u64 {
            let material_hash = test_material_hash() ^ index;
            cache.register_program(material_hash, test_program(&device, None));
            let mut key = test_key(test_vertex_layout());
            key.material_hash = material_hash;
            let pipeline = cache
                .get_or_create(&device, &key, "stress")
                .expect("stress pipeline");
            keys.push(key);
            pipelines.push(pipeline);
        }
        let err = pollster::block_on(guard.pop());
        assert!(err.is_none(), "validation error: {err:?}");
        assert_eq!(cache.len(), 32);

        // Every key hits (memo + map).
        for (key, pipeline) in keys.iter().zip(&pipelines) {
            assert_eq!(cache.get(key), Some(pipeline));
            assert!(cache.is_ready(key));
        }
    }

    #[test]
    fn pipeline_cache_fnv_hash() {
        let key = sample_key();
        assert_eq!(key.fnv_hash(), fnv1a(&key));
        assert_eq!(key.fnv_hash(), sample_key().fnv_hash());
        assert_ne!(key.fnv_hash(), PipelineKey::default().fnv_hash());
    }

    #[test]
    fn pipeline_cache_with_capacity_reserve() {
        let cache = PipelineCache::with_capacity(8, 4, 2);
        assert!(cache.is_empty());
        assert_eq!(cache.layout_len(), 0);
        assert_eq!(cache.program_len(), 0);
        assert_eq!(cache.memo.len(), MEMO_SLOTS);

        let mut cache = PipelineCache::new();
        cache.reserve(16, 8, 4);
        cache.shrink_to_fit();
        assert!(cache.is_empty());
    }

    #[test]
    fn pipeline_cache_is_ready() {
        let cache = PipelineCache::new();
        assert!(!cache.is_ready(&sample_key()));
        assert!(!cache.is_ready(&PipelineKey::default()));
    }

    #[test]
    fn pipeline_cache_miss_creates() {
        let Some((device, _queue)) = test_device() else {
            eprintln!("pipeline_cache_miss_creates: skipped (no wgpu adapter)");
            return;
        };
        let mut cache = PipelineCache::new();
        let key = test_key(test_vertex_layout());

        // No program registered yet -> PipelineMiss, nothing cached.
        let err = cache.get_or_create(&device, &key, "miss").unwrap_err();
        assert!(matches!(err, RendererError::PipelineMiss(_)), "{err:?}");
        assert_eq!(cache.len(), 0);

        // Register the program; the same key now creates a pipeline.
        cache.register_program(key.material_hash, test_program(&device, None));
        let pipeline = cache
            .get_or_create(&device, &key, "miss")
            .expect("registered program must create the pipeline");
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.get(&key), Some(&pipeline));

        // A different material hash is a different key -> a different pipeline.
        let mut other_key = key.clone();
        other_key.material_hash = key.material_hash ^ 1;
        cache.register_program(other_key.material_hash, test_program(&device, None));
        let other = cache
            .get_or_create(&device, &other_key, "miss-2")
            .expect("second material must create a second pipeline");
        assert_ne!(pipeline, other);
        assert_eq!(cache.len(), 2);
    }

    #[test]
    fn pipeline_cache_clear() {
        let Some((device, _queue)) = test_device() else {
            eprintln!("pipeline_cache_clear: skipped (no wgpu adapter)");
            return;
        };
        let bgl = test_uniform_layout(&device);
        let mut cache = PipelineCache::new();
        let layout = test_pipeline_layout(&mut cache, &device, &bgl);
        cache.register_program(test_material_hash(), test_program(&device, Some(layout)));
        let key = test_key(test_vertex_layout());
        cache
            .get_or_create(&device, &key, "clear")
            .expect("pipeline creation");
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.layout_len(), 1);
        assert_eq!(cache.program_len(), 1);

        cache.clear_pipelines();
        assert_eq!(cache.len(), 0);
        assert!(!cache.contains(&key));
        // Layouts and programs survive clear_pipelines.
        assert_eq!(cache.layout_len(), 1);
        assert_eq!(cache.program_len(), 1);

        // Rebuild after clear_pipelines, then full clear.
        cache
            .get_or_create(&device, &key, "clear")
            .expect("pipeline recreation");
        cache.clear();
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.layout_len(), 0);
        assert_eq!(cache.program_len(), 0);
        assert!(cache.get(&key).is_none());
    }

    #[test]
    fn pipeline_layout_consistent() {
        let Some((device, _queue)) = test_device() else {
            eprintln!("pipeline_layout_consistent: skipped (no wgpu adapter)");
            return;
        };
        let mut cache = PipelineCache::new();
        let bgl_a = test_uniform_layout(&device);
        // Structurally different from `bgl_a` (vertex-only visibility) but
        // still a plain uniform buffer, so no special device limits are needed.
        let bgl_b = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("three-wgpu-test-bgl-b"),
            entries: &[BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::VERTEX,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        // Same inputs -> same handle (cache hit).
        let a1 = cache.get_or_create_layout(&device, std::slice::from_ref(&bgl_a), 0, "layout-a");
        let a2 = cache.get_or_create_layout(&device, std::slice::from_ref(&bgl_a), 0, "layout-a");
        assert_eq!(a1, a2, "layout cache hit must return the same handle");
        assert_eq!(cache.layout_len(), 1);

        // Different bind group layout -> different pipeline layout.
        let b = cache.get_or_create_layout(&device, std::slice::from_ref(&bgl_b), 0, "layout-b");
        assert_ne!(a1, b);
        assert_eq!(cache.layout_len(), 2);

        // Two bind group layouts in order -> one more entry.
        let d = cache.get_or_create_layout(&device, &[bgl_a.clone(), bgl_b.clone()], 0, "layout-d");
        assert_ne!(a1, d);
        assert_eq!(cache.layout_len(), 3);
        let d2 =
            cache.get_or_create_layout(&device, &[bgl_a.clone(), bgl_b.clone()], 0, "layout-d");
        assert_eq!(d, d2);
        assert_eq!(cache.layout_len(), 3);

        // A different immediate size is a different key (pure key check: the
        // `IMMEDIATES` device feature is required to actually create such a
        // layout, so it is not exercised on the GPU here).
        assert_ne!(
            LayoutKey::pipeline(vec![bgl_a.clone()], 0),
            LayoutKey::pipeline(vec![bgl_a.clone()], 16)
        );

        // Lookup by key returns the canonical handle.
        let key = LayoutKey::pipeline(vec![bgl_a], 0);
        assert_eq!(cache.layout(&key), Some(&a1));
        // An empty bind-group-layout list was never created.
        let missing = LayoutKey::pipeline(vec![], 0);
        assert!(cache.layout(&missing).is_none());
    }

    #[test]
    fn pipeline_cache_program_registry() {
        let Some((device, _queue)) = test_device() else {
            eprintln!("pipeline_cache_program_registry: skipped (no wgpu adapter)");
            return;
        };
        let mut cache = PipelineCache::new();
        let program = test_program(&device, None);

        assert!(cache.register_program(7, program.clone()).is_none());
        assert_eq!(cache.program_len(), 1);
        assert_eq!(cache.program(7), Some(&program));

        // Re-registering replaces and returns the old program.
        let replacement = Program::vertex_only(test_vertex_shader(&device), None);
        let old = cache.register_program(7, replacement.clone());
        assert_eq!(old, Some(program));
        assert_eq!(cache.program(7), Some(&replacement));

        let removed = cache.remove_program(7);
        assert_eq!(removed, Some(replacement));
        assert!(cache.program(7).is_none());
        assert_eq!(cache.program_len(), 0);
    }

    #[test]
    fn pipeline_cache_validation() {
        let Some((device, _queue)) = test_device() else {
            eprintln!("pipeline_cache_validation: skipped (no wgpu adapter)");
            return;
        };
        let mut cache = PipelineCache::new();
        cache.register_program(1, test_program(&device, None));
        cache.register_program(9, Program::vertex_only(test_vertex_shader(&device), None));

        // Zero MSAA is rejected.
        let mut key = test_key(test_vertex_layout());
        key.material_hash = 1;
        key.msaa_samples = 0;
        assert!(matches!(
            cache.get_or_create(&device, &key, "bad-msaa"),
            Err(RendererError::NotSupported(_))
        ));

        // Non-power-of-two MSAA is rejected.
        key.msaa_samples = 3;
        assert!(matches!(
            cache.get_or_create(&device, &key, "bad-msaa"),
            Err(RendererError::NotSupported(_))
        ));

        // A depth format as color target is rejected.
        key.msaa_samples = 1;
        key.target_format = TextureFormat::Depth24Plus;
        assert!(matches!(
            cache.get_or_create(&device, &key, "bad-target"),
            Err(RendererError::NotSupported(_))
        ));

        // A non-depth depth_format disables depth testing (the wgpu-31
        // replacement for the removed `TextureFormat::Undefined` sentinel).
        key.target_format = TextureFormat::Rgba8Unorm;
        key.depth_format = TextureFormat::Rgba8Unorm;
        assert!(!key.depth_enabled());
        let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let no_depth = cache
            .get_or_create(&device, &key, "no-depth")
            .expect("no-depth pipeline");
        let err = pollster::block_on(guard.pop());
        assert!(err.is_none(), "validation error: {err:?}");
        assert!(cache.contains(&key));
        assert_eq!(cache.get(&key), Some(&no_depth));

        // A vertex-only program may use any target_format (no fragment stage).
        key.material_hash = 9;
        key.depth_format = TextureFormat::Depth24Plus;
        assert!(key.depth_enabled());
        assert!(cache.get_or_create(&device, &key, "vertex-only").is_ok());
    }

    #[test]
    fn pipeline_cache_vertex_layout_variants() {
        let Some((device, _queue)) = test_device() else {
            eprintln!("pipeline_cache_vertex_layout_variants: skipped (no wgpu adapter)");
            return;
        };
        let mut cache = PipelineCache::new();
        cache.register_program(test_material_hash(), test_program(&device, None));

        // The same shader with a different (but still valid) vertex stride is
        // a different pipeline.
        let key_a = test_key(test_vertex_layout());
        let mut key_b = key_a.clone();
        key_b.vertex_layout = VertexLayout::new().with_buffer(
            VertexBufferLayout::new(16, VertexStepMode::Vertex).with_attribute(
                wgpu::VertexAttribute {
                    format: VertexFormat::Float32x2,
                    offset: 0,
                    shader_location: 0,
                },
            ),
        );
        let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let a = cache
            .get_or_create(&device, &key_a, "variant-a")
            .expect("layout A");
        let b = cache
            .get_or_create(&device, &key_b, "variant-b")
            .expect("layout B");
        let err = pollster::block_on(guard.pop());
        assert!(err.is_none(), "validation error: {err:?}");
        assert_ne!(a, b);
        assert_eq!(cache.len(), 2);
    }

    #[test]
    fn pipeline_cache_blend_and_topology_variants() {
        let Some((device, _queue)) = test_device() else {
            eprintln!("pipeline_cache_blend_and_topology_variants: skipped (no wgpu adapter)");
            return;
        };
        let mut cache = PipelineCache::new();
        cache.register_program(test_material_hash(), test_program(&device, None));

        let opaque = test_key(test_vertex_layout());
        let mut blended = opaque.clone();
        blended.blend = Some(BlendState::ALPHA_BLENDING);
        let mut lines = opaque.clone();
        lines.primitive_topology = PrimitiveTopology::LineList;
        let mut no_cull = opaque.clone();
        no_cull.cull_mode = None;

        let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let a = cache
            .get_or_create(&device, &opaque, "opaque")
            .expect("opaque");
        let b = cache
            .get_or_create(&device, &blended, "blended")
            .expect("blended");
        let c = cache
            .get_or_create(&device, &lines, "lines")
            .expect("lines");
        let d = cache
            .get_or_create(&device, &no_cull, "no-cull")
            .expect("no-cull");
        let err = pollster::block_on(guard.pop());
        assert!(err.is_none(), "validation error: {err:?}");

        assert_ne!(a, b);
        assert_ne!(a, c);
        assert_ne!(a, d);
        assert_eq!(cache.len(), 4);
    }
}
