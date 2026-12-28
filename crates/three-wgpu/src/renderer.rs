//! The WebGPU renderer — a Rust port of Three.js r188's
//! [`WebGPURenderer.js`](https://github.com/mrdoob/three.js/blob/r188/src/renderers/webgpu/WebGPURenderer.js)
//! and [`Renderer.js`](https://github.com/mrdoob/three.js/blob/r188/src/renderers/common/Renderer.js).
//!
//! ## Render loop
//!
//! ```text
//! render(scene, camera)
//!   │
//!   ├─ 1. RenderList::build     traverse, frustum-cull, split opaque/transparent
//!   ├─ 2. RenderList::sort      front-to-back opaque, back-to-front transparent
//!   ├─ 3. ShadowPass::render    depth pass for shadow-casting lights
//!   ├─ 4. Main pass             begin render pass, draw each item
//!   └─ 5. Submit                queue.submit(encoder.finish())
//! ```
//!
//! ## Uniform layout
//!
//! The renderer uses the frozen bind-group layout from CONTRACTS.md §9.4
//! (camera / object / material uniform buffers in group 0), with the
//! uniform structs from [`crate::bind_groups`].
//!
//! ## Module ownership
//!
//! The pipeline cache, bind-group cache, render list, render target,
//! shadow pass and MSAA state live in their own modules
//! ([`crate::pipeline_cache`], [`crate::bind_group_cache`],
//! [`crate::render_list`], [`crate::render_target`],
//! [`crate::shadow_pass`], [`crate::msaa`]); this module owns the
//! [`WebGpuRenderer`] orchestrator, [`RendererConfig`] and
//! [`RenderInfo`].

use std::{
    collections::HashMap,
    fmt,
    future::Future,
    mem::size_of,
    time::{SystemTime, UNIX_EPOCH},
};

use three_core::{
    Camera, GeometryHandle, LightHandle, MaterialHandle, ObjectKind, Scene, World,
};
use three_geometries::{Attribute, BufferGeometry, InstancedBufferGeometry};
use three_materials::{
    LineBasicMaterial, LineDashedMaterial, MeshBasicMaterial, MeshLambertMaterial,
    MeshMatcapMaterial, MeshPhongMaterial, MeshPhysicalMaterial, MeshStandardMaterial,
    MeshToonMaterial, PointsMaterial, ShadowMaterial, SpriteMaterial,
};
use three_math::{Color, ColorManagement, ColorSpace, Matrix4, Vector2, Vector4};
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupLayout, BindGroupLayoutDescriptor, BindGroupLayoutEntry,
    BindingType, Buffer, BufferBindingType, BufferDescriptor, BufferUsages, Extent3d, Face,
    IndexFormat, LoadOp, MultisampleState, Operations, PipelineLayout, PipelineLayoutDescriptor,
    PolygonMode, PrimitiveState, PrimitiveTopology, RenderPass, RenderPassColorAttachment,
    RenderPassDepthStencilAttachment, RenderPipeline, RenderPipelineDescriptor, Sampler,
    SamplerBindingType, SamplerDescriptor, ShaderStages, StoreOp, TextureFormat, TextureSampleType,
    TextureUsages, TextureView, TextureViewDimension, TexelCopyBufferInfo, TexelCopyBufferLayout,
    TexelCopyTextureInfo, VertexAttribute, VertexFormat, VertexStepMode,
};

use crate::bind_group_cache::BindGroupCache;
use crate::bind_groups::{CameraUniform, MaterialUniform, ObjectUniform};
use crate::device::{
    Device, RendererError, Surface, create_instance, default_limits, request_adapter,
    request_device, supported_features,
};
use crate::headless::Frame;
use crate::msaa::Msaa;
use crate::pipeline_cache::{PipelineCache, VertexBufferLayout, VertexLayout};
use crate::render_list::{RenderItem, RenderList, batch_instanced};
use crate::render_target::{
    RenderTarget, RenderTargetHandle, RenderTargetOptions, hdr_format_for,
};
use crate::shadow_pass::ShadowPass;

/// The WGSL shader used by the main render pass.
///
/// A compact Lambertian shader: the vertex stage transforms positions by
/// `model` / `view_proj` and passes the world-space normal; the fragment
/// stage applies a fixed directional light plus ambient term, modulated by
/// the material colour. This is the minimal shader needed to produce
/// non-blank pixels for the headless visual-parity harness; the full
/// node-based shader compiler lives in `three-tsl`.
const MAIN_SHADER_WGSL: &str = r"
struct CameraUniform {
    view_proj : mat4x4<f32>,
    view : mat4x4<f32>,
    proj : mat4x4<f32>,
    position : vec4<f32>,
    near_far : vec2<f32>,
    _pad : vec2<f32>,
}

struct ObjectUniform {
    model : mat4x4<f32>,
    model_view : mat4x4<f32>,
    normal : mat4x4<f32>,
    color : vec4<f32>,
    _pad : vec4<f32>,
}

struct MaterialUniform {
    color : vec4<f32>,
    emissive : vec4<f32>,
    roughness_metalness : vec2<f32>,
    opacity_alpha_test : vec2<f32>,
    _pad : vec4<f32>,
}

@group(0) @binding(0) var<uniform> camera : CameraUniform;
@group(0) @binding(1) var<uniform> object : ObjectUniform;
@group(0) @binding(2) var<uniform> material : MaterialUniform;

struct VertexInput {
    @location(0) position : vec3<f32>,
    @location(1) normal : vec3<f32>,
}

struct VertexOutput {
    @builtin(position) clip_pos : vec4<f32>,
    @location(0) world_normal : vec3<f32>,
    @location(1) world_pos : vec3<f32>,
}

@vertex
fn vs_main(input : VertexInput) -> VertexOutput {
    var output : VertexOutput;
    let world_pos = object.model * vec4<f32>(input.position, 1.0);
    output.clip_pos = camera.view_proj * world_pos;
    output.world_normal = normalize((object.normal * vec4<f32>(input.normal, 0.0)).xyz);
    output.world_pos = world_pos.xyz;
    return output;
}

@fragment
fn fs_main(input : VertexOutput) -> @location(0) vec4<f32> {
    let light_dir = normalize(vec3<f32>(0.5, 1.0, 0.75));
    let n = normalize(input.world_normal);
    let diffuse = max(dot(n, light_dir), 0.0);
    let ambient = 0.25;
    let base = material.color.rgb * object.color.rgb;
    let lit = base * (ambient + diffuse) + material.emissive.rgb;
    let alpha = material.color.a * object.color.a;
    return vec4<f32>(lit, alpha);
}
";

/// Storage-backed shader used for instancing and multi-draw-indirect batching.
///
/// Bind group 0 remains the frozen uniform layout. Bind group 1 contains three
/// read-only storage buffers:
///
/// * `draw_ids[instance_index]` selects the per-draw object/material record;
/// * `draw_objects[draw_id]` contains the object's world transform and the
///   material colour (so multi-draw does not depend on `draw_index`);
/// * `instances[instance_index]` contains the local instance transform/colour.
///
/// Nonzero `first_instance` offsets make `instance_index` span the whole batch.
/// The same pipeline therefore serves direct instanced draws and indirect
/// multi-draws without requiring the optional `SHADER_DRAW_INDEX` feature.
const STORAGE_SHADER_WGSL: &str = r"
struct CameraUniform {
    view_proj : mat4x4<f32>,
    view : mat4x4<f32>,
    proj : mat4x4<f32>,
    position : vec4<f32>,
    near_far : vec2<f32>,
    _pad : vec2<f32>,
}

struct ObjectUniform {
    model : mat4x4<f32>,
    model_view : mat4x4<f32>,
    normal : mat4x4<f32>,
    color : vec4<f32>,
    _pad : vec4<f32>,
}

struct MaterialUniform {
    color : vec4<f32>,
    emissive : vec4<f32>,
    roughness_metalness : vec2<f32>,
    opacity_alpha_test : vec2<f32>,
    _pad : vec4<f32>,
}

struct DrawObject {
    object : ObjectUniform,
    material : MaterialUniform,
}

struct InstanceData {
    matrix : mat4x4<f32>,
    color : vec4<f32>,
}

@group(0) @binding(0) var<uniform> camera : CameraUniform;
@group(0) @binding(1) var<uniform> object : ObjectUniform;
@group(0) @binding(2) var<uniform> material : MaterialUniform;

@group(1) @binding(0) var<storage, read> draw_ids : array<u32>;
@group(1) @binding(1) var<storage, read> draw_objects : array<DrawObject>;
@group(1) @binding(2) var<storage, read> instances : array<InstanceData>;

struct VertexInput {
    @location(0) position : vec3<f32>,
    @location(1) normal : vec3<f32>,
}

struct VertexOutput {
    @builtin(position) clip_pos : vec4<f32>,
    @location(0) world_normal : vec3<f32>,
    @location(1) world_pos : vec3<f32>,
    @location(2) base_color : vec4<f32>,
    @location(3) emissive : vec4<f32>,
}

@vertex
fn vs_main(
    input : VertexInput,
    @builtin(instance_index) instance_index : u32,
) -> VertexOutput {
    var output : VertexOutput;
    let draw_object = draw_objects[draw_ids[instance_index]];
    let instance = instances[instance_index];
    let world_pos = draw_object.object.model * instance.matrix * vec4<f32>(input.position, 1.0);
    output.clip_pos = camera.view_proj * world_pos;
    output.world_normal = normalize((draw_object.object.normal * instance.matrix * vec4<f32>(input.normal, 0.0)).xyz);
    output.world_pos = world_pos.xyz;
    output.base_color = draw_object.material.color * draw_object.object.color * instance.color;
    output.emissive = draw_object.material.emissive;
    return output;
}

@fragment
fn fs_main(input : VertexOutput) -> @location(0) vec4<f32> {
    let light_dir = normalize(vec3<f32>(0.5, 1.0, 0.75));
    let n = normalize(input.world_normal);
    let diffuse = max(dot(n, light_dir), 0.0);
    let ambient = 0.25;
    let lit = input.base_color.rgb * (ambient + diffuse) + input.emissive.rgb;
    return vec4<f32>(lit, input.base_color.a);
}
";

/// Renderer configuration.
///
/// The default is 1920×1080, pixel ratio 1.0, all backends,
/// high-performance power preference, 4× MSAA, shadows and multidraw
/// enabled, and shader validation enabled.
#[derive(Clone, Debug)]
pub struct RendererConfig {
    /// The width of the drawing buffer in logical pixels.
    pub width: u32,
    /// The height of the drawing buffer in logical pixels.
    pub height: u32,
    /// The device pixel ratio.
    pub pixel_ratio: f32,
    /// The wgpu backends to enable.
    pub backends: wgpu::Backends,
    /// The power preference for adapter selection.
    pub power_preference: wgpu::PowerPreference,
    /// The MSAA sample count.
    pub msaa_samples: u32,
    /// Whether shadows are enabled.
    pub enable_shadows: bool,
    /// Whether multidraw (indirect) is enabled.
    pub enable_multidraw: bool,
    /// Whether shaders are validated with naga.
    pub shader_validation: bool,
}

impl Default for RendererConfig {
    fn default() -> Self {
        Self {
            width: 1920,
            height: 1080,
            pixel_ratio: 1.0,
            backends: wgpu::Backends::all(),
            power_preference: wgpu::PowerPreference::HighPerformance,
            msaa_samples: 4,
            enable_shadows: true,
            enable_multidraw: true,
            shader_validation: true,
        }
    }
}

/// Native multi-draw feature mask used by wgpu 31.
///
/// wgpu 31 renamed the historical `MULTI_DRAW_INDIRECT` feature to
/// [`wgpu::Features::MULTI_DRAW_INDIRECT_COUNT`]. The latter is optional:
/// `RenderPass::multi_draw_indirect` itself only requires
/// `DownlevelFlags::INDIRECT_EXECUTION`, and wgpu emulates the multi-draw form
/// when this native feature is absent. This alias preserves the task-facing
/// `MULTI_DRAW_INDIRECT` name without pretending that the native feature is
/// required.
pub const MULTI_DRAW_INDIRECT: wgpu::Features = wgpu::Features::MULTI_DRAW_INDIRECT_COUNT;

/// Bytes per object/material dynamic-uniform slot (both offsets are 256-aligned).
const UNIFORM_SLOT_BYTES: u64 = 512;
/// Bytes per non-indexed or indexed indirect argument record.
const INDIRECT_ARGS_SIZE: usize = size_of::<wgpu::util::DrawIndirectArgs>();

/// Capability snapshot controlling indirect and instanced rendering.
///
/// `active` is the strict multi-draw path. The storage-backed direct instanced
/// path only needs `vertex_storage`; devices without it use the legacy uniform
/// pipeline and direct draws.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MultidrawCapabilities {
    /// Whether `RendererConfig::enable_multidraw` (or `set_multidraw`) is on.
    pub enabled: bool,
    /// Whether the adapter supports indirect draw/dispatch execution.
    pub indirect_execution: bool,
    /// Whether the adapter supports storage buffers in vertex shaders.
    pub vertex_storage: bool,
    /// Whether nonzero indirect `first_instance` values are enabled.
    ///
    /// The batching scheme uses `first_instance` to select per-draw data, so
    /// this is required in addition to indirect execution.
    pub first_instance: bool,
    /// Whether the optional native, non-emulated multi-draw feature is enabled.
    pub native: bool,
}

impl MultidrawCapabilities {
    /// Returns `true` when compatible runs may use `multi_draw_indirect`.
    #[must_use]
    pub fn active(&self) -> bool {
        self.enabled && self.indirect_execution && self.vertex_storage && self.first_instance
    }

    /// Returns `true` when the storage-backed direct instanced path is usable.
    #[must_use]
    pub fn storage_instancing(&self) -> bool {
        self.vertex_storage
    }
}

/// Per-draw object and material records uploaded to a storage buffer.
///
/// The nested layout matches the WGSL `DrawObject` struct in
/// [`STORAGE_SHADER_WGSL`]. Keeping material data here means every command in a
/// multi-draw can use different objects without depending on `draw_index`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DrawObject {
    /// Object transform and tint (224 bytes).
    pub object: ObjectUniform,
    /// Material colour and shading parameters (64 bytes).
    pub material: MaterialUniform,
}

impl DrawObject {
    /// The WGSL struct size in bytes.
    pub const SIZE: usize = 288;

    /// Creates a record from object and material uniforms.
    #[must_use]
    pub const fn new(object: ObjectUniform, material: MaterialUniform) -> Self {
        Self { object, material }
    }
}

/// A column-major 4×4 matrix with WGSL `mat4x4` alignment.
///
/// [`Matrix4`] is the Three.js-compatible CPU representation; this wrapper
/// adds the 16-byte alignment required for an element of a WGSL storage array.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct InstanceMatrix {
    /// Column-major matrix elements.
    pub matrix: Matrix4,
}

impl InstanceMatrix {
    /// The WGSL matrix size in bytes.
    pub const SIZE: usize = 64;

    /// Creates an instance matrix from `matrix`.
    #[must_use]
    pub const fn new(matrix: Matrix4) -> Self {
        Self { matrix }
    }

    /// Creates the identity instance matrix.
    #[must_use]
    pub const fn identity() -> Self {
        Self::new(Matrix4::IDENTITY)
    }
}

/// Per-instance transform and colour in a storage-backed draw.
///
/// The 80-byte layout matches the WGSL `InstanceData` struct. A white, opaque
/// colour is used when a geometry has no `instanceColor` attribute.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct InstanceData {
    /// Local instance transform.
    pub matrix: InstanceMatrix,
    /// Instance tint (rgb) and opacity (a).
    pub color: Vector4,
}

impl InstanceData {
    /// The WGSL struct size in bytes.
    pub const SIZE: usize = 80;

    /// Creates instance data with an opaque white colour.
    #[must_use]
    pub const fn from_matrix(matrix: Matrix4) -> Self {
        Self {
            matrix: InstanceMatrix::new(matrix),
            color: Vector4::new(1.0, 1.0, 1.0, 1.0),
        }
    }
}

/// Render-related statistics for the current frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RenderInfoRender {
    /// The number of render calls since the app started.
    pub calls: u32,
    /// The number of render calls in the current frame.
    pub frame_calls: u32,
    /// The number of draw calls in the current frame.
    pub draw_calls: u32,
    /// The number of rendered triangles in the current frame.
    pub triangles: u32,
    /// The number of rendered points in the current frame.
    pub points: u32,
    /// The number of rendered lines in the current frame.
    pub lines: u32,
}

/// Compute-related statistics for the current frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RenderInfoCompute {
    /// The number of compute calls since the app started.
    pub calls: u32,
    /// The number of compute calls in the current frame.
    pub frame_calls: u32,
}

/// Memory-related statistics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RenderInfoMemory {
    /// The number of active geometries.
    pub geometries: u32,
    /// The number of active textures.
    pub textures: u32,
    /// The number of active programs.
    pub programs: u32,
    /// The total allocated memory in bytes.
    pub total: u64,
}

/// A series of statistical information about the GPU memory and the
/// rendering process. Mirrors Three.js `Info`.
#[derive(Clone, Debug, Default)]
pub struct RenderInfo {
    /// Whether frame metrics are reset at the start of each frame.
    pub auto_reset: bool,
    /// The current frame ID.
    pub frame: u32,
    /// The number of render and compute calls since the app started.
    pub calls: u32,
    /// Render-related metrics.
    pub render: RenderInfoRender,
    /// Compute-related metrics.
    pub compute: RenderInfoCompute,
    /// Memory-related metrics.
    pub memory: RenderInfoMemory,
}

impl RenderInfo {
    /// Creates a new, zeroed info with `auto_reset = true`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            auto_reset: true,
            ..Default::default()
        }
    }

    /// Resets the per-frame counters.
    pub fn reset(&mut self) {
        self.render = RenderInfoRender::default();
        self.compute = RenderInfoCompute::default();
    }

    /// Called at the start of a frame when `auto_reset` is set.
    pub fn begin_frame(&mut self) {
        if self.auto_reset {
            self.reset();
        }
        self.frame = self.frame.wrapping_add(1);
    }
}

/// GPU-side geometry buffers (interleaved position + normal).
#[derive(Clone, Debug)]
pub struct GeometryGpu {
    /// The interleaved vertex buffer (position + normal).
    pub vertex_buffer: Buffer,
    /// The optional index buffer.
    pub index_buffer: Option<Buffer>,
    /// The index format.
    pub index_format: IndexFormat,
    /// The vertex count.
    pub vertex_count: u32,
    /// The index count.
    pub index_count: u32,
}

/// Per-frame draw statistics accumulated across all three render buckets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct DrawStats {
    /// Rendered triangles, including all instances.
    triangles: u32,
    /// Multi-draw commands (not single direct draws).
    batches: u32,
    /// Render items submitted by those multi-draw commands.
    indirect_draws: u32,
    /// Total instances across direct and indirect draws.
    instances: u32,
}

impl DrawStats {
    /// Adds `other` using saturating statistics arithmetic.
    fn accumulate(&mut self, other: Self) {
        self.triangles = self.triangles.saturating_add(other.triangles);
        self.batches = self.batches.saturating_add(other.batches);
        self.indirect_draws = self.indirect_draws.saturating_add(other.indirect_draws);
        self.instances = self.instances.saturating_add(other.instances);
    }
}

/// The WebGPU renderer.
pub struct WebGpuRenderer {
    /// The device bundle.
    pub device: Device,
    /// The default queue.
    pub queue: wgpu::Queue,
    /// The surface, if rendering to a window.
    pub surface: Option<Surface>,
    /// The surface configuration.
    pub config: wgpu::SurfaceConfiguration,
    /// The pipeline cache.
    pub pipelines: PipelineCache,
    /// The bind-group cache.
    pub bind_groups: BindGroupCache,
    /// The render list.
    pub render_list: RenderList,
    /// The shadow pass.
    pub shadow_pass: ShadowPass,
    /// The render target.
    pub render_target: RenderTarget,
    /// The MSAA state.
    pub msaa: Msaa,
    /// The width in logical pixels.
    pub width: u32,
    /// The height in logical pixels.
    pub height: u32,
    /// The device pixel ratio.
    pub pixel_ratio: f32,
    /// The clear colour.
    pub clear_color: Color,
    /// The clear alpha (stored separately because [`Color`] is RGB-only).
    pub clear_alpha: f32,
    /// Whether to clear automatically before each render.
    pub auto_clear: bool,
    /// Render statistics.
    pub info: RenderInfo,
    /// The tone mapping operator applied to the final output
    /// (upstream `renderer.toneMapping`, default `NoToneMapping`).
    pub tone_mapping: ToneMappingMode,
    /// The tone mapping exposure (upstream `renderer.toneMappingExposure`,
    /// default `1.0`).
    pub tone_mapping_exposure: f32,
    /// The output colour space of the default framebuffer
    /// (upstream `renderer.outputColorSpace`, default `SRGBColorSpace`).
    pub output_color_space: ColorSpace,
    // --- internal state ---
    pipeline: Option<RenderPipeline>,
    bind_group_layout: Option<BindGroupLayout>,
    pipeline_layout: Option<PipelineLayout>,
    storage_bind_group_layout: Option<BindGroupLayout>,
    camera_buffer: Option<Buffer>,
    dynamic_uniform_buffer: Option<Buffer>,
    dynamic_uniform_slots: usize,
    draw_id_buffer: Option<Buffer>,
    draw_object_buffer: Option<Buffer>,
    instance_data_buffer: Option<Buffer>,
    indirect_buffer: Option<Buffer>,
    bind_group: Option<BindGroup>,
    storage_bind_group: Option<BindGroup>,
    readback_buffer: Option<Buffer>,
    geometry_cache: HashMap<GeometryHandle, GeometryGpu>,
    draw_ids: Vec<u32>,
    draw_objects: Vec<DrawObject>,
    instance_data: Vec<InstanceData>,
    indirect_data: Vec<u8>,
    multidraw_capabilities: MultidrawCapabilities,
    storage_pipeline: bool,
    frame_batches: u32,
    frame_indirect_draws: u32,
    frame_instances: u32,
    colour_format: TextureFormat,
    sort_objects: bool,
    disposed: bool,
    // --- HDR output (tone mapping) state ---
    hdr_target: Option<RenderTarget>,
    post_pipeline: Option<RenderPipeline>,
    post_pipeline_layout: Option<PipelineLayout>,
    post_bind_group_layout: Option<BindGroupLayout>,
    post_bind_group: Option<BindGroup>,
    post_uniform_buffer: Option<Buffer>,
    post_sampler: Option<Sampler>,
}

#[allow(
    clippy::missing_fields_in_debug,
    reason = "concise debug output; wgpu handles are not meaningfully printable"
)]
impl fmt::Debug for WebGpuRenderer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WebGpuRenderer")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("pixel_ratio", &self.pixel_ratio)
            .field("msaa", &self.msaa)
            .field("info", &self.info)
            .finish()
    }
}

/// Creates a device with the optional native features required by batching.
///
/// `Device::new` deliberately requests only the WebGPU feature mask. Multi-draw
/// count is a native-only wgpu feature, so the renderer performs the same
/// adapter/device sequence itself and adds it only when both enabled and
/// supported. `INDIRECT_FIRST_INSTANCE` is already part of the WebGPU mask but
/// is included explicitly to make the batching requirement self-documenting.
fn create_renderer_device(config: &RendererConfig) -> Result<Device, RendererError> {
    let instance = create_instance(config.backends);
    let adapter = request_adapter(&instance, config.backends, config.power_preference)?;
    let mut features = supported_features(&adapter);
    if config.enable_multidraw {
        let optional = wgpu::Features::INDIRECT_FIRST_INSTANCE | MULTI_DRAW_INDIRECT;
        features |= adapter.features() & optional;
    }
    let limits = default_limits();
    let (inner, queue) = request_device(&adapter, features, limits.clone())?;
    let info = adapter.get_info();
    Ok(Device::from_parts(
        inner, adapter, instance, queue, features, limits, info,
    ))
}

/// Creates bind group 1 for the storage-backed instancing shader.
fn create_storage_bind_group_layout(device: &Device) -> BindGroupLayout {
    let entries = [0u32, 1, 2].map(|binding| BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::VERTEX,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    });
    device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("three-rs instancing storage bgl"),
        entries: &entries,
    })
}

/// Returns a replacement buffer only when `required_bytes` exceeds the current
/// allocation. `usage` is combined with `COPY_DST` for CPU uploads.
fn ensure_gpu_buffer(
    device: &Device,
    current: Option<&Buffer>,
    required_bytes: u64,
    usage: BufferUsages,
    label: &'static str,
) -> Result<Option<Buffer>, RendererError> {
    if let Some(current) = current
        && current.size() >= required_bytes
    {
        return Ok(None);
    }
    if required_bytes == 0 || required_bytes > device.limits.max_buffer_size {
        return Err(RendererError::InvalidState(format!(
            "invalid GPU buffer capacity {required_bytes} bytes"
        )));
    }
    Ok(Some(device.create_buffer(&BufferDescriptor {
        label: Some(label),
        size: required_bytes,
        usage: usage | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })))
}

impl WebGpuRenderer {
    /// Creates a new renderer from a configuration.
    #[allow(
        clippy::unused_async,
        clippy::unused_async_trait_impl,
        reason = "CONTRACTS.md §10.1 freezes `new` as an async constructor"
    )]
    pub async fn new(config: RendererConfig) -> Result<Self, RendererError> {
        let device = create_renderer_device(&config)?;
        Self::from_device(device, config, None)
    }

    /// Creates a new headless renderer (no surface).
    pub fn new_headless(width: u32, height: u32) -> Result<Self, RendererError> {
        let config = RendererConfig {
            width,
            height,
            backends: wgpu::Backends::VULKAN | wgpu::Backends::DX12 | wgpu::Backends::GL,
            power_preference: wgpu::PowerPreference::LowPower,
            ..RendererConfig::default()
        };
        let device = create_renderer_device(&config)?;
        Self::from_device(device, config, None)
    }

    /// Creates a renderer from an existing device.
    pub fn from_device(
        device: Device,
        config: RendererConfig,
        surface: Option<Surface>,
    ) -> Result<Self, RendererError> {
        let width = config.width.max(1);
        let height = config.height.max(1);
        let downlevel = device.adapter.get_downlevel_capabilities();
        let multidraw_capabilities = MultidrawCapabilities {
            enabled: config.enable_multidraw,
            indirect_execution: downlevel
                .flags
                .contains(wgpu::DownlevelFlags::INDIRECT_EXECUTION),
            vertex_storage: downlevel
                .flags
                .contains(wgpu::DownlevelFlags::VERTEX_STORAGE),
            first_instance: device
                .features
                .contains(wgpu::Features::INDIRECT_FIRST_INSTANCE),
            native: device.features.contains(MULTI_DRAW_INDIRECT),
        };
        let colour_format = match &surface {
            Some(surface) => {
                let capabilities = surface.get_capabilities(&device.adapter);
                capabilities
                    .formats
                    .first()
                    .copied()
                    .unwrap_or(TextureFormat::Rgba8Unorm)
            }
            None => TextureFormat::Rgba8Unorm,
        };

        let msaa = Msaa::new(config.msaa_samples);
        let render_target = RenderTarget::new(&device, width, height, colour_format, msaa.samples);

        let surface_config = wgpu::SurfaceConfiguration {
            usage: TextureUsages::RENDER_ATTACHMENT,
            format: colour_format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width,
            height,
            present_mode: wgpu::PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode: wgpu::CompositeAlphaMode::Auto,
            view_formats: Vec::new(),
        };

        if let Some(surface) = &surface {
            surface.configure(&device.inner, &surface_config);
        }

        let shadow_pass = ShadowPass::new(&device, width, height);
        let queue = device.queue.clone();
        let renderer = Self {
            device,
            queue,
            surface,
            config: surface_config,
            pipelines: PipelineCache::new(),
            bind_groups: BindGroupCache::new(),
            render_list: RenderList::new(),
            shadow_pass,
            render_target,
            msaa,
            width,
            height,
            pixel_ratio: config.pixel_ratio.max(1e-6),
            clear_color: Color::new_hex(0x00_00_00),
            clear_alpha: 1.0,
            auto_clear: true,
            info: RenderInfo::new(),
            pipeline: None,
            bind_group_layout: None,
            pipeline_layout: None,
            storage_bind_group_layout: None,
            camera_buffer: None,
            dynamic_uniform_buffer: None,
            dynamic_uniform_slots: 0,
            draw_id_buffer: None,
            draw_object_buffer: None,
            instance_data_buffer: None,
            indirect_buffer: None,
            bind_group: None,
            storage_bind_group: None,
            readback_buffer: None,
            geometry_cache: HashMap::new(),
            draw_ids: Vec::new(),
            draw_objects: Vec::new(),
            instance_data: Vec::new(),
            indirect_data: Vec::new(),
            multidraw_capabilities,
            storage_pipeline: false,
            frame_batches: 0,
            frame_indirect_draws: 0,
            frame_instances: 0,
            colour_format,
            sort_objects: true,
            disposed: false,
            tone_mapping: ToneMappingMode::None,
            tone_mapping_exposure: 1.0,
            output_color_space: ColorSpace::Srgb,
            hdr_target: None,
            post_pipeline: None,
            post_pipeline_layout: None,
            post_bind_group_layout: None,
            post_bind_group: None,
            post_uniform_buffer: None,
            post_sampler: None,
        };
        Ok(renderer)
    }

    /// Sets the renderer size in logical pixels.
    pub fn set_size(&mut self, width: u32, height: u32) {
        let width = width.max(1);
        let height = height.max(1);
        self.width = width;
        self.height = height;
        let drawing_width = (f64::from(width) * f64::from(self.pixel_ratio)) as u32;
        let drawing_height = (f64::from(height) * f64::from(self.pixel_ratio)) as u32;
        self.render_target
            .resize(&self.device, drawing_width.max(1), drawing_height.max(1));
        self.invalidate_hdr_target();
        self.config.width = drawing_width.max(1);
        self.config.height = drawing_height.max(1);
        if let Some(surface) = &self.surface {
            let mut config = self.config.clone();
            config.width = drawing_width.max(1);
            config.height = drawing_height.max(1);
            surface.configure(&self.device.inner, &config);
        }
    }

    /// Sets the device pixel ratio.
    pub fn set_pixel_ratio(&mut self, ratio: f32) {
        self.pixel_ratio = ratio.max(1e-6);
        let drawing_width = (f64::from(self.width) * f64::from(self.pixel_ratio)) as u32;
        let drawing_height = (f64::from(self.height) * f64::from(self.pixel_ratio)) as u32;
        self.render_target
            .resize(&self.device, drawing_width.max(1), drawing_height.max(1));
        self.invalidate_hdr_target();
    }

    /// Sets the clear colour and alpha.
    pub fn set_clear_color(&mut self, color: Color, alpha: f32) {
        self.clear_color = Color::new_rgb(color.r, color.g, color.b);
        self.clear_alpha = alpha.clamp(0.0, 1.0);
    }

    /// Sets whether to clear automatically before each render.
    pub fn set_auto_clear(&mut self, value: bool) {
        self.auto_clear = value;
    }

    /// Sets whether objects are sorted.
    pub fn set_sort_objects(&mut self, value: bool) {
        self.sort_objects = value;
    }

    /// Enables or disables multi-draw-indirect batching at runtime.
    ///
    /// Disabling batching does not disable storage-backed instancing. Direct
    /// draws remain available on every device, including devices that lack
    /// indirect execution or nonzero `first_instance` support.
    pub fn set_multidraw(&mut self, enabled: bool) {
        self.multidraw_capabilities.enabled = enabled;
    }

    /// Returns the current multi-draw capability snapshot.
    #[must_use]
    pub fn multidraw_capabilities(&self) -> MultidrawCapabilities {
        self.multidraw_capabilities
    }

    /// Returns `true` when compatible runs will be submitted indirectly.
    #[must_use]
    pub fn multidraw_active(&self) -> bool {
        self.multidraw_capabilities.active()
    }

    /// Returns `true` when the device supports multi-draw, ignoring the
    /// renderer's runtime enable flag.
    #[must_use]
    pub fn multidraw_supported(&self) -> bool {
        self.multidraw_capabilities.indirect_execution
            && self.multidraw_capabilities.vertex_storage
            && self.multidraw_capabilities.first_instance
    }

    /// Returns `true` when the optional native multi-draw feature is enabled.
    ///
    /// `false` does not disable batching: wgpu emulates multi-draw on devices
    /// without `MULTI_DRAW_INDIRECT_COUNT`.
    #[must_use]
    pub fn native_multidraw_supported(&self) -> bool {
        self.multidraw_capabilities.native
    }

    /// Returns the number of multi-draw commands in the last rendered frame.
    #[must_use]
    pub fn frame_batches(&self) -> u32 {
        self.frame_batches
    }

    /// Returns the number of render items submitted by multi-draw in the last
    /// rendered frame. Single-item runs use direct draws and are not counted.
    #[must_use]
    pub fn frame_indirect_draws(&self) -> u32 {
        self.frame_indirect_draws
    }

    /// Returns the total number of instances drawn in the last frame.
    #[must_use]
    pub fn frame_instances(&self) -> u32 {
        self.frame_instances
    }

    /// Returns the drawing buffer width.
    #[must_use]
    pub fn drawing_buffer_width(&self) -> u32 {
        (f64::from(self.width) * f64::from(self.pixel_ratio)) as u32
    }

    /// Returns the drawing buffer height.
    #[must_use]
    pub fn drawing_buffer_height(&self) -> u32 {
        (f64::from(self.height) * f64::from(self.pixel_ratio)) as u32
    }

    /// Returns the current render target.
    #[must_use]
    pub fn get_render_target(&self) -> &RenderTarget {
        &self.render_target
    }

    /// Sets the render target (currently only the offscreen target is supported).
    pub fn set_render_target(&mut self, _target: Option<RenderTargetHandle>) {
        // TODO: support named render targets.
    }

    /// Sets the viewport.
    pub fn set_viewport(&mut self, _x: u32, _y: u32, _w: u32, _h: u32) {
        // TODO: viewport state.
    }

    /// Sets the scissor rectangle.
    pub fn set_scissor(&mut self, _x: u32, _y: u32, _w: u32, _h: u32) {
        // TODO: scissor state.
    }

    /// Renders the scene with the given camera.
    ///
    /// The caller must have called `scene.update_matrix_world(true)` and
    /// `camera.update_projection_matrix()` / `camera.update_matrix_world_inverse()`
    /// before this call.
    pub fn render(&mut self, scene: &Scene, camera: &Camera) -> Result<(), RendererError> {
        if self.disposed {
            return Err(RendererError::InvalidState(
                "renderer has been disposed".to_string(),
            ));
        }

        self.ensure_pipeline();
        self.ensure_bind_group()?;

        // 1. Build the render list.
        self.render_list.build(scene, camera, &self.device);
        if self.sort_objects {
            self.render_list.sort();
        }

        // Statistics.
        self.info.begin_frame();
        self.info.calls = self.info.calls.wrapping_add(1);
        self.info.render.calls = self.info.render.calls.wrapping_add(1);
        self.info.render.frame_calls = self.info.render.frame_calls.wrapping_add(1);

        // 2. Update the camera uniform.
        self.update_camera_uniform(camera);

        // Collect the items (avoids borrow conflicts with the render pass).
        let opaque = self.render_list.opaque.clone();
        let transparent = self.render_list.transparent.clone();
        let transmissive = self.render_list.transmissive.clone();
        let total_slots = u32::try_from(self.render_list.len()).map_err(|_| {
            RendererError::InvalidState("render list exceeds the u32 draw-item limit".to_string())
        })?;
        self.ensure_uniform_capacity(total_slots as usize)?;

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("three-rs frame"),
            });

        // 3. Shadow pass.
        let lights = collect_lights(scene);
        self.shadow_pass.render(&mut encoder, scene, &lights, camera);

        // 4. Main pass. When an output transform is active the scene is
        // rendered into an internal floating-point (HDR) target and a
        // fullscreen post pass applies exposure + tone mapping + colour-space
        // conversion before the 8-bit default framebuffer (mirrors Three.js
        // `Renderer.js#needsFrameBufferTarget`). The views are cloned so the
        // render pass does not borrow `self.render_target` while `draw_list`
        // mutably borrows `self`.
        let clear = self.clear_color_wgpu();
        let mut next_slot = 0u32;
        let stats = if self.needs_output_transform() {
            self.ensure_hdr_target();
            self.ensure_post_pipeline();
            self.ensure_post_bind_group()?;
            let (colour_view, depth_view, resolve_target) = self.hdr_views();
            let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("three-rs main hdr"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &colour_view,
                    depth_slice: None,
                    resolve_target: resolve_target.as_ref(),
                    ops: Operations {
                        load: LoadOp::Clear(clear),
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: depth_view.as_ref().map(|view| {
                    RenderPassDepthStencilAttachment {
                        view,
                        depth_ops: Some(Operations {
                            load: LoadOp::Clear(1.0),
                            store: StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }
                }),
                ..Default::default()
            });
            let stats = self.draw_scene(
                &mut render_pass,
                scene,
                camera,
                &opaque,
                &transparent,
                &transmissive,
                &mut next_slot,
            )?;
            drop(render_pass);
            self.render_post_pass(&mut encoder)?;
            stats
        } else {
            let colour_view = self.render_target.view.clone();
            let depth_view = self.render_target.depth_view.clone();
            let resolve_target = self.render_target.resolve_target.clone();
            let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("three-rs main"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &colour_view,
                    depth_slice: None,
                    resolve_target: resolve_target.as_ref(),
                    ops: Operations {
                        load: LoadOp::Clear(clear),
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: depth_view.as_ref().map(|view| {
                    RenderPassDepthStencilAttachment {
                        view,
                        depth_ops: Some(Operations {
                            load: LoadOp::Clear(1.0),
                            store: StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }
                }),
                ..Default::default()
            });
            let stats = self.draw_scene(
                &mut render_pass,
                scene,
                camera,
                &opaque,
                &transparent,
                &transmissive,
                &mut next_slot,
            )?;
            drop(render_pass);
            stats
        };

        self.queue.submit(Some(encoder.finish()));

        let actual_draw_calls = total_slots
            .saturating_sub(stats.indirect_draws)
            .saturating_add(stats.batches);
        self.info
            .render
            .draw_calls
            .wrapping_add_assign(actual_draw_calls);
        self.info
            .render
            .triangles
            .wrapping_add_assign(stats.triangles);
        self.frame_batches = stats.batches;
        self.frame_indirect_draws = stats.indirect_draws;
        self.frame_instances = stats.instances;
        self.info.memory.geometries = self.geometry_cache.len() as u32;
        self.info.memory.programs = self.pipelines.len() as u32;

        Ok(())
    }

    /// Async variant of [`WebGpuRenderer::render`].
    pub fn render_async(
        &mut self,
        scene: &Scene,
        camera: &Camera,
    ) -> impl Future<Output = Result<(), RendererError>> {
        std::future::ready(self.render(scene, camera))
    }

    /// Reads back the colour buffer as RGBA8 bytes.
    ///
    /// The GPU-side rows are padded to a 256-byte multiple (the
    /// `COPY_BUFFER_ALIGNMENT` requirement of `copy_texture_to_buffer`);
    /// the returned Vec is tightly packed RGBA8.
    pub fn read_pixels(&mut self) -> Result<Vec<u8>, RendererError> {
        let width = self.render_target.width;
        let height = self.render_target.height;
        let row_bytes = u64::from(width) * 4;
        // `bytes_per_row` must be a multiple of 256.
        let bytes_per_row = row_bytes.div_ceil(256) * 256;
        let buffer_size = bytes_per_row * u64::from(height);

        let buffer = self.device.create_buffer(&BufferDescriptor {
            label: Some("three-rs readback"),
            size: buffer_size,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("three-rs readback"),
            });
        // Resolve the readback texture (the single-sample resolve target when
        // MSAA is active, otherwise the colour texture itself).
        let readback_texture = self
            .render_target
            .resolve_target
            .as_ref()
            .map_or_else(|| self.render_target.texture.clone(), |view| view.texture().clone());
        encoder.copy_texture_to_buffer(
            TexelCopyTextureInfo {
                texture: &readback_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            TexelCopyBufferInfo {
                buffer: &buffer,
                layout: TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(u32::try_from(bytes_per_row).unwrap_or(0)),
                    rows_per_image: Some(height),
                },
            },
            Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(Some(encoder.finish()));

        // Map and read. `PollType::wait_indefinitely` blocks until the
        // submission completes *and* the mapping callback fires; a plain
        // `Poll` would return immediately and `recv()` would then deadlock.
        let buffer_slice = buffer.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        buffer_slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        let _ = self
            .device
            .inner
            .poll(wgpu::PollType::wait_indefinitely());
        let map_result = receiver
            .recv()
            .map_err(|_| RendererError::Gpu("map callback channel closed".to_string()))?;
        map_result
            .map_err(|error| RendererError::Gpu(format!("buffer map failed: {error}")))?;

        let data = {
            let view = buffer_slice
                .get_mapped_range()
                .map_err(|error| RendererError::Gpu(format!("buffer map failed: {error}")))?;
            let source = view.as_ref();
            // De-pad: copy `row_bytes` from each padded GPU row into the
            // tightly-packed output.
            let mut bytes = vec![0u8; (row_bytes * u64::from(height)) as usize];
            for row in 0..height {
                let src_start = (u64::from(row) * bytes_per_row) as usize;
                let src_end = src_start + row_bytes as usize;
                let dst_start = (u64::from(row) * row_bytes) as usize;
                let dst_end = dst_start + row_bytes as usize;
                if src_end <= source.len() && dst_end <= bytes.len() {
                    bytes[dst_start..dst_end].copy_from_slice(&source[src_start..src_end]);
                }
            }
            drop(view);
            bytes
        };
        buffer.unmap();
        self.readback_buffer = Some(buffer);
        Ok(data)
    }

    /// Captures the current frame as a [`Frame`].
    pub fn capture_frame(&mut self) -> Result<Frame, RendererError> {
        let rgba = self.read_pixels()?;
        let timestamp_ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos());
        Ok(Frame {
            width: self.render_target.width,
            height: self.render_target.height,
            rgba,
            timestamp_ns,
        })
    }

    /// Disposes the renderer, freeing GPU resources.
    pub fn dispose(&mut self) {
        if self.disposed {
            return;
        }
        self.pipelines.clear();
        self.bind_groups.clear();
        self.geometry_cache.clear();
        self.pipeline = None;
        self.bind_group_layout = None;
        self.pipeline_layout = None;
        self.storage_bind_group_layout = None;
        self.camera_buffer = None;
        self.dynamic_uniform_buffer = None;
        self.dynamic_uniform_slots = 0;
        self.draw_id_buffer = None;
        self.draw_object_buffer = None;
        self.instance_data_buffer = None;
        self.indirect_buffer = None;
        self.bind_group = None;
        self.storage_bind_group = None;
        self.readback_buffer = None;
        self.draw_ids.clear();
        self.draw_objects.clear();
        self.instance_data.clear();
        self.indirect_data.clear();
        self.frame_batches = 0;
        self.frame_indirect_draws = 0;
        self.frame_instances = 0;
        self.hdr_target = None;
        self.post_pipeline = None;
        self.post_pipeline_layout = None;
        self.post_bind_group_layout = None;
        self.post_bind_group = None;
        self.post_uniform_buffer = None;
        self.post_sampler = None;
        self.disposed = true;
    }

    /// Returns `true` if the renderer has been disposed.
    #[must_use]
    pub fn is_disposed(&self) -> bool {
        self.disposed
    }

    /// Sets the tone mapping operator (upstream `renderer.toneMapping`).
    ///
    /// When the operator is not [`ToneMappingMode::None`] the scene is rendered
    /// into an internal floating-point (HDR) target and a fullscreen pass
    /// applies `toneMappingExposure` + the operator before the 8-bit default
    /// framebuffer. The default is [`ToneMappingMode::None`].
    pub fn set_tone_mapping(&mut self, mode: ToneMappingMode) {
        self.tone_mapping = mode;
    }

    /// Returns the current tone mapping operator.
    #[must_use]
    pub const fn tone_mapping(&self) -> ToneMappingMode {
        self.tone_mapping
    }

    /// Sets the tone mapping exposure (upstream `renderer.toneMappingExposure`).
    ///
    /// The default is `1.0`. Values are not clamped; negative exposures are
    /// allowed and produce a black image for the non-linear operators.
    pub fn set_tone_mapping_exposure(&mut self, exposure: f32) {
        self.tone_mapping_exposure = exposure;
    }

    /// Returns the current tone mapping exposure.
    #[must_use]
    pub const fn tone_mapping_exposure(&self) -> f32 {
        self.tone_mapping_exposure
    }

    /// Sets the output colour space of the default framebuffer
    /// (upstream `renderer.outputColorSpace`).
    ///
    /// The default is [`ColorSpace::Srgb`]. When the working colour space
    /// differs, the HDR output pass applies the linear sRGB → sRGB transfer
    /// function after tone mapping.
    pub fn set_output_color_space(&mut self, space: ColorSpace) {
        self.output_color_space = space;
    }

    /// Returns the current output colour space.
    #[must_use]
    pub const fn output_color_space(&self) -> ColorSpace {
        self.output_color_space
    }

    /// Returns `true` when the final output requires a tone mapping /
    /// colour-space pass.
    ///
    /// Mirrors Three.js `Renderer.js#needsFrameBufferTarget`: the pass is
    /// required when tone mapping is active or when the output colour space
    /// differs from the working colour space.
    #[must_use]
    pub fn needs_output_transform(&self) -> bool {
        self.tone_mapping != ToneMappingMode::None || self.srgb_output()
    }

    /// Returns `true` when the output pass must encode linear sRGB → sRGB.
    ///
    /// Only [`ColorSpace::Srgb`] is supported; every other colour space is
    /// treated as the working (linear sRGB) space.
    #[must_use]
    pub fn srgb_output(&self) -> bool {
        self.output_color_space == ColorSpace::Srgb
            && ColorManagement::working_color_space() != ColorSpace::Srgb
    }

    // --- internal ---

    fn clear_color_wgpu(&self) -> wgpu::Color {
        wgpu::Color {
            r: f64::from(self.clear_color.r),
            g: f64::from(self.clear_color.g),
            b: f64::from(self.clear_color.b),
            a: f64::from(self.clear_alpha),
        }
    }

    /// Drops the internal HDR target and invalidates the post-process bind
    /// group.
    ///
    /// Called by [`WebGpuRenderer::set_size`] / [`WebGpuRenderer::set_pixel_ratio`];
    /// the target is recreated lazily on the next [`WebGpuRenderer::render`].
    fn invalidate_hdr_target(&mut self) {
        self.hdr_target = None;
        self.post_bind_group = None;
    }

    /// Ensures the internal floating-point (HDR) render target exists at the
    /// current drawing-buffer size.
    ///
    /// The target is recreated when the size or MSAA sample count changes. The
    /// colour format is selected with [`hdr_format_for`] (preferring
    /// `rgba16float`, falling back to `rgba32float` and then `rgba8unorm`).
    fn ensure_hdr_target(&mut self) {
        let width = self.drawing_buffer_width().max(1);
        let height = self.drawing_buffer_height().max(1);
        let samples = self.msaa.samples.max(1);
        let needs_recreate = self.hdr_target.as_ref().is_none_or(|target| {
            target.width != width
                || target.height != height
                || target.sample_count != samples
        });
        if !needs_recreate {
            return;
        }
        let format = hdr_format_for(&self.device.adapter);
        let target = RenderTarget::new_with_options(
            &self.device,
            RenderTargetOptions {
                width,
                height,
                format,
                sample_count: samples,
                ..RenderTargetOptions::default()
            },
        );
        self.hdr_target = Some(target);
        // The bind group holds a reference to the old texture view.
        self.post_bind_group = None;
    }

    /// Returns the colour / depth / resolve views of the internal HDR target.
    ///
    /// Falls back to the default render target when no HDR target exists
    /// (which can only happen if [`WebGpuRenderer::render`] is called with an
    /// output transform after a manual field reset).
    fn hdr_views(&self) -> (TextureView, Option<TextureView>, Option<TextureView>) {
        match &self.hdr_target {
            Some(target) => (
                target.view.clone(),
                target.resolve_target.clone(),
                target.depth_view.clone(),
            ),
            None => (
                self.render_target.view.clone(),
                self.render_target.resolve_target.clone(),
                self.render_target.depth_view.clone(),
            ),
        }
    }

    /// Lazily creates the fullscreen post-process pipeline.
    ///
    /// The pipeline renders a single fullscreen triangle into the 8-bit
    /// default framebuffer; its target format is the renderer's colour format
    /// and its multisample count matches the default render target.
    fn ensure_post_pipeline(&mut self) {
        if self.post_pipeline.is_some() {
            return;
        }
        let device = &self.device;
        let shader = device.create_shader_module_from_wgsl("three-rs post", POST_SHADER_WGSL);
        let bind_group_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("three-rs post bgl"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: false },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Sampler(SamplerBindingType::NonFiltering),
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("three-rs post layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("three-rs post"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: self.colour_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: PrimitiveState {
                topology: PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: None,
            multisample: MultisampleState {
                count: self.msaa.samples.max(1),
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview_mask: None,
            cache: None,
        });
        self.post_bind_group_layout = Some(bind_group_layout);
        self.post_pipeline_layout = Some(pipeline_layout);
        self.post_pipeline = Some(pipeline);
    }

    /// Lazily creates the post-process bind group (uniform buffer + HDR
    /// texture view + nearest sampler).
    fn ensure_post_bind_group(&mut self) -> Result<(), RendererError> {
        if self.post_bind_group.is_some() {
            return Ok(());
        }
        let bind_group_layout = self
            .post_bind_group_layout
            .clone()
            .ok_or_else(|| RendererError::InvalidState("post pipeline not initialised".to_string()))?;
        let hdr_view = self
            .hdr_target
            .as_ref()
            .ok_or_else(|| RendererError::InvalidState("HDR target not initialised".to_string()))?
            .sample_view()
            .clone();
        let device = &self.device;
        let uniform_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("three-rs post uniform"),
            size: PostUniform::SIZE as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("three-rs post sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            lod_min_clamp: 0.0,
            lod_max_clamp: 32.0,
            compare: None,
            anisotropy_clamp: 1,
            border_color: None,
        });
        let bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("three-rs post bg"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&hdr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });
        self.post_uniform_buffer = Some(uniform_buffer);
        self.post_sampler = Some(sampler);
        self.post_bind_group = Some(bind_group);
        Ok(())
    }

    /// Renders the fullscreen tone-mapping pass into the default render
    /// target.
    ///
    /// The pass samples the resolved HDR target, applies
    /// `toneMappingExposure` + [`ToneMappingMode`] and optionally encodes
    /// linear sRGB → sRGB. Alpha is preserved (clamped to `[0, 1]`).
    fn render_post_pass(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<(), RendererError> {
        let pipeline = self
            .post_pipeline
            .clone()
            .ok_or_else(|| RendererError::InvalidState("post pipeline not initialised".to_string()))?;
        let bind_group = self
            .post_bind_group
            .clone()
            .ok_or_else(|| RendererError::InvalidState("post bind group not initialised".to_string()))?;
        let uniform = PostUniform::new(
            self.tone_mapping_exposure,
            self.tone_mapping,
            self.srgb_output(),
        );
        if let Some(buffer) = self.post_uniform_buffer.clone() {
            self.queue
                .write_buffer(&buffer, 0, bytemuck::bytes_of(&uniform));
        }
        let colour_view = self.render_target.view.clone();
        let resolve_target = self.render_target.resolve_target.clone();
        let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("three-rs post"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: &colour_view,
                depth_slice: None,
                resolve_target: resolve_target.as_ref(),
                ops: Operations {
                    load: LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            ..Default::default()
        });
        render_pass.set_pipeline(&pipeline);
        render_pass.set_bind_group(0, &bind_group, &[]);
        render_pass.draw(0..3, 0..1);
        drop(render_pass);
        Ok(())
    }

    /// Draws the opaque, transparent and transmissive render lists into
    /// `render_pass`, returning the accumulated statistics.
    #[allow(clippy::too_many_arguments)]
    fn draw_scene(
        &mut self,
        render_pass: &mut RenderPass<'_>,
        scene: &Scene,
        camera: &Camera,
        opaque: &[RenderItem],
        transparent: &[RenderItem],
        transmissive: &[RenderItem],
        next_slot: &mut u32,
    ) -> Result<DrawStats, RendererError> {
        let mut stats = DrawStats::default();
        stats.accumulate(self.draw_list(render_pass, scene, camera, opaque, next_slot)?);
        stats.accumulate(self.draw_list(render_pass, scene, camera, transparent, next_slot)?);
        stats.accumulate(self.draw_list(render_pass, scene, camera, transmissive, next_slot)?);
        Ok(stats)
    }

    fn ensure_pipeline(&mut self) {
        if self.pipeline.is_some() {
            return;
        }
        self.storage_pipeline = self.multidraw_capabilities.vertex_storage;
        let device = &self.device;
        let (shader_source, label) = if self.storage_pipeline {
            (STORAGE_SHADER_WGSL, "three-rs storage main")
        } else {
            (MAIN_SHADER_WGSL, "three-rs main")
        };
        let shader = device.create_shader_module_from_wgsl(label, shader_source);
        // The bind-group layout is created here (not in `ensure_bind_group`)
        // so the render pipeline and the bind group share the *exact same*
        // layout object — wgpu validates `set_bind_group` against the
        // pipeline layout, and reusing one object removes any doubt.
        let bind_group_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("three-rs main bgl"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::VERTEX | ShaderStages::FRAGMENT,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::VERTEX | ShaderStages::FRAGMENT,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::VERTEX | ShaderStages::FRAGMENT,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let storage_bind_group_layout = if self.storage_pipeline {
            Some(create_storage_bind_group_layout(device))
        } else {
            None
        };
        let bind_group_layouts: &[Option<&BindGroupLayout>] =
            if let Some(storage_layout) = &storage_bind_group_layout {
                &[Some(&bind_group_layout), Some(storage_layout)]
            } else {
                &[Some(&bind_group_layout)]
            };
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("three-rs main layout"),
            bind_group_layouts,
            immediate_size: 0,
        });
        // Position (location 0) + normal (location 1), 24-byte stride.
        let vertex_layout = VertexLayout::new().with_buffer(
            VertexBufferLayout::new(24, VertexStepMode::Vertex)
                .with_attribute(VertexAttribute {
                    format: VertexFormat::Float32x3,
                    offset: 0,
                    shader_location: 0,
                })
                .with_attribute(VertexAttribute {
                    format: VertexFormat::Float32x3,
                    offset: 12,
                    shader_location: 1,
                }),
        );
        let buffers = vertex_layout.to_wgpu_options();
        // Match the render target's depth format (the sibling `RenderTarget`
        // defaults to `Depth24Plus`); a mismatch is a wgpu validation error.
        let depth_format = self
            .render_target
            .depth_format()
            .unwrap_or(TextureFormat::Depth24Plus);
        let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label,
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &buffers,
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: self.colour_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: PrimitiveState {
                topology: PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(Face::Back),
                unclipped_depth: false,
                polygon_mode: PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: MultisampleState {
                count: self.msaa.samples.max(1),
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview_mask: None,
            cache: None,
        });
        self.bind_group_layout = Some(bind_group_layout);
        self.pipeline_layout = Some(pipeline_layout);
        self.storage_bind_group_layout = storage_bind_group_layout;
        self.pipeline = Some(pipeline);
    }

    fn ensure_bind_group(&mut self) -> Result<(), RendererError> {
        if self.bind_group.is_some() {
            return Ok(());
        }
        let device = &self.device;
        let camera_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("three-rs camera uniform"),
            size: CameraUniform::SIZE as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dynamic_uniform_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("three-rs dynamic object/material uniforms"),
            size: UNIFORM_SLOT_BYTES,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.camera_buffer = Some(camera_buffer);
        self.dynamic_uniform_buffer = Some(dynamic_uniform_buffer);
        self.dynamic_uniform_slots = 1;
        self.bind_group = None;
        self.storage_bind_group = None;
        if self.storage_pipeline {
            self.ensure_indirect_resources(1, 1)?;
        } else {
            self.rebuild_bind_groups()?;
        }
        Ok(())
    }

    /// Rebuilds bind groups after any dynamically sized buffer is replaced.
    fn rebuild_bind_groups(&mut self) -> Result<(), RendererError> {
        let bind_group_layout = self
            .bind_group_layout
            .clone()
            .ok_or_else(|| RendererError::InvalidState("pipeline not initialised".to_string()))?;
        let camera_buffer = self
            .camera_buffer
            .clone()
            .ok_or_else(|| RendererError::InvalidState("camera buffer not initialised".to_string()))?;
        let dynamic_uniform_buffer = self
            .dynamic_uniform_buffer
            .clone()
            .ok_or_else(|| RendererError::InvalidState("uniform buffer not initialised".to_string()))?;
        let device = &self.device;
        let bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("three-rs main bg"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: camera_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: dynamic_uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: dynamic_uniform_buffer.as_entire_binding(),
                },
            ],
        });

        let storage_bind_group = if let Some(layout) = self.storage_bind_group_layout.clone() {
            let draw_id_buffer = self
                .draw_id_buffer
                .clone()
                .ok_or_else(|| RendererError::InvalidState("draw-id buffer not initialised".to_string()))?;
            let draw_object_buffer = self
                .draw_object_buffer
                .clone()
                .ok_or_else(|| RendererError::InvalidState("draw-object buffer not initialised".to_string()))?;
            let instance_data_buffer = self
                .instance_data_buffer
                .clone()
                .ok_or_else(|| RendererError::InvalidState("instance buffer not initialised".to_string()))?;
            Some(device.create_bind_group(&BindGroupDescriptor {
                label: Some("three-rs instancing storage bg"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: draw_id_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: draw_object_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: instance_data_buffer.as_entire_binding(),
                    },
                ],
            }))
        } else {
            None
        };
        self.bind_group = Some(bind_group);
        self.storage_bind_group = storage_bind_group;
        Ok(())
    }

    /// Grows the dynamic uniform buffer to `slots` 512-byte object/material slots.
    fn ensure_uniform_capacity(&mut self, slots: usize) -> Result<(), RendererError> {
        let required_slots = slots.max(1);
        if required_slots <= self.dynamic_uniform_slots {
            return Ok(());
        }
        let Some(bytes) = required_slots.checked_mul(UNIFORM_SLOT_BYTES as usize) else {
            return Err(RendererError::InvalidState(
                "dynamic uniform buffer capacity overflow".to_string(),
            ));
        };
        let bytes = u64::try_from(bytes).map_err(|_| {
            RendererError::InvalidState("dynamic uniform buffer capacity overflow".to_string())
        })?;
        let Some(buffer) = ensure_gpu_buffer(
            &self.device,
            self.dynamic_uniform_buffer.as_ref(),
            bytes,
            BufferUsages::UNIFORM,
            "three-rs dynamic object/material uniforms",
        )? else {
            self.dynamic_uniform_slots = required_slots;
            return Ok(());
        };
        self.dynamic_uniform_buffer = Some(buffer);
        self.dynamic_uniform_slots = required_slots;
        self.rebuild_bind_groups()
    }

    /// Grows the four buffers used by direct instancing and indirect batches.
    ///
    /// Capacities are always at least one element so bind groups remain valid
    /// for empty draws. Existing buffers are reused across frames.
    fn ensure_indirect_resources(
        &mut self,
        draw_count: usize,
        instance_count: usize,
    ) -> Result<(), RendererError> {
        let draws = draw_count.max(1);
        let instances = instance_count.max(1);
        let draw_id_bytes = instances
            .checked_mul(size_of::<u32>())
            .ok_or_else(|| RendererError::InvalidState("draw-id capacity overflow".to_string()))?;
        let draw_object_bytes = draws
            .checked_mul(DrawObject::SIZE)
            .ok_or_else(|| RendererError::InvalidState("draw-object capacity overflow".to_string()))?;
        let instance_bytes = instances
            .checked_mul(InstanceData::SIZE)
            .ok_or_else(|| RendererError::InvalidState("instance capacity overflow".to_string()))?;
        let indirect_bytes = draws
            .checked_mul(INDIRECT_ARGS_SIZE)
            .ok_or_else(|| RendererError::InvalidState("indirect capacity overflow".to_string()))?;
        let draw_id_bytes = u64::try_from(draw_id_bytes).map_err(|_| {
            RendererError::InvalidState("draw-id capacity overflow".to_string())
        })?;
        let draw_object_bytes = u64::try_from(draw_object_bytes).map_err(|_| {
            RendererError::InvalidState("draw-object capacity overflow".to_string())
        })?;
        let instance_bytes = u64::try_from(instance_bytes).map_err(|_| {
            RendererError::InvalidState("instance capacity overflow".to_string())
        })?;
        let indirect_bytes = u64::try_from(indirect_bytes).map_err(|_| {
            RendererError::InvalidState("indirect capacity overflow".to_string())
        })?;

        let mut changed = false;
        if let Some(buffer) = ensure_gpu_buffer(
            &self.device,
            self.draw_id_buffer.as_ref(),
            draw_id_bytes,
            BufferUsages::STORAGE,
            "three-rs draw ids",
        )? {
            self.draw_id_buffer = Some(buffer);
            changed = true;
        }
        if let Some(buffer) = ensure_gpu_buffer(
            &self.device,
            self.draw_object_buffer.as_ref(),
            draw_object_bytes,
            BufferUsages::STORAGE,
            "three-rs draw objects",
        )? {
            self.draw_object_buffer = Some(buffer);
            changed = true;
        }
        if let Some(buffer) = ensure_gpu_buffer(
            &self.device,
            self.instance_data_buffer.as_ref(),
            instance_bytes,
            BufferUsages::STORAGE,
            "three-rs instance data",
        )? {
            self.instance_data_buffer = Some(buffer);
            changed = true;
        }
        if let Some(buffer) = ensure_gpu_buffer(
            &self.device,
            self.indirect_buffer.as_ref(),
            indirect_bytes,
            BufferUsages::INDIRECT,
            "three-rs indirect arguments",
        )? {
            self.indirect_buffer = Some(buffer);
            changed = true;
        }
        if changed {
            self.rebuild_bind_groups()?;
        }
        Ok(())
    }

    fn update_camera_uniform(&mut self, camera: &Camera) {
        let Some(buffer) = self.camera_buffer.clone() else {
            return;
        };
        let view_proj = {
            let mut matrix = Matrix4::identity();
            matrix.multiply_matrices(&camera.projection_matrix, &camera.matrix_world_inverse);
            matrix
        };
        let position = camera.matrix_world_inverse.extract_position();
        let uniform = CameraUniform {
            view_proj,
            view: camera.matrix_world_inverse,
            proj: camera.projection_matrix,
            position: Vector4::new(position.x, position.y, position.z, 1.0),
            near_far: Vector2::new(camera.near, camera.far),
            pad: Vector2::new(0.0, 0.0),
        };
        self.queue
            .write_buffer(&buffer, 0, bytemuck::bytes_of(&uniform));
    }

    /// Draws one render bucket, using indirect batches whenever possible.
    ///
    /// `next_slot` assigns a unique dynamic-uniform slot to every render item.
    /// It is shared across buckets by [`WebGpuRenderer::render`].
    fn draw_list(
        &mut self,
        render_pass: &mut RenderPass<'_>,
        scene: &Scene,
        camera: &Camera,
        items: &[RenderItem],
        next_slot: &mut u32,
    ) -> Result<DrawStats, RendererError> {
        let mut stats = DrawStats::default();
        if self.multidraw_active() {
            for batch in batch_instanced(items) {
                let slot = *next_slot;
                let batch_len = batch.len();
                let outcome = if batch_len >= 2 {
                    self.draw_batch(render_pass, scene, camera, batch.items, slot)?
                } else {
                    let item = batch.items.first().copied().ok_or_else(|| {
                        RendererError::InvalidState("empty render batch".to_string())
                    })?;
                    self.draw_item(render_pass, scene, camera, item, slot)?
                };
                stats.accumulate(outcome);
                let batch_len = u32::try_from(batch_len).map_err(|_| {
                    RendererError::InvalidState("render batch exceeds the u32 draw limit".to_string())
                })?;
                *next_slot = next_slot.checked_add(batch_len).ok_or_else(|| {
                    RendererError::InvalidState("dynamic uniform slot overflow".to_string())
                })?;
            }
            return Ok(stats);
        }

        for &item in items {
            let slot = *next_slot;
            stats.accumulate(self.draw_item(render_pass, scene, camera, item, slot)?);
            *next_slot = next_slot.checked_add(1).ok_or_else(|| {
                RendererError::InvalidState("dynamic uniform slot overflow".to_string())
            })?;
        }
        Ok(stats)
    }

    /// Draws one item directly, with storage-backed instancing when available.
    fn draw_item(
        &mut self,
        render_pass: &mut RenderPass<'_>,
        scene: &Scene,
        camera: &Camera,
        item: RenderItem,
        uniform_slot: u32,
    ) -> Result<DrawStats, RendererError> {
        let object = scene
            .world
            .object(item.object)
            .ok_or_else(|| RendererError::InvalidState("stale object handle".to_string()))?;
        let mesh = scene
            .world
            .mesh(item.mesh)
            .ok_or_else(|| RendererError::InvalidState("stale mesh handle".to_string()))?;
        let geometry = geometry_view(&scene.world, mesh.geometry)
            .ok_or_else(|| RendererError::InvalidState("stale geometry handle".to_string()))?;
        let object_uniform = make_object_uniform(camera, object.matrix_world);
        let material_uniform = make_material_uniform(&scene.world, mesh.material);
        self.write_item_uniforms(uniform_slot, &object_uniform, &material_uniform)?;

        // Geometry buffers.
        let gpu = self.ensure_geometry(item.geometry, geometry)?;
        let (start, count) = draw_range(mesh, geometry, &item, geometry_draw_count(&gpu));
        let pipeline = self
            .pipeline
            .clone()
            .ok_or_else(|| RendererError::InvalidState("pipeline not initialised".to_string()))?;
        render_pass.set_pipeline(&pipeline);
        self.set_uniform_bind_group(render_pass, uniform_slot)?;
        render_pass.set_vertex_buffer(0, gpu.vertex_buffer.slice(..));
        if let Some(index_buffer) = gpu.index_buffer.clone() {
            render_pass.set_index_buffer(index_buffer.slice(..), gpu.index_format);
        }

        if self.storage_pipeline {
            self.prepare_direct_storage(
                &scene.world,
                mesh,
                &item,
                &object_uniform,
                &material_uniform,
            )?;
            let storage_bind_group = self.storage_bind_group.clone().ok_or_else(|| {
                RendererError::InvalidState("storage bind group not initialised".to_string())
            })?;
            render_pass.set_bind_group(1, &storage_bind_group, &[]);
            if gpu.index_buffer.is_some() {
                render_pass.draw_indexed(
                    start..start.saturating_add(count),
                    0,
                    0..item.instance_count,
                );
            } else {
                render_pass.draw(start..start.saturating_add(count), 0..item.instance_count);
            }
        } else if gpu.index_buffer.is_some() {
            // Legacy fallback: repeat the draw to preserve instance_count. The
            // legacy shader has no per-instance attribute path.
            for _ in 0..item.instance_count {
                render_pass.draw_indexed(start..start.saturating_add(count), 0, 0..1);
            }
        } else {
            for _ in 0..item.instance_count {
                render_pass.draw(start..start.saturating_add(count), 0..1);
            }
        }

        let triangles = count
            .saturating_div(3)
            .saturating_mul(item.instance_count);
        Ok(DrawStats {
            triangles,
            batches: 0,
            indirect_draws: 0,
            instances: item.instance_count,
        })
    }

    /// Uploads direct-draw object and per-instance storage data.
    fn prepare_direct_storage(
        &mut self,
        world: &World,
        mesh: &three_core::Mesh,
        item: &RenderItem,
        object_uniform: &ObjectUniform,
        material_uniform: &MaterialUniform,
    ) -> Result<(), RendererError> {
        self.draw_ids.clear();
        self.draw_objects.clear();
        self.instance_data.clear();
        self.draw_ids.push(0);
        self.draw_objects
            .push(DrawObject::new(*object_uniform, *material_uniform));
        self.instance_data
            .extend(collect_instance_data(world, mesh, item.instance_count));
        if self.instance_data.is_empty() {
            self.instance_data
                .push(InstanceData::from_matrix(Matrix4::IDENTITY));
        }
        self.ensure_indirect_resources(1, item.instance_count.max(1) as usize)?;

        let draw_id_buffer = self.draw_id_buffer.clone().ok_or_else(|| {
            RendererError::InvalidState("draw-id buffer not initialised".to_string())
        })?;
        let draw_object_buffer = self.draw_object_buffer.clone().ok_or_else(|| {
            RendererError::InvalidState("draw-object buffer not initialised".to_string())
        })?;
        let instance_data_buffer = self.instance_data_buffer.clone().ok_or_else(|| {
            RendererError::InvalidState("instance buffer not initialised".to_string())
        })?;
        self.queue
            .write_buffer(&draw_id_buffer, 0, bytemuck::cast_slice(&self.draw_ids));
        self.queue.write_buffer(
            &draw_object_buffer,
            0,
            bytemuck::cast_slice(&self.draw_objects),
        );
        self.queue.write_buffer(
            &instance_data_buffer,
            0,
            bytemuck::cast_slice(&self.instance_data),
        );
        Ok(())
    }

    /// Draws a contiguous compatible run with one multi-draw command.
    fn draw_batch(
        &mut self,
        render_pass: &mut RenderPass<'_>,
        scene: &Scene,
        camera: &Camera,
        items: &[RenderItem],
        uniform_slot: u32,
    ) -> Result<DrawStats, RendererError> {
        if items.is_empty() {
            return Ok(DrawStats::default());
        }
        let draw_count = u32::try_from(items.len())
            .map_err(|_| RendererError::InvalidState("draw count exceeds u32".to_string()))?;
        let indirect_bytes = items.len().checked_mul(INDIRECT_ARGS_SIZE).ok_or_else(|| {
            RendererError::InvalidState("indirect argument capacity overflow".to_string())
        })?;
        self.draw_ids.clear();
        self.draw_objects.clear();
        self.instance_data.clear();
        self.indirect_data.clear();
        self.indirect_data.reserve(indirect_bytes);

        let mut instance_offset = 0u32;
        let mut triangles = 0u32;
        let mut first_gpu: Option<GeometryGpu> = None;
        for (index, item) in items.iter().enumerate() {
            let draw_index = u32::try_from(index)
                .map_err(|_| RendererError::InvalidState("draw index exceeds u32".to_string()))?;
            let object = scene
                .world
                .object(item.object)
                .ok_or_else(|| RendererError::InvalidState("stale object handle".to_string()))?;
            let mesh = scene
                .world
                .mesh(item.mesh)
                .ok_or_else(|| RendererError::InvalidState("stale mesh handle".to_string()))?;
            let geometry = geometry_view(&scene.world, mesh.geometry)
                .ok_or_else(|| RendererError::InvalidState("stale geometry handle".to_string()))?;
            let object_uniform = make_object_uniform(camera, object.matrix_world);
            let material_uniform = make_material_uniform(&scene.world, mesh.material);
            let item_slot = uniform_slot.checked_add(draw_index).ok_or_else(|| {
                RendererError::InvalidState("dynamic uniform slot overflow".to_string())
            })?;
            self.write_item_uniforms(item_slot, &object_uniform, &material_uniform)?;
            let gpu = self.ensure_geometry(item.geometry, geometry)?;
            if let Some(first) = &first_gpu
                && first.index_buffer.is_some() != gpu.index_buffer.is_some()
            {
                return Err(RendererError::InvalidState(
                    "cannot mix indexed and non-indexed geometry in one indirect batch".to_string(),
                ));
            }
            if first_gpu.is_none() {
                first_gpu = Some(gpu.clone());
            }

            self.draw_objects
                .push(DrawObject::new(object_uniform, material_uniform));
            self.instance_data
                .extend(collect_instance_data(&scene.world, mesh, item.instance_count));
            let draw_id_count = usize::try_from(item.instance_count).map_err(|_| {
                RendererError::InvalidState("instance count exceeds usize".to_string())
            })?;
            let draw_id_len = self.draw_ids.len().checked_add(draw_id_count).ok_or_else(|| {
                RendererError::InvalidState("draw-id storage capacity overflow".to_string())
            })?;
            self.draw_ids.resize(draw_id_len, draw_index);

            let first_instance = instance_offset;
            instance_offset = instance_offset.checked_add(item.instance_count).ok_or_else(|| {
                RendererError::InvalidState("batch instance offset overflow".to_string())
            })?;
            let (start, count) =
                draw_range(mesh, geometry, item, geometry_draw_count(&gpu));
            if gpu.index_buffer.is_some() {
                let args = wgpu::util::DrawIndexedIndirectArgs {
                    index_count: count,
                    instance_count: item.instance_count,
                    first_index: start,
                    base_vertex: 0,
                    first_instance,
                };
                self.indirect_data.extend_from_slice(args.as_bytes());
            } else {
                let args = wgpu::util::DrawIndirectArgs {
                    vertex_count: count,
                    instance_count: item.instance_count,
                    first_vertex: start,
                    first_instance,
                };
                self.indirect_data.extend_from_slice(args.as_bytes());
            }
            triangles = triangles.saturating_add(
                count.saturating_div(3)
                    .saturating_mul(item.instance_count),
            );
        }

        // Keep storage arrays non-empty even for a batch of zero-instance draws.
        if self.draw_ids.is_empty() {
            self.draw_ids.push(0);
        }
        if self.instance_data.is_empty() {
            self.instance_data
                .push(InstanceData::from_matrix(Matrix4::IDENTITY));
        }
        self.ensure_indirect_resources(items.len(), self.draw_ids.len())?;
        let draw_id_buffer = self.draw_id_buffer.clone().ok_or_else(|| {
            RendererError::InvalidState("draw-id buffer not initialised".to_string())
        })?;
        let draw_object_buffer = self.draw_object_buffer.clone().ok_or_else(|| {
            RendererError::InvalidState("draw-object buffer not initialised".to_string())
        })?;
        let instance_data_buffer = self.instance_data_buffer.clone().ok_or_else(|| {
            RendererError::InvalidState("instance buffer not initialised".to_string())
        })?;
        let indirect_buffer = self.indirect_buffer.clone().ok_or_else(|| {
            RendererError::InvalidState("indirect buffer not initialised".to_string())
        })?;
        self.queue
            .write_buffer(&draw_id_buffer, 0, bytemuck::cast_slice(&self.draw_ids));
        self.queue.write_buffer(
            &draw_object_buffer,
            0,
            bytemuck::cast_slice(&self.draw_objects),
        );
        self.queue.write_buffer(
            &instance_data_buffer,
            0,
            bytemuck::cast_slice(&self.instance_data),
        );
        self.queue.write_buffer(&indirect_buffer, 0, &self.indirect_data);

        let pipeline = self
            .pipeline
            .clone()
            .ok_or_else(|| RendererError::InvalidState("pipeline not initialised".to_string()))?;
        let storage_bind_group = self.storage_bind_group.clone().ok_or_else(|| {
            RendererError::InvalidState("storage bind group not initialised".to_string())
        })?;
        let first_gpu = first_gpu
            .ok_or_else(|| RendererError::InvalidState("empty indirect batch".to_string()))?;
        render_pass.set_pipeline(&pipeline);
        self.set_uniform_bind_group(render_pass, uniform_slot)?;
        render_pass.set_bind_group(1, &storage_bind_group, &[]);
        render_pass.set_vertex_buffer(0, first_gpu.vertex_buffer.slice(..));
        if let Some(index_buffer) = first_gpu.index_buffer.clone() {
            render_pass.set_index_buffer(index_buffer.slice(..), first_gpu.index_format);
            render_pass.multi_draw_indexed_indirect(&indirect_buffer, 0, draw_count);
        } else {
            render_pass.multi_draw_indirect(&indirect_buffer, 0, draw_count);
        }

        Ok(DrawStats {
            triangles,
            batches: 1,
            indirect_draws: draw_count,
            instances: instance_offset,
        })
    }

    /// Writes one item's object/material uniforms into its unique aligned slot.
    fn write_item_uniforms(
        &mut self,
        slot: u32,
        object_uniform: &ObjectUniform,
        material_uniform: &MaterialUniform,
    ) -> Result<(), RendererError> {
        let buffer = self.dynamic_uniform_buffer.clone().ok_or_else(|| {
            RendererError::InvalidState("uniform buffer not initialised".to_string())
        })?;
        self.queue.write_buffer(
            &buffer,
            object_uniform_offset(slot),
            bytemuck::bytes_of(object_uniform),
        );
        self.queue.write_buffer(
            &buffer,
            material_uniform_offset(slot),
            bytemuck::bytes_of(material_uniform),
        );
        Ok(())
    }

    /// Binds group 0 with the two dynamic offsets for `slot`.
    fn set_uniform_bind_group(
        &mut self,
        render_pass: &mut RenderPass<'_>,
        slot: u32,
    ) -> Result<(), RendererError> {
        let bind_group = self
            .bind_group
            .clone()
            .ok_or_else(|| RendererError::InvalidState("bind group not initialised".to_string()))?;
        let object_offset = u32::try_from(object_uniform_offset(slot)).map_err(|_| {
            RendererError::InvalidState("uniform dynamic offset exceeds u32".to_string())
        })?;
        let material_offset = u32::try_from(material_uniform_offset(slot)).map_err(|_| {
            RendererError::InvalidState("uniform dynamic offset exceeds u32".to_string())
        })?;
        render_pass.set_bind_group(0, &bind_group, &[object_offset, material_offset]);
        Ok(())
    }

    fn ensure_geometry(
        &mut self,
        handle: GeometryHandle,
        geometry: &BufferGeometry,
    ) -> Result<GeometryGpu, RendererError> {
        if let Some(gpu) = self.geometry_cache.get(&handle) {
            return Ok(gpu.clone());
        }

        let positions = geometry
            .get_attribute("position")
            .ok_or_else(|| RendererError::InvalidState("geometry has no position attribute".to_string()))?;
        let normals = geometry.get_attribute("normal");
        let count = positions.count();

        let mut vertices = Vec::with_capacity(count as usize * 6);
        for index in 0..count {
            vertices.push(positions.get_x(index));
            vertices.push(positions.get_y(index));
            vertices.push(positions.get_z(index));
            if let Some(normals) = normals {
                vertices.push(normals.get_x(index));
                vertices.push(normals.get_y(index));
                vertices.push(normals.get_z(index));
            } else {
                vertices.extend_from_slice(&[0.0, 1.0, 0.0]);
            }
        }

        let vertex_buffer = self.device.create_buffer(&BufferDescriptor {
            label: Some("three-rs vertex buffer"),
            size: bytemuck::cast_slice::<f32, u8>(&vertices).len() as u64,
            usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&vertex_buffer, 0, bytemuck::cast_slice(&vertices));

        let (index_buffer, index_format, index_count) = match geometry.index() {
            Some(index) => {
                let indices = index.to_vec();
                let buffer = self.device.create_buffer(&BufferDescriptor {
                    label: Some("three-rs index buffer"),
                    size: bytemuck::cast_slice::<u32, u8>(&indices).len() as u64,
                    usage: BufferUsages::INDEX | BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.queue
                    .write_buffer(&buffer, 0, bytemuck::cast_slice(&indices));
                (Some(buffer), IndexFormat::Uint32, indices.len() as u32)
            }
            None => (None, IndexFormat::Uint32, 0),
        };

        let gpu = GeometryGpu {
            vertex_buffer,
            index_buffer,
            index_format,
            vertex_count: count,
            index_count,
        };
        self.geometry_cache.insert(handle, gpu.clone());
        Ok(gpu)
    }
}

/// Converts a three-math `Matrix4` (column-major `[f32; 16]`) into the
/// column-major `[[f32; 4]; 4]` layout expected by WGSL `mat4x4<f32>`.
///
/// The renderer's uniform structs (`crate::bind_groups`) store `Matrix4`
/// directly; this helper is kept for the numerical-parity tests and for
/// callers that need the raw array form.
#[must_use]
pub fn matrix4_to_wgsl(matrix: &Matrix4) -> [[f32; 4]; 4] {
    let elements = &matrix.elements;
    [
        [elements[0], elements[1], elements[2], elements[3]],
        [elements[4], elements[5], elements[6], elements[7]],
        [elements[8], elements[9], elements[10], elements[11]],
        [elements[12], elements[13], elements[14], elements[15]],
    ]
}

/// Returns the material colour for `handle`, defaulting to white.
#[must_use]
pub fn material_color(world: &World, handle: MaterialHandle) -> Color {
    macro_rules! try_color {
        ($($ty:ty),* $(,)?) => {
            $(
                if let Some(material) = world.material::<$ty>(handle) {
                    return material.parameters.color;
                }
            )*
        };
    }
    try_color!(
        MeshBasicMaterial,
        MeshStandardMaterial,
        MeshPhysicalMaterial,
        MeshLambertMaterial,
        MeshPhongMaterial,
        MeshToonMaterial,
        MeshMatcapMaterial,
        PointsMaterial,
        LineBasicMaterial,
        LineDashedMaterial,
        SpriteMaterial,
        ShadowMaterial,
    );
    Color::new_hex(0xff_ffff)
}

/// Returns the base `BufferGeometry` for either supported geometry resource type.
fn geometry_view<'a>(world: &'a World, handle: GeometryHandle) -> Option<&'a BufferGeometry> {
    if let Some(geometry) = world.geometry::<BufferGeometry>(handle) {
        return Some(geometry);
    }
    world
        .geometry::<InstancedBufferGeometry>(handle)
        .map(|geometry| &geometry.geometry)
}

/// Builds the object uniform for `model` and `camera`.
fn make_object_uniform(camera: &Camera, model: Matrix4) -> ObjectUniform {
    let mut model_view = Matrix4::identity();
    model_view.multiply_matrices(&camera.matrix_world_inverse, &model);
    ObjectUniform {
        model,
        model_view,
        normal: model,
        color: Vector4::new(1.0, 1.0, 1.0, 1.0),
        pad: Vector2::new(0.0, 0.0),
        pad2: Vector2::new(0.0, 0.0),
    }
}

/// Builds the material uniform for `handle`.
fn make_material_uniform(world: &World, handle: MaterialHandle) -> MaterialUniform {
    let colour = material_color(world, handle);
    MaterialUniform {
        color: Vector4::new(colour.r, colour.g, colour.b, 1.0),
        emissive: Vector4::new(0.0, 0.0, 0.0, 1.0),
        roughness_metalness: Vector2::new(1.0, 0.0),
        opacity_alpha_test: Vector2::new(1.0, 0.0),
        pad: Vector2::new(0.0, 0.0),
        pad2: Vector2::new(0.0, 0.0),
    }
}

/// Returns the number of vertices or indices selected by the active index state.
fn geometry_draw_count(gpu: &GeometryGpu) -> u32 {
    if gpu.index_buffer.is_some() {
        gpu.index_count
    } else {
        gpu.vertex_count
    }
}

/// Resolves geometry groups and mesh/geometry draw ranges without panicking on
/// malformed or out-of-range values.
///
/// An explicit mesh draw range wins over the geometry draw range. `u32::MAX`
/// is the Rust representation of Three.js `Infinity` and means "to the end".
fn draw_range(
    mesh: &three_core::Mesh,
    geometry: &BufferGeometry,
    item: &RenderItem,
    total: u32,
) -> (u32, u32) {
    let (start, count) = if let Some(group) = item.group {
        (group.start, group.count)
    } else if mesh.draw_range != (0, u32::MAX) {
        mesh.draw_range
    } else {
        geometry.draw_range
    };
    let start = start.min(total);
    let count = if count == u32::MAX {
        total - start
    } else {
        count.min(total - start)
    };
    (start, count)
}

/// Returns the byte offset of an object uniform within a dynamic-uniform slot.
fn object_uniform_offset(slot: u32) -> u64 {
    u64::from(slot) * UNIFORM_SLOT_BYTES
}

/// Returns the byte offset of a material uniform within a dynamic-uniform slot.
fn material_uniform_offset(slot: u32) -> u64 {
    object_uniform_offset(slot) + 256
}

/// Collects per-instance matrices and optional colours for `instance_count`.
///
/// Missing or malformed attributes fall back to identity/white per instance
/// instead of panicking. Supported matrix layouts are `F32` with item size 16,
/// `V4` with four rows per instance, and interleaved attributes with item size
/// 16. Supported colour layouts are `F32`, `V3`, or interleaved with item size
/// 3.
fn collect_instance_data(
    world: &World,
    mesh: &three_core::Mesh,
    instance_count: u32,
) -> Vec<InstanceData> {
    let Some(geometry) = geometry_view(world, mesh.geometry) else {
        return Vec::new();
    };
    let matrices = geometry.get_attribute("instanceMatrix");
    let colors = geometry.get_attribute("instanceColor");
    let mut data = Vec::with_capacity(instance_count as usize);
    for index in 0..instance_count {
        let matrix = read_instance_matrix(matrices, index).unwrap_or(Matrix4::IDENTITY);
        let mut instance = InstanceData::from_matrix(matrix);
        if let Some(color) = read_instance_color(colors, index) {
            instance.color = color;
        }
        data.push(instance);
    }
    data
}

/// Reads one column-major instance matrix from a supported attribute layout.
fn read_instance_matrix(attribute: Option<&Attribute>, index: u32) -> Option<Matrix4> {
    let attribute = attribute?;
    match attribute {
        Attribute::F32(attribute) if attribute.item_size == 16 => {
            if index >= attribute.count() {
                return None;
            }
            let mut elements = [0.0f32; 16];
            for (component, element) in elements.iter_mut().enumerate() {
                *element = attribute.get_component(index, component as u32);
            }
            Some(Matrix4::from_array(&elements))
        }
        Attribute::V4(attribute) if attribute.item_size == 4 => {
            let base = index.checked_mul(4)?;
            let end = base.checked_add(4)?;
            if end > attribute.count() {
                return None;
            }
            let mut elements = [0.0f32; 16];
            for (component, element) in elements.iter_mut().enumerate() {
                let row = base + component / 4;
                *element = attribute.get_component(row, (component % 4) as u32);
            }
            Some(Matrix4::from_array(&elements))
        }
        Attribute::Interleaved(attribute) if attribute.item_size == 16 => {
            if index >= attribute.count() {
                return None;
            }
            let mut elements = [0.0f32; 16];
            for (component, element) in elements.iter_mut().enumerate() {
                *element = attribute.get_component(index, component as u32);
            }
            Some(Matrix4::from_array(&elements))
        }
        _ => None,
    }
}

/// Reads one RGB instance colour, defaulting alpha to `1.0`.
fn read_instance_color(attribute: Option<&Attribute>, index: u32) -> Option<Vector4> {
    let attribute = attribute?;
    match attribute {
        Attribute::F32(attribute) if attribute.item_size == 3 => {
            if index >= attribute.count() {
                return None;
            }
            Some(Vector4::new(
                attribute.get_x(index),
                attribute.get_y(index),
                attribute.get_z(index),
                1.0,
            ))
        }
        Attribute::V3(attribute) if attribute.item_size == 3 => {
            if index >= attribute.count() {
                return None;
            }
            Some(Vector4::new(
                attribute.get_x(index),
                attribute.get_y(index),
                attribute.get_z(index),
                1.0,
            ))
        }
        Attribute::Interleaved(attribute) if attribute.item_size == 3 => {
            if index >= attribute.count() {
                return None;
            }
            Some(Vector4::new(
                attribute.get_x(index),
                attribute.get_y(index),
                attribute.get_z(index),
                1.0,
            ))
        }
        _ => None,
    }
}

/// Collects all light handles in the scene.
fn collect_lights(scene: &Scene) -> Vec<LightHandle> {
    let mut lights = Vec::new();
    let root = scene.root();
    scene.traverse(root, &mut |object| {
        if let ObjectKind::Light(handle) = object.kind {
            lights.push(handle);
        }
    });
    lights
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline_cache::{LayoutKey, PipelineKey};
    use crate::render_list::RenderItem;
    use three_core::{CameraHandle, MeshHandle, ObjectHandle};
    use three_geometries::{Attribute, BufferGeometry, IndexArray};
    use three_materials::{MeshBasicMaterial, MeshBasicMaterialParameters};
    use three_math::{Color, Matrix4};

    // --- construction / defaults ---

    #[test]
    fn test_renderer_config_default() {
        let config = RendererConfig::default();
        assert_eq!(config.width, 1920);
        assert_eq!(config.height, 1080);
        assert_eq!(config.pixel_ratio, 1.0);
        assert_eq!(config.backends, wgpu::Backends::all());
        assert_eq!(config.power_preference, wgpu::PowerPreference::HighPerformance);
        assert_eq!(config.msaa_samples, 4);
        assert!(config.enable_shadows);
        assert!(config.enable_multidraw);
        assert!(config.shader_validation);
    }

    #[test]
    fn test_render_info_new() {
        let info = RenderInfo::new();
        assert!(info.auto_reset);
        assert_eq!(info.frame, 0);
        assert_eq!(info.calls, 0);
        assert_eq!(info.render.calls, 0);
    }

    #[test]
    fn test_render_info_begin_frame_resets() {
        let mut info = RenderInfo::new();
        info.render.calls = 5;
        info.render.draw_calls = 3;
        info.frame = 1;
        info.begin_frame();
        assert_eq!(info.frame, 2);
        assert_eq!(info.render.calls, 0);
        assert_eq!(info.render.draw_calls, 0);
    }

    #[test]
    fn test_render_info_no_auto_reset() {
        let mut info = RenderInfo::new();
        info.auto_reset = false;
        info.render.calls = 5;
        info.begin_frame();
        assert_eq!(info.render.calls, 5);
    }

    #[test]
    fn test_uniform_sizes() {
        // WGSL uniform structs are 16-byte aligned; the on-the-wire sizes
        // are 224 / 224 / 64 (CONTRACTS.md §9.4's 216 / 56 are the raw
        // member sums before alignment padding).
        assert_eq!(CameraUniform::SIZE, 224);
        assert_eq!(ObjectUniform::SIZE, 224);
        assert_eq!(MaterialUniform::SIZE, 64);
        // GPU upload parity: bytemuck bytes match size_of.
        let camera = CameraUniform::default();
        assert_eq!(bytemuck::bytes_of(&camera).len(), CameraUniform::SIZE);
        let object = ObjectUniform::default();
        assert_eq!(bytemuck::bytes_of(&object).len(), ObjectUniform::SIZE);
        let material = MaterialUniform::default();
        assert_eq!(bytemuck::bytes_of(&material).len(), MaterialUniform::SIZE);
    }

    #[test]
    fn test_vertex_layout_position_normal() {
        let layout = VertexLayout::new().with_buffer(
            VertexBufferLayout::new(24, VertexStepMode::Vertex)
                .with_attribute(VertexAttribute {
                    format: VertexFormat::Float32x3,
                    offset: 0,
                    shader_location: 0,
                })
                .with_attribute(VertexAttribute {
                    format: VertexFormat::Float32x3,
                    offset: 12,
                    shader_location: 1,
                }),
        );
        assert_eq!(layout.buffers.len(), 1);
        assert_eq!(layout.buffers[0].array_stride, 24);
        assert_eq!(layout.buffers[0].attributes.len(), 2);
        assert_eq!(layout.buffers[0].attributes[0].shader_location, 0);
        assert_eq!(layout.buffers[0].attributes[0].offset, 0);
        assert_eq!(layout.buffers[0].attributes[1].shader_location, 1);
        assert_eq!(layout.buffers[0].attributes[1].offset, 12);
        assert_eq!(layout.to_wgpu().len(), 1);
    }

    #[test]
    fn test_msaa_new() {
        let msaa = Msaa::new(4);
        assert_eq!(msaa.samples, 4);
        assert!(msaa.resolve);
        let msaa = Msaa::new(1);
        assert_eq!(msaa.samples, 1);
        assert!(!msaa.resolve);
        let msaa = Msaa::new(0);
        assert_eq!(msaa.samples, 1);
        assert!(!msaa.resolve);
    }

    #[test]
    fn test_render_list_new() {
        let list = RenderList::new();
        assert!(list.is_empty());
        assert_eq!(list.len(), 0);
        assert_eq!(list.opaque.len(), 0);
        assert_eq!(list.transparent.len(), 0);
        assert_eq!(list.transmissive.len(), 0);
    }

    #[test]
    fn test_render_list_clear() {
        let mut list = RenderList::new();
        list.opaque.push(RenderItem::new(
            ObjectHandle::NULL,
            MeshHandle::NULL,
            GeometryHandle::NULL,
            MaterialHandle::NULL,
            0.0,
            0,
            0,
            0,
            0,
        ));
        assert_eq!(list.len(), 1);
        list.clear();
        assert!(list.is_empty());
    }

    #[test]
    fn test_render_list_sort_opaque_front_to_back() {
        let mut list = RenderList::new();
        let make = |z: f32| {
            RenderItem::new(
                ObjectHandle::NULL,
                MeshHandle::NULL,
                GeometryHandle::NULL,
                MaterialHandle::NULL,
                z,
                0,
                0,
                0,
                0,
            )
        };
        list.opaque.push(make(10.0));
        list.opaque.push(make(1.0));
        list.opaque.push(make(5.0));
        list.sort();
        assert_eq!(list.opaque[0].z, 1.0);
        assert_eq!(list.opaque[1].z, 5.0);
        assert_eq!(list.opaque[2].z, 10.0);
    }

    #[test]
    fn test_render_list_sort_transparent_back_to_front() {
        let mut list = RenderList::new();
        let make = |z: f32| {
            RenderItem::new(
                ObjectHandle::NULL,
                MeshHandle::NULL,
                GeometryHandle::NULL,
                MaterialHandle::NULL,
                z,
                0,
                0,
                0,
                0,
            )
        };
        list.transparent.push(make(1.0));
        list.transparent.push(make(10.0));
        list.transparent.push(make(5.0));
        list.sort();
        assert_eq!(list.transparent[0].z, 10.0);
        assert_eq!(list.transparent[1].z, 5.0);
        assert_eq!(list.transparent[2].z, 1.0);
    }

    // --- matrix4_to_wgsl ---

    #[test]
    fn test_matrix4_to_wgsl_identity() {
        let identity = Matrix4::identity();
        let wgsl = matrix4_to_wgsl(&identity);
        assert_eq!(wgsl[0], [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(wgsl[1], [0.0, 1.0, 0.0, 0.0]);
        assert_eq!(wgsl[2], [0.0, 0.0, 1.0, 0.0]);
        assert_eq!(wgsl[3], [0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn test_matrix4_to_wgsl_translation() {
        let mut matrix = Matrix4::identity();
        matrix.set_position(1.0, 2.0, 3.0);
        let wgsl = matrix4_to_wgsl(&matrix);
        // Column-major: the translation lives in column 3.
        assert_eq!(wgsl[3], [1.0, 2.0, 3.0, 1.0]);
    }

    #[test]
    fn test_matrix4_to_wgsl_matches_elements() {
        let mut matrix = Matrix4::identity();
        for (index, element) in matrix.elements.iter_mut().enumerate() {
            *element = index as f32;
        }
        let wgsl = matrix4_to_wgsl(&matrix);
        for column in 0..4 {
            for row in 0..4 {
                assert_eq!(wgsl[column][row], matrix.elements[column * 4 + row]);
            }
        }
    }

    // --- material_color ---

    #[test]
    fn test_material_color_basic() {
        let mut world = World::new();
        let material = MeshBasicMaterial::new(MeshBasicMaterialParameters {
            color: Color::new_hex(0xff_00_00),
            ..Default::default()
        });
        let handle = world.insert_material(material);
        let color = material_color(&world, handle);
        assert!((color.r - 1.0).abs() < 1e-6);
        assert!(color.g.abs() < 1e-6);
        assert!(color.b.abs() < 1e-6);
    }

    #[test]
    fn test_material_color_default_white() {
        let world = World::new();
        let color = material_color(&world, MaterialHandle::NULL);
        assert!((color.r - 1.0).abs() < 1e-6);
        assert!((color.g - 1.0).abs() < 1e-6);
        assert!((color.b - 1.0).abs() < 1e-6);
    }

    // --- pipeline / bind group caches ---

    #[test]
    fn test_pipeline_cache_new() {
        let cache = PipelineCache::new();
        assert!(cache.is_empty());
        assert_eq!(cache.len(), 0);
    }

    #[test]
    fn test_pipeline_cache_clear() {
        let mut cache = PipelineCache::new();
        assert_eq!(cache.len(), 0);
        cache.clear();
        assert_eq!(cache.len(), 0);
    }

    #[test]
    fn test_pipeline_key_hash() {
        let key_a = PipelineKey::new(
            1,
            VertexLayout::new(),
            TextureFormat::Rgba8Unorm,
            4,
            TextureFormat::Depth32Float,
            PrimitiveTopology::TriangleList,
            Some(Face::Back),
            None,
        );
        let key_b = key_a.clone();
        assert_eq!(key_a, key_b);
        let mut set = std::collections::HashSet::new();
        set.insert(key_a.clone());
        assert!(set.contains(&key_b));
        let _ = key_a.hash_key();
    }

    #[test]
    fn test_bind_group_cache_new() {
        let mut cache = BindGroupCache::new();
        assert_eq!(cache.len(), 0);
        cache.clear();
        assert_eq!(cache.len(), 0);
    }

    #[test]
    fn test_layout_key_hash() {
        let key_a = LayoutKey::bind_group(Vec::new());
        let key_b = key_a.clone();
        assert_eq!(key_a, key_b);
        assert_eq!(key_a.hash_key(), key_b.hash_key());
    }

    // --- shadow pass ---

    #[test]
    fn test_shadow_pass_new() {
        // `ShadowPass::new` requires a device; this test only checks the
        // type is constructible via the renderer (covered below).
        let _ = std::any::type_name::<ShadowPass>();
    }

    // --- headless renderer ---

    fn headless_renderer() -> Option<WebGpuRenderer> {
        WebGpuRenderer::new_headless(64, 64).ok()
    }

    #[test]
    fn test_renderer_new_headless() {
        if let Some(renderer) = headless_renderer() {
            assert_eq!(renderer.width, 64);
            assert_eq!(renderer.height, 64);
            assert_eq!(renderer.pixel_ratio, 1.0);
            assert_eq!(renderer.msaa.samples, 4);
            assert!(!renderer.is_disposed());
        }
    }

    #[test]
    fn test_renderer_set_size_pixel_ratio() {
        if let Some(mut renderer) = headless_renderer() {
            renderer.set_size(128, 96);
            assert_eq!(renderer.width, 128);
            assert_eq!(renderer.height, 96);
            renderer.set_pixel_ratio(2.0);
            assert_eq!(renderer.pixel_ratio, 2.0);
            assert_eq!(renderer.drawing_buffer_width(), 256);
            assert_eq!(renderer.drawing_buffer_height(), 192);
        }
    }

    #[test]
    fn test_renderer_set_clear_color() {
        if let Some(mut renderer) = headless_renderer() {
            renderer.set_clear_color(Color::new_hex(0xff_00_00), 0.5);
            assert!((renderer.clear_color.r - 1.0).abs() < 1e-6);
            assert!(renderer.clear_color.g.abs() < 1e-6);
            assert!((renderer.clear_alpha - 0.5).abs() < 1e-6);
        }
    }

    #[test]
    fn test_renderer_dispose() {
        if let Some(mut renderer) = headless_renderer() {
            renderer.dispose();
            assert!(renderer.is_disposed());
            // Rendering after dispose is an error.
            let scene = Scene::new();
            let mut camera = Camera::new();
            camera.update_projection_matrix();
            let result = renderer.render(&scene, &camera);
            assert!(result.is_err());
        }
    }

    // --- scene rendering ---

    fn build_test_scene() -> (Scene, CameraHandle) {
        let mut scene = Scene::new();

        // A single triangle in the XY plane, facing +Z.
        let mut geometry = BufferGeometry::new();
        geometry.set_attribute(
            "position",
            Attribute::v3(vec![
                [-0.5, -0.5, 0.0],
                [0.5, -0.5, 0.0],
                [0.0, 0.5, 0.0],
            ]),
        );
        geometry.set_attribute(
            "normal",
            Attribute::v3(vec![[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
        );
        geometry.compute_bounding_sphere();
        let geometry_handle = scene.world.insert_geometry(geometry);

        let material = MeshBasicMaterial::new(MeshBasicMaterialParameters {
            color: Color::new_hex(0x00_ff_00),
            ..Default::default()
        });
        let material_handle = scene.world.insert_material(material);

        let mesh_handle = scene.create_mesh(geometry_handle, material_handle);
        // `create_mesh` does not parent the node — attach it to the root.
        scene.add(mesh_handle);
        scene.set_position(mesh_handle, 0.0, 0.0, 0.0);

        let camera_handle = scene.create_camera();
        scene.add(camera_handle);
        {
            let camera = scene.world.camera_mut(camera_handle).unwrap();
            camera.kind = three_core::CameraKind::Perspective { fov: 60.0, aspect: 1.0 };
            camera.near = 0.1;
            camera.far = 100.0;
            camera.update_projection_matrix();
        }
        let object_handle: ObjectHandle = camera_handle.into();
        scene.set_position(object_handle, 0.0, 0.0, 3.0);
        scene.update_matrix_world(true);
        // `Scene::update_matrix_world` does not refresh the camera's
        // `matrix_world_inverse`; do it explicitly (mirrors Three.js
        // `camera.updateMatrixWorld()`).
        let matrix_world = scene.world.object(object_handle).unwrap().matrix_world;
        scene
            .world
            .camera_mut(camera_handle)
            .unwrap()
            .update_matrix_world_inverse(&matrix_world);
        (scene, camera_handle)
    }

    #[test]
    fn test_renderer_render_scene_camera() {
        let Some(mut renderer) = headless_renderer() else {
            return;
        };
        let (scene, camera_handle) = build_test_scene();
        let camera = scene.camera(camera_handle);
        let result = renderer.render(&scene, camera);
        assert!(result.is_ok(), "render failed: {result:?}");
        assert!(renderer.info.render.calls >= 1);
        assert!(!renderer.render_list.is_empty());
    }

    #[test]
    fn test_renderer_info_counts() {
        let Some(mut renderer) = headless_renderer() else {
            return;
        };
        let (scene, camera_handle) = build_test_scene();
        let camera = scene.camera(camera_handle);
        renderer.render(&scene, camera).expect("render");
        assert_eq!(renderer.info.render.calls, 1);
        assert_eq!(renderer.info.render.frame_calls, 1);
        assert!(renderer.info.render.draw_calls >= 1);
        assert!(renderer.info.render.triangles >= 1);
        assert_eq!(renderer.info.frame, 1);
    }

    #[test]
    fn test_renderer_read_pixels() {
        let Some(mut renderer) = headless_renderer() else {
            return;
        };
        let (scene, camera_handle) = build_test_scene();
        let camera = scene.camera(camera_handle);
        renderer.render(&scene, camera).expect("render");
        let pixels = renderer.read_pixels().expect("read pixels");
        assert_ne!(pixels.len(), 0);
        assert_eq!(pixels.len() % 4, 0);
    }

    #[test]
    fn test_renderer_capture_frame() {
        let Some(mut renderer) = headless_renderer() else {
            return;
        };
        let (scene, camera_handle) = build_test_scene();
        let camera = scene.camera(camera_handle);
        renderer.render(&scene, camera).expect("render");
        let frame = renderer.capture_frame().expect("capture frame");
        assert_eq!(frame.width, 64);
        assert_eq!(frame.height, 64);
        assert!(
            !frame.is_blank(0),
            "frame should not be blank after rendering a triangle"
        );
        let png = frame.to_png().expect("png");
        assert!(png.len() > 8);
    }

    #[test]
    fn test_renderer_capture_frame_blank() {
        let Some(mut renderer) = headless_renderer() else {
            return;
        };
        let scene = Scene::new();
        let mut camera = Camera::new();
        camera.update_projection_matrix();
        renderer.render(&scene, &camera).expect("render empty scene");
        let frame = renderer.capture_frame().expect("capture frame");
        assert!(frame.is_blank(2), "empty scene should be blank");
    }

    #[test]
    fn test_renderer_render_empty_scene() {
        let Some(mut renderer) = headless_renderer() else {
            return;
        };
        let scene = Scene::new();
        let mut camera = Camera::new();
        camera.update_projection_matrix();
        let result = renderer.render(&scene, &camera);
        assert!(result.is_ok(), "empty scene render failed: {result:?}");
        assert_eq!(renderer.render_list.len(), 0);
    }

    #[test]
    fn test_renderer_geometry_cache() {
        let Some(mut renderer) = headless_renderer() else {
            return;
        };
        let (scene, camera_handle) = build_test_scene();
        let camera = scene.camera(camera_handle);
        renderer.render(&scene, camera).expect("render");
        assert_eq!(renderer.geometry_cache.len(), 1);
        // Second render reuses the cache.
        renderer.render(&scene, camera).expect("render 2");
        assert_eq!(renderer.geometry_cache.len(), 1);
    }

    // --- geometry helpers ---

    #[test]
    fn test_geometry_index_roundtrip() {
        let mut geometry = BufferGeometry::new();
        geometry.set_index(IndexArray::from_slice(&[0, 1, 2]));
        let index = geometry.index().expect("index");
        assert_eq!(index.to_vec(), vec![0, 1, 2]);
    }

    #[test]
    fn test_camera_uniform_default() {
        let uniform = CameraUniform::default();
        assert_eq!(uniform.view_proj, Matrix4::identity());
        assert_eq!(uniform.near_far, Vector2::new(0.0, 0.0));
    }

    // --- strict headless acceptance tests ---
    //
    // These panic (rather than skip) when no adapter is available, because
    // headless operation is a hard requirement of the crate.

    #[test]
    fn test_headless_strict() {
        let renderer = WebGpuRenderer::new_headless(64, 64)
            .expect("headless renderer creation must succeed");
        assert_eq!(renderer.width, 64);
        assert_eq!(renderer.height, 64);
        assert_eq!(renderer.msaa.samples, 4);
        assert_ne!(renderer.device.adapter_name(), "");
    }

    #[test]
    fn test_headless_render_triangle_strict() {
        let mut renderer = WebGpuRenderer::new_headless(64, 64)
            .expect("headless renderer creation must succeed");
        let (scene, camera_handle) = build_test_scene();
        let camera = scene.camera(camera_handle);
        renderer
            .render(&scene, camera)
            .expect("headless render must succeed");
        let frame = renderer
            .capture_frame()
            .expect("headless capture must succeed");
        assert!(
            !frame.is_blank(0),
            "rendered triangle must produce non-blank pixels"
        );
    }

    #[test]
    fn test_headless_read_pixels_strict() {
        let mut renderer = WebGpuRenderer::new_headless(32, 32)
            .expect("headless renderer creation must succeed");
        let (scene, camera_handle) = build_test_scene();
        let camera = scene.camera(camera_handle);
        renderer.render(&scene, camera).expect("render");
        let pixels = renderer.read_pixels().expect("read pixels");
        assert_eq!(pixels.len(), 32 * 32 * 4);
    }

    // --- acceptance tests (exact names from agent_37.json) ---

    #[test]
    fn renderer_new_headless() {
        let renderer = WebGpuRenderer::new_headless(64, 64).expect("headless renderer");
        assert_eq!(renderer.width, 64);
        assert_eq!(renderer.height, 64);
        assert_eq!(renderer.pixel_ratio, 1.0);
        assert!(!renderer.is_disposed());
    }

    #[test]
    fn renderer_set_size_pixel_ratio() {
        let mut renderer = WebGpuRenderer::new_headless(64, 64).expect("headless renderer");
        renderer.set_size(128, 96);
        assert_eq!(renderer.width, 128);
        assert_eq!(renderer.height, 96);
        renderer.set_pixel_ratio(2.0);
        assert_eq!(renderer.pixel_ratio, 2.0);
        assert_eq!(renderer.drawing_buffer_width(), 256);
        assert_eq!(renderer.drawing_buffer_height(), 192);
    }

    #[test]
    fn renderer_set_clear_color() {
        let mut renderer = WebGpuRenderer::new_headless(64, 64).expect("headless renderer");
        renderer.set_clear_color(Color::new_hex(0xff_00_00), 0.5);
        assert!((renderer.clear_color.r - 1.0).abs() < 1e-6);
        assert!(renderer.clear_color.g.abs() < 1e-6);
        assert!((renderer.clear_alpha - 0.5).abs() < 1e-6);
    }

    #[test]
    fn renderer_render_scene_camera() {
        let mut renderer = WebGpuRenderer::new_headless(64, 64).expect("headless renderer");
        let (scene, camera_handle) = build_test_scene();
        let camera = scene.camera(camera_handle);
        renderer.render(&scene, camera).expect("render");
        assert!(!renderer.render_list.is_empty());
        assert_eq!(renderer.info.render.calls, 1);
    }

    #[test]
    fn renderer_read_pixels() {
        let mut renderer = WebGpuRenderer::new_headless(64, 64).expect("headless renderer");
        let (scene, camera_handle) = build_test_scene();
        let camera = scene.camera(camera_handle);
        renderer.render(&scene, camera).expect("render");
        let pixels = renderer.read_pixels().expect("read pixels");
        assert_eq!(pixels.len(), 64 * 64 * 4);
    }

    #[test]
    fn renderer_capture_frame() {
        let mut renderer = WebGpuRenderer::new_headless(64, 64).expect("headless renderer");
        let (scene, camera_handle) = build_test_scene();
        let camera = scene.camera(camera_handle);
        renderer.render(&scene, camera).expect("render");
        let frame = renderer.capture_frame().expect("capture");
        assert_eq!(frame.width, 64);
        assert_eq!(frame.height, 64);
        assert!(!frame.is_blank(0));
        assert!(frame.to_png().expect("png").len() > 8);
    }

    #[test]
    fn renderer_info_counts() {
        let mut renderer = WebGpuRenderer::new_headless(64, 64).expect("headless renderer");
        let (scene, camera_handle) = build_test_scene();
        let camera = scene.camera(camera_handle);
        renderer.render(&scene, camera).expect("render");
        assert_eq!(renderer.info.render.calls, 1);
        assert_eq!(renderer.info.render.frame_calls, 1);
        assert!(renderer.info.render.draw_calls >= 1);
        assert!(renderer.info.render.triangles >= 1);
        assert_eq!(renderer.info.frame, 1);
    }
}
