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
//! (a subset: camera / object / material uniform buffers in group 0).
//!
//! ## Scaffold note
//!
//! The types [`PipelineCache`], [`BindGroupCache`], [`RenderList`],
//! [`RenderTarget`], [`ShadowPass`] and [`Msaa`] are defined here so this
//! module is self-contained while the sibling modules (`pipeline_cache.rs`,
//! `bind_group_cache.rs`, `render_list.rs`, `render_target.rs`,
//! `shadow_pass.rs`, `msaa.rs`) are being written in parallel. Their
//! canonical homes are those modules per CONTRACTS.md §10; the
//! orchestrator should reconcile the duplicate definitions during
//! integration. The public API matches the frozen contract exactly.

use std::{
    collections::HashMap,
    fmt,
    time::{SystemTime, UNIX_EPOCH},
};

use bytemuck::{Pod, Zeroable};
use three_core::{
    Camera, GeometryHandle, LightHandle, MaterialHandle, MeshHandle, ObjectHandle, ObjectKind,
    Scene, World,
};
use three_geometries::BufferGeometry;
use three_materials::{
    LineBasicMaterial, LineDashedMaterial, Material, MeshBasicMaterial, MeshDepthMaterial,
    MeshDistanceMaterial, MeshLambertMaterial, MeshMatcapMaterial, MeshNormalMaterial,
    MeshPhongMaterial, MeshPhysicalMaterial, MeshStandardMaterial, MeshToonMaterial,
    PointsMaterial, RawShaderMaterial, ShadowMaterial, ShaderMaterial, SpriteMaterial,
};
use three_math::{Color, Frustum, Matrix4, Vector3};
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry as WgpuBindGroupEntry, BindGroupLayout,
    BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingType, BlendState, Buffer,
    BufferBindingType, BufferDescriptor, BufferUsages, CommandEncoder, Extent3d, Face, IndexFormat,
    LoadOp, MultisampleState, Operations, PipelineLayout, PipelineLayoutDescriptor, PolygonMode,
    PrimitiveState, PrimitiveTopology, RenderPass, RenderPassColorAttachment,
    RenderPassDepthStencilAttachment, RenderPipeline, RenderPipelineDescriptor, ShaderStages,
    StoreOp, TextureFormat, TextureUsages, TextureView, TextureViewDescriptor, TexelCopyBufferInfo,
    TexelCopyBufferLayout, TexelCopyTextureInfo, VertexAttribute, VertexBufferLayout, VertexFormat,
    VertexStepMode,
};

use crate::device::{Device, Frame, RendererError, Surface};

/// The WGSL shader used by the main render pass.
///
/// A compact Lambertian shader: the vertex stage transforms positions by
/// `model` / `view_proj` and passes the world-space normal; the fragment
/// stage applies a fixed directional light plus ambient term, modulated by
/// the material colour. This is the minimal shader needed to produce
/// non-blank pixels for the headless visual-parity harness; the full
/// node-based shader compiler lives in `three-tsl`.
const MAIN_SHADER_WGSL: &str = r#"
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
    _pad : vec2<f32>,
}

struct MaterialUniform {
    color : vec4<f32>,
    emissive : vec4<f32>,
    roughness_metalness : vec2<f32>,
    opacity_alpha_test : vec2<f32>,
    _pad : vec2<f32>,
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
"#;

/// Camera uniform buffer (224 bytes), matching CONTRACTS.md §9.4.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct CameraUniform {
    /// Combined view-projection matrix.
    pub view_proj: [[f32; 4]; 4],
    /// View matrix.
    pub view: [[f32; 4]; 4],
    /// Projection matrix.
    pub proj: [[f32; 4]; 4],
    /// Camera world position (xyz) and 1.0 (w).
    pub position: [f32; 4],
    /// Near and far plane distances.
    pub near_far: [f32; 2],
    /// Padding to 224 bytes.
    pub pad: [f32; 2],
}

/// Object uniform buffer (216 bytes), matching CONTRACTS.md §9.4.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct ObjectUniform {
    /// Model matrix.
    pub model: [[f32; 4]; 4],
    /// Model-view matrix.
    pub model_view: [[f32; 4]; 4],
    /// Normal matrix.
    pub normal: [[f32; 4]; 4],
    /// Object tint (rgb) and alpha.
    pub color: [f32; 4],
    /// Padding to 216 bytes.
    pub pad: [f32; 2],
}

/// Material uniform buffer (56 bytes), matching CONTRACTS.md §9.4.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct MaterialUniform {
    /// Base colour (rgb) and opacity (a).
    pub color: [f32; 4],
    /// Emissive colour (rgb) and 1.0 (a).
    pub emissive: [f32; 4],
    /// Roughness and metalness.
    pub roughness_metalness: [f32; 2],
    /// Opacity and alpha-test threshold.
    pub opacity_alpha_test: [f32; 2],
    /// Padding to 56 bytes.
    pub pad: [f32; 2],
}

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

/// A single vertex attribute description.
///
/// This is a thin alias for [`wgpu::VertexAttribute`] so the public API
/// reads naturally while staying zero-cost.
pub type VertexAttributeDesc = wgpu::VertexAttribute;

/// A vertex layout: the stride and the attribute list.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct VertexLayout {
    /// The attributes, in location order.
    pub attributes: Vec<VertexAttributeDesc>,
    /// The vertex stride in bytes.
    pub stride: u32,
}

impl VertexLayout {
    /// Creates the standard position + normal layout (24-byte stride).
    #[must_use]
    pub fn position_normal() -> Self {
        Self {
            attributes: vec![
                VertexAttributeDesc {
                    shader_location: 0,
                    offset: 0,
                    format: VertexFormat::Float32x3,
                },
                VertexAttributeDesc {
                    shader_location: 1,
                    offset: 12,
                    format: VertexFormat::Float32x3,
                },
            ],
            stride: 24,
        }
    }

    /// Returns the wgpu vertex buffer layout.
    #[must_use]
    pub fn to_wgpu(&self) -> VertexBufferLayout<'_> {
        VertexBufferLayout {
            array_stride: u64::from(self.stride),
            step_mode: VertexStepMode::Vertex,
            attributes: &self.attributes,
        }
    }
}

/// A render pipeline cache key.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PipelineKey {
    /// A hash of the material / shader.
    pub material_hash: u64,
    /// The vertex layout.
    pub vertex_layout: VertexLayout,
    /// The colour target format.
    pub target_format: TextureFormat,
    /// The MSAA sample count.
    pub msaa_samples: u32,
    /// The depth buffer format.
    pub depth_format: TextureFormat,
    /// The primitive topology.
    pub primitive_topology: PrimitiveTopology,
    /// The face culling mode.
    pub cull_mode: Option<Face>,
    /// The blend state.
    pub blend: Option<BlendState>,
}

/// A cache of render pipelines keyed by [`PipelineKey`].
pub struct PipelineCache {
    pipelines: HashMap<PipelineKey, RenderPipeline>,
    layouts: HashMap<VertexLayout, PipelineLayout>,
}

impl fmt::Debug for PipelineCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PipelineCache")
            .field("len", &self.pipelines.len())
            .finish()
    }
}

impl Default for PipelineCache {
    fn default() -> Self {
        Self::new()
    }
}

impl PipelineCache {
    /// Creates an empty cache.
    #[must_use]
    pub fn new() -> Self {
        Self {
            pipelines: HashMap::new(),
            layouts: HashMap::new(),
        }
    }

    /// Returns the pipeline for `key`, creating it if absent.
    ///
    /// The created pipeline uses the built-in [`MAIN_SHADER_WGSL`] shader
    /// with the key's topology, culling, blending and MSAA state.
    pub fn get_or_create(
        &mut self,
        device: &Device,
        key: &PipelineKey,
        label: &str,
    ) -> Result<RenderPipeline, RendererError> {
        if let Some(pipeline) = self.pipelines.get(key) {
            return Ok(pipeline.clone());
        }

        let shader = device.create_shader_module_from_wgsl("three-rs pipeline cache", MAIN_SHADER_WGSL);
        let bind_group_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("three-rs pipeline cache bgl"),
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
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::VERTEX | ShaderStages::FRAGMENT,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("three-rs pipeline cache layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let vertex_layout = key.vertex_layout.to_wgpu();
        let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(vertex_layout)],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: key.target_format,
                    blend: key.blend,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: PrimitiveState {
                topology: key.primitive_topology,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: key.cull_mode,
                unclipped_depth: false,
                polygon_mode: PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: key.depth_format,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: MultisampleState {
                count: key.msaa_samples.max(1),
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview_mask: None,
            cache: None,
        });

        self.layouts.insert(key.vertex_layout.clone(), pipeline_layout);
        self.pipelines.insert(key.clone(), pipeline.clone());
        Ok(pipeline)
    }

    /// Removes all cached pipelines.
    pub fn clear(&mut self) {
        self.pipelines.clear();
        self.layouts.clear();
    }

    /// Returns the number of cached pipelines.
    #[must_use]
    pub fn len(&self) -> usize {
        self.pipelines.len()
    }

    /// Returns `true` if the cache is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pipelines.is_empty()
    }
}

/// A bind-group layout cache key.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct LayoutKey {
    /// The number of uniform bindings.
    pub uniform_count: u32,
    /// The number of texture bindings.
    pub texture_count: u32,
    /// The number of storage bindings.
    pub storage_count: u32,
}

/// A bind-group cache key.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct BindGroupKey {
    /// The layout key.
    pub layout: LayoutKey,
    /// A hash of the bound resources.
    pub resource_hash: u64,
}

/// A bind-group entry (a binding index and its resource).
#[derive(Clone, Debug)]
pub enum BindGroupEntryResource {
    /// A uniform buffer.
    Buffer(Buffer),
    /// A texture view.
    TextureView(TextureView),
    /// A sampler.
    Sampler(wgpu::Sampler),
}

/// A single bind-group entry.
#[derive(Clone, Debug)]
pub struct BindGroupEntry {
    /// The binding index.
    pub binding: u32,
    /// The resource.
    pub resource: BindGroupEntryResource,
}

/// A cache of bind groups.
pub struct BindGroupCache {
    groups: HashMap<BindGroupKey, BindGroup>,
    layouts: HashMap<LayoutKey, BindGroupLayout>,
}

impl fmt::Debug for BindGroupCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BindGroupCache")
            .field("len", &self.groups.len())
            .finish()
    }
}

impl Default for BindGroupCache {
    fn default() -> Self {
        Self::new()
    }
}

impl BindGroupCache {
    /// Creates an empty cache.
    #[must_use]
    pub fn new() -> Self {
        Self {
            groups: HashMap::new(),
            layouts: HashMap::new(),
        }
    }

    /// Returns the bind-group layout for `key`, creating it if absent.
    pub fn get_or_create_layout(
        &mut self,
        device: &Device,
        key: &LayoutKey,
        label: &str,
    ) -> BindGroupLayout {
        if let Some(layout) = self.layouts.get(key) {
            return layout.clone();
        }
        let mut entries = Vec::new();
        for index in 0..key.uniform_count {
            entries.push(BindGroupLayoutEntry {
                binding: index,
                visibility: ShaderStages::VERTEX | ShaderStages::FRAGMENT,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            });
        }
        for index in 0..key.texture_count {
            entries.push(BindGroupLayoutEntry {
                binding: key.uniform_count + index,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            });
        }
        for index in 0..key.storage_count {
            entries.push(BindGroupLayoutEntry {
                binding: key.uniform_count + key.texture_count + index,
                visibility: ShaderStages::VERTEX | ShaderStages::FRAGMENT,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            });
        }
        let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &entries,
        });
        self.layouts.insert(key.clone(), layout.clone());
        layout
    }

    /// Returns the bind group for `key`, creating it from `entries` if absent.
    pub fn get_or_create_uniforms(
        &mut self,
        device: &Device,
        layout: &BindGroupLayout,
        entries: &[BindGroupEntry],
    ) -> BindGroup {
        let mut resource_hash = 0u64;
        for entry in entries {
            resource_hash = resource_hash
                .wrapping_mul(31)
                .wrapping_add(u64::from(entry.binding));
            resource_hash = resource_hash.wrapping_add(match &entry.resource {
                BindGroupEntryResource::Buffer(buffer) => buffer.size(),
                BindGroupEntryResource::TextureView(view) => {
                    u64::from(view.texture().size().width)
                }
                BindGroupEntryResource::Sampler(_) => 0,
            });
        }
        let key = BindGroupKey {
            layout: LayoutKey {
                uniform_count: entries.len() as u32,
                texture_count: 0,
                storage_count: 0,
            },
            resource_hash,
        };
        if let Some(group) = self.groups.get(&key) {
            return group.clone();
        }
        let wgpu_entries = entries
            .iter()
            .map(|entry| WgpuBindGroupEntry {
                binding: entry.binding,
                resource: match &entry.resource {
                    BindGroupEntryResource::Buffer(buffer) => buffer.as_entire_binding(),
                    BindGroupEntryResource::TextureView(view) => {
                        wgpu::BindingResource::TextureView(view)
                    }
                    BindGroupEntryResource::Sampler(sampler) => {
                        wgpu::BindingResource::Sampler(sampler)
                    }
                },
            })
            .collect::<Vec<_>>();
        let group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("three-rs bind group"),
            layout,
            entries: &wgpu_entries,
        });
        self.groups.insert(key, group.clone());
        group
    }

    /// Removes all cached bind groups.
    pub fn clear(&mut self) {
        self.groups.clear();
        self.layouts.clear();
    }

    /// Returns the number of cached bind groups.
    #[must_use]
    pub fn len(&self) -> usize {
        self.groups.len()
    }
}

/// A single renderable item.
#[derive(Clone, Copy, Debug)]
pub struct RenderItem {
    /// The object node.
    pub object: ObjectHandle,
    /// The mesh payload.
    pub mesh: MeshHandle,
    /// The geometry resource.
    pub geometry: GeometryHandle,
    /// The material resource.
    pub material: MaterialHandle,
    /// The view-space depth (for sorting).
    pub z: f32,
    /// The group order.
    pub group_order: u32,
    /// The render order.
    pub render_order: i32,
    /// The program (shader) ID.
    pub program_id: u64,
    /// The material ID.
    pub material_id: u64,
}

impl RenderItem {
    /// Computes the view-space depth of the item's world position.
    #[must_use]
    pub fn depth(world_position: &Vector3, view: &Matrix4) -> f32 {
        let transformed = world_position.apply_matrix4(view);
        -transformed.z
    }
}

/// The render list: opaque, transparent and transmissive items.
///
/// Built by traversing the scene, frustum-culling, and splitting by
/// material transparency. Sorted front-to-back for opaque and
/// back-to-front for transparent.
#[derive(Clone, Debug, Default)]
pub struct RenderList {
    /// Opaque items (sorted front-to-back).
    pub opaque: Vec<RenderItem>,
    /// Transparent items (sorted back-to-front).
    pub transparent: Vec<RenderItem>,
    /// Transmissive items.
    pub transmissive: Vec<RenderItem>,
}

impl RenderList {
    /// Creates an empty render list.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Builds the render list from `scene` and `camera`.
    ///
    /// Traverses the scene graph, skips invisible objects, frustum-culls
    /// meshes with a bounding sphere, and splits items into opaque /
    /// transparent / transmissive buckets.
    pub fn build(&mut self, scene: &Scene, camera: &Camera, _device: &Device) {
        self.clear();

        let view_proj = {
            let mut matrix = Matrix4::identity();
            matrix.multiply_matrices(&camera.projection_matrix, &camera.matrix_world_inverse);
            matrix
        };
        let frustum = Frustum::new().set_from_projection_matrix(&view_proj);
        let view = camera.matrix_world_inverse;

        let root = scene.root();
        // Manual stack traversal so we keep the `ObjectHandle` for each node
        // (the `Scene::traverse` callback only receives `&Object3D`).
        let mut stack = vec![root];
        while let Some(handle) = stack.pop() {
            let Some(object) = scene.world.object(handle) else {
                continue;
            };
            // Mirror Three.js `projectObject`: an invisible node prunes its
            // whole subtree.
            if !object.visible {
                continue;
            }
            for child in object.children.iter().rev() {
                stack.push(*child);
            }
            let ObjectKind::Mesh(mesh_handle) = object.kind else {
                continue;
            };
            let Some(mesh) = scene.world.mesh(mesh_handle) else {
                continue;
            };
            let Some(geometry) = scene.world.geometry::<BufferGeometry>(mesh.geometry) else {
                continue;
            };

            // Frustum culling (skipped when the geometry has no bounds yet).
            if object.frustum_culled {
                if let Some(sphere) = geometry.bounding_sphere {
                    let mut world_sphere = sphere;
                    world_sphere.apply_matrix4(&object.matrix_world);
                    if !frustum.intersects_sphere(&world_sphere) {
                        continue;
                    }
                }
            }

            let world_position = object.matrix_world.extract_position();
            let z = RenderItem::depth(&world_position, &view);

            let Some(material) = as_dyn_material(&scene.world, mesh.material) else {
                continue;
            };

            let item = RenderItem {
                object: handle,
                mesh: mesh_handle,
                geometry: mesh.geometry,
                material: mesh.material,
                z,
                group_order: 0,
                render_order: object.render_order,
                program_id: 0,
                material_id: u64::from(mesh.material.get().index),
            };

            if material.transparent() {
                self.transparent.push(item);
            } else {
                self.opaque.push(item);
            }
        }
    }

    /// Sorts the render list: opaque front-to-back, transparent back-to-front.
    pub fn sort(&mut self) {
        self.opaque.sort_by(|a, b| {
            a.render_order
                .cmp(&b.render_order)
                .then(a.z.total_cmp(&b.z))
                .then(a.program_id.cmp(&b.program_id))
                .then(a.material_id.cmp(&b.material_id))
        });
        self.transparent.sort_by(|a, b| {
            a.render_order
                .cmp(&b.render_order)
                .then(b.z.total_cmp(&a.z))
                .then(a.program_id.cmp(&b.program_id))
                .then(a.material_id.cmp(&b.material_id))
        });
        self.transmissive.sort_by(|a, b| a.z.total_cmp(&b.z));
    }

    /// Removes all items.
    pub fn clear(&mut self) {
        self.opaque.clear();
        self.transparent.clear();
        self.transmissive.clear();
    }

    /// Returns the total number of items.
    #[must_use]
    pub fn len(&self) -> usize {
        self.opaque.len() + self.transparent.len() + self.transmissive.len()
    }

    /// Returns `true` if the render list is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A handle to a render target.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct RenderTargetHandle(pub u32);

/// An offscreen render target with colour and depth attachments.
pub struct RenderTarget {
    /// The colour texture (multisampled when `sample_count > 1`).
    pub texture: wgpu::Texture,
    /// The colour texture view.
    pub view: TextureView,
    /// The depth texture.
    pub depth: Option<wgpu::Texture>,
    /// The depth texture view.
    pub depth_view: Option<TextureView>,
    /// The width in pixels.
    pub width: u32,
    /// The height in pixels.
    pub height: u32,
    /// The colour format.
    pub format: TextureFormat,
    /// The MSAA sample count.
    pub sample_count: u32,
    /// The resolve target view (when MSAA is active).
    pub resolve_target: Option<TextureView>,
    /// The single-sample resolve texture (when MSAA is active).
    pub resolve_texture: Option<wgpu::Texture>,
}

impl fmt::Debug for RenderTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RenderTarget")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("format", &self.format)
            .field("sample_count", &self.sample_count)
            .finish()
    }
}

impl RenderTarget {
    /// Creates a new render target.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &Device,
        width: u32,
        height: u32,
        format: TextureFormat,
        samples: u32,
    ) -> Self {
        let samples = samples.max(1);
        let usage =
            TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC | TextureUsages::TEXTURE_BINDING;
        let size = Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };

        let (texture, view, resolve_target, resolve_texture) = if samples > 1 {
            let msaa_texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("three-rs msaa colour"),
                size,
                mip_level_count: 1,
                sample_count: samples,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let msaa_view = msaa_texture.create_view(&TextureViewDescriptor::default());

            let resolve_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("three-rs resolve colour"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let resolve_view = resolve_tex.create_view(&TextureViewDescriptor::default());
            (msaa_texture, msaa_view, Some(resolve_view), Some(resolve_tex))
        } else {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("three-rs colour"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = texture.create_view(&TextureViewDescriptor::default());
            (texture, view, None, None)
        };

        let depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("three-rs depth"),
            size,
            mip_level_count: 1,
            sample_count: samples,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let depth_view = depth.create_view(&TextureViewDescriptor::default());

        Self {
            texture,
            view,
            depth: Some(depth),
            depth_view: Some(depth_view),
            width,
            height,
            format,
            sample_count: samples,
            resolve_target,
            resolve_texture,
        }
    }

    /// Resizes the render target (recreating the textures).
    pub fn resize(&mut self, device: &Device, width: u32, height: u32) {
        if width == self.width && height == self.height {
            return;
        }
        *self = Self::new(device, width, height, self.format, self.sample_count);
    }

    /// Returns the colour texture to copy from for readback.
    #[must_use]
    pub fn readback_texture(&self) -> &wgpu::Texture {
        self.resolve_texture.as_ref().unwrap_or(&self.texture)
    }

    /// Returns the colour view to attach to the render pass.
    #[must_use]
    pub fn colour_view(&self) -> TextureView {
        self.view.clone()
    }

    /// Returns the depth view to attach to the render pass.
    #[must_use]
    pub fn depth_view(&self) -> Option<TextureView> {
        self.depth_view.clone()
    }

    /// Returns the resolve target view.
    #[must_use]
    pub fn resolve_target(&self) -> Option<TextureView> {
        self.resolve_target.clone()
    }
}

/// Multisample anti-aliasing state.
#[derive(Clone, Copy, Debug)]
pub struct Msaa {
    /// The sample count.
    pub samples: u32,
    /// Whether a resolve pass is required.
    pub resolve: bool,
}

impl Msaa {
    /// Creates a new MSAA state.
    #[must_use]
    pub fn new(samples: u32) -> Self {
        let samples = samples.max(1);
        Self {
            samples,
            resolve: samples > 1,
        }
    }

    /// Returns the maximum sample count supported by `device` for RGBA8.
    #[must_use]
    pub fn supported(device: &Device) -> u32 {
        let features = device
            .adapter
            .get_texture_format_features(TextureFormat::Rgba8Unorm);
        features
            .flags
            .supported_sample_counts()
            .into_iter()
            .max()
            .unwrap_or(1)
    }
}

/// GPU-side geometry buffers.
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

/// The shadow pass.
///
/// Renders depth for shadow-casting lights. The full cascade / cube /
/// spot implementation lives in `shadow_pass.rs` (agent 40); this
/// scaffold records the light list and is a no-op on the GPU until that
/// lands.
pub struct ShadowPass {
    /// The shadow map width.
    pub width: u32,
    /// The shadow map height.
    pub height: u32,
    /// The lights that cast shadows.
    pub lights: Vec<LightHandle>,
    /// Whether the shadow pass is enabled.
    pub enabled: bool,
}

impl fmt::Debug for ShadowPass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ShadowPass")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("lights", &self.lights.len())
            .field("enabled", &self.enabled)
            .finish()
    }
}

impl ShadowPass {
    /// Creates a new shadow pass.
    pub fn new(_device: &Device, width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            lights: Vec::new(),
            enabled: false,
        }
    }

    /// Renders the shadow map for the given lights.
    ///
    /// This is a scaffold: it collects the shadow-casting lights and
    /// records them. The GPU depth pass is implemented in `shadow_pass.rs`.
    pub fn render(
        &mut self,
        _encoder: &mut CommandEncoder,
        scene: &Scene,
        lights: &[LightHandle],
        _camera: &Camera,
    ) {
        self.lights.clear();
        for handle in lights {
            if let Some(light) = scene.world.light(*handle) {
                if light.cast_shadow {
                    self.lights.push(*handle);
                }
            }
        }
        self.enabled = !self.lights.is_empty();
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
    // --- internal state ---
    pipeline: Option<RenderPipeline>,
    bind_group_layout: Option<BindGroupLayout>,
    pipeline_layout: Option<PipelineLayout>,
    camera_buffer: Option<Buffer>,
    object_buffer: Option<Buffer>,
    material_buffer: Option<Buffer>,
    bind_group: Option<BindGroup>,
    readback_buffer: Option<Buffer>,
    geometry_cache: HashMap<GeometryHandle, GeometryGpu>,
    depth_format: TextureFormat,
    colour_format: TextureFormat,
    sort_objects: bool,
    disposed: bool,
}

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

impl WebGpuRenderer {
    /// Creates a new renderer from a configuration.
    pub async fn new(config: RendererConfig) -> Result<Self, RendererError> {
        let device = Device::new(&config)?;
        Self::from_device(device, config, None).await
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
        let device = Device::new(&config)?;
        pollster::block_on(Self::from_device(device, config, None))
    }

    /// Creates a renderer from an existing device.
    pub async fn from_device(
        device: Device,
        config: RendererConfig,
        surface: Option<Surface>,
    ) -> Result<Self, RendererError> {
        let width = config.width.max(1);
        let height = config.height.max(1);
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
            camera_buffer: None,
            object_buffer: None,
            material_buffer: None,
            bind_group: None,
            readback_buffer: None,
            geometry_cache: HashMap::new(),
            depth_format: wgpu::TextureFormat::Depth32Float,
            colour_format,
            sort_objects: true,
            disposed: false,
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
        // TODO: support named render targets (agent 39).
    }

    /// Sets the viewport.
    pub fn set_viewport(&mut self, _x: u32, _y: u32, _w: u32, _h: u32) {
        // TODO: viewport state (agent 39).
    }

    /// Sets the scissor rectangle.
    pub fn set_scissor(&mut self, _x: u32, _y: u32, _w: u32, _h: u32) {
        // TODO: scissor state (agent 39).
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

        self.ensure_pipeline()?;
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

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("three-rs frame"),
            });

        // 3. Shadow pass.
        let lights = collect_lights(scene);
        self.shadow_pass.render(&mut encoder, scene, &lights, camera);

        // 4. Main pass.
        let colour_view = self.render_target.colour_view();
        let depth_view = self.render_target.depth_view();
        let resolve_target = self.render_target.resolve_target();
        let clear = self.clear_color_wgpu();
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

        let mut triangles = 0u32;
        for item in opaque.iter().chain(transparent.iter()).chain(transmissive.iter()) {
            triangles += self.draw_item(&mut render_pass, scene, camera, *item)?;
        }
        drop(render_pass);

        self.queue.submit(Some(encoder.finish()));

        self.info.render.draw_calls = self.info.render.draw_calls.wrapping_add(
            (opaque.len() + transparent.len() + transmissive.len()) as u32,
        );
        self.info.render.triangles = self.info.render.triangles.wrapping_add(triangles);
        self.info.memory.geometries = self.geometry_cache.len() as u32;
        self.info.memory.programs = self.pipelines.len() as u32;

        Ok(())
    }

    /// Async variant of [`WebGpuRenderer::render`].
    pub async fn render_async(
        &mut self,
        scene: &Scene,
        camera: &Camera,
    ) -> Result<(), RendererError> {
        self.render(scene, camera)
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
        let bytes_per_row = (row_bytes + 255) / 256 * 256;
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
        encoder.copy_texture_to_buffer(
            TexelCopyTextureInfo {
                texture: self.render_target.readback_texture(),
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
            wgpu::Extent3d {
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
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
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
        self.camera_buffer = None;
        self.object_buffer = None;
        self.material_buffer = None;
        self.bind_group = None;
        self.readback_buffer = None;
        self.disposed = true;
    }

    /// Returns `true` if the renderer has been disposed.
    #[must_use]
    pub fn is_disposed(&self) -> bool {
        self.disposed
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

    fn ensure_pipeline(&mut self) -> Result<(), RendererError> {
        if self.pipeline.is_some() {
            return Ok(());
        }
        let key = PipelineKey {
            material_hash: 0,
            vertex_layout: VertexLayout::position_normal(),
            target_format: self.colour_format,
            msaa_samples: self.msaa.samples,
            depth_format: self.depth_format,
            primitive_topology: PrimitiveTopology::TriangleList,
            cull_mode: Some(Face::Back),
            blend: None,
        };
        let pipeline = self.pipelines.get_or_create(&self.device, &key, "three-rs main")?;
        self.pipeline = Some(pipeline);
        Ok(())
    }

    fn ensure_bind_group(&mut self) -> Result<(), RendererError> {
        if self.bind_group.is_some() {
            return Ok(());
        }
        let device = &self.device;
        let camera_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("three-rs camera uniform"),
            size: std::mem::size_of::<CameraUniform>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let object_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("three-rs object uniform"),
            size: std::mem::size_of::<ObjectUniform>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let material_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("three-rs material uniform"),
            size: std::mem::size_of::<MaterialUniform>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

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
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::VERTEX | ShaderStages::FRAGMENT,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("three-rs main layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("three-rs main bg"),
            layout: &bind_group_layout,
            entries: &[
                WgpuBindGroupEntry {
                    binding: 0,
                    resource: camera_buffer.as_entire_binding(),
                },
                WgpuBindGroupEntry {
                    binding: 1,
                    resource: object_buffer.as_entire_binding(),
                },
                WgpuBindGroupEntry {
                    binding: 2,
                    resource: material_buffer.as_entire_binding(),
                },
            ],
        });

        self.camera_buffer = Some(camera_buffer);
        self.object_buffer = Some(object_buffer);
        self.material_buffer = Some(material_buffer);
        self.bind_group_layout = Some(bind_group_layout);
        self.pipeline_layout = Some(pipeline_layout);
        self.bind_group = Some(bind_group);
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
            view_proj: matrix4_to_wgsl(&view_proj),
            view: matrix4_to_wgsl(&camera.matrix_world_inverse),
            proj: matrix4_to_wgsl(&camera.projection_matrix),
            position: [position.x, position.y, position.z, 1.0],
            near_far: [camera.near, camera.far],
            pad: [0.0, 0.0],
        };
        self.queue
            .write_buffer(&buffer, 0, bytemuck::bytes_of(&uniform));
    }

    fn draw_item(
        &mut self,
        render_pass: &mut RenderPass,
        scene: &Scene,
        camera: &Camera,
        item: RenderItem,
    ) -> Result<u32, RendererError> {
        let object = scene
            .world
            .object(item.object)
            .ok_or_else(|| RendererError::InvalidState("stale object handle".to_string()))?;
        let mesh = scene
            .world
            .mesh(item.mesh)
            .ok_or_else(|| RendererError::InvalidState("stale mesh handle".to_string()))?;
        let geometry = scene
            .world
            .geometry::<BufferGeometry>(mesh.geometry)
            .ok_or_else(|| RendererError::InvalidState("stale geometry handle".to_string()))?;

        // Object uniform.
        let model = object.matrix_world;
        let mut model_view = Matrix4::identity();
        model_view.multiply_matrices(&camera.matrix_world_inverse, &model);
        let object_uniform = ObjectUniform {
            model: matrix4_to_wgsl(&model),
            model_view: matrix4_to_wgsl(&model_view),
            normal: matrix4_to_wgsl(&model),
            color: [1.0, 1.0, 1.0, 1.0],
            pad: [0.0, 0.0],
        };
        if let Some(buffer) = self.object_buffer.clone() {
            self.queue
                .write_buffer(&buffer, 0, bytemuck::bytes_of(&object_uniform));
        }

        // Material uniform.
        let colour = material_color(&scene.world, mesh.material);
        let material_uniform = MaterialUniform {
            color: [colour.r, colour.g, colour.b, 1.0],
            emissive: [0.0, 0.0, 0.0, 1.0],
            roughness_metalness: [1.0, 0.0],
            opacity_alpha_test: [1.0, 0.0],
            pad: [0.0, 0.0],
        };
        if let Some(buffer) = self.material_buffer.clone() {
            self.queue
                .write_buffer(&buffer, 0, bytemuck::bytes_of(&material_uniform));
        }

        // Geometry buffers.
        let gpu = self.ensure_geometry(item.geometry, geometry)?;

        // Draw.
        let pipeline = self
            .pipeline
            .clone()
            .ok_or_else(|| RendererError::InvalidState("pipeline not initialised".to_string()))?;
        let bind_group = self
            .bind_group
            .clone()
            .ok_or_else(|| RendererError::InvalidState("bind group not initialised".to_string()))?;
        render_pass.set_pipeline(&pipeline);
        render_pass.set_bind_group(0, &bind_group, &[]);
        render_pass.set_vertex_buffer(0, gpu.vertex_buffer.slice(..));
        if let Some(index_buffer) = gpu.index_buffer.clone() {
            render_pass.set_index_buffer(index_buffer.slice(..), gpu.index_format);
            render_pass.draw_indexed(0..gpu.index_count, 0, 0..1);
        } else {
            render_pass.draw(0..gpu.vertex_count, 0..1);
        }

        // Approximate triangle count.
        let triangles = if gpu.index_count > 0 {
            gpu.index_count / 3
        } else {
            gpu.vertex_count / 3
        };
        Ok(triangles)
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
                    .write_buffer(&buffer, 0, bytemuck::cast_slice::<u32, u8>(&indices));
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

/// Returns the material as a `&dyn Material`, or `None` if the concrete
/// type is unknown.
fn as_dyn_material<'a>(world: &'a World, handle: MaterialHandle) -> Option<&'a dyn Material> {
    macro_rules! try_material {
        ($($ty:ty),* $(,)?) => {
            $(
                if let Some(material) = world.material::<$ty>(handle) {
                    return Some(material);
                }
            )*
        };
    }
    try_material!(
        MeshBasicMaterial,
        MeshStandardMaterial,
        MeshPhysicalMaterial,
        MeshLambertMaterial,
        MeshPhongMaterial,
        MeshToonMaterial,
        MeshMatcapMaterial,
        MeshNormalMaterial,
        MeshDepthMaterial,
        MeshDistanceMaterial,
        PointsMaterial,
        LineBasicMaterial,
        LineDashedMaterial,
        ShaderMaterial,
        RawShaderMaterial,
        SpriteMaterial,
        ShadowMaterial,
    );
    None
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
    use three_core::{CameraHandle, MeshHandle, ObjectHandle};
    use three_geometries::{Attribute, BufferGeometry, IndexArray};
    use three_materials::{MeshBasicMaterial, MeshBasicMaterialParameters};
    use three_math::{Color, Matrix4, Vector3};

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
        assert_eq!(std::mem::size_of::<CameraUniform>(), 224);
        assert_eq!(std::mem::size_of::<ObjectUniform>(), 216);
        assert_eq!(std::mem::size_of::<MaterialUniform>(), 56);
        // GPU upload parity: bytemuck bytes match size_of.
        let camera = CameraUniform::default();
        assert_eq!(bytemuck::bytes_of(&camera).len(), std::mem::size_of::<CameraUniform>());
        let object = ObjectUniform::default();
        assert_eq!(bytemuck::bytes_of(&object).len(), std::mem::size_of::<ObjectUniform>());
        let material = MaterialUniform::default();
        assert_eq!(bytemuck::bytes_of(&material).len(), std::mem::size_of::<MaterialUniform>());
    }

    #[test]
    fn test_vertex_layout_position_normal() {
        let layout = VertexLayout::position_normal();
        assert_eq!(layout.stride, 24);
        assert_eq!(layout.attributes.len(), 2);
        assert_eq!(layout.attributes[0].shader_location, 0);
        assert_eq!(layout.attributes[0].offset, 0);
        assert_eq!(layout.attributes[0].format, VertexFormat::Float32x3);
        assert_eq!(layout.attributes[1].shader_location, 1);
        assert_eq!(layout.attributes[1].offset, 12);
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
        assert!(list.opaque.is_empty());
        assert!(list.transparent.is_empty());
        assert!(list.transmissive.is_empty());
    }

    #[test]
    fn test_render_list_clear() {
        let mut list = RenderList::new();
        list.opaque.push(RenderItem {
            object: ObjectHandle::NULL,
            mesh: MeshHandle::NULL,
            geometry: GeometryHandle::NULL,
            material: MaterialHandle::NULL,
            z: 0.0,
            group_order: 0,
            render_order: 0,
            program_id: 0,
            material_id: 0,
        });
        assert_eq!(list.len(), 1);
        list.clear();
        assert!(list.is_empty());
    }

    #[test]
    fn test_render_list_sort_opaque_front_to_back() {
        let mut list = RenderList::new();
        let make = |z: f32| RenderItem {
            object: ObjectHandle::NULL,
            mesh: MeshHandle::NULL,
            geometry: GeometryHandle::NULL,
            material: MaterialHandle::NULL,
            z,
            group_order: 0,
            render_order: 0,
            program_id: 0,
            material_id: 0,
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
        let make = |z: f32| RenderItem {
            object: ObjectHandle::NULL,
            mesh: MeshHandle::NULL,
            geometry: GeometryHandle::NULL,
            material: MaterialHandle::NULL,
            z,
            group_order: 0,
            render_order: 0,
            program_id: 0,
            material_id: 0,
        };
        list.transparent.push(make(1.0));
        list.transparent.push(make(10.0));
        list.transparent.push(make(5.0));
        list.sort();
        assert_eq!(list.transparent[0].z, 10.0);
        assert_eq!(list.transparent[1].z, 5.0);
        assert_eq!(list.transparent[2].z, 1.0);
    }

    #[test]
    fn test_render_item_depth() {
        let view = Matrix4::identity();
        let position = Vector3::new(0.0, 0.0, -5.0);
        let depth = RenderItem::depth(&position, &view);
        assert!((depth - 5.0).abs() < 1e-6);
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
        let key_a = PipelineKey {
            material_hash: 1,
            vertex_layout: VertexLayout::position_normal(),
            target_format: TextureFormat::Rgba8Unorm,
            msaa_samples: 4,
            depth_format: TextureFormat::Depth32Float,
            primitive_topology: PrimitiveTopology::TriangleList,
            cull_mode: Some(Face::Back),
            blend: None,
        };
        let key_b = key_a.clone();
        assert_eq!(key_a, key_b);
        let mut set = std::collections::HashSet::new();
        set.insert(key_a.clone());
        assert!(set.contains(&key_b));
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
        let key = LayoutKey {
            uniform_count: 3,
            texture_count: 2,
            storage_count: 1,
        };
        let mut set = std::collections::HashSet::new();
        set.insert(key.clone());
        assert!(set.contains(&key));
    }

    // --- shadow pass ---

    #[test]
    fn test_shadow_pass_new() {
        let pass = ShadowPass {
            width: 1024,
            height: 1024,
            lights: Vec::new(),
            enabled: false,
        };
        assert_eq!(pass.width, 1024);
        assert!(!pass.enabled);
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
            let mut camera = three_core::Camera::new();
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
        scene.set_position(mesh_handle, 0.0, 0.0, 0.0);

        let camera_handle = scene.create_camera();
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
        assert!(renderer.render_list.len() >= 1);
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
        assert!(!pixels.is_empty());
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
        assert!(!frame.is_blank(0), "frame should not be blank after rendering a triangle");
        let png = frame.to_png().expect("png");
        assert!(png.len() > 8);
    }

    #[test]
    fn test_renderer_capture_frame_blank() {
        let Some(mut renderer) = headless_renderer() else {
            return;
        };
        let scene = Scene::new();
        let mut camera = three_core::Camera::new();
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
        let mut camera = three_core::Camera::new();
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
    fn test_camera_uniform_zeroable() {
        let uniform = CameraUniform::zeroed();
        assert_eq!(uniform.view_proj, [[0.0; 4]; 4]);
        assert_eq!(uniform.near_far, [0.0, 0.0]);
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
        assert!(!renderer.device.adapter_name().is_empty());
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
}
