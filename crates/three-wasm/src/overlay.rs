//! Inspector render paths: wireframe, normals, UV checker, base-color and the
//! grid floor.
//!
//! The `three-wgpu` demo renderer draws every material with one compact
//! Lambertian WGSL shader (`MAIN_SHADER_WGSL`): it has no wireframe topology,
//! no normal-material shader and no line-primitive path. The inspector modes
//! therefore split into two mechanisms:
//!
//! * **Material swap** (`ModeMaterials`) — UV Checker and Base Color replace
//!   every mesh material with a `MeshBasicMaterial` (procedural checker
//!   `DataTexture`, or the original base color + base map). The renderer's
//!   own pipeline draws them; the lighting sliders are bypassed (flat
//!   `ambient = 1, key = 0, fill = 0`) so the modes read as unlit.
//! * **Direct wgpu pass** (`OverlayState`) — Wireframe, Normals and the grid
//!   floor are drawn by a small private pipeline owned by this module. After
//!   `WebGpuRenderer::render` has produced the frame in the offscreen render
//!   target (and before `present_frame` blits it to the canvas), the overlay
//!   acquires the resolved colour texture, attaches its own `Depth32Float`
//!   buffer and draws:
//!
//!   - *Wireframe*: a dark silhouette triangle pass (correct depth) followed
//!     by de-duplicated triangle edges as `LineList` (depth test + bias).
//!   - *Normals*: every mesh with a world-space normal → RGB fragment shader.
//!   - *Grid floor*: a depth-only pre-pass of the scene triangles, then grid
//!     lines that depth-test against the model.
//!
//! All colours in the direct pass are display-referred sRGB written straight
//! into the non-sRGB render target (the renderer's post pass is bypassed), so
//! uniform colours are authored as sRGB and need no transfer function.

use std::borrow::Cow;
use std::collections::HashMap;

use three_core::{
    Camera, MaterialHandle, MeshHandle, ObjectHandle, ObjectKind, Scene, TextureHandle, World,
};
use three_geometries::{Attribute, BufferGeometry, InstancedBufferGeometry, WireframeGeometry};
use three_materials::{
    DataTexture, MeshBasicMaterial, MeshBasicMaterialParameters, MeshLambertMaterial,
    MeshPhongMaterial, MeshPhysicalMaterial, MeshStandardMaterial, TextureFilter, Wrapping,
};
use three_math::{Color, Matrix4};
use three_wgpu::{matrix4_to_wgsl, WebGpuRenderer};
use wasm_bindgen::JsValue;
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingType, Buffer, BufferBindingType, BufferUsages, ColorTargetState,
    ColorWrites, CommandEncoderDescriptor, CompareFunction, DepthBiasState, DepthStencilState,
    Extent3d, FrontFace, IndexFormat, LoadOp, MultisampleState, Operations, PipelineLayout,
    PipelineLayoutDescriptor, PolygonMode, PrimitiveState, PrimitiveTopology,
    RenderPassColorAttachment, RenderPassDepthStencilAttachment, RenderPassDescriptor,
    RenderPipeline, RenderPipelineDescriptor, ShaderModuleDescriptor, ShaderSource, ShaderStages,
    StencilState, StoreOp, Texture, TextureAspect, TextureDescriptor, TextureDimension,
    TextureUsages, TextureView, TextureViewDescriptor, VertexAttribute, VertexBufferLayout,
    VertexFormat, VertexStepMode,
};
use wgpu::util::{BufferInitDescriptor, DeviceExt};

/// The five inspector render modes (persisted to the UI as `0..=4`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RenderMode {
    /// Original glTF / procedural materials, lit.
    Lit = 0,
    /// Dark silhouette + de-duplicated edge lines (direct wgpu pass).
    Wireframe = 1,
    /// World-space normals → RGB (direct wgpu pass).
    Normals = 2,
    /// Procedural UV-checker `DataTexture` on an unlit material.
    UvChecker = 3,
    /// Base color (+ base map) only, unlit.
    BaseColor = 4,
}

impl RenderMode {
    /// Parses a `0..=4` selector value.
    #[must_use]
    pub fn from_u32(value: u32) -> Option<Self> {
        match value {
            0 => Some(Self::Lit),
            1 => Some(Self::Wireframe),
            2 => Some(Self::Normals),
            3 => Some(Self::UvChecker),
            4 => Some(Self::BaseColor),
            _ => None,
        }
    }

    /// The `0..=4` selector value.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    /// Display name for the UI.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Lit => "Lit PBR",
            Self::Wireframe => "Wireframe",
            Self::Normals => "Normals",
            Self::UvChecker => "UV Checker",
            Self::BaseColor => "Base Color",
        }
    }

    /// Whether the mode forces flat (unlit) lighting.
    #[must_use]
    pub const fn is_unlit(self) -> bool {
        matches!(self, Self::UvChecker | Self::BaseColor)
    }

    /// Whether the mode is drawn by the direct wgpu pass (not the renderer).
    #[must_use]
    pub const fn is_direct_pass(self) -> bool {
        matches!(self, Self::Wireframe | Self::Normals)
    }
}

// ---------------------------------------------------------------------------
// WGSL
// ---------------------------------------------------------------------------

/// Shared uniform block: `mvp` transforms local → clip space (the model matrix
/// is pre-multiplied on the CPU), `payload` carries the pass-specific data
/// (colour `vec4` in column 0 for the flat shaders, the normal matrix for the
/// normals shader).
const MESH_UNIFORM_WGSL: &str = r"
struct MeshUniform {
    mvp : mat4x4<f32>,
    payload : mat4x4<f32>,
    _pad : array<f32, 32>,
};
@group(0) @binding(0) var<uniform> u : MeshUniform;
";

/// Vertex shader for the depth / silhouette passes: position only.
///
/// WGSL does not allow a matrix at a single `@location`: the instance matrix
/// arrives as four `vec4` columns (locations 2..5) and is reassembled here.
const MESH_VERT_POSITION_WGSL: &str = r"
struct VertexInput {
    @location(0) position : vec3<f32>,
    @location(1) normal : vec3<f32>,
    @location(2) inst0 : vec4<f32>,
    @location(3) inst1 : vec4<f32>,
    @location(4) inst2 : vec4<f32>,
    @location(5) inst3 : vec4<f32>,
};
@vertex
fn vs_main(input : VertexInput) -> @builtin(position) vec4<f32> {
    let instance = mat4x4<f32>(input.inst0, input.inst1, input.inst2, input.inst3);
    return u.mvp * instance * vec4<f32>(input.position, 1.0);
}
";

/// Vertex shader for the normals pass: position + world-space normal.
const MESH_VERT_NORMAL_WGSL: &str = r"
struct VertexOutput {
    @builtin(position) clip : vec4<f32>,
    @location(0) world_normal : vec3<f32>,
};
struct VertexInput {
    @location(0) position : vec3<f32>,
    @location(1) normal : vec3<f32>,
    @location(2) inst0 : vec4<f32>,
    @location(3) inst1 : vec4<f32>,
    @location(4) inst2 : vec4<f32>,
    @location(5) inst3 : vec4<f32>,
};
@vertex
fn vs_main(input : VertexInput) -> VertexOutput {
    var output : VertexOutput;
    let instance = mat4x4<f32>(input.inst0, input.inst1, input.inst2, input.inst3);
    output.clip = u.mvp * instance * vec4<f32>(input.position, 1.0);
    let n = u.payload * vec4<f32>(input.normal, 0.0);
    output.world_normal = normalize(n.xyz);
    return output;
}
";

/// Flat colour fragment (silhouette / edges): `payload[0]` is the sRGB colour.
const FLAT_FRAG_WGSL: &str = r"
@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return u.payload[0];
}
";

/// Depth pre-pass fragment: writes nothing (empty colour write mask). The
/// pipeline still declares the colour target so it is attachment-compatible
/// with the grid pass (wgpu rejects a vertex-only pipeline in a pass that has
/// a colour attachment).
const DEPTH_FRAG_WGSL: &str = r"
@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(0.0);
}
";

/// Normals fragment: world normals mapped to `[0, 1]` RGB.
const NORMAL_FRAG_WGSL: &str = r"
@fragment
fn fs_main(input : VertexOutput) -> @location(0) vec4<f32> {
    let n = clamp(input.world_normal * 0.5 + 0.5, vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(n, 1.0);
}
";

/// Line vertex shader, non-instanced (grid, non-instanced edges).
const LINE_VERT_PLAIN_WGSL: &str = r"
struct VertexInput {
    @location(0) position : vec3<f32>,
};
@vertex
fn vs_main(input : VertexInput) -> @builtin(position) vec4<f32> {
    return u.mvp * vec4<f32>(input.position, 1.0);
}
";

/// Line vertex shader, instanced (edges of an instanced mesh).
const LINE_VERT_INSTANCED_WGSL: &str = r"
struct VertexInput {
    @location(0) position : vec3<f32>,
    @location(1) inst0 : vec4<f32>,
    @location(2) inst1 : vec4<f32>,
    @location(3) inst2 : vec4<f32>,
    @location(4) inst3 : vec4<f32>,
};
@vertex
fn vs_main(input : VertexInput) -> @builtin(position) vec4<f32> {
    let instance = mat4x4<f32>(input.inst0, input.inst1, input.inst2, input.inst3);
    return u.mvp * instance * vec4<f32>(input.position, 1.0);
}
";

// ---------------------------------------------------------------------------
// GPU resource helpers
// ---------------------------------------------------------------------------

/// Creates a buffer initialised with `data` (vertex / index / uniform usage).
fn upload_buffer(device: &wgpu::Device, label: &str, data: &[u8], usage: BufferUsages) -> Buffer {
    device.create_buffer_init(&BufferInitDescriptor {
        label: Some(label),
        contents: data,
        usage,
    })
}

/// Bytes of a flat `f32` slice.
fn f32_bytes(values: &[f32]) -> &[u8] {
    bytemuck::cast_slice(values)
}

/// Bytes of a flat `u32` slice.
fn u32_bytes(values: &[u32]) -> &[u8] {
    bytemuck::cast_slice(values)
}

/// Flattens a position / normal attribute into a flat `xyz` `f32` vector.
///
/// Accepts the `F32` (item size 3) and `V3` layouts the loaders emit.
fn attribute_f32(attribute: &Attribute, item_size: u32) -> Option<Vec<f32>> {
    match attribute {
        Attribute::F32(buffer) if buffer.item_size == item_size => Some(buffer.array.clone()),
        Attribute::V2(buffer) if item_size == 2 => {
            Some(buffer.array.iter().flat_map(|v| [v[0], v[1]]).collect())
        }
        Attribute::V3(buffer) if item_size == 3 => {
            Some(buffer.array.iter().flat_map(|v| [v[0], v[1], v[2]]).collect())
        }
        Attribute::V4(buffer) if item_size == 4 => {
            Some(buffer.array.iter().flat_map(|v| [v[0], v[1], v[2], v[3]]).collect())
        }
        _ => None,
    }
}

/// The base `BufferGeometry` of either supported geometry resource type.
fn geometry_view(world: &World, handle: three_core::GeometryHandle) -> Option<&BufferGeometry> {
    if let Some(geometry) = world.geometry::<BufferGeometry>(handle) {
        return Some(geometry);
    }
    world
        .geometry::<InstancedBufferGeometry>(handle)
        .map(|geometry| &geometry.geometry)
}

/// The per-mesh instance count (0 / sentinel values collapse to 1).
fn mesh_instance_count(mesh: &three_core::Mesh, geometry: Option<&InstancedBufferGeometry>) -> u32 {
    if mesh.instance_count > 0 {
        return mesh.instance_count;
    }
    geometry
        .map(|g| g.instance_count)
        .filter(|count| *count != InstancedBufferGeometry::INFINITE && *count > 0)
        .unwrap_or(1)
}

/// Depth-first pre-order traversal of the scene graph (insertion order).
fn collect_handles(scene: &Scene) -> Vec<ObjectHandle> {
    let mut handles = Vec::new();
    let mut stack = vec![scene.root()];
    while let Some(handle) = stack.pop() {
        let Some(object) = scene.world.object(handle) else {
            continue;
        };
        for child in object.children.iter().rev() {
            stack.push(*child);
        }
        handles.push(handle);
    }
    handles
}

/// Accumulates a world-space box (base half-extents + a translation offset).
fn accumulate_bounds(
    bounds_min: &mut [f32; 3],
    bounds_max: &mut [f32; 3],
    has_bounds: &mut bool,
    half: ([f32; 3], [f32; 3]),
    offset: [f32; 3],
) {
    for axis in 0..3 {
        bounds_min[axis] = bounds_min[axis].min(half.0[axis] + offset[axis]);
        bounds_max[axis] = bounds_max[axis].max(half.1[axis] + offset[axis]);
    }
    *has_bounds = true;
}

// ---------------------------------------------------------------------------
// Per-mesh GPU data
// ---------------------------------------------------------------------------

/// One mesh's private GPU resources for the direct pass.
struct OverlayMesh {
    /// The scene node (world matrix source).
    object: ObjectHandle,
    /// Triangle positions (flat `xyz`), vertex buffer slot 0.
    position_buffer: Buffer,
    /// Triangle normals (flat `xyz`), vertex buffer slot 1 (zero when absent).
    normal_buffer: Buffer,
    /// Index buffer (u32), when the geometry is indexed.
    index_buffer: Option<Buffer>,
    /// Index count (0 for non-indexed draws).
    index_count: u32,
    /// Vertex count (non-indexed draws).
    vertex_count: u32,
    /// Per-instance matrices (identity 1-instance buffer when not instanced).
    instance_buffer: Buffer,
    /// Instance count (1 when not instanced).
    instance_count: u32,
    /// Whether the mesh is instanced (selects the instanced draw / line pipeline).
    instanced: bool,
    /// De-duplicated edge line vertices (flat `xyz`), `None` when empty.
    edge_buffer: Option<Buffer>,
    /// Edge line vertex count.
    edge_count: u32,
    /// Per-mesh uniform (`mvp` + `payload`) for the triangle passes
    /// (silhouette colour / normal matrix).
    uniform_buffer: Buffer,
    /// Bind group referencing `uniform_buffer`.
    bind_group: BindGroup,
    /// Per-mesh uniform for the line pass (edge colour). A separate buffer
    /// because `write_buffer` is staged: the tri and line payload writes must
    /// not share a buffer (the last write would win for both draws).
    line_uniform_buffer: Buffer,
    /// Bind group referencing `line_uniform_buffer`.
    line_bind_group: BindGroup,
}

impl OverlayMesh {
    /// Binds the vertex buffers for a triangle draw (mesh layout).
    fn bind_mesh(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_vertex_buffer(0, self.position_buffer.slice(..));
        pass.set_vertex_buffer(1, self.normal_buffer.slice(..));
        pass.set_vertex_buffer(2, self.instance_buffer.slice(..));
    }

    /// Draws the mesh's triangles with the current pipeline.
    fn draw_triangles(&self, pass: &mut wgpu::RenderPass<'_>) {
        self.bind_mesh(pass);
        let instances = 0..self.instance_count;
        if let Some(index_buffer) = &self.index_buffer {
            pass.set_index_buffer(index_buffer.slice(..), IndexFormat::Uint32);
            pass.draw_indexed(0..self.index_count, 0, instances);
        } else {
            pass.draw(0..self.vertex_count, instances);
        }
    }

    /// Draws the mesh's edge lines with the current line pipeline.
    fn draw_edges(&self, pass: &mut wgpu::RenderPass<'_>) {
        let Some(edge_buffer) = &self.edge_buffer else {
            return;
        };
        pass.set_vertex_buffer(0, edge_buffer.slice(..));
        if self.instanced {
            pass.set_vertex_buffer(1, self.instance_buffer.slice(..));
        }
        pass.draw(0..self.edge_count, 0..self.instance_count);
    }
}

/// The grid floor line buffers.
struct GridData {
    /// Minor grid lines (every cell).
    minor_buffer: Buffer,
    /// Minor line vertex count.
    minor_count: u32,
    /// Major grid lines (every 5th cell).
    major_buffer: Buffer,
    /// Major line vertex count.
    major_count: u32,
    /// Minor-line uniform (world → clip MVP, rewritten per frame).
    minor_uniform: Buffer,
    /// Minor-line bind group.
    minor_bind_group: BindGroup,
    /// Major-line uniform (world → clip MVP, rewritten per frame).
    major_uniform: Buffer,
    /// Major-line bind group.
    major_bind_group: BindGroup,
    /// Minor-line colour (sRGB).
    minor_color: [f32; 4],
    /// Major-line colour (sRGB).
    major_color: [f32; 4],
}

/// What the direct pass draws this frame.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum OverlayPass {
    /// Lit frame already in the render target; depth pre-pass + grid lines.
    GridOnly,
    /// Full frame: silhouette + edges (+ grid).
    Wireframe,
    /// Full frame: normals (+ grid).
    Normals,
}

/// Direct-wgpu inspector render paths (wireframe / normals / grid).
pub struct OverlayState {
    /// Shared bind-group layout (binding 0 = per-mesh uniform).
    bind_group_layout: Option<BindGroupLayout>,
    /// Shared pipeline layout.
    pipeline_layout: Option<PipelineLayout>,
    /// Depth-only triangle pipeline (vertex shader only, no fragment).
    depth_pipeline: Option<RenderPipeline>,
    /// Silhouette triangle pipeline (flat dark colour).
    tri_pipeline: Option<RenderPipeline>,
    /// World-normal triangle pipeline.
    normal_pipeline: Option<RenderPipeline>,
    /// Non-instanced line pipeline.
    line_pipeline: Option<RenderPipeline>,
    /// Instanced line pipeline.
    line_instanced_pipeline: Option<RenderPipeline>,
    /// Private depth buffer (recreated on resize).
    depth_texture: Option<Texture>,
    /// Private depth view.
    depth_view: Option<TextureView>,
    /// Depth buffer size it was created at.
    depth_size: (u32, u32),
    /// Per-mesh GPU data for the active scene.
    meshes: Vec<OverlayMesh>,
    /// Grid floor buffers (built from the active scene bounds).
    grid: Option<GridData>,
    /// Whether the grid floor is drawn (the scene-control toggle).
    grid_visible: bool,
    /// Whether the mesh / grid data is stale and must be rebuilt.
    dirty: bool,
}

impl Default for OverlayState {
    fn default() -> Self {
        Self {
            bind_group_layout: None,
            pipeline_layout: None,
            depth_pipeline: None,
            tri_pipeline: None,
            normal_pipeline: None,
            line_pipeline: None,
            line_instanced_pipeline: None,
            depth_texture: None,
            depth_view: None,
            depth_size: (0, 0),
            meshes: Vec::new(),
            grid: None,
            grid_visible: false,
            dirty: true,
        }
    }
}

/// Silhouette colour (sRGB): a dark blue-grey surface under the edges.
const SILHOUETTE_SRGB: [f32; 4] = [0.075, 0.082, 0.10, 1.0];
/// Edge colour (sRGB): bright neutral.
const EDGE_SRGB: [f32; 4] = [0.78, 0.82, 0.90, 1.0];
/// Minor grid line colour (sRGB).
const GRID_MINOR_SRGB: [f32; 4] = [0.16, 0.17, 0.20, 1.0];
/// Major grid line colour (sRGB).
const GRID_MAJOR_SRGB: [f32; 4] = [0.28, 0.30, 0.35, 1.0];

impl OverlayState {
    /// Marks the mesh / grid GPU data stale (call on scene / model change).
    pub fn mark_dirty(&mut self) {
        self.dirty = true;
    }

    /// Shows or hides the grid floor (the scene-control toggle).
    pub fn set_grid_visible(&mut self, visible: bool) {
        self.grid_visible = visible;
    }

    /// Drops every GPU resource (scene swap / teardown).
    pub fn clear(&mut self) {
        self.meshes.clear();
        self.grid = None;
        self.depth_texture = None;
        self.depth_view = None;
        self.depth_size = (0, 0);
        self.dirty = true;
    }

    /// Lazily builds the pipelines (once per device).
    fn ensure_pipelines(&mut self, renderer: &WebGpuRenderer) -> Result<(), String> {
        if self.pipeline_layout.is_some() {
            return Ok(());
        }
        let device = &renderer.device;
        let color_format = renderer.render_target.format;

        let bind_group_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("three-rs inspector uniform layout"),
            entries: &[BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::VERTEX_FRAGMENT,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("three-rs inspector pipeline layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let depth_module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("three-rs inspector depth shader"),
            source: ShaderSource::Wgsl(Cow::Owned(format!(
                "{MESH_UNIFORM_WGSL}{MESH_VERT_POSITION_WGSL}{DEPTH_FRAG_WGSL}"
            ))),
        });
        let tri_module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("three-rs inspector silhouette shader"),
            source: ShaderSource::Wgsl(Cow::Owned(format!(
                "{MESH_UNIFORM_WGSL}{MESH_VERT_POSITION_WGSL}{FLAT_FRAG_WGSL}"
            ))),
        });
        let normal_module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("three-rs inspector normals shader"),
            source: ShaderSource::Wgsl(Cow::Owned(format!(
                "{MESH_UNIFORM_WGSL}{MESH_VERT_NORMAL_WGSL}{NORMAL_FRAG_WGSL}"
            ))),
        });
        let line_plain_module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("three-rs inspector line shader"),
            source: ShaderSource::Wgsl(Cow::Owned(format!(
                "{MESH_UNIFORM_WGSL}{LINE_VERT_PLAIN_WGSL}{FLAT_FRAG_WGSL}"
            ))),
        });
        let line_instanced_module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("three-rs inspector instanced line shader"),
            source: ShaderSource::Wgsl(Cow::Owned(format!(
                "{MESH_UNIFORM_WGSL}{LINE_VERT_INSTANCED_WGSL}{FLAT_FRAG_WGSL}"
            ))),
        });

        // Mesh layout: slot 0 = position (Float32x3), slot 1 = normal
        // (Float32x3), slot 2 = instanceMatrix (mat4x4 at location 2,
        // instance step). Every mesh binds all three slots (a zero normal
        // buffer / identity instance buffer when the geometry lacks them).
        let mesh_layout = [
            VertexBufferLayout {
                array_stride: 12,
                step_mode: VertexStepMode::Vertex,
                attributes: &[VertexAttribute {
                    format: VertexFormat::Float32x3,
                    offset: 0,
                    shader_location: 0,
                }],
            },
            VertexBufferLayout {
                array_stride: 12,
                step_mode: VertexStepMode::Vertex,
                attributes: &[VertexAttribute {
                    format: VertexFormat::Float32x3,
                    offset: 0,
                    shader_location: 1,
                }],
            },
            VertexBufferLayout {
                array_stride: 64,
                step_mode: VertexStepMode::Instance,
                attributes: &[
                    VertexAttribute {
                        format: VertexFormat::Float32x4,
                        offset: 0,
                        shader_location: 2,
                    },
                    VertexAttribute {
                        format: VertexFormat::Float32x4,
                        offset: 16,
                        shader_location: 3,
                    },
                    VertexAttribute {
                        format: VertexFormat::Float32x4,
                        offset: 32,
                        shader_location: 4,
                    },
                    VertexAttribute {
                        format: VertexFormat::Float32x4,
                        offset: 48,
                        shader_location: 5,
                    },
                ],
            },
        ];
        // Line layouts: slot 0 = position; instanced adds the instance matrix
        // at location 1 (slot 1).
        let line_layout = [VertexBufferLayout {
            array_stride: 12,
            step_mode: VertexStepMode::Vertex,
            attributes: &[VertexAttribute {
                format: VertexFormat::Float32x3,
                offset: 0,
                shader_location: 0,
            }],
        }];
        let line_instanced_layout = [
            VertexBufferLayout {
                array_stride: 12,
                step_mode: VertexStepMode::Vertex,
                attributes: &[VertexAttribute {
                    format: VertexFormat::Float32x3,
                    offset: 0,
                    shader_location: 0,
                }],
            },
            VertexBufferLayout {
                array_stride: 64,
                step_mode: VertexStepMode::Instance,
                attributes: &[
                    VertexAttribute {
                        format: VertexFormat::Float32x4,
                        offset: 0,
                        shader_location: 1,
                    },
                    VertexAttribute {
                        format: VertexFormat::Float32x4,
                        offset: 16,
                        shader_location: 2,
                    },
                    VertexAttribute {
                        format: VertexFormat::Float32x4,
                        offset: 32,
                        shader_location: 3,
                    },
                    VertexAttribute {
                        format: VertexFormat::Float32x4,
                        offset: 48,
                        shader_location: 4,
                    },
                ],
            },
        ];

        let primitive = |topology| PrimitiveState {
            topology,
            strip_index_format: None,
            front_face: FrontFace::Ccw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: PolygonMode::Fill,
            conservative: false,
        };
        let depth_state = |bias: i32| DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(CompareFunction::LessEqual),
            stencil: StencilState::default(),
            bias: DepthBiasState {
                constant: bias,
                slope_scale: 0.0,
                clamp: 0.0,
            },
        };
        let multisample = MultisampleState {
            count: 1,
            mask: !0,
            alpha_to_coverage_enabled: false,
        };
        let color_target = |format| ColorTargetState {
            format,
            blend: None,
            write_mask: ColorWrites::ALL,
        };
        let color_target_empty = |format| ColorTargetState {
            format,
            blend: None,
            write_mask: ColorWrites::empty(),
        };

        let make = |label: &str,
                    module: &wgpu::ShaderModule,
                    vs: &str,
                    fs: Option<(&str, ColorTargetState)>,
                    buffers: &[VertexBufferLayout<'_>],
                    topology: PrimitiveTopology,
                    depth: Option<DepthStencilState>|
         -> RenderPipeline {
            // wgpu 31 models vertex buffer slots as `Option` (a slot may be
            // left unbound); every slot here is bound.
            let buffer_options: Vec<Option<VertexBufferLayout<'_>>> =
                buffers.iter().map(|layout| Some(layout.clone())).collect();
            let (fragment_entry, fragment_target) = match fs {
                Some((entry, target)) => (Some(entry), Some(target)),
                None => (None, None),
            };
            let targets = [fragment_target];
            let fragment = fragment_entry.map(|entry| wgpu::FragmentState {
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                targets: &targets,
            });
            device.create_render_pipeline(&RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some(vs),
                    compilation_options: Default::default(),
                    buffers: &buffer_options,
                },
                primitive: primitive(topology),
                depth_stencil: depth,
                multisample,
                fragment,
                multiview_mask: None,
                cache: None,
            })
        };

        self.depth_pipeline = Some(make(
            "three-rs inspector depth pipeline",
            &depth_module,
            "vs_main",
            Some(("fs_main", color_target_empty(color_format))),
            &mesh_layout,
            PrimitiveTopology::TriangleList,
            Some(depth_state(0)),
        ));
        self.tri_pipeline = Some(make(
            "three-rs inspector silhouette pipeline",
            &tri_module,
            "vs_main",
            Some(("fs_main", color_target(color_format))),
            &mesh_layout,
            PrimitiveTopology::TriangleList,
            Some(depth_state(0)),
        ));
        self.normal_pipeline = Some(make(
            "three-rs inspector normals pipeline",
            &normal_module,
            "vs_main",
            Some(("fs_main", color_target(color_format))),
            &mesh_layout,
            PrimitiveTopology::TriangleList,
            Some(depth_state(0)),
        ));
        // LineList rejects a non-zero depth bias (wgpu validation), so the
        // edges rely on `LessEqual` against the silhouette depth (the edges
        // sit exactly on the surface).
        self.line_pipeline = Some(make(
            "three-rs inspector line pipeline",
            &line_plain_module,
            "vs_main",
            Some(("fs_main", color_target(color_format))),
            &line_layout,
            PrimitiveTopology::LineList,
            Some(depth_state(0)),
        ));
        self.line_instanced_pipeline = Some(make(
            "three-rs inspector instanced line pipeline",
            &line_instanced_module,
            "vs_main",
            Some(("fs_main", color_target(color_format))),
            &line_instanced_layout,
            PrimitiveTopology::LineList,
            Some(depth_state(0)),
        ));
        self.bind_group_layout = Some(bind_group_layout);
        self.pipeline_layout = Some(pipeline_layout);
        Ok(())
    }

    /// Lazily (re)creates the private depth buffer at the render-target size.
    fn ensure_depth(&mut self, renderer: &WebGpuRenderer) {
        let width = renderer.render_target.width.max(1);
        let height = renderer.render_target.height.max(1);
        if self.depth_view.is_some() && self.depth_size == (width, height) {
            return;
        }
        let texture = renderer.device.create_texture(&TextureDescriptor {
            label: Some("three-rs inspector depth"),
            size: Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&TextureViewDescriptor {
            aspect: TextureAspect::DepthOnly,
            ..TextureViewDescriptor::default()
        });
        self.depth_texture = Some(texture);
        self.depth_view = Some(view);
        self.depth_size = (width, height);
    }

    /// Rebuilds the per-mesh GPU data + grid for `scene`.
    ///
    /// Panic-free: malformed / missing attributes skip the offending mesh.
    pub fn rebuild(&mut self, renderer: &WebGpuRenderer, scene: &Scene) {
        if let Err(error) = self.ensure_pipelines(renderer) {
            web_sys::console::error_1(&JsValue::from_str(&format!(
                "inspector pipelines: {error}"
            )));
        }
        let Some(bind_group_layout) = self.bind_group_layout.clone() else {
            return;
        };
        let device = &renderer.device;
        let mut meshes: Vec<OverlayMesh> = Vec::new();
        let mut bounds_min = [f32::INFINITY; 3];
        let mut bounds_max = [f32::NEG_INFINITY; 3];
        let mut has_bounds = false;

        for handle in collect_handles(scene) {
            let Some(object) = scene.world.object(handle) else {
                continue;
            };
            let ObjectKind::Mesh(mesh_handle) = object.kind else {
                continue;
            };
            let Some(mesh) = scene.world.mesh(mesh_handle) else {
                continue;
            };
            let geometry_handle = mesh.geometry;
            let instanced_geometry =
                scene.world.geometry::<InstancedBufferGeometry>(geometry_handle);
            let Some(geometry) = geometry_view(&scene.world, geometry_handle) else {
                continue;
            };
            let Some(position) = geometry.get_attribute("position") else {
                continue;
            };
            let Some(positions) = attribute_f32(position, 3) else {
                continue;
            };
            let vertex_count = positions.len() / 3;
            if vertex_count == 0 {
                continue;
            }

            // Index buffer (u32); non-indexed geometries draw consecutive triples.
            let (index_buffer, index_count) = match geometry.index() {
                Some(index) => {
                    let indices = index.to_vec();
                    let buffer = upload_buffer(
                        device,
                        "three-rs inspector index",
                        u32_bytes(&indices),
                        BufferUsages::INDEX | BufferUsages::COPY_DST,
                    );
                    (Some(buffer), indices.len() as u32)
                }
                None => (None, 0),
            };

            // Normals (zero buffer when absent — the normals pass draws grey).
            let normals = geometry
                .get_attribute("normal")
                .and_then(|normal| attribute_f32(normal, 3))
                .filter(|normals| normals.len() == positions.len())
                .unwrap_or_else(|| vec![0.0; positions.len()]);

            // Per-instance matrices.
            let instances = mesh_instance_count(mesh, instanced_geometry);
            let instance_matrices: Vec<f32> = geometry
                .get_attribute("instanceMatrix")
                .and_then(|attribute| attribute_f32(attribute, 16))
                .filter(|matrices| matrices.len() >= instances as usize * 16)
                .unwrap_or_default();
            let instanced = instances > 1 && !instance_matrices.is_empty();
            let instance_count = if instanced { instances } else { 1 };
            let instance_buffer = if instanced {
                upload_buffer(
                    device,
                    "three-rs inspector instance",
                    f32_bytes(&instance_matrices),
                    BufferUsages::VERTEX | BufferUsages::COPY_DST,
                )
            } else {
                upload_buffer(
                    device,
                    "three-rs inspector identity",
                    f32_bytes(&[
                        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
                        0.0, 1.0,
                    ]),
                    BufferUsages::VERTEX | BufferUsages::COPY_DST,
                )
            };

            // De-duplicated edge lines (WireframeGeometry does the dedup).
            let edge_vertices: Vec<f32> = {
                let wireframe = WireframeGeometry::from_geometry(geometry.clone());
                let wireframe = wireframe.into_buffer_geometry();
                wireframe
                    .get_attribute("position")
                    .and_then(|attribute| attribute_f32(attribute, 3))
                    .unwrap_or_default()
            };
            let edge_buffer = if edge_vertices.is_empty() {
                None
            } else {
                Some(upload_buffer(
                    device,
                    "three-rs inspector edges",
                    f32_bytes(&edge_vertices),
                    BufferUsages::VERTEX | BufferUsages::COPY_DST,
                ))
            };
            let edge_count = (edge_vertices.len() / 3) as u32;

            // Per-mesh uniforms + bind groups (triangle pass and line pass
            // use separate buffers so their staged payload writes differ).
            let uniform_buffer = upload_buffer(
                device,
                "three-rs inspector uniform",
                &[0u8; 256],
                BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            );
            let bind_group = device.create_bind_group(&BindGroupDescriptor {
                label: Some("three-rs inspector bind group"),
                layout: &bind_group_layout,
                entries: &[BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                }],
            });
            let line_uniform_buffer = upload_buffer(
                device,
                "three-rs inspector line uniform",
                &[0u8; 256],
                BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            );
            let line_bind_group = device.create_bind_group(&BindGroupDescriptor {
                label: Some("three-rs inspector line bind group"),
                layout: &bind_group_layout,
                entries: &[BindGroupEntry {
                    binding: 0,
                    resource: line_uniform_buffer.as_entire_binding(),
                }],
            });

            // World bounds (base geometry + instance translations) for the grid.
            let matrix = object.matrix_world;
            let e = &matrix.elements;
            let mut half_min = [f32::INFINITY; 3];
            let mut half_max = [f32::NEG_INFINITY; 3];
            for vertex in positions.chunks_exact(3) {
                for axis in 0..3 {
                    half_min[axis] = half_min[axis].min(vertex[axis]);
                    half_max[axis] = half_max[axis].max(vertex[axis]);
                }
            }
            let half = (half_min, half_max);
            accumulate_bounds(
                &mut bounds_min,
                &mut bounds_max,
                &mut has_bounds,
                half,
                [e[12], e[13], e[14]],
            );
            if instanced {
                for instance in instance_matrices.chunks_exact(16) {
                    accumulate_bounds(
                        &mut bounds_min,
                        &mut bounds_max,
                        &mut has_bounds,
                        half,
                        [instance[12], instance[13], instance[14]],
                    );
                }
            }

            meshes.push(OverlayMesh {
                object: handle,
                position_buffer: upload_buffer(
                    device,
                    "three-rs inspector positions",
                    f32_bytes(&positions),
                    BufferUsages::VERTEX | BufferUsages::COPY_DST,
                ),
                normal_buffer: upload_buffer(
                    device,
                    "three-rs inspector normals",
                    f32_bytes(&normals),
                    BufferUsages::VERTEX | BufferUsages::COPY_DST,
                ),
                index_buffer,
                index_count,
                vertex_count: vertex_count as u32,
                instance_buffer,
                instance_count,
                instanced,
                edge_buffer,
                edge_count,
                uniform_buffer,
                bind_group,
                line_uniform_buffer,
                line_bind_group,
            });
        }

        self.meshes = meshes;
        self.grid = if has_bounds {
            self.build_grid(renderer, bounds_min, bounds_max)
        } else {
            None
        };
        self.dirty = false;
    }

    /// Builds the grid floor line buffers from the scene world bounds.
    fn build_grid(
        &mut self,
        renderer: &WebGpuRenderer,
        bounds_min: [f32; 3],
        bounds_max: [f32; 3],
    ) -> Option<GridData> {
        let bind_group_layout = self.bind_group_layout.clone()?;
        let device = &renderer.device;
        let size = [
            bounds_max[0] - bounds_min[0],
            bounds_max[1] - bounds_min[1],
            bounds_max[2] - bounds_min[2],
        ];
        let max_dim = size[0].max(size[1]).max(size[2]).max(0.001);
        let center = [
            (bounds_min[0] + bounds_max[0]) * 0.5,
            (bounds_min[1] + bounds_max[1]) * 0.5,
            (bounds_min[2] + bounds_max[2]) * 0.5,
        ];
        let span = (max_dim * 0.8).max(2.0);
        let step = span / 20.0;
        let y = bounds_min[1] - 0.02 * max_dim;
        let cells = 20u32;
        let mut minor: Vec<f32> = Vec::new();
        let mut major: Vec<f32> = Vec::new();
        for i in 0..=cells {
            let offset = -span + step * i as f32;
            let target = if i % 5 == 0 { &mut major } else { &mut minor };
            // Line along X at z = offset.
            target.extend_from_slice(&[center[0] - span, y, center[2] + offset]);
            target.extend_from_slice(&[center[0] + span, y, center[2] + offset]);
            // Line along Z at x = offset.
            target.extend_from_slice(&[center[0] + offset, y, center[2] - span]);
            target.extend_from_slice(&[center[0] + offset, y, center[2] + span]);
        }
        let minor_buffer = upload_buffer(
            device,
            "three-rs inspector grid minor",
            f32_bytes(&minor),
            BufferUsages::VERTEX | BufferUsages::COPY_DST,
        );
        let major_buffer = upload_buffer(
            device,
            "three-rs inspector grid major",
            f32_bytes(&major),
            BufferUsages::VERTEX | BufferUsages::COPY_DST,
        );
        let minor_count = (minor.len() / 3) as u32;
        let major_count = (major.len() / 3) as u32;
        let uniform = |label: &str, color: [f32; 4]| {
            let buffer = upload_buffer(
                device,
                label,
                &[0u8; 256],
                BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            );
            let bind_group = device.create_bind_group(&BindGroupDescriptor {
                label: Some("three-rs inspector grid bind group"),
                layout: &bind_group_layout,
                entries: &[BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                }],
            });
            let mut payload = [[0.0f32; 4]; 4];
            payload[0] = color;
            // The grid vertices are world-space; the MVP is rewritten every
            // frame from the camera (identity here is only a placeholder).
            let uniform = MeshUniform::new(Matrix4::identity(), payload);
            renderer
                .queue
                .write_buffer(&buffer, 0, bytemuck::bytes_of(&uniform));
            (buffer, bind_group)
        };
        let (minor_uniform, minor_bind_group) =
            uniform("three-rs inspector grid minor uniform", GRID_MINOR_SRGB);
        let (major_uniform, major_bind_group) =
            uniform("three-rs inspector grid major uniform", GRID_MAJOR_SRGB);
        Some(GridData {
            minor_buffer,
            minor_count,
            major_buffer,
            major_count,
            minor_uniform,
            minor_bind_group,
            major_uniform,
            major_bind_group,
            minor_color: GRID_MINOR_SRGB,
            major_color: GRID_MAJOR_SRGB,
        })
    }

    /// Writes the per-mesh `mvp` uniforms for the current camera (both the
    /// triangle and line uniform buffers).
    fn update_matrices(
        &self,
        renderer: &WebGpuRenderer,
        scene: &Scene,
        view_proj: &Matrix4,
    ) {
        for mesh in &self.meshes {
            let Some(object) = scene.world.object(mesh.object) else {
                continue;
            };
            let mut mvp = Matrix4::identity();
            mvp.multiply_matrices(view_proj, &object.matrix_world);
            let uniform = MeshUniform::new(mvp, [[0.0; 4]; 4]);
            let bytes = bytemuck::bytes_of(&uniform);
            renderer.queue.write_buffer(&mesh.uniform_buffer, 0, bytes);
            renderer.queue.write_buffer(&mesh.line_uniform_buffer, 0, bytes);
        }
    }

    /// Rewrites every mesh uniform's payload column 0 with a flat sRGB colour.
    ///
    /// `line` selects the line-pass uniform buffer (edge colour) vs the
    /// triangle-pass buffer (silhouette colour); the two are separate so the
    /// staged `write_buffer` calls do not collide.
    fn write_payload(
        &self,
        renderer: &WebGpuRenderer,
        scene: &Scene,
        view_proj: &Matrix4,
        color: [f32; 4],
        line: bool,
    ) {
        let mut payload = [[0.0f32; 4]; 4];
        payload[0] = color;
        for mesh in &self.meshes {
            let Some(object) = scene.world.object(mesh.object) else {
                continue;
            };
            let mut mvp = Matrix4::identity();
            mvp.multiply_matrices(view_proj, &object.matrix_world);
            let uniform = MeshUniform::new(mvp, payload);
            let bytes = bytemuck::bytes_of(&uniform);
            let buffer = if line {
                &mesh.line_uniform_buffer
            } else {
                &mesh.uniform_buffer
            };
            renderer.queue.write_buffer(buffer, 0, bytes);
        }
    }

    /// Rewrites every mesh uniform's payload with the inverse-transpose model
    /// matrix (the normals pass normal matrix).
    fn write_normal_matrices(&self, renderer: &WebGpuRenderer, scene: &Scene, view_proj: &Matrix4) {
        for mesh in &self.meshes {
            let Some(object) = scene.world.object(mesh.object) else {
                continue;
            };
            let mut mvp = Matrix4::identity();
            mvp.multiply_matrices(view_proj, &object.matrix_world);
            let mut normal = object.matrix_world;
            normal.invert();
            normal.transpose();
            let uniform = MeshUniform::new(mvp, matrix4_to_wgsl(&normal));
            renderer
                .queue
                .write_buffer(&mesh.uniform_buffer, 0, bytemuck::bytes_of(&uniform));
        }
    }

    /// The resolved (single-sampled) colour view of the render target.
    fn color_view(renderer: &WebGpuRenderer) -> TextureView {
        renderer
            .render_target
            .resolve_target
            .clone()
            .unwrap_or_else(|| renderer.render_target.view.clone())
    }

    /// Clears the private depth buffer and draws the grid / wireframe / normals
    /// pass into the render target, then submits.
    ///
    /// `present_frame` must be called afterwards to blit the result to the
    /// canvas. Returns the draw-call / triangle counts for the HUD.
    pub fn render(
        &mut self,
        renderer: &mut WebGpuRenderer,
        scene: &Scene,
        camera: &Camera,
        pass: OverlayPass,
    ) -> Result<(u32, u32), String> {
        if self.dirty {
            self.rebuild(renderer, scene);
        }
        self.ensure_pipelines(renderer)?;
        self.ensure_depth(renderer);
        let Some(depth_view) = self.depth_view.clone() else {
            return Err("inspector depth buffer unavailable".to_string());
        };
        let color_view = Self::color_view(renderer);

        // Clear colour: the renderer's clear colour is stored linear; the
        // direct pass bypasses the post pass, so encode it to sRGB here.
        let clear = renderer.clear_color;
        let clear = wgpu::Color {
            r: f64::from(linear_to_srgb(clear.r)),
            g: f64::from(linear_to_srgb(clear.g)),
            b: f64::from(linear_to_srgb(clear.b)),
            a: f64::from(renderer.clear_alpha),
        };

        let mut view_proj = Matrix4::identity();
        view_proj.multiply_matrices(&camera.projection_matrix, &camera.matrix_world_inverse);
        self.update_matrices(renderer, scene, &view_proj);

        let mut encoder = renderer
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("three-rs inspector overlay"),
            });

        let color_load = match pass {
            OverlayPass::GridOnly => LoadOp::Load,
            _ => LoadOp::Clear(clear),
        };
        {
            let mut render_pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("three-rs inspector pass"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: color_load,
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(Operations {
                        load: LoadOp::Clear(1.0),
                        store: StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });

            match pass {
                OverlayPass::GridOnly => {
                    // Depth-only pre-pass: fills the private depth buffer so the
                    // grid lines depth-test against the model.
                    if let Some(pipeline) = self.depth_pipeline.clone() {
                        for mesh in &self.meshes {
                            render_pass.set_pipeline(&pipeline);
                            render_pass.set_bind_group(0, &mesh.bind_group, &[]);
                            mesh.draw_triangles(&mut render_pass);
                        }
                    }
                }
                OverlayPass::Wireframe => {
                    // Silhouette (dark, depth-writing), then bright edges.
                    if let Some(pipeline) = self.tri_pipeline.clone() {
                        self.write_payload(renderer, scene, &view_proj, SILHOUETTE_SRGB, false);
                        for mesh in &self.meshes {
                            render_pass.set_pipeline(&pipeline);
                            render_pass.set_bind_group(0, &mesh.bind_group, &[]);
                            mesh.draw_triangles(&mut render_pass);
                        }
                    }
                    if let Some(pipeline) = self.line_pipeline.clone() {
                        self.write_payload(renderer, scene, &view_proj, EDGE_SRGB, true);
                        for mesh in &self.meshes {
                            if mesh.instanced {
                                continue;
                            }
                            render_pass.set_pipeline(&pipeline);
                            render_pass.set_bind_group(0, &mesh.line_bind_group, &[]);
                            mesh.draw_edges(&mut render_pass);
                        }
                    }
                    if let Some(pipeline) = self.line_instanced_pipeline.clone() {
                        self.write_payload(renderer, scene, &view_proj, EDGE_SRGB, true);
                        for mesh in &self.meshes {
                            if !mesh.instanced {
                                continue;
                            }
                            render_pass.set_pipeline(&pipeline);
                            render_pass.set_bind_group(0, &mesh.line_bind_group, &[]);
                            mesh.draw_edges(&mut render_pass);
                        }
                    }
                }
                OverlayPass::Normals => {
                    if let Some(pipeline) = self.normal_pipeline.clone() {
                        self.write_normal_matrices(renderer, scene, &view_proj);
                        for mesh in &self.meshes {
                            render_pass.set_pipeline(&pipeline);
                            render_pass.set_bind_group(0, &mesh.bind_group, &[]);
                            mesh.draw_triangles(&mut render_pass);
                        }
                    }
                }
            }

            // Grid floor (every mode, when built and visible). The grid
            // vertices are world-space, so the MVP is the camera view-projection.
            if self.grid_visible {
                if let Some(grid) = &self.grid {
                    let minor = MeshUniform::new(
                        view_proj,
                        grid_payload(grid.minor_color),
                    );
                    renderer
                        .queue
                        .write_buffer(&grid.minor_uniform, 0, bytemuck::bytes_of(&minor));
                    let major = MeshUniform::new(
                        view_proj,
                        grid_payload(grid.major_color),
                    );
                    renderer
                        .queue
                        .write_buffer(&grid.major_uniform, 0, bytemuck::bytes_of(&major));
                    if let Some(pipeline) = self.line_pipeline.clone() {
                        render_pass.set_pipeline(&pipeline);
                        render_pass.set_bind_group(0, &grid.minor_bind_group, &[]);
                        render_pass.set_vertex_buffer(0, grid.minor_buffer.slice(..));
                        render_pass.draw(0..grid.minor_count, 0..1);
                        render_pass.set_bind_group(0, &grid.major_bind_group, &[]);
                        render_pass.set_vertex_buffer(0, grid.major_buffer.slice(..));
                        render_pass.draw(0..grid.major_count, 0..1);
                    }
                }
            }
        }

        // Draw-call / triangle statistics for the HUD (one draw per mesh per
        // pass; instanced meshes count their instances' triangles).
        let mut draws = self.meshes.len() as u32;
        let mut triangles = 0u64;
        for mesh in &self.meshes {
            let mesh_tris = if mesh.index_count > 0 {
                mesh.index_count / 3
            } else {
                mesh.vertex_count / 3
            };
            triangles += u64::from(mesh_tris) * u64::from(mesh.instance_count);
        }
        if pass == OverlayPass::Wireframe {
            draws += self
                .meshes
                .iter()
                .filter(|mesh| mesh.edge_buffer.is_some())
                .count() as u32;
        }
        if self.grid_visible && self.grid.is_some() {
            draws += 2;
        }

        renderer.queue.submit(Some(encoder.finish()));
        Ok((draws, triangles.min(u32::MAX as u64) as u32))
    }
}

/// Converts a linear-light component to sRGB (the display transfer).
#[must_use]
pub fn linear_to_srgb(component: f32) -> f32 {
    if component <= 0.0031308 {
        component * 12.92
    } else {
        1.055 * component.powf(1.0 / 2.4) - 0.055
    }
}

/// Converts an sRGB component to linear light.
#[must_use]
pub fn srgb_to_linear(component: f32) -> f32 {
    if component <= 0.04045 {
        component / 12.92
    } else {
        ((component + 0.055) / 1.055).powf(2.4)
    }
}

/// The per-mesh uniform block (256 bytes, WGSL `mat4x4` alignment).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MeshUniform {
    /// Local → clip space (view-projection × model, pre-multiplied).
    pub mvp: [[f32; 4]; 4],
    /// Pass payload: colour `vec4` in column 0, or the normal matrix.
    pub payload: [[f32; 4]; 4],
    /// Padding to 256 bytes (uniform buffer alignment safety).
    pub pad: [[f32; 4]; 8],
}

impl MeshUniform {
    /// Builds the uniform block.
    #[must_use]
    pub fn new(mvp: Matrix4, payload: [[f32; 4]; 4]) -> Self {
        Self {
            mvp: matrix4_to_wgsl(&mvp),
            payload,
            pad: [[0.0; 4]; 8],
        }
    }
}

/// Builds a colour payload (column 0 = sRGB colour) for the flat shaders.
#[must_use]
fn grid_payload(color: [f32; 4]) -> [[f32; 4]; 4] {
    let mut payload = [[0.0f32; 4]; 4];
    payload[0] = color;
    payload
}

// ---------------------------------------------------------------------------
// Material-swap modes (UV Checker / Base Color)
// ---------------------------------------------------------------------------

/// Per-scene material replacements for the unlit inspector modes.
///
/// The original material handles are saved on apply and restored on the next
/// apply / restore, so switching back to Lit PBR is lossless. Replacement
/// materials are inserted into the scene world (they live as long as the
/// scene; the handles go stale on scene swap, which clears this state).
pub struct ModeMaterials {
    /// Scene index these swaps belong to (`usize::MAX` = none).
    scene: usize,
    /// Saved original material per mesh payload.
    originals: Vec<(MeshHandle, MaterialHandle)>,
    /// Shared UV-checker material.
    checker: Option<MaterialHandle>,
    /// Base-color material per original material index.
    base_color: HashMap<usize, MaterialHandle>,
}

impl Default for ModeMaterials {
    fn default() -> Self {
        Self {
            scene: usize::MAX,
            originals: Vec::new(),
            checker: None,
            base_color: HashMap::new(),
        }
    }
}

impl ModeMaterials {
    /// Whether a swap is currently applied.
    #[must_use]
    pub fn is_applied(&self) -> bool {
        !self.originals.is_empty()
    }

    /// Resolves a mesh's material handle to the original when a swap is
    /// active (the inspector lists the original materials).
    #[must_use]
    pub fn resolve(&self, mesh_handle: MeshHandle, current: MaterialHandle) -> MaterialHandle {
        if self.originals.is_empty() {
            return current;
        }
        for &(handle, material) in &self.originals {
            if handle == mesh_handle {
                return material;
            }
        }
        current
    }

    /// Restores the original materials (no-op when nothing is applied).
    pub fn restore(&mut self, scene: &mut Scene) {
        for &(mesh_handle, material) in &self.originals {
            if let Some(mesh) = scene.world.meshes.get_mut_handle(mesh_handle.get()) {
                mesh.material = material;
            }
        }
        self.originals.clear();
        self.checker = None;
        self.base_color.clear();
        self.scene = usize::MAX;
    }

    /// Applies `mode` to `scene` (Lit restores the originals).
    pub fn apply(&mut self, scene_index: usize, scene: &mut Scene, mode: RenderMode) {
        if mode == RenderMode::Lit {
            self.restore(scene);
            return;
        }
        // Restore a previous swap first (idempotent mode switches).
        if self.is_applied() {
            self.restore(scene);
        }
        self.scene = scene_index;

        // Collect the meshes + their original materials.
        let mut meshes: Vec<(MeshHandle, MaterialHandle)> = Vec::new();
        for handle in collect_handles(scene) {
            let Some(object) = scene.world.object(handle) else {
                continue;
            };
            let ObjectKind::Mesh(mesh_handle) = object.kind else {
                continue;
            };
            let Some(mesh) = scene.world.mesh(mesh_handle) else {
                continue;
            };
            meshes.push((mesh_handle, mesh.material));
        }
        self.originals = meshes.clone();

        match mode {
            RenderMode::UvChecker => {
                let texture = make_checker_texture();
                let texture_handle: TextureHandle = scene.world.insert_texture(texture);
                let material = MeshBasicMaterial::new(MeshBasicMaterialParameters {
                    color: Color::WHITE,
                    map: Some(texture_handle),
                    ..MeshBasicMaterialParameters::default()
                });
                let material_handle = scene.world.insert_material(material);
                self.checker = Some(material_handle);
                for &(mesh_handle, _) in &meshes {
                    assign_material(scene, mesh_handle, material_handle);
                }
            }
            RenderMode::BaseColor => {
                for &(mesh_handle, original) in &meshes {
                    let material_handle = *self.base_color.entry(original.index()).or_insert_with(|| {
                        let (color, map) = base_color_of(&scene.world, original);
                        let material = MeshBasicMaterial::new(MeshBasicMaterialParameters {
                            color,
                            map,
                            ..MeshBasicMaterialParameters::default()
                        });
                        scene.world.insert_material(material)
                    });
                    assign_material(scene, mesh_handle, material_handle);
                }
            }
            _ => {}
        }
    }
}

/// Builds the procedural UV-checker texture (64×64 RGBA8, 8×8 cells, repeat).
///
/// Texels are linear-light values (the renderer's post pass encodes to sRGB).
/// 64 px wide keeps `bytes_per_row` a multiple of 256 for the upload.
fn make_checker_texture() -> DataTexture {
    const SIZE: u32 = 64;
    const CELL: u32 = 8;
    let light = srgb_to_linear(0.88);
    let dark = srgb_to_linear(0.18);
    let mut data = Vec::with_capacity((SIZE * SIZE * 4) as usize);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let checker = ((x / CELL) + (y / CELL)) % 2 == 0;
            let value = if checker { light } else { dark };
            let byte = (value * 255.0) as u8;
            data.extend_from_slice(&[byte, byte, byte, 255]);
        }
    }
    let mut texture = DataTexture::new(data, SIZE, SIZE);
    texture.texture.wrap_s = Wrapping::Repeat;
    texture.texture.wrap_t = Wrapping::Repeat;
    texture.texture.mag_filter = TextureFilter::Nearest;
    texture.texture.min_filter = TextureFilter::Nearest;
    texture
}

/// Reads a material's base color + base map (the unlit inspection pair).
fn base_color_of(
    world: &World,
    handle: MaterialHandle,
) -> (Color, Option<TextureHandle>) {
    macro_rules! try_color {
        ($($ty:ty),* $(,)?) => {
            $(
                if let Some(material) = world.material::<$ty>(handle) {
                    return (material.parameters.color, material.parameters.map);
                }
            )*
        };
    }
    try_color!(
        MeshStandardMaterial,
        MeshPhysicalMaterial,
        MeshBasicMaterial,
        MeshLambertMaterial,
        MeshPhongMaterial,
    );
    (Color::WHITE, None)
}

/// Assigns `material` to a mesh payload.
fn assign_material(scene: &mut Scene, mesh_handle: MeshHandle, material: MaterialHandle) {
    if let Some(mesh) = scene.world.meshes.get_mut_handle(mesh_handle.get()) {
        mesh.material = material;
    }
}
