//! Depth-only shadow pass: cascade shadow maps, point-light cube shadows and
//! spot-light perspective shadows.
//!
//! 1:1 with Three.js r188's shadow rendering:
//!
//! * [`WebGLShadowMap.js`](https://github.com/mrdoob/three.js/blob/dev/src/renderers/webgl/WebGLShadowMap.js)
//!   â€” the classic render-to-shadow-map loop (the task's
//!   `src/renderers/common/ShadowMap.js` no longer exists in r188; its logic
//!   moved here). Owns the per-light viewport / frame-extent machinery, the
//!   `shadowSide` table (`FrontSide -> BackSide`, `BackSide -> FrontSide`,
//!   `DoubleSide -> DoubleSide`) and the depth-material selection.
//! * [`ShadowNode.js`](https://github.com/mrdoob/three.js/blob/dev/src/nodes/lighting/ShadowNode.js)
//!   â€” the WebGPU node-based shadow renderer: a `DepthTexture` with
//!   `LessEqualCompare`, a `[0, 1]` depth range and the `bias * projection *
//!   view` shadow matrix.
//! * [`PointShadowNode.js`](https://github.com/mrdoob/three.js/blob/dev/src/nodes/lighting/PointShadowNode.js)
//!   â€” point-light cube shadows: six 90Â° perspective faces (`+X, -X, +Y, -Y,
//!   +Z, -Z`), a pure-translation shadow matrix and the WebGL / WebGPU
//!   cube-direction tables.
//! * [`CSMShadowNode.js`](https://github.com/mrdoob/three.js/blob/dev/examples/jsm/csm/CSMShadowNode.js)
//!   â€” cascaded directional shadows: the `uniform` / `logarithmic` /
//!   `practical` (Î» = 0.5) split schemes and the per-cascade orthographic
//!   frusta.
//!
//! The CPU-side shadow state and matrix math live in `three-lights`
//! ([`three_lights::shadow`], [`three_lights::shadow_map`]); this module owns
//! the GPU resources (the depth atlas, the depth-only pipeline, the geometry
//! cache) and drives the render passes.
//!
//! # Architecture
//!
//! ```text
//! Scene + lights + camera
//!      â”‚
//!      â–¼
//! plan_lights()  â”€â”€ per light: ShadowMapSlot, layer_base, per-face matrices
//!      â”‚
//!      â–¼
//! collect_draws() â”€â”€ frustum cull + geometry upload + uniform pool
//!      â”‚
//!      â–¼
//! execute_passes() â”€â”€ one depth-only render pass per array layer
//! ```
//!
//! ## Depth atlas
//!
//! The atlas is a single 2-D **depth array texture**
//! (`depth32float`, `TEXTURE_BINDING | RENDER_ATTACHMENT`). Every
//! `(light, face)` pair owns one full array layer:
//!
//! | light kind   | faces                        | layer layout            |
//! | ------------ | ---------------------------- | ----------------------- |
//! | directional  | `CASCADE_COUNT` (4 cascades) | `layer_base + cascade`  |
//! | point        | `CUBE_FACE_COUNT` (6 faces)  | `layer_base + face`     |
//! | spot         | 1 perspective frustum        | `layer_base`            |
//!
//! This matches the frozen material bind-group layout
//! (`CONTRACTS.md` Â§9.4: `@binding(10) @group(1) var shadow_map:
//! texture_depth_2d_array;`). The main pass samples the atlas with
//! [`ShadowPass::depth_view`] and addresses a layer with
//! [`ShadowPass::face_layer`].
//!
//! The CPU-side [`three_lights::shadow_map::ShadowMap`] allocator still
//! carves `(x, y, w, h)` slots (shelf packing) so the resolution / face-count
//! policy is shared with the rest of the engine; the slot's `x` / `y` are
//! bookkeeping only (array layers are linear).
//!
//! ## Depth-only rendering
//!
//! The pipeline has **no colour attachments and no fragment stage**: the
//! rasterizer writes the interpolated `gl_Position.z / w` depth directly.
//! The vertex shader transforms `position` by the per-draw `view_proj *
//! model` uniform (uploaded through a dynamic-offset uniform buffer).
//!
//! ## Coordinate system
//!
//! Shadow cameras use [`CoordinateSystem::WebGpu`] (the `[0, 1]` depth
//! range), matching `ShadowNode.setupShadow` (`shadow.camera.coordinateSystem
//! = camera.coordinateSystem`). The shadow matrix is therefore the WebGPU
//! bias (`identity` Z) from [`three_lights::shadow::LightShadow::update_matrix`].
//!
//! ## Numerical parity
//!
//! * Cascade splits: `CascadeConfig::compute` (uniform / logarithmic /
//!   practical Î» = 0.5), `splits[0] == near`, `splits[N] == far`.
//! * Point cube directions / ups: the WebGL and WebGPU tables from
//!   `PointShadowNode.js` (the WebGPU set negates the X faces).
//! * Spot fov: `RAD2DEG * 2 * angle * focus`; aspect: `(mapSize.x /
//!   mapSize.y) * aspect`; far: `light.distance || camera.far`.
//! * Shadow matrix: `bias * projection * view` with the WebGPU identity-Z
//!   bias.
//!
//! # Contract gaps (reported to the orchestrator)
//!
//! * `three_core::Object3D` has no `cast_shadow` / `receive_shadow` fields, so
//!   the pass renders **every visible mesh** (upstream filters on
//!   `object.castShadow`). The light-side `cast_shadow` flag *is* honoured.
//! * `three_core::Light` (the arena payload) has no `target`, `distance` or
//!   `angle` fields. Directional / spot lights aim at the **world origin**;
//!   point / spot `distance` is `0` (use the shadow camera far plane); the
//!   spot cone angle is the upstream default `PI / 3`.
//! * `three_core::Camera` (the payload passed to [`ShadowPass::render`]) has
//!   no `layers` field, so layer filtering uses `Layers::ALL`.
//! * Per-object `shadowSide` is not available; the pipeline culls
//!   `Face::Back` (the upstream default for `FrontSide` materials). Override
//!   with [`ShadowPass::set_cull_mode`].

#![allow(clippy::missing_const_for_fn)] // const-ness depends on dependency crates
#![allow(
    clippy::float_cmp,
    reason = "1:1 Three.js parity requires exact float comparisons"
)]
#![allow(clippy::trivially_copy_pass_by_ref)] // JS-style `&self` API.

use std::borrow::Cow;
use std::mem::size_of;
use std::num::NonZeroU64;

use hashbrown::HashMap;
use three_core::{
    Camera, GeometryHandle, LightHandle, LightKind, Mesh, ObjectHandle, ObjectKind, Scene,
    ShadowConfig,
};
use three_geometries::{Attribute, BufferGeometry, IndexArray};
use three_lights::{
    CASCADE_COUNT, CUBE_FACE_COUNT, CascadeConfig, CascadeSplitMode, DirectionalLightShadow,
    LightShadow, PointLightShadow, ShadowCamera, ShadowLightType, ShadowMap, ShadowMapSlot,
    SpotLightShadow,
};
use three_math::{CoordinateSystem, Frustum, Matrix4, Vector2};
use wgpu::util::{BufferInitDescriptor, DeviceExt};
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingResource, BindingType, Buffer, BufferBinding, BufferBindingType,
    BufferDescriptor, BufferUsages, CommandEncoder, CompareFunction, DepthBiasState,
    DepthStencilState, Device, Extent3d, Face, IndexFormat, LoadOp, MultisampleState, Operations,
    PipelineCompilationOptions, PipelineLayout, PipelineLayoutDescriptor, PolygonMode,
    PrimitiveState, PrimitiveTopology, RenderPipeline, RenderPipelineDescriptor, ShaderModule,
    ShaderModuleDescriptor, ShaderSource, ShaderStages, StencilState, StoreOp, Texture,
    TextureAspect, TextureComponentSwizzle, TextureDescriptor, TextureDimension, TextureFormat,
    TextureUsages, TextureView, TextureViewDescriptor, TextureViewDimension, VertexAttribute,
    VertexBufferLayout, VertexFormat, VertexStepMode,
};

/// The depth format of the shadow atlas.
///
/// `depth32float` is the WebGPU-native depth format (the `[0, 1]` range used
/// by `ShadowNode.js`); it is renderable and sampleable on every backend.
pub const SHADOW_DEPTH_FORMAT: TextureFormat = TextureFormat::Depth32Float;

/// The number of cascades in a directional cascade shadow map.
///
/// Re-exported from [`three_lights::shadow_map::CASCADE_COUNT`] so the
/// renderer and the main pass agree on the cascade count.
pub const SHADOW_CASCADE_COUNT: usize = CASCADE_COUNT;

/// The number of cube faces in a point-light shadow map.
pub const SHADOW_CUBE_FACE_COUNT: usize = CUBE_FACE_COUNT;

/// The maximum number of draws per frame the uniform pool can hold.
///
/// The pool is `MAX_DRAWS_PER_FRAME * slot_size` bytes (1 MiB at the typical
/// 256-byte alignment); draws beyond the limit are skipped with a log
/// warning rather than panicking.
pub const MAX_DRAWS_PER_FRAME: usize = 4096;

/// The default cascade split mode (upstream `CSMShadowNode` default).
pub const DEFAULT_SPLIT_MODE: CascadeSplitMode = CascadeSplitMode::Practical;

/// The default spot-light cone angle (upstream `SpotLight.angle = PI / 3`).
pub const DEFAULT_SPOT_ANGLE: f32 = std::f32::consts::FRAC_PI_3;

/// The default spot-light shadow camera fov (upstream `SpotLightShadow`).
pub const DEFAULT_SPOT_FOV: f32 = 50.0;

/// The default point-light shadow camera fov (upstream `PointLightShadow`).
pub const DEFAULT_POINT_FOV: f32 = 90.0;

/// The depth-only shadow-pass shader.
///
/// A single vertex stage transforms the position by the per-draw uniform;
/// there is deliberately **no fragment stage** so the pass writes depth only.
pub const SHADOW_SHADER: &str = r"// Depth-only shadow pass: no fragment stage, the rasterizer writes depth.
struct DrawUniform {
    model : mat4x4<f32>,
    view_proj : mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> draw : DrawUniform;

@vertex
fn vs(@location(0) position : vec3<f32>) -> @builtin(position) vec4<f32> {
    return draw.view_proj * draw.model * vec4<f32>(position, 1.0);
}
";

/// The per-draw uniform block (128 bytes, `#[repr(C)]`).
///
/// Uploaded through a dynamic-offset uniform buffer: `model` is the mesh's
/// world matrix and `view_proj` is the light face's
/// `projection * matrix_world_inverse`. Both are column-major
/// (`Matrix4::elements` order), matching WGSL `mat4x4<f32>`.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DrawUniform {
    /// The mesh world matrix (column-major).
    pub model: [[f32; 4]; 4],
    /// The light face view-projection matrix (column-major).
    pub view_proj: [[f32; 4]; 4],
}

/// The per-cascade plan of a directional light.
///
/// Returned by [`plan_directional`]; consumed by [`ShadowPass::plan_lights`].
#[derive(Clone, Debug)]
pub struct DirectionalPlan {
    /// Per-cascade view-projection matrices (world -> clip).
    pub view_proj: [Matrix4; CASCADE_COUNT],
    /// Per-cascade shadow matrices (world -> shadow UV + depth).
    pub shadow_matrix: [Matrix4; CASCADE_COUNT],
    /// The `CASCADE_COUNT + 1` split distances (`splits[0] == near`).
    pub splits: [f32; CASCADE_COUNT + 1],
}

/// The six-face plan of a point light.
///
/// Returned by [`plan_point`]; consumed by [`ShadowPass::plan_lights`].
#[derive(Clone, Debug)]
pub struct PointPlan {
    /// Per-face view-projection matrices (world -> clip), `+X, -X, +Y, -Y, +Z, -Z`.
    pub view_proj: [Matrix4; CUBE_FACE_COUNT],
    /// Per-face shadow matrices (the pure translation by `-lightPosition`).
    pub shadow_matrix: [Matrix4; CUBE_FACE_COUNT],
}

/// The single-frustum plan of a spot light.
///
/// Returned by [`plan_spot`]; consumed by [`ShadowPass::plan_lights`].
#[derive(Clone, Debug)]
pub struct SpotPlan {
    /// The perspective view-projection matrix (world -> clip).
    pub view_proj: Matrix4,
    /// The shadow matrix (world -> shadow UV + depth).
    pub shadow_matrix: Matrix4,
}

/// Computes the cascade plan of a directional light.
///
/// `config` supplies the orthographic shadow camera
/// (`camera_left/right/top/bottom/near/far`) and the shadow-map resolution;
/// `light_world` is the light's world matrix; `camera` supplies the
/// *viewing* camera's `near` / `far`, which define the cascade split range
/// (upstream `CSMShadowNode._getBreaks` uses `camera.near` / `camera.far`);
/// `split_mode` selects the split scheme; `resolution` is the texels per
/// cascade.
///
/// The light aims at the **world origin** (the arena `Light` payload has no
/// `target` field â€” see the module documentation). The shadow matrices use
/// the WebGPU `[0, 1]` depth range and the identity-Z bias.
#[must_use]
pub fn plan_directional(
    config: &ShadowConfig,
    light_world: &Matrix4,
    camera: &Camera,
    split_mode: CascadeSplitMode,
    resolution: u32,
) -> DirectionalPlan {
    let mut shadow = DirectionalLightShadow::with_camera(orthographic_camera(config));
    apply_shadow_config(&mut shadow.base, config);
    let target_world = Matrix4::identity();
    shadow.update_matrices(light_world, &target_world);

    let cascade = CascadeConfig::compute(resolution, camera.near, camera.far, split_mode);
    let mut plan = DirectionalPlan {
        view_proj: [Matrix4::identity(); CASCADE_COUNT],
        shadow_matrix: [Matrix4::identity(); CASCADE_COUNT],
        splits: cascade.splits,
    };
    for i in 0..CASCADE_COUNT {
        // Degenerate cascade (far <= near): keep the identity matrix rather
        // than produce inf / NaN (upstream `makeOrthographic` divides by
        // `far - near` without a guard).
        if cascade.splits[i + 1] <= cascade.splits[i] {
            continue;
        }
        // Each cascade reuses the light's view matrix but gets its own
        // [near, far] depth range.
        let mut cam = shadow.camera;
        cam.near = cascade.splits[i];
        cam.far = cascade.splits[i + 1];
        cam.update_projection_matrix();

        plan.view_proj[i].multiply_matrices(&cam.projection_matrix, &cam.matrix_world_inverse);
        // Full-frame bias: the array layer replaces the atlas viewport.
        shadow
            .base
            .update_matrix(&ShadowCamera::Orthographic(cam), None);
        plan.shadow_matrix[i] = shadow.base.matrix;
    }
    plan
}

/// Computes the six-face plan of a point light.
///
/// `config` supplies the perspective shadow camera (`camera_near` /
/// `camera_far`, fov `90`, aspect `1`); `light_world` is the light's world
/// matrix. `distance` is `0` (the arena `Light` payload has no `distance`
/// field), so the camera far plane is used (upstream
/// `light.distance || camera.far`). The shadow matrix of every face is the
/// pure translation by `-lightPosition` (upstream `PointShadowNode`).
#[must_use]
pub fn plan_point(config: &ShadowConfig, light_world: &Matrix4) -> PointPlan {
    let mut shadow = PointLightShadow::with_camera(perspective_camera(config, DEFAULT_POINT_FOV));
    apply_shadow_config(&mut shadow.base, config);
    let distance = 0.0;
    shadow.update_matrices(light_world, distance);

    let mut plan = PointPlan {
        view_proj: [Matrix4::identity(); CUBE_FACE_COUNT],
        shadow_matrix: [Matrix4::identity(); CUBE_FACE_COUNT],
    };
    for face in 0..CUBE_FACE_COUNT {
        shadow.update_face(light_world, distance, face);
        let cam = shadow.camera;
        plan.view_proj[face].multiply_matrices(&cam.projection_matrix, &cam.matrix_world_inverse);
        plan.shadow_matrix[face] = shadow.base.matrix;
    }
    plan
}

/// Computes the perspective plan of a spot light.
///
/// `config` supplies the perspective shadow camera; `light_world` is the
/// light's world matrix. The cone angle is [`DEFAULT_SPOT_ANGLE`] and the
/// distance is `0` (the arena `Light` payload has no `angle` / `distance`
/// fields â€” see the module documentation). The fov tracks the cone
/// (`RAD2DEG * 2 * angle * focus`) and the aspect tracks the map size
/// (upstream `SpotLightShadow.updateMatrices`).
#[must_use]
pub fn plan_spot(config: &ShadowConfig, light_world: &Matrix4) -> SpotPlan {
    let mut shadow = SpotLightShadow::with_camera(perspective_camera(config, DEFAULT_SPOT_FOV));
    apply_shadow_config(&mut shadow.base, config);
    let target_world = Matrix4::identity();
    shadow.update_matrices(light_world, &target_world, DEFAULT_SPOT_ANGLE, 0.0);

    let cam = shadow.camera;
    let mut view_proj = Matrix4::identity();
    view_proj.multiply_matrices(&cam.projection_matrix, &cam.matrix_world_inverse);
    SpotPlan {
        view_proj,
        shadow_matrix: shadow.base.matrix,
    }
}

/// The GPU-side shadow state of one light, produced by
/// [`ShadowPass::plan_lights`] and stored on the pass for the main render
/// pass to sample.
#[derive(Clone, Debug)]
pub struct LightShadowState {
    /// The light handle.
    pub light: LightHandle,
    /// The light kind (selects the face count).
    pub kind: LightKind,
    /// The CPU-side atlas slot (resolution / face-count policy).
    pub slot: ShadowMapSlot,
    /// The first array layer of this light.
    pub layer_base: u32,
    /// The shadow-map resolution in texels per face.
    pub resolution: u32,
    /// The number of render faces (`CASCADE_COUNT`, `CUBE_FACE_COUNT` or `1`).
    pub face_count: u32,
    /// Per-face view-projection matrices (world -> clip).
    pub view_proj: Vec<Matrix4>,
    /// Per-face shadow matrices (world -> shadow UV + depth).
    pub shadow_matrix: Vec<Matrix4>,
    /// The cascade split distances (directional lights only).
    pub splits: [f32; CASCADE_COUNT + 1],
}

/// A single draw call recorded by the shadow pass.
#[derive(Clone, Debug)]
struct ShadowDraw {
    /// The geometry handle (looked up in the GPU cache at draw time).
    geometry: GeometryHandle,
    /// The dynamic offset of this draw's [`DrawUniform`] in the uniform pool.
    uniform_offset: wgpu::DynamicOffset,
    /// Whether the geometry is indexed.
    indexed: bool,
    /// The first index (or vertex) of the draw range.
    start: u32,
    /// The number of indices (or vertices) of the draw range.
    count: u32,
}

/// The GPU buffers of one cached geometry.
#[derive(Clone, Debug)]
struct GpuGeometry {
    /// The vertex buffer (position only, `float32x3`).
    vertex_buffer: Buffer,
    /// The optional index buffer.
    index_buffer: Option<Buffer>,
    /// The number of vertices.
    vertex_count: u32,
    /// The number of indices (`0` when non-indexed).
    index_count: u32,
    /// The index format (`None` when non-indexed).
    index_format: Option<IndexFormat>,
    /// The position attribute version at upload time.
    position_version: u32,
    /// The index attribute version at upload time.
    index_version: u32,
}

/// The depth-only shadow pass.
///
/// Owns the depth atlas, the depth-only pipeline, the geometry cache and the
/// per-light shadow state. Call [`ShadowPass::render`] once per frame (before
/// the main pass) and sample the atlas with [`ShadowPass::depth_view`] /
/// [`ShadowPass::face_layer`] / [`ShadowPass::face_shadow_matrix`].
///
/// ```rust,no_run
/// # use three_wgpu::shadow_pass::ShadowPass;
/// # fn example(device: &wgpu::Device) {
/// let mut pass = ShadowPass::new(device, 2048, 2048);
/// pass.set_enabled(true);
/// # }
/// ```
pub struct ShadowPass {
    /// The logical GPU device (cloned; `wgpu::Device` is an cheap handle).
    device: Device,
    /// The CPU-side atlas allocator (shelf packing, shared policy).
    atlas: ShadowMap,
    /// The depth array texture (recreated when the layer count / resolution grows).
    depth_texture: Option<Texture>,
    /// Per-layer views into the depth texture.
    layer_views: Vec<TextureView>,
    /// The full-array view (all layers) for the main pass to sample.
    full_view: Option<TextureView>,
    /// The number of array layers currently allocated.
    layer_count: u32,
    /// The depth atlas resolution (texels per face).
    resolution: u32,
    /// The compiled depth-only shader module.
    shader: Option<ShaderModule>,
    /// The pipeline layout (bind group 0 = dynamic-offset uniform buffer).
    pipeline_layout: Option<PipelineLayout>,
    /// The depth-only render pipeline (no colour targets, no fragment stage).
    pipeline: Option<RenderPipeline>,
    /// The uniform pool buffer (`UNIFORM | COPY_DST`).
    uniform_buffer: Option<Buffer>,
    /// The bind group binding the uniform pool.
    bind_group: Option<BindGroup>,
    /// The uniform slot size in bytes (rounded up to the device alignment).
    uniform_slot_size: wgpu::BufferAddress,
    /// The CPU staging buffer for the uniform pool.
    uniform_data: Vec<u8>,
    /// The number of draws uploaded in the current frame.
    uniform_draw_count: usize,
    /// The per-light shadow state from the last render.
    lights: Vec<LightShadowState>,
    /// The GPU geometry cache (keyed by `GeometryHandle`).
    geometries: HashMap<GeometryHandle, GpuGeometry>,
    /// Whether the pass is enabled (upstream `WebGLShadowMap.enabled`).
    pub enabled: bool,
    /// Whether the shadow maps update every frame (upstream `autoUpdate`).
    pub auto_update: bool,
    /// Whether the shadow maps update on the next render (upstream `needsUpdate`).
    pub needs_update: bool,
    /// The cascade split mode.
    pub split_mode: CascadeSplitMode,
    /// The face culling mode (upstream `shadowSide` default: `Back`).
    pub cull_mode: Option<Face>,
    /// The number of frames rendered.
    pub frame_count: u64,
    /// The number of draw calls issued in the last frame.
    pub draw_calls: u32,
}

impl ShadowPass {
    /// Constructs a shadow pass with an initial atlas of `width x height`
    /// texels.
    ///
    /// `width` / `height` seed the CPU-side [`ShadowMap`] allocator and are
    /// clamped to at least `1`; the GPU depth texture is created lazily on
    /// the first render (when the actual light resolutions and layer count
    /// are known). The depth-only pipeline, the uniform pool and the bind
    /// group are created eagerly.
    ///
    /// # Panics
    ///
    /// Panics if `wgpu` panics while creating the shader module or pipeline
    /// (a device-lost or validation error is logged by `wgpu`, not panicked;
    /// the pass then simply stays disabled).
    pub fn new(device: &Device, width: u32, height: u32) -> Self {
        let mut pass = Self {
            device: device.clone(),
            atlas: ShadowMap::new(width.max(1), height.max(1)),
            depth_texture: None,
            layer_views: Vec::new(),
            full_view: None,
            layer_count: 0,
            resolution: 0,
            shader: None,
            pipeline_layout: None,
            pipeline: None,
            uniform_buffer: None,
            bind_group: None,
            uniform_slot_size: 0,
            uniform_data: Vec::new(),
            uniform_draw_count: 0,
            lights: Vec::new(),
            geometries: HashMap::new(),
            enabled: true,
            auto_update: true,
            needs_update: false,
            split_mode: DEFAULT_SPLIT_MODE,
            cull_mode: Some(Face::Back),
            frame_count: 0,
            draw_calls: 0,
        };
        pass.init_gpu();
        pass
    }

    /// Creates the shader module, pipeline layout, uniform pool, bind group
    /// and depth-only pipeline.
    fn init_gpu(&mut self) {
        let shader = self.device.create_shader_module(ShaderModuleDescriptor {
            label: Some("shadow_pass/depth"),
            source: ShaderSource::Wgsl(Cow::Borrowed(SHADOW_SHADER)),
        });
        self.shader = Some(shader);

        let bind_group_layout = self
            .device
            .create_bind_group_layout(&BindGroupLayoutDescriptor {
                label: Some("shadow_pass/bind_group_layout"),
                entries: &[BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::VERTEX,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: NonZeroU64::new(size_of::<DrawUniform>() as u64),
                    },
                    count: None,
                }],
            });

        let pipeline_layout = self
            .device
            .create_pipeline_layout(&PipelineLayoutDescriptor {
                label: Some("shadow_pass/pipeline_layout"),
                bind_group_layouts: &[Some(&bind_group_layout)],
                immediate_size: 0,
            });
        self.pipeline_layout = Some(pipeline_layout);

        // The uniform pool: one slot per draw, rounded up to the device's
        // uniform-buffer offset alignment so dynamic offsets are valid.
        let alignment = self
            .device
            .limits()
            .min_uniform_buffer_offset_alignment
            .max(1);
        let slot_size = round_up(
            size_of::<DrawUniform>() as wgpu::BufferAddress,
            alignment as wgpu::BufferAddress,
        );
        let buffer_size = slot_size.saturating_mul(MAX_DRAWS_PER_FRAME as wgpu::BufferAddress);
        let uniform_buffer = self.device.create_buffer(&BufferDescriptor {
            label: Some("shadow_pass/uniform"),
            size: buffer_size,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // Bind exactly one slot: `max_uniform_buffer_binding_size` (64 KiB by
        // default) limits the *binding*, not the buffer, so the pool can be
        // larger than 64 KiB as long as each dynamic binding is one slot.
        let bind_group = self.device.create_bind_group(&BindGroupDescriptor {
            label: Some("shadow_pass/bind_group"),
            layout: &bind_group_layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: BindingResource::Buffer(BufferBinding {
                    buffer: &uniform_buffer,
                    offset: 0,
                    size: NonZeroU64::new(slot_size),
                }),
            }],
        });
        self.uniform_buffer = Some(uniform_buffer);
        self.bind_group = Some(bind_group);
        self.uniform_slot_size = slot_size;
        self.uniform_data = vec![0u8; buffer_size as usize];

        self.build_pipeline();
    }

    /// (Re)builds the depth-only render pipeline.
    ///
    /// Called once from [`ShadowPass::new`] and again whenever
    /// [`ShadowPass::set_cull_mode`] changes the culling mode.
    fn build_pipeline(&mut self) {
        let pipeline = {
            let (Some(shader), Some(pipeline_layout)) =
                (self.shader.as_ref(), self.pipeline_layout.as_ref())
            else {
                return;
            };
            let cull_mode = self.cull_mode;
            self.device
                .create_render_pipeline(&depth_pipeline_descriptor(
                    shader,
                    pipeline_layout,
                    cull_mode,
                ))
        };
        self.pipeline = Some(pipeline);
    }

    /// Renders the shadow maps of `lights` into the depth atlas.
    ///
    /// `encoder` receives the render passes; `scene` is the scene graph;
    /// `lights` are the candidate lights (filtered by `cast_shadow`,
    /// visibility and the presence of a [`ShadowConfig`]); `camera` is the
    /// viewing camera (its `near` / `far` define the cascade split range).
    ///
    /// The method is infallible (the frozen contract returns `()`): a lost
    /// device or a validation error is logged and the pass is skipped.
    ///
    /// # Upstream
    ///
    /// Mirrors `WebGLShadowMap.render(lights, scene, camera)` and
    /// `ShadowNode.updateShadow(frame)`: plan the matrices, cull the scene,
    /// render each face / cascade into its own viewport (here: array layer).
    pub fn render(
        &mut self,
        encoder: &mut CommandEncoder,
        scene: &Scene,
        lights: &[LightHandle],
        camera: &Camera,
    ) {
        if !self.enabled {
            return;
        }
        if !self.auto_update && !self.needs_update {
            return;
        }
        if lights.is_empty() {
            return;
        }

        let states = self.plan_lights(scene, lights, camera);
        if states.is_empty() {
            return;
        }

        let total_layers = states.iter().map(|state| state.face_count).sum::<u32>();
        let max_resolution = states
            .iter()
            .map(|state| state.resolution)
            .max()
            .unwrap_or(1);
        if total_layers != self.layer_count || max_resolution != self.resolution {
            self.recreate_texture(max_resolution, total_layers);
        }

        let draws = self.collect_draws(scene, &states);
        self.lights = states;
        self.upload_uniforms();
        self.execute_passes(encoder, &draws);

        self.needs_update = false;
        self.frame_count = self.frame_count.saturating_add(1);
    }

    /// Plans the per-light shadow state (slots, layers, matrices).
    fn plan_lights(
        &mut self,
        scene: &Scene,
        lights: &[LightHandle],
        camera: &Camera,
    ) -> Vec<LightShadowState> {
        self.atlas.clear();
        let mut states = Vec::new();
        let mut layer_base = 0u32;

        for &light in lights {
            let object_handle = ObjectHandle::from(light);
            let Some(object) = scene.world.object(object_handle) else {
                continue;
            };
            if !object.visible {
                continue;
            }
            let light_world = object.matrix_world;
            let Some(payload) = scene.world.light(light) else {
                continue;
            };
            if !payload.cast_shadow {
                continue;
            }
            let Some(config) = payload.shadow else {
                continue;
            };

            let light_type = match payload.kind {
                LightKind::Directional => ShadowLightType::Directional,
                LightKind::Point => ShadowLightType::Point,
                LightKind::Spot => ShadowLightType::Spot,
                _ => continue,
            };
            // Shadow maps are square; use the larger map-size dimension.
            let resolution = config.map_size[0].max(config.map_size[1]).max(1);
            let slot = self.atlas.allocate(light_type, resolution);
            let face_count = match payload.kind {
                LightKind::Directional => CASCADE_COUNT as u32,
                LightKind::Point => CUBE_FACE_COUNT as u32,
                LightKind::Spot => 1,
                _ => 1,
            };

            let mut state = LightShadowState {
                light,
                kind: payload.kind,
                slot,
                layer_base,
                resolution: slot.resolution,
                face_count,
                view_proj: Vec::new(),
                shadow_matrix: Vec::new(),
                splits: [0.0; CASCADE_COUNT + 1],
            };
            match payload.kind {
                LightKind::Directional => {
                    let plan = plan_directional(
                        &config,
                        &light_world,
                        camera,
                        self.split_mode,
                        slot.resolution,
                    );
                    state.view_proj = plan.view_proj.to_vec();
                    state.shadow_matrix = plan.shadow_matrix.to_vec();
                    state.splits = plan.splits;
                }
                LightKind::Point => {
                    let plan = plan_point(&config, &light_world);
                    state.view_proj = plan.view_proj.to_vec();
                    state.shadow_matrix = plan.shadow_matrix.to_vec();
                }
                LightKind::Spot => {
                    let plan = plan_spot(&config, &light_world);
                    state.view_proj = vec![plan.view_proj];
                    state.shadow_matrix = vec![plan.shadow_matrix];
                }
                _ => {}
            }

            layer_base = layer_base.saturating_add(face_count);
            states.push(state);
        }
        states
    }

    /// Collects the draws of every layer, uploading geometry and filling the
    /// uniform pool.
    fn collect_draws(
        &mut self,
        scene: &Scene,
        states: &[LightShadowState],
    ) -> Vec<Vec<ShadowDraw>> {
        let total_layers = states
            .iter()
            .map(|state| state.face_count as usize)
            .sum::<usize>();
        let mut draws: Vec<Vec<ShadowDraw>> = vec![Vec::new(); total_layers];
        self.uniform_draw_count = 0;

        let root = scene.root();
        for state in states {
            for face in 0..state.face_count as usize {
                let layer = state.layer_base as usize + face;
                let Some(view_proj) = state.view_proj.get(face) else {
                    continue;
                };
                // WebGPU [0, 1] depth range for the culling frustum.
                let frustum = Frustum::new().set_from_projection_matrix_with(
                    view_proj,
                    CoordinateSystem::WebGpu,
                    false,
                );

                let mut stack = vec![root];
                while let Some(handle) = stack.pop() {
                    let Some(object) = scene.world.object(handle) else {
                        continue;
                    };
                    if !object.visible {
                        continue;
                    }
                    stack.extend(object.children.iter().copied());

                    let ObjectKind::Mesh(mesh_handle) = object.kind else {
                        continue;
                    };
                    let Some(mesh) = scene.world.mesh(mesh_handle) else {
                        continue;
                    };
                    let Some(geometry) = scene.world.geometry::<BufferGeometry>(mesh.geometry)
                    else {
                        continue;
                    };
                    let model = object.matrix_world;

                    if !self.is_visible(scene, handle, geometry, &model, &frustum) {
                        continue;
                    }
                    let Some(gpu) = self.ensure_geometry(mesh.geometry, geometry) else {
                        continue;
                    };
                    let indexed = gpu.index_buffer.is_some();
                    let (start, count) = draw_range(geometry, mesh);
                    if count == 0 {
                        continue;
                    }
                    let Some(uniform_offset) = self.push_uniform(&model, view_proj) else {
                        continue;
                    };
                    draws[layer].push(ShadowDraw {
                        geometry: mesh.geometry,
                        uniform_offset,
                        indexed,
                        start,
                        count,
                    });
                }
            }
        }
        draws
    }

    /// Returns whether the object's bounding sphere intersects the light
    /// frustum.
    ///
    /// The SoA [`three_core::World::bounding_spheres`] slots are seeded with a
    /// **zero-radius** sphere (not `Sphere::make_empty()`'s negative radius)
    /// and are only valid once the render list computes them, so a
    /// zero-radius sphere is treated as "uncomputed" and falls back to the
    /// geometry's bounding sphere transformed by the model matrix. When
    /// neither is available the object is not culled.
    fn is_visible(
        &self,
        scene: &Scene,
        handle: ObjectHandle,
        geometry: &BufferGeometry,
        model: &Matrix4,
        frustum: &Frustum,
    ) -> bool {
        if let Some(sphere) = scene.world.bounding_sphere(handle) {
            if sphere.radius > 0.0 {
                return frustum.intersects_sphere(sphere);
            }
        }
        if let Some(sphere) = geometry.bounding_sphere {
            let mut world_sphere = sphere;
            world_sphere.apply_matrix4(model);
            return frustum.intersects_sphere(&world_sphere);
        }
        true
    }

    /// Ensures the GPU buffers of `geometry` exist and are up to date.
    ///
    /// Uploads (or re-uploads) the position attribute and the index buffer
    /// when the attribute versions change. Only `vec3` position attributes
    /// (`Attribute::V3` or `Attribute::F32` with `item_size == 3`) are
    /// supported; other layouts are skipped.
    fn ensure_geometry(
        &mut self,
        handle: GeometryHandle,
        geometry: &BufferGeometry,
    ) -> Option<&GpuGeometry> {
        let position = geometry.get_attribute("position")?;
        let (vertex_bytes, position_version, vertex_count) = vertex_attribute_data(position)?;
        let (index_bytes, index_version, index_format, index_count) = match &geometry.index {
            Some(index) => {
                let (bytes, version, format, count) = index_attribute_data(index);
                (Some(bytes), version, Some(format), count)
            }
            None => (None, 0, None, 0),
        };

        let needs_upload = match self.geometries.get(&handle) {
            Some(gpu) => {
                gpu.position_version != position_version
                    || gpu.index_version != index_version
                    || gpu.vertex_count != vertex_count
                    || gpu.index_count != index_count
            }
            None => true,
        };

        if needs_upload {
            let device = self.device.clone();
            let vertex_buffer = device.create_buffer_init(&BufferInitDescriptor {
                label: Some("shadow_pass/vertex"),
                contents: vertex_bytes,
                usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
            });
            let index_buffer = index_bytes.map(|bytes| {
                device.create_buffer_init(&BufferInitDescriptor {
                    label: Some("shadow_pass/index"),
                    contents: bytes,
                    usage: BufferUsages::INDEX | BufferUsages::COPY_DST,
                })
            });
            let gpu = GpuGeometry {
                vertex_buffer,
                index_buffer,
                vertex_count,
                index_count,
                index_format,
                position_version,
                index_version,
            };
            self.geometries.insert(handle, gpu);
        }
        self.geometries.get(&handle)
    }

    /// Appends one draw's uniform to the pool and returns its dynamic offset.
    ///
    /// Returns `None` when the pool is exhausted (more than
    /// [`MAX_DRAWS_PER_FRAME`] draws in a frame); the caller skips the draw.
    fn push_uniform(
        &mut self,
        model: &Matrix4,
        view_proj: &Matrix4,
    ) -> Option<wgpu::DynamicOffset> {
        if self.uniform_draw_count >= MAX_DRAWS_PER_FRAME {
            log::warn!(
                "shadow_pass: uniform pool exhausted ({MAX_DRAWS_PER_FRAME} draws), skipping draws"
            );
            return None;
        }
        let offset = self.uniform_draw_count as wgpu::BufferAddress * self.uniform_slot_size;
        let offset = u32::try_from(offset).ok()?;
        let uniform = DrawUniform {
            model: mat4_to_arrays(model),
            view_proj: mat4_to_arrays(view_proj),
        };
        let bytes = bytemuck::bytes_of(&uniform);
        let start = usize::try_from(offset).unwrap_or(usize::MAX);
        let end = start.saturating_add(bytes.len());
        if end > self.uniform_data.len() {
            return None;
        }
        self.uniform_data[start..end].copy_from_slice(bytes);
        self.uniform_draw_count += 1;
        Some(offset)
    }

    /// Uploads the whole uniform pool with a single `write_buffer`.
    fn upload_uniforms(&mut self) {
        let Some(buffer) = &self.uniform_buffer else {
            return;
        };
        let bytes =
            (self.uniform_draw_count as wgpu::BufferAddress).saturating_mul(self.uniform_slot_size);
        if bytes == 0 {
            return;
        }
        let end = usize::try_from(bytes).unwrap_or(self.uniform_data.len());
        let end = end.min(self.uniform_data.len());
        if end == 0 {
            return;
        }
        let queue = self.device.queue();
        queue.write_buffer(buffer, 0, &self.uniform_data[..end]);
    }

    /// Issues one depth-only render pass per array layer.
    fn execute_passes(&mut self, encoder: &mut CommandEncoder, draws: &[Vec<ShadowDraw>]) {
        let mut draw_calls = 0u32;
        for (layer, layer_draws) in draws.iter().enumerate() {
            if layer_draws.is_empty() {
                continue;
            }
            let (Some(view), Some(pipeline), Some(bind_group)) = (
                self.layer_views.get(layer),
                self.pipeline.as_ref(),
                self.bind_group.as_ref(),
            ) else {
                continue;
            };

            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("shadow_pass"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view,
                        depth_ops: Some(Operations {
                            load: LoadOp::Clear(1.0),
                            store: StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(pipeline);
                for draw in layer_draws {
                    let Some(gpu) = self.geometries.get(&draw.geometry) else {
                        continue;
                    };
                    pass.set_bind_group(0, bind_group, &[draw.uniform_offset]);
                    pass.set_vertex_buffer(0, gpu.vertex_buffer.slice(..));
                    if draw.indexed {
                        let (Some(index_buffer), Some(index_format)) =
                            (gpu.index_buffer.as_ref(), gpu.index_format)
                        else {
                            continue;
                        };
                        pass.set_index_buffer(index_buffer.slice(..), index_format);
                        pass.draw_indexed(
                            draw.start..draw.start.saturating_add(draw.count),
                            0,
                            0..1,
                        );
                    } else {
                        pass.draw(draw.start..draw.start.saturating_add(draw.count), 0..1);
                    }
                    draw_calls = draw_calls.saturating_add(1);
                }
            }
        }
        self.draw_calls = draw_calls;
    }

    /// (Re)creates the depth atlas texture and its views.
    fn recreate_texture(&mut self, resolution: u32, layer_count: u32) {
        let resolution = resolution.max(1);
        let layer_count = layer_count.max(1);
        let texture = self.device.create_texture(&TextureDescriptor {
            label: Some("shadow_pass/depth_atlas"),
            size: Extent3d {
                width: resolution,
                height: resolution,
                depth_or_array_layers: layer_count,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: SHADOW_DEPTH_FORMAT,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });

        let mut layer_views = Vec::with_capacity(layer_count as usize);
        for layer in 0..layer_count {
            layer_views.push(texture.create_view(&TextureViewDescriptor {
                label: Some("shadow_pass/depth_layer"),
                format: Some(SHADOW_DEPTH_FORMAT),
                dimension: Some(TextureViewDimension::D2Array),
                usage: None,
                aspect: TextureAspect::DepthOnly,
                base_mip_level: 0,
                mip_level_count: Some(1),
                base_array_layer: layer,
                array_layer_count: Some(1),
                swizzle: TextureComponentSwizzle::default(),
            }));
        }
        let full_view = texture.create_view(&TextureViewDescriptor {
            label: Some("shadow_pass/depth_atlas"),
            format: Some(SHADOW_DEPTH_FORMAT),
            dimension: Some(TextureViewDimension::D2Array),
            usage: None,
            aspect: TextureAspect::DepthOnly,
            base_mip_level: 0,
            mip_level_count: Some(1),
            base_array_layer: 0,
            array_layer_count: Some(layer_count),
            swizzle: TextureComponentSwizzle::default(),
        });

        self.depth_texture = Some(texture);
        self.layer_views = layer_views;
        self.full_view = Some(full_view);
        self.layer_count = layer_count;
        self.resolution = resolution;
    }

    /// Returns the depth atlas texture, or `None` before the first render.
    #[must_use]
    pub fn depth_texture(&self) -> Option<&Texture> {
        self.depth_texture.as_ref()
    }

    /// Returns the full depth atlas view (all array layers), or `None`.
    ///
    /// This is the view the main pass binds as
    /// `texture_depth_2d_array` (CONTRACTS.md Â§9.4, binding 10).
    #[must_use]
    pub fn depth_view(&self) -> Option<&TextureView> {
        self.full_view.as_ref()
    }

    /// Returns the view of a single array layer, or `None`.
    #[must_use]
    pub fn layer_view(&self, layer: u32) -> Option<&TextureView> {
        self.layer_views.get(layer as usize)
    }

    /// Returns the number of array layers in the depth atlas.
    #[must_use]
    pub fn layer_count(&self) -> u32 {
        self.layer_count
    }

    /// Returns the depth atlas resolution (texels per face).
    #[must_use]
    pub fn resolution(&self) -> u32 {
        self.resolution
    }

    /// Returns the CPU-side atlas dimensions `(width, height)` in texels.
    #[must_use]
    pub fn atlas_size(&self) -> (u32, u32) {
        self.atlas.atlas_size()
    }

    /// Returns the shadow state of `light`, or `None`.
    #[must_use]
    pub fn light_state(&self, light: LightHandle) -> Option<&LightShadowState> {
        self.lights.iter().find(|state| state.light == light)
    }

    /// Returns the atlas slot of `light`, or `None`.
    #[must_use]
    pub fn slot(&self, light: LightHandle) -> Option<&ShadowMapSlot> {
        self.light_state(light).map(|state| &state.slot)
    }

    /// Returns the shadow matrix of the first face of `light`, or `None`.
    #[must_use]
    pub fn shadow_matrix(&self, light: LightHandle) -> Option<&Matrix4> {
        self.face_shadow_matrix(light, 0)
    }

    /// Returns the shadow matrix of `face` of `light`, or `None`.
    #[must_use]
    pub fn face_shadow_matrix(&self, light: LightHandle, face: usize) -> Option<&Matrix4> {
        let state = self.light_state(light)?;
        state.shadow_matrix.get(face)
    }

    /// Returns the view-projection matrix of `face` of `light`, or `None`.
    #[must_use]
    pub fn face_view_proj(&self, light: LightHandle, face: usize) -> Option<&Matrix4> {
        let state = self.light_state(light)?;
        state.view_proj.get(face)
    }

    /// Returns the array layer of `face` of `light`, or `None`.
    ///
    /// The main pass uses this to address the shadow map:
    /// `textureSampleCompare(shadow_map, sampler, uv, depth, layer)`.
    #[must_use]
    pub fn face_layer(&self, light: LightHandle, face: usize) -> Option<u32> {
        let state = self.light_state(light)?;
        if face >= state.face_count as usize {
            return None;
        }
        Some(state.layer_base.saturating_add(face as u32))
    }

    /// Returns the cascade split distances of `light`, or `None`.
    ///
    /// Only directional lights have cascades; `splits[0] == near` and
    /// `splits[CASCADE_COUNT] == far`.
    #[must_use]
    pub fn cascade_splits(&self, light: LightHandle) -> Option<[f32; CASCADE_COUNT + 1]> {
        let state = self.light_state(light)?;
        if state.kind != LightKind::Directional {
            return None;
        }
        Some(state.splits)
    }

    /// Returns the number of draw calls issued in the last frame.
    #[must_use]
    pub fn draw_calls(&self) -> u32 {
        self.draw_calls
    }

    /// Returns the number of frames rendered.
    #[must_use]
    pub fn frame_count(&self) -> u64 {
        self.frame_count
    }

    /// Enables or disables the shadow pass.
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    /// Returns whether the shadow pass is enabled.
    #[must_use]
    pub fn enabled(&self) -> bool {
        self.enabled
    }

    /// Sets the cascade split mode.
    pub fn set_split_mode(&mut self, mode: CascadeSplitMode) {
        self.split_mode = mode;
    }

    /// Returns the cascade split mode.
    #[must_use]
    pub fn split_mode(&self) -> CascadeSplitMode {
        self.split_mode
    }

    /// Sets the face culling mode and rebuilds the pipeline.
    ///
    /// The upstream default is `Some(Face::Back)` (the `shadowSide` of a
    /// `FrontSide` material). Pass `None` to disable culling (the
    /// `DoubleSide` shadow side).
    pub fn set_cull_mode(&mut self, cull_mode: Option<Face>) {
        if self.cull_mode != cull_mode {
            self.cull_mode = cull_mode;
            self.build_pipeline();
        }
    }

    /// Returns the face culling mode.
    #[must_use]
    pub fn cull_mode(&self) -> Option<Face> {
        self.cull_mode
    }

    /// Frees the GPU resources.
    ///
    /// The pass can be reused after `dispose` (the pipeline, the uniform
    /// pool and the bind group are kept; only the atlas, the geometry cache
    /// and the per-light state are dropped). The next [`ShadowPass::render`]
    /// recreates the depth atlas and re-uploads the geometry cache.
    pub fn dispose(&mut self) {
        self.depth_texture = None;
        self.layer_views.clear();
        self.full_view = None;
        self.geometries.clear();
        self.lights.clear();
        self.layer_count = 0;
        self.resolution = 0;
        self.uniform_draw_count = 0;
        self.draw_calls = 0;
    }
}

/// Builds the depth-only render pipeline descriptor.
///
/// Factored out of [`ShadowPass::build_pipeline`] so the depth-only property
/// (no colour targets, no fragment stage) is unit-testable.
fn depth_pipeline_descriptor<'a>(
    shader: &'a ShaderModule,
    pipeline_layout: &'a PipelineLayout,
    cull_mode: Option<Face>,
) -> RenderPipelineDescriptor<'a> {
    RenderPipelineDescriptor {
        label: Some("shadow_pass/pipeline"),
        layout: Some(pipeline_layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs"),
            compilation_options: PipelineCompilationOptions::default(),
            buffers: &[Some(VertexBufferLayout {
                array_stride: 12,
                step_mode: VertexStepMode::Vertex,
                attributes: &[VertexAttribute {
                    format: VertexFormat::Float32x3,
                    offset: 0,
                    shader_location: 0,
                }],
            })],
        },
        primitive: PrimitiveState {
            topology: PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode,
            unclipped_depth: false,
            polygon_mode: PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(DepthStencilState {
            format: SHADOW_DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(CompareFunction::LessEqual),
            stencil: StencilState::default(),
            // Guard against shadow acne for default configs (`bias = 0` in
            // `ShadowConfig`): a small slope-scaled rasterizer bias offsets
            // the stored depth without changing the CPU shadow matrices.
            bias: DepthBiasState {
                constant: 2,
                slope_scale: 2.0,
                clamp: 0.0,
            },
        }),
        multisample: MultisampleState::default(),
        // Depth only: no fragment stage, no colour attachments.
        fragment: None,
        multiview_mask: None,
        cache: None,
    }
}

/// Builds the orthographic shadow camera from a [`ShadowConfig`].
///
/// The camera uses [`CoordinateSystem::WebGpu`] (the `[0, 1]` depth range).
fn orthographic_camera(config: &ShadowConfig) -> three_core::OrthographicCamera {
    let mut camera = three_core::OrthographicCamera::new(
        config.camera_left,
        config.camera_right,
        config.camera_top,
        config.camera_bottom,
        config.camera_near,
        config.camera_far,
    );
    camera.coordinate_system = CoordinateSystem::WebGpu;
    camera.update_projection_matrix();
    camera
}

/// Builds the perspective shadow camera from a [`ShadowConfig`] and `fov`.
///
/// The camera uses [`CoordinateSystem::WebGpu`] (the `[0, 1]` depth range).
fn perspective_camera(config: &ShadowConfig, fov: f32) -> three_core::PerspectiveCamera {
    let mut camera =
        three_core::PerspectiveCamera::new(fov, 1.0, config.camera_near, config.camera_far);
    camera.coordinate_system = CoordinateSystem::WebGpu;
    camera.update_projection_matrix();
    camera
}

/// Copies the shadow parameters of `config` into `shadow`.
fn apply_shadow_config(shadow: &mut LightShadow, config: &ShadowConfig) {
    shadow.map_size = Vector2::new(config.map_size[0] as f32, config.map_size[1] as f32);
    shadow.bias = config.bias;
    shadow.normal_bias = config.normal_bias;
    shadow.radius = config.radius;
    shadow.blur_samples = config.blur_samples;
}

/// Extracts the position attribute's bytes, version and vertex count.
///
/// Only `vec3` positions are supported (`Attribute::V3` or `Attribute::F32`
/// with `item_size == 3`); other layouts return `None`.
fn vertex_attribute_data(attribute: &Attribute) -> Option<(&[u8], u32, u32)> {
    match attribute {
        Attribute::V3(buffer) => Some((buffer.as_bytes(), buffer.version, buffer.count())),
        Attribute::F32(buffer) if buffer.item_size == 3 => {
            Some((buffer.as_bytes(), buffer.version, buffer.count()))
        }
        _ => None,
    }
}

/// Extracts the index buffer's bytes, version, format and index count.
fn index_attribute_data(index: &IndexArray) -> (&[u8], u32, IndexFormat, u32) {
    match index {
        IndexArray::U16(buffer) => (
            buffer.as_bytes(),
            buffer.version,
            IndexFormat::Uint16,
            buffer.count(),
        ),
        IndexArray::U32(buffer) => (
            buffer.as_bytes(),
            buffer.version,
            IndexFormat::Uint32,
            buffer.count(),
        ),
    }
}

/// Computes the draw range of a mesh, intersecting the geometry's and the
/// mesh's `draw_range` and clamping to the buffer bounds.
fn draw_range(geometry: &BufferGeometry, mesh: &Mesh) -> (u32, u32) {
    let total = geometry.draw_count();
    let (geometry_start, geometry_count) = geometry.draw_range;
    let (mesh_start, mesh_count) = mesh.draw_range;
    let start = geometry_start.max(mesh_start);
    let count = if geometry_count == u32::MAX {
        total
    } else {
        geometry_count
    };
    let count = if mesh_count == u32::MAX {
        count
    } else {
        mesh_count.min(count)
    };
    let count = count.min(total.saturating_sub(start));
    (start, count)
}

/// Converts a column-major [`Matrix4`] into WGSL `mat4x4<f32>` storage
/// (an array of four column vectors).
fn mat4_to_arrays(matrix: &Matrix4) -> [[f32; 4]; 4] {
    let elements = &matrix.elements;
    [
        [elements[0], elements[1], elements[2], elements[3]],
        [elements[4], elements[5], elements[6], elements[7]],
        [elements[8], elements[9], elements[10], elements[11]],
        [elements[12], elements[13], elements[14], elements[15]],
    ]
}

/// Rounds `value` up to the next multiple of `alignment`.
const fn round_up(
    value: wgpu::BufferAddress,
    alignment: wgpu::BufferAddress,
) -> wgpu::BufferAddress {
    if alignment == 0 {
        return value;
    }
    value.div_ceil(alignment) * alignment
}

/// Returns the adapter used by the test helpers, or `None`.
#[cfg(test)]
fn test_adapter() -> Option<wgpu::Adapter> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())).ok()
}

/// Creates a headless device for the GPU tests, or `None` when no adapter is
/// available in the test environment.
#[cfg(test)]
fn test_device() -> Option<(Device, wgpu::Queue)> {
    let adapter = test_adapter()?;
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytemuck::Zeroable;
    use three_core::{CameraHandle, CameraKind, Layers, MeshHandle};
    use three_math::Vector3;
    use wgpu::CommandEncoderDescriptor;

    /// Asserts two floats are within `eps` (absolute).
    fn assert_near(actual: f32, expected: f32, eps: f32) {
        assert!(
            (actual - expected).abs() <= eps,
            "expected {expected}, got {actual} (eps {eps})"
        );
    }

    /// Builds a translation matrix.
    fn translation(x: f32, y: f32, z: f32) -> Matrix4 {
        let mut matrix = Matrix4::identity();
        matrix.elements[12] = x;
        matrix.elements[13] = y;
        matrix.elements[14] = z;
        matrix
    }

    /// Transforms a point by a column-major matrix with a perspective divide.
    fn transform_point(matrix: &Matrix4, point: Vector3) -> Vector3 {
        let elements = &matrix.elements;
        let w = 1.0
            / (elements[3] * point.x
                + elements[7] * point.y
                + elements[11] * point.z
                + elements[15]);
        Vector3::new(
            (elements[0] * point.x + elements[4] * point.y + elements[8] * point.z + elements[12])
                * w,
            (elements[1] * point.x + elements[5] * point.y + elements[9] * point.z + elements[13])
                * w,
            (elements[2] * point.x + elements[6] * point.y + elements[10] * point.z + elements[14])
                * w,
        )
    }

    /// A test camera at the origin looking down -Z, near 0.1, far 100.
    fn test_camera() -> Camera {
        let mut camera = Camera::new_with_kind(CameraKind::Perspective {
            fov: 60.0,
            aspect: 1.0,
        });
        camera.near = 0.1;
        camera.far = 100.0;
        camera.update_projection_matrix();
        camera
    }

    /// A default shadow config with a 512x512 map.
    fn test_config() -> ShadowConfig {
        ShadowConfig {
            map_size: [512, 512],
            ..ShadowConfig::default()
        }
    }

    /// Builds a scene with one triangle mesh, one directional light above it
    /// and a perspective camera.
    fn test_scene() -> (Scene, LightHandle, CameraHandle) {
        let mut scene = Scene::new();

        let mut geometry = BufferGeometry::new();
        geometry.set_attribute(
            "position",
            Attribute::v3(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        );
        geometry.set_index(IndexArray::from_slice(&[0, 1, 2]));
        geometry.compute_bounding_sphere();
        let geometry_handle = scene.world.insert_geometry(geometry);
        let material_handle = scene.world.insert_material(());
        let mesh: MeshHandle = scene.create_mesh(geometry_handle, material_handle);
        scene.add(mesh);

        let light = scene.create_light();
        scene.light_mut(light).kind = LightKind::Directional;
        scene.light_mut(light).cast_shadow = true;
        scene.light_mut(light).shadow = Some(test_config());
        scene.set_position(light, 0.0, 5.0, 0.0);
        scene.add(light);

        let camera = scene.create_camera();
        scene.camera_mut(camera).kind = CameraKind::Perspective {
            fov: 60.0,
            aspect: 1.0,
        };
        scene.camera_mut(camera).near = 0.1;
        scene.camera_mut(camera).far = 100.0;
        scene.camera_mut(camera).update_projection_matrix();
        scene.set_position(camera, 0.0, 0.0, 5.0);
        scene.add(camera);

        scene.update_matrix_world(true);
        (scene, light, camera)
    }

    /// Renders `pass` for `lights` and returns the command buffer.
    fn render_once(
        pass: &mut ShadowPass,
        device: &Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        lights: &[LightHandle],
        camera: &Camera,
    ) -> Result<(), wgpu::Error> {
        let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("shadow_pass/test"),
        });
        pass.render(&mut encoder, scene, lights, camera);
        let buffer = encoder.finish();
        queue.submit(Some(buffer));
        match pollster::block_on(guard.pop()) {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    // ------------------------------------------------------------------
    // Shader / uniform layout
    // ------------------------------------------------------------------

    #[test]
    fn draw_uniform_layout() {
        // The uniform block must be 128 bytes and Pod/Zeroable for zero-copy upload.
        assert_eq!(size_of::<DrawUniform>(), 128);
        assert_eq!(bytemuck::bytes_of(&DrawUniform::zeroed()).len(), 128);
        let uniform = DrawUniform {
            model: [[1.0; 4]; 4],
            view_proj: [[2.0; 4]; 4],
        };
        let bytes = bytemuck::bytes_of(&uniform);
        assert_eq!(bytes.len(), 128);
        // First f32 of the model column 0.
        let first = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        assert_eq!(first, 1.0);
    }

    #[test]
    fn mat4_to_arrays_column_major() {
        let identity = mat4_to_arrays(&Matrix4::identity());
        for (column, values) in identity.iter().enumerate() {
            for (row, value) in values.iter().enumerate() {
                let expected = if column == row { 1.0 } else { 0.0 };
                assert_eq!(*value, expected);
            }
        }

        let matrix = translation(1.0, 2.0, 3.0);
        let arrays = mat4_to_arrays(&matrix);
        // Column 3 holds the translation.
        assert_eq!(arrays[3], [1.0, 2.0, 3.0, 1.0]);
        assert_eq!(arrays[0], [1.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn shadow_shader_validates_with_naga() {
        // CONTRACTS.md Â§0.4: every WGSL string is validated with naga.
        let module = naga::front::wgsl::parse_str(SHADOW_SHADER).expect("WGSL parse failed");
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator.validate(&module).expect("WGSL validation failed");
    }

    #[test]
    fn shadow_shader_is_depth_only() {
        // No fragment stage: the rasterizer writes the depth directly.
        assert!(SHADOW_SHADER.contains("@vertex"));
        assert!(!SHADOW_SHADER.contains("@fragment"));
        assert!(SHADOW_SHADER.contains("@builtin(position)"));
        assert!(SHADOW_SHADER.contains("var<uniform> draw"));
    }

    #[test]
    fn depth_pipeline_descriptor_is_depth_only() {
        // The descriptor has no colour targets and no fragment stage.
        let Some((device, _queue)) = test_device() else {
            eprintln!("depth_pipeline_descriptor_is_depth_only: no adapter, skipping");
            return;
        };
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("test"),
            source: ShaderSource::Wgsl(Cow::Borrowed(SHADOW_SHADER)),
        });
        let bind_group_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("test"),
            entries: &[BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::VERTEX,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: NonZeroU64::new(128),
                },
                count: None,
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("test"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let descriptor = depth_pipeline_descriptor(&shader, &pipeline_layout, Some(Face::Back));
        assert!(
            descriptor.fragment.is_none(),
            "depth-only: no fragment stage"
        );
        assert!(descriptor.depth_stencil.is_some());
        let depth = descriptor.depth_stencil.as_ref().expect("depth");
        assert_eq!(depth.format, SHADOW_DEPTH_FORMAT);
        assert_eq!(depth.depth_write_enabled, Some(true));
        assert_eq!(depth.depth_compare, Some(CompareFunction::LessEqual));
        assert!(
            depth.bias.constant > 0 && depth.bias.slope_scale > 0.0,
            "default depth bias must prevent shadow acne: {:?}",
            depth.bias
        );
        assert_eq!(descriptor.vertex.buffers.len(), 1);
        assert_eq!(descriptor.primitive.cull_mode, Some(Face::Back));
        assert_eq!(
            descriptor.primitive.topology,
            PrimitiveTopology::TriangleList
        );
        assert_eq!(descriptor.multisample.count, 1);
        // Smoke-test that wgpu accepts the pipeline.
        let _pipeline = device.create_render_pipeline(&descriptor);
    }

    #[test]
    fn round_up_aligns() {
        assert_eq!(round_up(0, 256), 0);
        assert_eq!(round_up(1, 256), 256);
        assert_eq!(round_up(128, 256), 256);
        assert_eq!(round_up(256, 256), 256);
        assert_eq!(round_up(257, 256), 512);
        assert_eq!(round_up(100, 0), 100);
    }

    // ------------------------------------------------------------------
    // Directional cascades
    // ------------------------------------------------------------------

    #[test]
    fn plan_directional_cascades() {
        // Acceptance: shadow_pass_cascades (plan level).
        let config = test_config();
        let light_world = translation(0.0, 10.0, 0.0);
        let camera = test_camera();
        let plan = plan_directional(
            &config,
            &light_world,
            &camera,
            CascadeSplitMode::Uniform,
            512,
        );

        assert_eq!(plan.splits.len(), CASCADE_COUNT + 1);
        assert_eq!(plan.view_proj.len(), CASCADE_COUNT);
        assert_eq!(plan.shadow_matrix.len(), CASCADE_COUNT);

        // Uniform split of [0.1, 100] into 4 cascades.
        assert_near(plan.splits[0], 0.1, 1e-5);
        assert_near(plan.splits[1], 25.075, 1e-3);
        assert_near(plan.splits[2], 50.05, 1e-3);
        assert_near(plan.splits[3], 75.025, 1e-3);
        assert_near(plan.splits[4], 100.0, 1e-5);

        // Every matrix is finite and the cascades differ.
        for matrix in &plan.shadow_matrix {
            assert!(matrix.elements.iter().all(|value| value.is_finite()));
        }
        for i in 0..CASCADE_COUNT {
            for j in (i + 1)..CASCADE_COUNT {
                assert_ne!(plan.shadow_matrix[i], plan.shadow_matrix[j]);
            }
        }
    }

    #[test]
    fn plan_directional_webgpu_depth_range() {
        // The WebGPU [0, 1] depth range: near -> 0, far -> 1.
        let config = test_config();
        let light_world = translation(0.0, 10.0, 0.0);
        let camera = test_camera();
        let plan = plan_directional(
            &config,
            &light_world,
            &camera,
            CascadeSplitMode::Uniform,
            512,
        );

        // Cascade 0 spans [splits[0], splits[1]]. A point `d` units in front
        // of the light (which looks down -Y) is at (0, 10 - d, 0).
        let near_point = Vector3::new(0.0, 10.0 - plan.splits[0], 0.0);
        let far_point = Vector3::new(0.0, 10.0 - plan.splits[1], 0.0);
        let near_shadow = transform_point(&plan.shadow_matrix[0], near_point);
        let far_shadow = transform_point(&plan.shadow_matrix[0], far_point);
        assert_near(near_shadow.z, 0.0, 1e-3);
        assert_near(far_shadow.z, 1.0, 1e-3);
    }

    #[test]
    fn plan_directional_light_position_maps_to_center() {
        // The light position projects to the centre of the shadow map.
        let config = test_config();
        let light_world = translation(0.0, 10.0, 0.0);
        let camera = test_camera();
        let plan = plan_directional(
            &config,
            &light_world,
            &camera,
            CascadeSplitMode::Uniform,
            512,
        );
        let center = transform_point(&plan.shadow_matrix[0], Vector3::new(0.0, 10.0, 0.0));
        assert_near(center.x, 0.5, 1e-4);
        assert_near(center.y, 0.5, 1e-4);
    }

    #[test]
    fn plan_directional_zero_near_far() {
        // Degenerate range (near == far) must not produce NaN / Infinity.
        let config = test_config();
        let light_world = translation(0.0, 10.0, 0.0);
        let mut camera = test_camera();
        camera.near = 10.0;
        camera.far = 10.0;
        camera.update_projection_matrix();
        let plan = plan_directional(
            &config,
            &light_world,
            &camera,
            CascadeSplitMode::Practical,
            512,
        );
        for matrix in &plan.shadow_matrix {
            assert!(matrix.elements.iter().all(|value| value.is_finite()));
        }
        for split in plan.splits {
            assert!(split.is_finite());
        }
    }

    #[test]
    fn plan_directional_split_modes() {
        let config = test_config();
        let light_world = translation(0.0, 10.0, 0.0);
        let mut camera = test_camera();
        // A non-zero near is required for the logarithmic scheme
        // (`near * (far / near) ^ (i / N)`); near = 0 falls back to uniform.
        camera.near = 1.0;
        camera.far = 1000.0;
        camera.update_projection_matrix();

        let uniform = plan_directional(
            &config,
            &light_world,
            &camera,
            CascadeSplitMode::Uniform,
            512,
        );
        assert_eq!(uniform.splits, [1.0, 250.75, 500.5, 750.25, 1000.0]);

        let logarithmic = plan_directional(
            &config,
            &light_world,
            &camera,
            CascadeSplitMode::Logarithmic,
            512,
        );
        assert_near(logarithmic.splits[1], 5.623, 1e-2);
        assert_near(logarithmic.splits[2], 31.62, 1e-1);
        assert_near(logarithmic.splits[3], 177.8, 1e-1);

        let practical = plan_directional(
            &config,
            &light_world,
            &camera,
            CascadeSplitMode::Practical,
            512,
        );
        for i in 0..=CASCADE_COUNT {
            assert_near(
                practical.splits[i],
                f32::midpoint(uniform.splits[i], logarithmic.splits[i]),
                1e-3,
            );
        }
    }

    // ------------------------------------------------------------------
    // Point cube
    // ------------------------------------------------------------------

    #[test]
    fn plan_point_cube_six_faces() {
        // Acceptance: shadow_pass_render_point (plan level).
        let config = test_config();
        let light_world = translation(1.0, 2.0, 3.0);
        let plan = plan_point(&config, &light_world);

        assert_eq!(plan.view_proj.len(), CUBE_FACE_COUNT);
        assert_eq!(plan.shadow_matrix.len(), CUBE_FACE_COUNT);

        // All six view-projection matrices are finite and distinct.
        for matrix in &plan.view_proj {
            assert!(matrix.elements.iter().all(|value| value.is_finite()));
        }
        for i in 0..CUBE_FACE_COUNT {
            for j in (i + 1)..CUBE_FACE_COUNT {
                assert_ne!(plan.view_proj[i], plan.view_proj[j]);
            }
        }

        // The shadow matrix is the pure translation by -lightPosition.
        for matrix in &plan.shadow_matrix {
            assert_near(matrix.elements[12], -1.0, 1e-5);
            assert_near(matrix.elements[13], -2.0, 1e-5);
            assert_near(matrix.elements[14], -3.0, 1e-5);
            assert_eq!(matrix.elements[15], 1.0);
        }

        // The shadow matrix is the pure translation by -lightPosition, so it
        // maps the light position to the origin (the cube direction / depth
        // are derived by the sampling shader, upstream PointShadowNode).
        for matrix in &plan.shadow_matrix {
            let origin = transform_point(matrix, Vector3::new(1.0, 2.0, 3.0));
            assert_near(origin.x, 0.0, 1e-4);
            assert_near(origin.y, 0.0, 1e-4);
            assert_near(origin.z, 0.0, 1e-4);
        }
    }

    #[test]
    fn plan_point_uses_camera_far() {
        // distance = 0 -> the shadow camera far plane (500).
        let config = test_config();
        let light_world = translation(0.0, 0.0, 0.0);
        let plan = plan_point(&config, &light_world);
        // A point at the far plane along +X projects to depth ~1 on face 0.
        let far_point = Vector3::new(500.0, 0.0, 0.0);
        let shadow = transform_point(&plan.view_proj[0], far_point);
        assert_near(shadow.z, 1.0, 1e-2);
    }

    // ------------------------------------------------------------------
    // Spot
    // ------------------------------------------------------------------

    #[test]
    fn plan_spot_perspective_frustum() {
        // Acceptance: shadow_pass_render_spot (plan level).
        let config = test_config();
        let light_world = translation(0.0, 10.0, 0.0);
        let plan = plan_spot(&config, &light_world);

        assert!(
            plan.view_proj
                .elements
                .iter()
                .all(|value| value.is_finite())
        );
        assert!(
            plan.shadow_matrix
                .elements
                .iter()
                .all(|value| value.is_finite())
        );

        // A point 5 units in front of the light (which looks down -Y from
        // (0, 10, 0)) projects to the centre of the shadow map. The light
        // position itself is the perspective camera eye and divides by w = 0
        // (NaN), so it must not be used.
        let center = transform_point(&plan.shadow_matrix, Vector3::new(0.0, 5.0, 0.0));
        assert_near(center.x, 0.5, 1e-4);
        assert_near(center.y, 0.5, 1e-4);

        // The projection is perspective (the fov tracks the 60-degree cone).
        // A perspective projection has a non-zero [3][2] element (the -1 in
        // the bottom row of the z column), unlike an orthographic one.
        assert_ne!(plan.view_proj.elements[11], 0.0);
    }

    #[test]
    fn plan_spot_fov_tracks_angle() {
        // The default angle PI/3 gives fov = 2 * 60 = 120 degrees.
        let config = test_config();
        let light_world = translation(0.0, 0.0, 5.0);
        let plan = plan_spot(&config, &light_world);
        // fov 120 degrees, aspect 1: the projection's y scale is
        // 1 / tan(fov/2) = 1 / tan(60deg) = 0.577.
        assert_near(plan.view_proj.elements[5], 0.577, 1e-2);
    }

    // ------------------------------------------------------------------
    // ShadowPass GPU tests
    // ------------------------------------------------------------------

    #[test]
    fn shadow_pass_new_defaults() {
        let Some((device, _queue)) = test_device() else {
            eprintln!("shadow_pass_new_defaults: no adapter, skipping");
            return;
        };
        let pass = ShadowPass::new(&device, 2048, 2048);
        assert!(pass.enabled());
        assert!(pass.auto_update);
        assert!(!pass.needs_update);
        assert_eq!(pass.split_mode(), DEFAULT_SPLIT_MODE);
        assert_eq!(pass.cull_mode(), Some(Face::Back));
        assert_eq!(pass.frame_count(), 0);
        assert_eq!(pass.draw_calls(), 0);
        assert_eq!(pass.layer_count(), 0);
        assert_eq!(pass.atlas_size(), (2048, 2048));
        assert!(pass.depth_texture().is_none());
        assert!(pass.depth_view().is_none());
    }

    #[test]
    fn shadow_pass_render_directional() {
        // Acceptance: shadow_pass_render_directional.
        let Some((device, queue)) = test_device() else {
            eprintln!("shadow_pass_render_directional: no adapter, skipping");
            return;
        };
        let (scene, light, camera_handle) = test_scene();
        let camera = scene.camera(camera_handle);
        let lights = [light];

        let mut pass = ShadowPass::new(&device, 2048, 2048);
        render_once(&mut pass, &device, &queue, &scene, &lights, camera)
            .expect("no validation error");

        assert_eq!(pass.frame_count(), 1);
        assert!(pass.draw_calls() > 0, "the triangle must be drawn");
        assert_eq!(pass.layer_count(), CASCADE_COUNT as u32);
        assert_eq!(pass.resolution(), 512);
        assert!(pass.depth_texture().is_some());
        assert!(pass.depth_view().is_some());
        assert_eq!(pass.atlas_size(), (2048, 2048));

        let slot = pass.slot(light).expect("slot");
        assert_eq!(slot.light_type, ShadowLightType::Directional);
        assert_eq!(slot.resolution, 512);
        assert!(slot.is_valid());

        for face in 0..CASCADE_COUNT {
            let matrix = pass.face_shadow_matrix(light, face).expect("shadow matrix");
            assert!(matrix.elements.iter().all(|value| value.is_finite()));
            let layer = pass.face_layer(light, face).expect("layer");
            assert_eq!(layer, face as u32);
            assert!(pass.layer_view(layer).is_some());
        }
        let splits = pass.cascade_splits(light).expect("splits");
        assert_near(splits[0], 0.1, 1e-5);
        assert_near(splits[4], 100.0, 1e-5);
        assert!(pass.cascade_splits(light).is_some());
    }

    #[test]
    fn shadow_pass_render_point() {
        // Acceptance: shadow_pass_render_point.
        let Some((device, queue)) = test_device() else {
            eprintln!("shadow_pass_render_point: no adapter, skipping");
            return;
        };
        let (mut scene, light, camera_handle) = test_scene();
        scene.light_mut(light).kind = LightKind::Point;
        scene.update_matrix_world(true);
        let camera = scene.camera(camera_handle);
        let lights = [light];

        let mut pass = ShadowPass::new(&device, 2048, 2048);
        render_once(&mut pass, &device, &queue, &scene, &lights, camera)
            .expect("no validation error");

        assert_eq!(pass.layer_count(), CUBE_FACE_COUNT as u32);
        assert!(pass.draw_calls() > 0);
        let slot = pass.slot(light).expect("slot");
        assert_eq!(slot.light_type, ShadowLightType::Point);
        assert_eq!(slot.face_count, CUBE_FACE_COUNT as u32);
        for face in 0..CUBE_FACE_COUNT {
            assert_eq!(pass.face_layer(light, face), Some(face as u32));
            let matrix = pass.face_shadow_matrix(light, face).expect("shadow matrix");
            assert!(matrix.elements.iter().all(|value| value.is_finite()));
        }
        // Point lights have no cascades.
        assert!(pass.cascade_splits(light).is_none());
    }

    #[test]
    fn shadow_pass_render_spot() {
        // Acceptance: shadow_pass_render_spot.
        let Some((device, queue)) = test_device() else {
            eprintln!("shadow_pass_render_spot: no adapter, skipping");
            return;
        };
        let (mut scene, light, camera_handle) = test_scene();
        scene.light_mut(light).kind = LightKind::Spot;
        scene.update_matrix_world(true);
        let camera = scene.camera(camera_handle);
        let lights = [light];

        let mut pass = ShadowPass::new(&device, 2048, 2048);
        render_once(&mut pass, &device, &queue, &scene, &lights, camera)
            .expect("no validation error");

        assert_eq!(pass.layer_count(), 1);
        assert!(pass.draw_calls() > 0);
        let slot = pass.slot(light).expect("slot");
        assert_eq!(slot.light_type, ShadowLightType::Spot);
        assert_eq!(pass.face_layer(light, 0), Some(0));
        assert!(pass.face_layer(light, 1).is_none());
    }

    #[test]
    fn shadow_pass_depth_only() {
        // Acceptance: shadow_pass_depth_only.
        // The pipeline has no colour attachments and no fragment stage, and
        // the render pass clears depth to 1.0 with StoreOp::Store.
        let Some((device, _queue)) = test_device() else {
            eprintln!("shadow_pass_depth_only: no adapter, skipping");
            return;
        };
        let mut pass = ShadowPass::new(&device, 512, 512);
        let shader = pass.shader.as_ref().expect("shader");
        let pipeline_layout = pass.pipeline_layout.as_ref().expect("pipeline layout");
        let descriptor = depth_pipeline_descriptor(shader, pipeline_layout, pass.cull_mode);
        assert!(descriptor.fragment.is_none());
        assert!(descriptor.depth_stencil.is_some());
        assert_eq!(
            descriptor.depth_stencil.as_ref().expect("depth").format,
            SHADOW_DEPTH_FORMAT
        );
        // The depth texture is renderable + sampleable, single-sampled.
        let (scene, light, camera_handle) = test_scene();
        let camera = scene.camera(camera_handle);
        let lights = [light];
        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("shadow_pass/depth_only"),
        });
        pass.render(&mut encoder, &scene, &lights, camera);
        let _buffer = encoder.finish();
        assert!(pass.depth_texture().is_some());
    }

    #[test]
    fn shadow_pass_cascades() {
        // Acceptance: shadow_pass_cascades (GPU level).
        let Some((device, queue)) = test_device() else {
            eprintln!("shadow_pass_cascades: no adapter, skipping");
            return;
        };
        let (scene, light, camera_handle) = test_scene();
        let camera = scene.camera(camera_handle);
        let lights = [light];

        let mut pass = ShadowPass::new(&device, 2048, 2048);
        pass.set_split_mode(CascadeSplitMode::Uniform);
        render_once(&mut pass, &device, &queue, &scene, &lights, camera)
            .expect("no validation error");

        // 4 cascades -> 4 layers, each with its own shadow matrix.
        assert_eq!(pass.layer_count(), 4);
        let splits = pass.cascade_splits(light).expect("splits");
        assert_near(splits[0], 0.1, 1e-5);
        assert_near(splits[4], 100.0, 1e-5);
        for face in 0..4 {
            assert_eq!(pass.face_layer(light, face), Some(face as u32));
            assert!(pass.face_shadow_matrix(light, face).is_some());
            assert!(pass.face_view_proj(light, face).is_some());
        }
        assert!(pass.face_layer(light, 4).is_none());
        assert!(pass.face_shadow_matrix(light, 4).is_none());
    }

    #[test]
    fn shadow_pass_multiple_lights_layer_mapping() {
        let Some((device, queue)) = test_device() else {
            eprintln!("shadow_pass_multiple_lights_layer_mapping: no adapter, skipping");
            return;
        };
        let (mut scene, light_a, camera_handle) = test_scene();
        // Add a point light and a spot light.
        let light_b = scene.create_light();
        scene.light_mut(light_b).kind = LightKind::Point;
        scene.light_mut(light_b).cast_shadow = true;
        scene.light_mut(light_b).shadow = Some(test_config());
        scene.set_position(light_b, 2.0, 2.0, 2.0);
        let light_c = scene.create_light();
        scene.light_mut(light_c).kind = LightKind::Spot;
        scene.light_mut(light_c).cast_shadow = true;
        scene.light_mut(light_c).shadow = Some(test_config());
        scene.set_position(light_c, -2.0, 2.0, 2.0);
        scene.update_matrix_world(true);

        let camera = scene.camera(camera_handle);
        let lights = [light_a, light_b, light_c];
        let mut pass = ShadowPass::new(&device, 2048, 2048);
        render_once(&mut pass, &device, &queue, &scene, &lights, camera)
            .expect("no validation error");

        // 4 (directional) + 6 (point) + 1 (spot) = 11 layers.
        assert_eq!(pass.layer_count(), 11);
        for face in 0..4 {
            assert_eq!(pass.face_layer(light_a, face), Some(face as u32));
        }
        for face in 0..6 {
            assert_eq!(pass.face_layer(light_b, face), Some(4 + face as u32));
        }
        assert_eq!(pass.face_layer(light_c, 0), Some(10));
    }

    #[test]
    fn shadow_pass_culls_outside_frustum() {
        let Some((device, queue)) = test_device() else {
            eprintln!("shadow_pass_culls_outside_frustum: no adapter, skipping");
            return;
        };
        let (mut scene, light, camera_handle) = test_scene();
        // Move the only mesh far outside the light's orthographic box.
        let root = scene.root();
        let mut mesh_handle = None;
        scene.traverse(root, &mut |object| {
            if let ObjectKind::Mesh(handle) = object.kind {
                mesh_handle = Some(handle);
            }
        });
        let mesh_handle = mesh_handle.expect("mesh handle");
        scene.set_position(ObjectHandle::from(mesh_handle), 1000.0, 0.0, 0.0);
        scene.update_matrix_world(true);

        let camera = scene.camera(camera_handle);
        let lights = [light];
        let mut pass = ShadowPass::new(&device, 2048, 2048);
        render_once(&mut pass, &device, &queue, &scene, &lights, camera)
            .expect("no validation error");
        assert_eq!(
            pass.draw_calls(),
            0,
            "the mesh is outside the light frustum"
        );
    }

    #[test]
    fn shadow_pass_no_lights() {
        let Some((device, _queue)) = test_device() else {
            eprintln!("shadow_pass_no_lights: no adapter, skipping");
            return;
        };
        let (scene, _light, camera_handle) = test_scene();
        let camera = scene.camera(camera_handle);
        let mut pass = ShadowPass::new(&device, 2048, 2048);
        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("shadow_pass/no_lights"),
        });
        pass.render(&mut encoder, &scene, &[], camera);
        let _buffer = encoder.finish();
        assert_eq!(pass.layer_count(), 0);
        assert_eq!(pass.draw_calls(), 0);
        assert_eq!(pass.frame_count(), 0);
    }

    #[test]
    fn shadow_pass_disabled() {
        let Some((device, _queue)) = test_device() else {
            eprintln!("shadow_pass_disabled: no adapter, skipping");
            return;
        };
        let (scene, light, camera_handle) = test_scene();
        let camera = scene.camera(camera_handle);
        let lights = [light];
        let mut pass = ShadowPass::new(&device, 2048, 2048);
        pass.set_enabled(false);
        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("shadow_pass/disabled"),
        });
        pass.render(&mut encoder, &scene, &lights, camera);
        let _buffer = encoder.finish();
        assert_eq!(pass.layer_count(), 0);
        assert!(!pass.enabled());
    }

    #[test]
    fn shadow_pass_auto_update() {
        let Some((device, _queue)) = test_device() else {
            eprintln!("shadow_pass_auto_update: no adapter, skipping");
            return;
        };
        let (scene, light, camera_handle) = test_scene();
        let camera = scene.camera(camera_handle);
        let lights = [light];
        let mut pass = ShadowPass::new(&device, 2048, 2048);
        pass.auto_update = false;

        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("shadow_pass/auto_update"),
        });
        pass.render(&mut encoder, &scene, &lights, camera);
        let _ = encoder.finish();
        assert_eq!(pass.frame_count(), 0, "autoUpdate = false skips the render");

        pass.needs_update = true;
        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("shadow_pass/needs_update"),
        });
        pass.render(&mut encoder, &scene, &lights, camera);
        let _ = encoder.finish();
        assert_eq!(pass.frame_count(), 1);
        assert!(
            !pass.needs_update,
            "needsUpdate is cleared after the render"
        );
    }

    #[test]
    fn shadow_pass_light_without_shadow_skipped() {
        let Some((device, _queue)) = test_device() else {
            eprintln!("shadow_pass_light_without_shadow_skipped: no adapter, skipping");
            return;
        };
        let (mut scene, light, camera_handle) = test_scene();
        scene.light_mut(light).cast_shadow = false;
        scene.update_matrix_world(true);
        let camera = scene.camera(camera_handle);
        let lights = [light];
        let mut pass = ShadowPass::new(&device, 2048, 2048);
        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("shadow_pass/no_cast"),
        });
        pass.render(&mut encoder, &scene, &lights, camera);
        let _ = encoder.finish();
        assert_eq!(pass.layer_count(), 0);
        assert_eq!(pass.draw_calls(), 0);
    }

    #[test]
    fn shadow_pass_invisible_light_skipped() {
        let Some((device, _queue)) = test_device() else {
            eprintln!("shadow_pass_invisible_light_skipped: no adapter, skipping");
            return;
        };
        let (mut scene, light, camera_handle) = test_scene();
        scene.object_mut(ObjectHandle::from(light)).visible = false;
        scene.update_matrix_world(true);
        let camera = scene.camera(camera_handle);
        let lights = [light];
        let mut pass = ShadowPass::new(&device, 2048, 2048);
        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("shadow_pass/invisible"),
        });
        pass.render(&mut encoder, &scene, &lights, camera);
        let _ = encoder.finish();
        assert_eq!(pass.layer_count(), 0);
    }

    #[test]
    fn shadow_pass_non_shadow_light_kind_skipped() {
        let Some((device, _queue)) = test_device() else {
            eprintln!("shadow_pass_non_shadow_light_kind_skipped: no adapter, skipping");
            return;
        };
        let (mut scene, light, camera_handle) = test_scene();
        scene.light_mut(light).kind = LightKind::Ambient;
        scene.update_matrix_world(true);
        let camera = scene.camera(camera_handle);
        let lights = [light];
        let mut pass = ShadowPass::new(&device, 2048, 2048);
        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("shadow_pass/ambient"),
        });
        pass.render(&mut encoder, &scene, &lights, camera);
        let _ = encoder.finish();
        assert_eq!(pass.layer_count(), 0);
    }

    #[test]
    fn shadow_pass_set_cull_mode_rebuilds_pipeline() {
        let Some((device, _queue)) = test_device() else {
            eprintln!("shadow_pass_set_cull_mode_rebuilds_pipeline: no adapter, skipping");
            return;
        };
        let mut pass = ShadowPass::new(&device, 512, 512);
        assert_eq!(pass.cull_mode(), Some(Face::Back));
        pass.set_cull_mode(None);
        assert_eq!(pass.cull_mode(), None);
        pass.set_cull_mode(Some(Face::Front));
        assert_eq!(pass.cull_mode(), Some(Face::Front));
        // Setting the same mode is a no-op (the pipeline is not rebuilt).
        pass.set_cull_mode(Some(Face::Front));
        assert_eq!(pass.cull_mode(), Some(Face::Front));
    }

    #[test]
    fn shadow_pass_dispose() {
        let Some((device, _queue)) = test_device() else {
            eprintln!("shadow_pass_dispose: no adapter, skipping");
            return;
        };
        let (scene, light, camera_handle) = test_scene();
        let camera = scene.camera(camera_handle);
        let lights = [light];
        let mut pass = ShadowPass::new(&device, 2048, 2048);
        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("shadow_pass/dispose"),
        });
        pass.render(&mut encoder, &scene, &lights, camera);
        let _ = encoder.finish();
        assert!(pass.depth_texture().is_some());

        pass.dispose();
        assert!(pass.depth_texture().is_none());
        assert!(pass.depth_view().is_none());
        assert_eq!(pass.layer_count(), 0);
        assert_eq!(pass.resolution(), 0);
        assert_eq!(pass.draw_calls(), 0);
        assert!(pass.light_state(light).is_none());
    }

    #[test]
    fn shadow_pass_reusable_after_dispose() {
        // `dispose` drops the atlas / geometry cache / per-light state but
        // keeps the pipeline and uniform pool, so the pass can render again.
        let Some((device, queue)) = test_device() else {
            eprintln!("shadow_pass_reusable_after_dispose: no adapter, skipping");
            return;
        };
        let (scene, light, camera_handle) = test_scene();
        let camera = scene.camera(camera_handle);
        let lights = [light];
        let mut pass = ShadowPass::new(&device, 2048, 2048);
        render_once(&mut pass, &device, &queue, &scene, &lights, camera).expect("render 1");
        assert_eq!(pass.frame_count(), 1);
        assert!(pass.depth_texture().is_some());

        pass.dispose();
        assert!(pass.depth_texture().is_none());
        assert_eq!(pass.layer_count(), 0);

        // The next render recreates the atlas and re-uploads the geometry.
        render_once(&mut pass, &device, &queue, &scene, &lights, camera).expect("render 2");
        assert_eq!(pass.frame_count(), 2);
        assert!(pass.depth_texture().is_some());
        assert_eq!(pass.layer_count(), CASCADE_COUNT as u32);
        assert!(pass.draw_calls() > 0);
        assert!(pass.light_state(light).is_some());
    }

    #[test]
    fn cascaded_shadow_render() {
        // Acceptance: cascaded_shadow_render.
        //
        // Full cascaded shadow atlas render (upstream `CSMShadowNode` +
        // `WebGLShadowMap`): a directional light with `CASCADE_COUNT`
        // cascades renders one depth-only pass per array layer, with
        // per-cascade split distances, shadow matrices and layer mapping,
        // and the atlas is sampleable by the main pass as a
        // `texture_depth_2d_array`.
        let Some((device, queue)) = test_device() else {
            eprintln!("cascaded_shadow_render: no adapter, skipping");
            return;
        };
        let (scene, light, camera_handle) = test_scene();
        let camera = scene.camera(camera_handle);
        let lights = [light];

        let mut pass = ShadowPass::new(&device, 2048, 2048);
        pass.set_split_mode(CascadeSplitMode::Practical);
        render_once(&mut pass, &device, &queue, &scene, &lights, camera)
            .expect("no validation error");

        // One array layer per cascade, at the light's map resolution.
        assert_eq!(pass.layer_count(), CASCADE_COUNT as u32);
        assert_eq!(pass.resolution(), 512);
        assert!(
            pass.draw_calls() > 0,
            "the triangle must be drawn into the cascades"
        );

        // The depth atlas is a sampleable 2D array texture.
        let texture = pass.depth_texture().expect("depth texture");
        assert_eq!(texture.width(), 512);
        assert_eq!(texture.height(), 512);
        assert_eq!(texture.depth_or_array_layers(), CASCADE_COUNT as u32);
        let view = pass.depth_view().expect("depth view");
        assert_eq!(view.texture().depth_or_array_layers(), CASCADE_COUNT as u32);
        assert_eq!(view.texture().format(), SHADOW_DEPTH_FORMAT);

        // Per-cascade state: ascending splits, finite matrices, layer mapping.
        let splits = pass.cascade_splits(light).expect("cascade splits");
        assert_near(splits[0], 0.1, 1e-5);
        assert_near(splits[CASCADE_COUNT], 100.0, 1e-5);
        for i in 0..CASCADE_COUNT {
            assert!(
                splits[i] < splits[i + 1],
                "cascade splits must be ascending"
            );
            let layer = pass.face_layer(light, i).expect("layer");
            assert_eq!(layer, i as u32);
            assert!(pass.layer_view(layer).is_some());
            let shadow_matrix = pass.face_shadow_matrix(light, i).expect("shadow matrix");
            assert!(shadow_matrix.elements.iter().all(|value| value.is_finite()));
            let view_proj = pass.face_view_proj(light, i).expect("view proj");
            assert!(view_proj.elements.iter().all(|value| value.is_finite()));
        }
        assert!(pass.face_layer(light, CASCADE_COUNT).is_none());
        assert!(pass.face_shadow_matrix(light, CASCADE_COUNT).is_none());

        // The light state is queryable and self-consistent.
        let state = pass.light_state(light).expect("light state");
        assert_eq!(state.light, light);
        assert_eq!(state.kind, LightKind::Directional);
        assert_eq!(state.face_count, CASCADE_COUNT as u32);
        assert_eq!(state.layer_base, 0);
        assert_eq!(state.resolution, 512);
        assert_eq!(state.view_proj.len(), CASCADE_COUNT);
        assert_eq!(state.shadow_matrix.len(), CASCADE_COUNT);
        assert_eq!(state.splits, splits);
        let slot = pass.slot(light).expect("slot");
        assert_eq!(slot.light_type, ShadowLightType::Directional);
        assert_eq!(slot.resolution, 512);
        assert_eq!(slot.face_count, 1);
        assert!(slot.is_valid());
        assert_eq!(
            pass.shadow_matrix(light),
            pass.face_shadow_matrix(light, 0)
        );

        // A second frame reuses the atlas (same texture handle) and
        // re-renders every cascade.
        let texture = texture.clone();
        render_once(&mut pass, &device, &queue, &scene, &lights, camera)
            .expect("no validation error");
        assert_eq!(pass.frame_count(), 2);
        assert_eq!(pass.depth_texture(), Some(&texture));
        assert_eq!(pass.layer_count(), CASCADE_COUNT as u32);
    }

    #[test]
    fn shadow_pass_second_render_reuses_atlas() {
        let Some((device, queue)) = test_device() else {
            eprintln!("shadow_pass_second_render_reuses_atlas: no adapter, skipping");
            return;
        };
        let (scene, light, camera_handle) = test_scene();
        let camera = scene.camera(camera_handle);
        let lights = [light];
        let mut pass = ShadowPass::new(&device, 2048, 2048);
        render_once(&mut pass, &device, &queue, &scene, &lights, camera).expect("render 1");
        let texture = pass.depth_texture().expect("texture").clone();
        render_once(&mut pass, &device, &queue, &scene, &lights, camera).expect("render 2");
        assert_eq!(pass.frame_count(), 2);
        // The atlas is reused (same texture handle) when the layer count and
        // resolution are unchanged.
        assert_eq!(pass.depth_texture(), Some(&texture));
    }

    #[test]
    fn shadow_pass_grows_with_resolution() {
        let Some((device, queue)) = test_device() else {
            eprintln!("shadow_pass_grows_with_resolution: no adapter, skipping");
            return;
        };
        let (mut scene, light, camera_handle) = test_scene();
        scene.light_mut(light).shadow = Some(ShadowConfig {
            map_size: [1024, 1024],
            ..ShadowConfig::default()
        });
        scene.update_matrix_world(true);
        let camera = scene.camera(camera_handle);
        let lights = [light];
        let mut pass = ShadowPass::new(&device, 2048, 2048);
        render_once(&mut pass, &device, &queue, &scene, &lights, camera).expect("render");
        assert_eq!(pass.resolution(), 1024);
        assert_eq!(pass.layer_count(), 4);
    }

    #[test]
    fn shadow_pass_uniform_pool_overflow() {
        let Some((device, _queue)) = test_device() else {
            eprintln!("shadow_pass_uniform_pool_overflow: no adapter, skipping");
            return;
        };
        let mut pass = ShadowPass::new(&device, 512, 512);
        let model = Matrix4::identity();
        let view_proj = Matrix4::identity();
        // Fill the pool.
        for _ in 0..MAX_DRAWS_PER_FRAME {
            assert!(pass.push_uniform(&model, &view_proj).is_some());
        }
        // The next draw is rejected.
        assert!(pass.push_uniform(&model, &view_proj).is_none());
        assert_eq!(pass.uniform_draw_count, MAX_DRAWS_PER_FRAME);
    }

    #[test]
    fn draw_range_intersects() {
        let mut geometry = BufferGeometry::new();
        geometry.set_attribute("position", Attribute::v3(vec![[0.0, 0.0, 0.0]; 6]));
        geometry.set_index(IndexArray::from_slice(&[0, 1, 2, 3, 4, 5]));
        let mesh = Mesh::default();
        // Full range.
        assert_eq!(draw_range(&geometry, &mesh), (0, 6));
        // Geometry draw range.
        geometry.set_draw_range(1, 3);
        assert_eq!(draw_range(&geometry, &mesh), (1, 3));
        // Mesh draw range intersects (start = max(1, 2) = 2, count = 3).
        let mesh = Mesh {
            draw_range: (2, u32::MAX),
            ..Mesh::default()
        };
        assert_eq!(draw_range(&geometry, &mesh), (2, 3));
        // Out-of-bounds start clamps to zero count.
        geometry.set_draw_range(100, 10);
        assert_eq!(draw_range(&geometry, &mesh), (100, 0));
    }

    #[test]
    fn vertex_attribute_data_layouts() {
        let v3 = Attribute::v3(vec![[1.0, 2.0, 3.0]]);
        let (bytes, version, count) = vertex_attribute_data(&v3).expect("v3");
        assert_eq!(bytes.len(), 12);
        assert_eq!(version, 0);
        assert_eq!(count, 1);

        let f32 = Attribute::f32(vec![1.0, 2.0, 3.0], 3);
        let (bytes, _version, count) = vertex_attribute_data(&f32).expect("f32");
        assert_eq!(bytes.len(), 12);
        assert_eq!(count, 1);

        // Unsupported layouts are rejected.
        assert!(vertex_attribute_data(&Attribute::v2(vec![[0.0, 0.0]])).is_none());
        assert!(vertex_attribute_data(&Attribute::v4(vec![[0.0; 4]])).is_none());
        assert!(vertex_attribute_data(&Attribute::f32(vec![0.0], 1)).is_none());
    }

    #[test]
    fn index_attribute_data_layouts() {
        let u16 = IndexArray::from_slice(&[0, 1, 2]);
        let (bytes, version, format, count) = index_attribute_data(&u16);
        assert_eq!(bytes.len(), 6);
        assert_eq!(version, 0);
        assert_eq!(format, IndexFormat::Uint16);
        assert_eq!(count, 3);

        let u32 = IndexArray::U32(three_geometries::BufferAttribute::new(vec![0u32, 1, 2], 1));
        let (bytes, _version, format, count) = index_attribute_data(&u32);
        assert_eq!(bytes.len(), 12);
        assert_eq!(format, IndexFormat::Uint32);
        assert_eq!(count, 3);
    }

    #[test]
    fn test_scene_helper_sanity() {
        let (scene, light, camera) = test_scene();
        // The payload arenas are padded to the object dense index (see
        // `Scene::create_mesh` / `create_light`), so count by kind instead of
        // by arena length.
        let root = scene.root();
        let mut mesh_count = 0;
        let mut light_count = 0;
        scene.traverse(root, &mut |object| {
            if matches!(object.kind, ObjectKind::Mesh(_)) {
                mesh_count += 1;
            }
            if matches!(object.kind, ObjectKind::Light(_)) {
                light_count += 1;
            }
        });
        assert_eq!(mesh_count, 1);
        assert_eq!(light_count, 1);
        assert!(scene.light(light).cast_shadow);
        assert_eq!(scene.light(light).kind, LightKind::Directional);
        assert!(scene.camera(camera).is_perspective());
        // The SoA world matrices were synced.
        let light_object = ObjectHandle::from(light);
        let world = scene.world.object(light_object).expect("light object");
        assert_near(world.matrix_world.elements[13], 5.0, 1e-5);
    }

    #[test]
    fn layers_all_is_default() {
        // The pass uses Layers::ALL (no camera layers in the payload).
        let layers = Layers::ALL;
        assert!(layers.test(&Layers::new()));
        assert!(layers.is_enabled(0));
        assert!(layers.is_enabled(31));
    }
}
