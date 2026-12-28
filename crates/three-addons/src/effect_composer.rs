//! `EffectComposer` and the [`Pass`] trait — a Rust port of Three.js r188's
//! [`EffectComposer.js`](https://github.com/mrdoob/three.js/blob/r188/examples/jsm/postprocessing/EffectComposer.js)
//! and [`Pass.js`](https://github.com/mrdoob/three.js/blob/r188/examples/jsm/postprocessing/Pass.js).
//!
//! # Architecture
//!
//! The composer owns a ping-pong pair of half-float render targets and an
//! ordered chain of [`Pass`] objects. Each pass reads the previous result
//! from `read_buffer`, writes into `write_buffer` (or the screen when it is
//! the last enabled pass and `render_to_screen` is set), and reports whether
//! the buffers must be swapped afterwards via [`Pass::needs_swap`].
//!
//! ```text
//! RenderPass ─▶ writeBuffer ─▶ swap ─▶ UnrealBloomPass ─▶ swap ─▶ OutputPass ─▶ screen
//! ```
//!
//! # Renderer ownership (contract §12)
//!
//! The frozen constructor is `EffectComposer::new(renderer: &WebGpuRenderer, ..) -> Self`
//! and [`EffectComposer::render`] takes only `&mut self`, so the composer must
//! own its renderer. `WebGpuRenderer` is not `Clone`, but every field of
//! `three_wgpu::Device` is a cheap `wgpu` handle (`Device`, `Adapter`,
//! `Instance`, `Queue` are all `Clone`). The composer therefore reconstructs a
//! `Device` from the caller's device with [`three_wgpu::Device::from_parts`]
//! and builds a second [`WebGpuRenderer`] that **shares the same GPU device**.
//! The caller's screen [`RenderTarget`] is cloned (wgpu textures/views are
//! ref-counted) into the composer's renderer so the composed frame lands in
//! the same textures the caller reads back.
//!
//! # Fullscreen passes
//!
//! Every fullscreen effect draws the Three.js `FullscreenTriangleGeometry`
//! (a single large triangle covering the viewport) through a per-effect
//! `wgpu::RenderPipeline`. The shared WGSL vertex stage, the pipeline factory
//! and the small buffer/bind-group helpers live in this module and are
//! re-used by [`crate::bloom_pass`], [`crate::ssao_pass`],
//! [`crate::smaa_pass`] and [`crate::output_pass`].
//!
//! # Masking
//!
//! [`MaskPassKind`] lets the composer track stencil-mask state without
//! down-casting. A pass that participates in masking overrides
//! [`Pass::mask_kind`]; the composer then performs the internal copy pass
//! (the JS `copyPass`) whenever a swapping pass runs while a mask is active.

use std::collections::HashMap;

use three_wgpu::{
    Device as GpuDevice, RenderTarget, RenderTargetOptions, RendererConfig, RendererError,
    WebGpuRenderer,
};
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingType, BlendComponent, BlendFactor, BlendOperation, BlendState,
    Buffer, BufferBindingType, BufferDescriptor, BufferUsages, Color, CommandEncoder, FilterMode,
    LoadOp, Sampler, SamplerBindingType, ShaderModuleDescriptor, ShaderSource, ShaderStages,
    StoreOp, TextureSampleType, TextureView, TextureViewDimension,
};

/// The shared fullscreen-triangle vertex stage.
///
/// Mirrors Three.js `FullscreenTriangleGeometry` + the `Pass.js` vertex
/// shader: a single triangle with vertices `(-1, 3)`, `(-1, -1)`, `(3, -1)`
/// and UVs `(0, 2)`, `(0, 0)`, `(2, 0)` so the interpolated UV covers
/// `[0, 1]` exactly over the viewport.
pub(crate) const FULLSCREEN_VERTEX_WGSL: &str = r"
struct VertexInput {
    @location(0) position : vec2<f32>,
    @location(1) uv : vec2<f32>,
}

struct VertexOutput {
    @builtin(position) clip_pos : vec4<f32>,
    @location(0) uv : vec2<f32>,
}

@vertex
fn vs_main(input : VertexInput) -> VertexOutput {
    return VertexOutput(vec4<f32>(input.position, 0.0, 1.0), input.uv);
}
";

/// The number of vertices of the fullscreen triangle.
pub(crate) const FULLSCREEN_VERTEX_COUNT: u32 = 3;
/// The byte stride of the fullscreen-triangle vertex buffer (two `vec2<f32>`).
pub(crate) const FULLSCREEN_VERTEX_STRIDE: u64 = 16;

/// A GPU buffer holding the three fullscreen-triangle vertices.
///
/// Created once per pass and shared by every draw of that pass.
pub(crate) struct FullscreenTriangle {
    vertex_buffer: Buffer,
}

impl FullscreenTriangle {
    /// Uploads the fullscreen triangle to the device.
    pub fn new(device: &GpuDevice) -> Self {
        // position.xy, uv.xy — see [`FULLSCREEN_VERTEX_WGSL`].
        let vertices: [f32; 12] = [
            -1.0, 3.0, 0.0, 2.0, //
            -1.0, -1.0, 0.0, 0.0, //
            3.0, -1.0, 2.0, 0.0, //
        ];
        let buffer = device.create_buffer(&BufferDescriptor {
            label: Some("three-rs fullscreen triangle"),
            size: size_of_val(&vertices) as u64,
            usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        device
            .queue
            .write_buffer(&buffer, 0, bytemuck::cast_slice(&vertices));
        Self {
            vertex_buffer: buffer,
        }
    }

    /// Binds the vertex buffer and draws the triangle.
    pub fn draw(&self, render_pass: &mut wgpu::RenderPass<'_>) {
        render_pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        render_pass.draw(0..FULLSCREEN_VERTEX_COUNT, 0..1);
    }
}

/// A cache key for [`get_or_create_pipeline`]: colour format + MSAA count.
pub(crate) type PipelineKey = (wgpu::TextureFormat, u32);

/// Creates a fullscreen [`wgpu::RenderPipeline`] for `fragment_wgsl`.
///
/// The module is the concatenation of [`FULLSCREEN_VERTEX_WGSL`] (entry
/// point `vs_main`) and `fragment_wgsl` (entry point `fs_main`). The pipeline
/// has no depth attachment, no culling and a single colour target.
pub(crate) fn create_fullscreen_pipeline(
    device: &GpuDevice,
    label: &str,
    fragment_wgsl: &str,
    bind_group_layout: &BindGroupLayout,
    color_format: wgpu::TextureFormat,
    samples: u32,
    blend: Option<BlendState>,
) -> wgpu::RenderPipeline {
    let source = format!("{FULLSCREEN_VERTEX_WGSL}\n{fragment_wgsl}");
    let module = device.create_shader_module(ShaderModuleDescriptor {
        label: Some(label),
        source: ShaderSource::Wgsl(std::borrow::Cow::Borrowed(&source)),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(bind_group_layout)],
        immediate_size: 0,
    });
    let attribute0 = wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x2,
        offset: 0,
        shader_location: 0,
    };
    let attribute1 = wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x2,
        offset: 8,
        shader_location: 1,
    };
    let buffer = wgpu::VertexBufferLayout {
        array_stride: FULLSCREEN_VERTEX_STRIDE,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &[attribute0, attribute1],
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[Some(buffer)],
        },
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: color_format,
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState {
            count: samples.max(1),
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        multiview_mask: None,
        cache: None,
    })
}

/// Returns the cached pipeline for `(format, samples)`, creating it on demand.
///
/// Passes cache their pipelines in a [`HashMap`] keyed by [`PipelineKey`] so
/// the same shader can render into single-sampled offscreen targets and the
/// (possibly multisampled) screen target.
pub(crate) fn get_or_create_pipeline(
    device: &GpuDevice,
    cache: &mut HashMap<PipelineKey, wgpu::RenderPipeline>,
    label: &str,
    fragment_wgsl: &str,
    bind_group_layout: &BindGroupLayout,
    format: wgpu::TextureFormat,
    samples: u32,
    blend: Option<BlendState>,
) -> wgpu::RenderPipeline {
    let key = (format, samples.max(1));
    if let Some(pipeline) = cache.get(&key) {
        return pipeline.clone();
    }
    let pipeline = create_fullscreen_pipeline(
        device,
        label,
        fragment_wgsl,
        bind_group_layout,
        key.0,
        key.1,
        blend,
    );
    cache.insert(key, pipeline.clone());
    pipeline
}

/// Creates a bind-group layout from raw entries.
pub(crate) fn create_bind_group_layout(
    device: &GpuDevice,
    label: &str,
    entries: &[BindGroupLayoutEntry],
) -> BindGroupLayout {
    device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some(label),
        entries,
    })
}

/// A uniform-buffer bind-group-layout entry.
pub(crate) fn uniform_entry(binding: u32, visibility: ShaderStages) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// A read-only storage-buffer bind-group-layout entry.
///
/// Used for parameter blocks that contain `array<f32, N>` fields: the WGSL
/// uniform address space requires array strides to be a multiple of 16 bytes
/// (`Alignment::MIN_UNIFORM`), which scalar arrays violate. Storage buffers
/// have no such restriction and use the same tight `#[repr(C)]` layout.
pub(crate) fn storage_entry(binding: u32, visibility: ShaderStages) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// A sampled-texture bind-group-layout entry.
pub(crate) fn texture_entry(
    binding: u32,
    visibility: ShaderStages,
    sample_type: TextureSampleType,
    view_dimension: TextureViewDimension,
    multisampled: bool,
) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility,
        ty: BindingType::Texture {
            sample_type,
            view_dimension,
            multisampled,
        },
        count: None,
    }
}

/// A sampler bind-group-layout entry.
pub(crate) fn sampler_entry(
    binding: u32,
    visibility: ShaderStages,
    ty: SamplerBindingType,
) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility,
        ty: BindingType::Sampler(ty),
        count: None,
    }
}

/// Creates a `UNIFORM | COPY_DST` buffer and uploads `data`.
pub(crate) fn create_uniform_buffer<T: bytemuck::Pod>(
    device: &GpuDevice,
    data: &T,
    label: &str,
) -> Buffer {
    let buffer = device.create_buffer(&BufferDescriptor {
        label: Some(label),
        size: size_of::<T>() as u64,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    device
        .queue
        .write_buffer(&buffer, 0, bytemuck::bytes_of(data));
    buffer
}

/// Re-uploads `data` into an existing uniform buffer.
pub(crate) fn write_uniform_buffer<T: bytemuck::Pod>(
    device: &GpuDevice,
    buffer: &Buffer,
    data: &T,
) {
    device
        .queue
        .write_buffer(buffer, 0, bytemuck::bytes_of(data));
}

/// Creates a clamp-to-edge sampler (linear or nearest).
pub(crate) fn create_sampler(device: &GpuDevice, filtering: bool, label: &str) -> Sampler {
    let (mag, min, mip) = if filtering {
        (
            FilterMode::Linear,
            FilterMode::Linear,
            wgpu::MipmapFilterMode::Linear,
        )
    } else {
        (
            FilterMode::Nearest,
            FilterMode::Nearest,
            wgpu::MipmapFilterMode::Nearest,
        )
    };
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some(label),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: mag,
        min_filter: min,
        mipmap_filter: mip,
        lod_min_clamp: 0.0,
        lod_max_clamp: 32.0,
        compare: None,
        anisotropy_clamp: 1,
        border_color: None,
    })
}

/// Creates a bind group from already-created resources.
pub(crate) fn create_bind_group<'a>(
    device: &GpuDevice,
    label: &str,
    layout: &BindGroupLayout,
    entries: &[BindGroupEntry<'a>],
) -> BindGroup {
    device.create_bind_group(&BindGroupDescriptor {
        label: Some(label),
        layout,
        entries,
    })
}

/// Returns the view a shader should sample: the MSAA resolve view when the
/// target is multisampled, otherwise the colour view.
pub(crate) fn sample_view(target: &RenderTarget) -> &TextureView {
    match &target.resolve_target {
        Some(resolve) => resolve,
        None => &target.view,
    }
}

/// Begins a colour-only render pass into `target`.
///
/// `load` controls whether the target is cleared first. Most passes use
/// `LoadOp::Clear`; additive blend passes use `LoadOp::Load` so they composite
/// over the existing contents.
pub(crate) fn begin_color_pass<'a>(
    encoder: &'a mut CommandEncoder,
    target: &'a RenderTarget,
    label: &'a str,
    load: LoadOp<Color>,
) -> wgpu::RenderPass<'a> {
    let color = target.color_attachment(load, StoreOp::Store);
    let descriptor = wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(color)],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    };
    encoder.begin_render_pass(&descriptor)
}

/// Binds a pipeline + bind group and draws the fullscreen triangle.
pub(crate) fn draw_fullscreen(
    render_pass: &mut wgpu::RenderPass<'_>,
    pipeline: &wgpu::RenderPipeline,
    bind_group: &BindGroup,
    triangle: &FullscreenTriangle,
) {
    render_pass.set_pipeline(pipeline);
    render_pass.set_bind_group(0, bind_group, &[]);
    triangle.draw(render_pass);
}

/// The mask-pass role of a [`Pass`], mirroring the JS `instanceof MaskPass` /
/// `instanceof ClearMaskPass` checks in `EffectComposer.render`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MaskPassKind {
    /// A regular pass (the default).
    #[default]
    None,
    /// A pass that enables the stencil mask.
    Mask,
    /// A pass that disables the stencil mask.
    ClearMask,
}

/// Abstract base class for all post-processing passes.
///
/// This is the Rust translation of Three.js `Pass`. The three frozen methods
/// ([`Pass::render`], [`Pass::set_size`], [`Pass::dispose`]) are the contract
/// surface; every other method is a provided default that mirrors a JS `Pass`
/// instance field. Concrete passes override the defaults they care about —
/// in particular [`Pass::set_render_to_screen`], which the composer calls
/// before rendering the last enabled pass.
pub trait Pass {
    /// Executes the pass.
    ///
    /// # Arguments
    ///
    /// * `renderer` — the composer's renderer (shares the caller's device).
    /// * `write` — the ping-pong write buffer.
    /// * `read` — the ping-pong read buffer (previous pass result).
    /// * `delta` — delta time in seconds.
    /// * `mask_active` — whether a stencil mask is currently active.
    fn render(
        &mut self,
        renderer: &mut WebGpuRenderer,
        write: Option<&RenderTarget>,
        read: Option<&RenderTarget>,
        delta: f32,
        mask_active: bool,
    ) -> Result<(), RendererError>;

    /// Resizes the pass's offscreen resources.
    fn set_size(&mut self, width: u32, height: u32);

    /// Frees the GPU resources owned by the pass.
    fn dispose(&mut self);

    /// Type-test flag, always `true` (JS `isPass`).
    fn is_pass(&self) -> bool {
        true
    }

    /// Whether the composer should run this pass. Default `true`.
    fn is_enabled(&self) -> bool {
        true
    }

    /// Sets [`Pass::is_enabled`]. Implementors that store the flag must
    /// override this.
    fn set_enabled(&mut self, _enabled: bool) {}

    /// Whether the composer should swap its ping-pong buffers after this
    /// pass. Default `true`.
    fn needs_swap(&self) -> bool {
        true
    }

    /// Sets [`Pass::needs_swap`].
    fn set_needs_swap(&mut self, _needs_swap: bool) {}

    /// Whether the pass clears its buffer before rendering. Default `false`.
    fn clear(&self) -> bool {
        false
    }

    /// Sets [`Pass::clear`].
    fn set_clear(&mut self, _clear: bool) {}

    /// Whether the pass renders to the screen. The composer sets this on the
    /// last enabled pass. Default `false`.
    fn render_to_screen(&self) -> bool {
        false
    }

    /// Sets [`Pass::render_to_screen`]. Implementors must override this to
    /// store the flag; the default is a no-op.
    fn set_render_to_screen(&mut self, _render_to_screen: bool) {}

    /// The mask-pass role used by the composer's stencil bookkeeping.
    fn mask_kind(&self) -> MaskPassKind {
        MaskPassKind::None
    }
}

/// A fullscreen copy used by the composer's mask path (the JS `copyPass`).
pub(crate) struct CopyPass {
    triangle: FullscreenTriangle,
    bind_group_layout: BindGroupLayout,
    sampler: Sampler,
    uniform_buffer: Buffer,
    pipeline_cache: HashMap<PipelineKey, wgpu::RenderPipeline>,
}

/// The copy fragment shader (`CopyShader`): `opacity * texture`.
const COPY_FRAGMENT_WGSL: &str = r"
struct CopyUniform {
    opacity : f32,
}
@group(0) @binding(0) var tDiffuse : texture_2d<f32>;
@group(0) @binding(1) var tSampler : sampler;
@group(0) @binding(2) var<uniform> copy : CopyUniform;
@fragment
fn fs_main(@location(0) uv : vec2<f32>) -> @location(0) vec4<f32> {
    return copy.opacity * textureSample(tDiffuse, tSampler, uv);
}
";

impl CopyPass {
    /// Creates the copy pass resources.
    pub fn new(device: &GpuDevice) -> Self {
        let bind_group_layout = create_bind_group_layout(
            device,
            "three-rs copy bgl",
            &[
                texture_entry(
                    0,
                    ShaderStages::FRAGMENT,
                    TextureSampleType::Float { filterable: true },
                    TextureViewDimension::D2,
                    false,
                ),
                sampler_entry(1, ShaderStages::FRAGMENT, SamplerBindingType::Filtering),
                uniform_entry(2, ShaderStages::FRAGMENT),
            ],
        );
        let sampler = create_sampler(device, true, "three-rs copy sampler");
        let uniform_buffer = create_uniform_buffer(device, &1.0f32, "three-rs copy uniform");
        Self {
            triangle: FullscreenTriangle::new(device),
            bind_group_layout,
            sampler,
            uniform_buffer,
            pipeline_cache: HashMap::new(),
        }
    }

    /// Copies `source` into `dest` with a fullscreen draw.
    pub fn render(
        &mut self,
        device: &GpuDevice,
        encoder: &mut CommandEncoder,
        source: &RenderTarget,
        dest: &RenderTarget,
    ) {
        let source_view = sample_view(source).clone();
        let bind_group = create_bind_group(
            device,
            "three-rs copy bg",
            &self.bind_group_layout,
            &[
                BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: self.uniform_buffer.as_entire_binding(),
                },
            ],
        );
        let pipeline = get_or_create_pipeline(
            device,
            &mut self.pipeline_cache,
            "three-rs copy",
            COPY_FRAGMENT_WGSL,
            &self.bind_group_layout,
            dest.format,
            dest.sample_count,
            None,
        );
        let mut render_pass =
            begin_color_pass(encoder, dest, "three-rs copy", LoadOp::Clear(Color::BLACK));
        draw_fullscreen(&mut render_pass, &pipeline, &bind_group, &self.triangle);
    }
}

/// Additive blend state (JS `AdditiveBlending` with `premultipliedAlpha`).
pub(crate) const ADDITIVE_BLEND: BlendState = BlendState {
    color: BlendComponent {
        src_factor: BlendFactor::One,
        dst_factor: BlendFactor::One,
        operation: BlendOperation::Add,
    },
    alpha: BlendComponent {
        src_factor: BlendFactor::One,
        dst_factor: BlendFactor::One,
        operation: BlendOperation::Add,
    },
};

/// A reusable fullscreen shader: the shared triangle, a bind-group layout with
/// `num_textures` sampled textures (one sampler each) plus one uniform buffer,
/// and a per-`(format, samples)` pipeline cache.
///
/// This is the workhorse behind [`crate::bloom_pass::UnrealBloomPass`],
/// [`crate::smaa_pass::SMAAPass`] and [`crate::ssao_pass::SSAOPass`]. The
/// WGSL fragment source is expected to declare:
///
/// ```wgsl
/// @group(0) @binding(0) var t0 : texture_2d<f32>;          // texture i
/// @group(0) @binding(N) var s0 : sampler;                  // sampler i
/// @group(0) @binding(2*N) var<storage, read> params : ...; // parameter block
/// ```
///
/// The parameter block is a **read-only storage buffer** (not a uniform) so
/// that `array<f32, N>` fields are legal — see [`storage_entry`].
pub(crate) struct FullscreenShader {
    /// The shared fullscreen triangle.
    pub(crate) triangle: FullscreenTriangle,
    bind_group_layout: BindGroupLayout,
    samplers: Vec<Sampler>,
    uniform_buffer: Buffer,
    /// Per-`(format, samples)` pipeline cache (shared with the SSAO pass).
    pub(crate) pipeline_cache: HashMap<PipelineKey, wgpu::RenderPipeline>,
    fragment_wgsl: String,
    blend: Option<BlendState>,
    num_textures: usize,
}

impl FullscreenShader {
    /// Creates the shader resources.
    ///
    /// # Arguments
    ///
    /// * `device` — the GPU device.
    /// * `label` — debug label prefix.
    /// * `fragment_wgsl` — the fragment shader source (entry point `fs_main`).
    /// * `num_textures` — number of sampled-texture bindings.
    /// * `sampler_filtering` — per-texture linear (`true`) / nearest (`false`)
    ///   filtering. Missing entries default to linear.
    /// * `uniform_size` — size in bytes of the uniform block.
    /// * `blend` — optional blend state for the colour target.
    pub fn new(
        device: &GpuDevice,
        label: &str,
        fragment_wgsl: impl Into<String>,
        num_textures: usize,
        sampler_filtering: &[bool],
        uniform_size: usize,
        blend: Option<BlendState>,
    ) -> Self {
        // Interleaved binding scheme: texture `i` at binding `2*i`, its
        // sampler at `2*i + 1`, and the parameter block at `2*num_textures`.
        // This matches the upstream shader layout (`tDiffuse`, `s0`, `tArea`,
        // `s1`, ...).
        let mut entries = Vec::with_capacity(2 * num_textures + 1);
        for i in 0..num_textures {
            entries.push(texture_entry(
                (2 * i) as u32,
                ShaderStages::FRAGMENT,
                TextureSampleType::Float { filterable: true },
                TextureViewDimension::D2,
                false,
            ));
            let filtering = sampler_filtering.get(i).copied().unwrap_or(true);
            entries.push(sampler_entry(
                (2 * i + 1) as u32,
                ShaderStages::FRAGMENT,
                if filtering {
                    SamplerBindingType::Filtering
                } else {
                    SamplerBindingType::NonFiltering
                },
            ));
        }
        // Parameter blocks use a read-only storage buffer: several shaders
        // carry `array<f32, N>` fields, which the WGSL uniform address space
        // rejects (array stride must be a multiple of 16). Storage buffers use
        // the same tight layout and have no such restriction.
        entries.push(storage_entry(
            (2 * num_textures) as u32,
            ShaderStages::FRAGMENT,
        ));
        let bind_group_layout = create_bind_group_layout(device, label, &entries);
        let samplers = (0..num_textures)
            .map(|i| {
                let filtering = sampler_filtering.get(i).copied().unwrap_or(true);
                create_sampler(device, filtering, label)
            })
            .collect();
        let uniform_buffer = device.create_buffer(&BufferDescriptor {
            label: Some(label),
            size: uniform_size as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            triangle: FullscreenTriangle::new(device),
            bind_group_layout,
            samplers,
            uniform_buffer,
            pipeline_cache: HashMap::new(),
            fragment_wgsl: fragment_wgsl.into(),
            blend,
            num_textures,
        }
    }

    /// Renders the fullscreen quad into `dest`, sampling `source_views`.
    ///
    /// `uniform_bytes` must be exactly the size passed to [`FullscreenShader::new`].
    pub fn render(
        &mut self,
        device: &GpuDevice,
        encoder: &mut CommandEncoder,
        source_views: &[&TextureView],
        dest: &RenderTarget,
        uniform_bytes: &[u8],
        load: LoadOp<Color>,
        label: &str,
    ) {
        device
            .queue
            .write_buffer(&self.uniform_buffer, 0, uniform_bytes);
        let mut entries = Vec::with_capacity(2 * self.num_textures + 1);
        for (i, view) in source_views.iter().enumerate() {
            entries.push(BindGroupEntry {
                binding: (2 * i) as u32,
                resource: wgpu::BindingResource::TextureView(view),
            });
        }
        for (i, sampler) in self.samplers.iter().enumerate() {
            entries.push(BindGroupEntry {
                binding: (2 * i + 1) as u32,
                resource: wgpu::BindingResource::Sampler(sampler),
            });
        }
        entries.push(BindGroupEntry {
            binding: (2 * self.num_textures) as u32,
            resource: self.uniform_buffer.as_entire_binding(),
        });
        let bind_group = create_bind_group(device, label, &self.bind_group_layout, &entries);
        let pipeline = get_or_create_pipeline(
            device,
            &mut self.pipeline_cache,
            label,
            &self.fragment_wgsl,
            &self.bind_group_layout,
            dest.format,
            dest.sample_count,
            self.blend,
        );
        let mut render_pass = begin_color_pass(encoder, dest, label, load);
        draw_fullscreen(&mut render_pass, &pipeline, &bind_group, &self.triangle);
    }
}

/// The post-processing chain manager (JS `EffectComposer`).
///
/// See the [module documentation](self) for the renderer-ownership model.
pub struct EffectComposer {
    /// The renderer used by the passes. Shares the caller's GPU device and
    /// screen target.
    pub renderer: WebGpuRenderer,
    /// The first ping-pong render target.
    pub render_target1: RenderTarget,
    /// The second ping-pong render target.
    pub render_target2: RenderTarget,
    /// The ordered chain of passes.
    pub passes: Vec<Box<dyn Pass>>,
    /// Whether the last enabled pass renders to the screen. Default `true`.
    pub render_to_screen: bool,
    /// `0` when [`EffectComposer::write_buffer`] is [`EffectComposer::render_target1`],
    /// `1` when it is [`EffectComposer::render_target2`].
    pub write_buffer_index: usize,
    /// Logical width (JS `_width`).
    width: u32,
    /// Logical height (JS `_height`).
    height: u32,
    /// Device pixel ratio (JS `_pixelRatio`).
    pixel_ratio: f32,
    /// Lazily-created mask copy pass.
    copy_pass: Option<CopyPass>,
}

impl EffectComposer {
    /// Constructs a new composer.
    ///
    /// # Arguments
    ///
    /// * `renderer` — the renderer whose device, size and screen target are
    ///   shared with the composer.
    /// * `render_target` — an optional render target to use as the ping-pong
    ///   pair. When `None`, a half-float target at the renderer's drawing
    ///   buffer size is created (JS default).
    ///
    /// # Panics
    ///
    /// Panics if the reconstructed renderer cannot be created (only possible
    /// for an already-disposed or invalid device).
    pub fn new(renderer: &WebGpuRenderer, render_target: Option<RenderTarget>) -> Self {
        // Reconstruct a Device that shares the caller's GPU handles.
        let device = GpuDevice::from_parts(
            renderer.device.inner.clone(),
            renderer.device.adapter.clone(),
            renderer.device.instance.clone(),
            renderer.device.queue.clone(),
            renderer.device.features,
            renderer.device.limits.clone(),
            renderer.device.info.clone(),
        );
        let config = RendererConfig {
            width: renderer.width,
            height: renderer.height,
            pixel_ratio: renderer.pixel_ratio,
            msaa_samples: renderer.msaa.samples,
            ..RendererConfig::default()
        };
        let mut owned = WebGpuRenderer::from_device(device, config, None)
            .expect("WebGpuRenderer::from_device is infallible for a live device");
        // Share the caller's screen target so readback sees the composed frame.
        owned.render_target = renderer.render_target.clone();
        owned.width = renderer.width;
        owned.height = renderer.height;
        owned.pixel_ratio = renderer.pixel_ratio;
        owned.clear_color = renderer.clear_color;
        owned.clear_alpha = renderer.clear_alpha;
        owned.auto_clear = renderer.auto_clear;

        let (width, height) = match &render_target {
            Some(target) => (target.width, target.height),
            None => (renderer.width, renderer.height),
        };
        let pixel_ratio = renderer.pixel_ratio.max(1e-6);
        let (effective_width, effective_height) = effective_size(width, height, pixel_ratio);

        let (render_target1, render_target2) = match render_target {
            Some(target) => {
                let target2 = target.clone();
                (target, target2)
            }
            None => {
                // `Rgba8Unorm` matches the three-wgpu renderer's fixed main
                // scene pipeline (`WebGpuRenderer::colour_format` is private
                // and defaults to `Rgba8Unorm`), so a `RenderPass` can render
                // the scene into the ping-pong buffer without a format
                // mismatch. Bloom's *internal* mips are still half-float.
                let options = RenderTargetOptions {
                    width: effective_width,
                    height: effective_height,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    sample_count: 1,
                    depth_buffer: true,
                    ..RenderTargetOptions::default()
                };
                let target1 = RenderTarget::new_with_options(&owned.device, options.clone());
                let target2 = RenderTarget::new_with_options(&owned.device, options);
                (target1, target2)
            }
        };

        Self {
            renderer: owned,
            render_target1,
            render_target2,
            passes: Vec::new(),
            render_to_screen: true,
            write_buffer_index: 0,
            width,
            height,
            pixel_ratio,
            copy_pass: None,
        }
    }

    /// Returns the effective (physical) size: logical size × pixel ratio.
    #[must_use]
    pub fn effective_size(&self) -> (u32, u32) {
        effective_size(self.width, self.height, self.pixel_ratio)
    }

    /// Returns the logical width.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Returns the logical height.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Returns the device pixel ratio.
    #[must_use]
    pub fn pixel_ratio(&self) -> f32 {
        self.pixel_ratio
    }

    /// Returns the current write buffer.
    #[must_use]
    pub fn write_buffer(&self) -> &RenderTarget {
        if self.write_buffer_index == 0 {
            &self.render_target1
        } else {
            &self.render_target2
        }
    }

    /// Returns the current read buffer.
    #[must_use]
    pub fn read_buffer(&self) -> &RenderTarget {
        if self.write_buffer_index == 0 {
            &self.render_target2
        } else {
            &self.render_target1
        }
    }

    /// Swaps the internal read/write buffers (JS `swapBuffers`).
    pub fn swap_buffers(&mut self) {
        self.write_buffer_index = 1 - self.write_buffer_index;
    }

    /// Adds a pass to the end of the chain, sizing it to the effective buffer
    /// size (JS `addPass`).
    pub fn add_pass(&mut self, mut pass: Box<dyn Pass>) {
        let (effective_width, effective_height) = self.effective_size();
        pass.set_size(effective_width, effective_height);
        self.passes.push(pass);
    }

    /// Inserts a pass at `index`, sizing it to the effective buffer size (JS
    /// `insertPass`).
    pub fn insert_pass(&mut self, index: usize, mut pass: Box<dyn Pass>) {
        let (effective_width, effective_height) = self.effective_size();
        pass.set_size(effective_width, effective_height);
        let index = index.min(self.passes.len());
        self.passes.insert(index, pass);
    }

    /// Removes the first pass that is the same object as `pass` (JS
    /// `removePass`).
    pub fn remove_pass(&mut self, pass: &dyn Pass) {
        if let Some(index) = self
            .passes
            .iter()
            .position(|candidate| std::ptr::eq(candidate.as_ref(), pass))
        {
            self.remove_pass_at(index);
        }
    }

    /// Removes the pass at `index` (additive helper; the frozen contract only
    /// fixes [`EffectComposer::remove_pass`]).
    pub fn remove_pass_at(&mut self, index: usize) {
        if index < self.passes.len() {
            self.passes.remove(index);
        }
    }

    /// Returns `true` when the pass at `pass_index` is the last enabled pass
    /// in the chain (JS `isLastEnabledPass`).
    #[must_use]
    pub fn is_last_enabled_pass(&self, pass_index: usize) -> bool {
        self.passes
            .iter()
            .skip(pass_index + 1)
            .all(|pass| !pass.is_enabled())
    }

    /// Executes all enabled passes in order (JS `render`).
    ///
    /// # Errors
    ///
    /// Returns the first [`RendererError`] raised by a pass.
    pub fn render(&mut self, delta: f32) -> Result<(), RendererError> {
        let mut mask_active = false;
        for i in 0..self.passes.len() {
            if !self.passes[i].is_enabled() {
                continue;
            }
            let render_to_screen = self.render_to_screen && self.is_last_enabled_pass(i);
            let pass = &mut self.passes[i];
            pass.set_render_to_screen(render_to_screen);
            let write: &RenderTarget = if self.write_buffer_index == 0 {
                &self.render_target1
            } else {
                &self.render_target2
            };
            let read: &RenderTarget = if self.write_buffer_index == 0 {
                &self.render_target2
            } else {
                &self.render_target1
            };
            pass.render(
                &mut self.renderer,
                Some(write),
                Some(read),
                delta,
                mask_active,
            )?;
            let needs_swap = pass.needs_swap();
            let mask_kind = pass.mask_kind();
            if needs_swap {
                if mask_active {
                    self.copy_for_mask();
                }
                self.swap_buffers();
            }
            match mask_kind {
                MaskPassKind::Mask => mask_active = true,
                MaskPassKind::ClearMask => mask_active = false,
                MaskPassKind::None => {}
            }
        }
        Ok(())
    }

    /// Resets the internal state, optionally adopting a new render target (JS
    /// `reset`).
    pub fn reset(&mut self, render_target: Option<RenderTarget>) {
        let target = match render_target {
            Some(target) => target,
            None => {
                // JS clones renderTarget1 and setSize's it. wgpu `Clone` shares
                // the underlying textures, so build a *fresh* target with the
                // same configuration instead (a clone would be destroyed by the
                // `dispose` below).
                let (effective_width, effective_height) = self.effective_size();
                let options = RenderTargetOptions {
                    width: effective_width,
                    height: effective_height,
                    format: self.render_target1.format,
                    sample_count: self.render_target1.sample_count,
                    depth_buffer: self.render_target1.has_depth(),
                    depth_format: self.render_target1.depth_format(),
                    ..RenderTargetOptions::default()
                };
                RenderTarget::new_with_options(&self.renderer.device, options)
            }
        };
        self.render_target1.dispose();
        self.render_target2.dispose();
        self.render_target1 = target;
        self.render_target2 = self.render_target1.clone();
        self.write_buffer_index = 0;
    }

    /// Resizes the ping-pong buffers and every pass (JS `setSize`).
    pub fn set_size(&mut self, width: u32, height: u32) {
        self.width = width.max(1);
        self.height = height.max(1);
        let (effective_width, effective_height) = self.effective_size();
        self.render_target1
            .resize(&self.renderer.device, effective_width, effective_height);
        self.render_target2
            .resize(&self.renderer.device, effective_width, effective_height);
        for pass in &mut self.passes {
            pass.set_size(effective_width, effective_height);
        }
    }

    /// Sets the device pixel ratio and resizes (JS `setPixelRatio`).
    pub fn set_pixel_ratio(&mut self, pixel_ratio: f32) {
        self.pixel_ratio = pixel_ratio.max(1e-6);
        self.set_size(self.width, self.height);
    }

    /// Frees the GPU resources of the ping-pong buffers and every pass (JS
    /// `dispose`).
    pub fn dispose(&mut self) {
        self.render_target1.dispose();
        self.render_target2.dispose();
        for pass in &mut self.passes {
            pass.dispose();
        }
    }

    /// Runs the internal copy pass (read buffer → write buffer) while a mask
    /// is active.
    fn copy_for_mask(&mut self) {
        // Clone the wgpu handles up front so the borrow checker allows the
        // mutable borrow of `self.copy_pass` below.
        let read = if self.write_buffer_index == 0 {
            self.render_target2.clone()
        } else {
            self.render_target1.clone()
        };
        let write = if self.write_buffer_index == 0 {
            self.render_target1.clone()
        } else {
            self.render_target2.clone()
        };
        let mut encoder =
            self.renderer
                .device
                .inner
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("three-rs mask copy"),
                });
        if self.copy_pass.is_none() {
            self.copy_pass = Some(CopyPass::new(&self.renderer.device));
        }
        if let Some(copy_pass) = &mut self.copy_pass {
            copy_pass.render(&self.renderer.device, &mut encoder, &read, &write);
        }
        self.renderer.queue.submit(Some(encoder.finish()));
    }
}

/// Computes the effective (physical) size from logical size and pixel ratio.
#[must_use]
pub(crate) fn effective_size(width: u32, height: u32, pixel_ratio: f32) -> (u32, u32) {
    let effective_width = (f64::from(width) * f64::from(pixel_ratio.max(1e-6))) as u32;
    let effective_height = (f64::from(height) * f64::from(pixel_ratio.max(1e-6))) as u32;
    (effective_width.max(1), effective_height.max(1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::TextureFormat;

    /// Creates a small headless renderer for the GPU tests.
    fn test_renderer() -> WebGpuRenderer {
        WebGpuRenderer::new_headless(16, 16)
            .unwrap_or_else(|error| panic!("headless renderer creation failed: {error:?}"))
    }

    /// A trivial pass that clears the write buffer to a solid colour.
    struct ClearPass {
        enabled: bool,
        needs_swap: bool,
        render_to_screen: bool,
        color: Color,
    }

    impl ClearPass {
        fn new(color: Color) -> Self {
            Self {
                enabled: true,
                needs_swap: true,
                render_to_screen: false,
                color,
            }
        }
    }

    impl Pass for ClearPass {
        fn render(
            &mut self,
            renderer: &mut WebGpuRenderer,
            write: Option<&RenderTarget>,
            _read: Option<&RenderTarget>,
            _delta: f32,
            _mask_active: bool,
        ) -> Result<(), RendererError> {
            let device = &renderer.device;
            let mut encoder =
                device
                    .inner
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("clear pass"),
                    });
            let target = if self.render_to_screen {
                renderer.render_target.clone()
            } else {
                write
                    .cloned()
                    .unwrap_or_else(|| renderer.render_target.clone())
            };
            // An empty pass: dropping the `RenderPass` ends it (wgpu 31 has
            // no `RenderPass::end`).
            drop(begin_color_pass(
                &mut encoder,
                &target,
                "clear pass",
                LoadOp::Clear(self.color),
            ));
            renderer.queue.submit(Some(encoder.finish()));
            Ok(())
        }

        fn set_size(&mut self, _width: u32, _height: u32) {}

        fn dispose(&mut self) {}

        fn is_enabled(&self) -> bool {
            self.enabled
        }

        fn set_enabled(&mut self, enabled: bool) {
            self.enabled = enabled;
        }

        fn needs_swap(&self) -> bool {
            self.needs_swap
        }

        fn set_needs_swap(&mut self, needs_swap: bool) {
            self.needs_swap = needs_swap;
        }

        fn render_to_screen(&self) -> bool {
            self.render_to_screen
        }

        fn set_render_to_screen(&mut self, render_to_screen: bool) {
            self.render_to_screen = render_to_screen;
        }
    }

    // --- construction / defaults ---

    #[test]
    fn test_composer_default_construction() {
        let renderer = test_renderer();
        let composer = EffectComposer::new(&renderer, None);
        assert_eq!(composer.width(), 16);
        assert_eq!(composer.height(), 16);
        assert_eq!(composer.pixel_ratio(), 1.0);
        assert!(composer.render_to_screen);
        assert_eq!(composer.write_buffer_index, 0);
        assert!(composer.passes.is_empty());
        assert_eq!(composer.effective_size(), (16, 16));
        // Rgba8 ping-pong pair (matches the renderer's main pipeline) with a
        // depth buffer.
        assert_eq!(composer.render_target1.format, TextureFormat::Rgba8Unorm);
        assert_eq!(composer.render_target2.format, TextureFormat::Rgba8Unorm);
        assert!(composer.render_target1.has_depth());
        assert_eq!(composer.render_target1.width, 16);
        assert_eq!(composer.render_target1.height, 16);
        // The screen target is shared with the caller.
        assert_eq!(
            composer.renderer.render_target.width,
            renderer.render_target.width
        );
    }

    #[test]
    fn test_composer_explicit_render_target() {
        let renderer = test_renderer();
        let options = RenderTargetOptions {
            width: 32,
            height: 24,
            format: TextureFormat::Rgba8Unorm,
            ..RenderTargetOptions::default()
        };
        let target = RenderTarget::new_with_options(&renderer.device, options);
        let composer = EffectComposer::new(&renderer, Some(target));
        // JS quirk: an explicit target sets the logical size to its physical size.
        assert_eq!(composer.width(), 32);
        assert_eq!(composer.height(), 24);
        assert_eq!(composer.render_target1.format, TextureFormat::Rgba8Unorm);
    }

    #[test]
    fn test_composer_add_insert_remove_pass() {
        let renderer = test_renderer();
        let mut composer = EffectComposer::new(&renderer, None);
        let pass_a: Box<dyn Pass> = Box::new(ClearPass::new(Color::RED));
        let pass_b: Box<dyn Pass> = Box::new(ClearPass::new(Color::GREEN));
        composer.add_pass(pass_a);
        composer.add_pass(pass_b);
        assert_eq!(composer.passes.len(), 2);
        assert!(!composer.is_last_enabled_pass(0));
        assert!(composer.is_last_enabled_pass(1));
        // Insert at the front.
        let pass_c: Box<dyn Pass> = Box::new(ClearPass::new(Color::BLUE));
        composer.insert_pass(0, pass_c);
        assert_eq!(composer.passes.len(), 3);
        // Remove the middle pass by identity. The borrow checker forbids
        // holding a reference into `composer.passes` across the `&mut self`
        // call, so identify the index first, then remove by index.
        let middle_index = composer
            .passes
            .iter()
            .position(|pass| std::ptr::eq(pass.as_ref(), composer.passes[1].as_ref()))
            .unwrap_or(1);
        composer.remove_pass_at(middle_index);
        assert_eq!(composer.passes.len(), 2);
    }

    #[test]
    fn test_composer_swap_buffers() {
        let renderer = test_renderer();
        let mut composer = EffectComposer::new(&renderer, None);
        let first = composer.write_buffer().width;
        assert_eq!(composer.write_buffer_index, 0);
        composer.swap_buffers();
        assert_eq!(composer.write_buffer_index, 1);
        assert_eq!(composer.write_buffer().width, first);
        composer.swap_buffers();
        assert_eq!(composer.write_buffer_index, 0);
    }

    #[test]
    fn test_composer_set_size_and_pixel_ratio() {
        let renderer = test_renderer();
        let mut composer = EffectComposer::new(&renderer, None);
        composer.set_size(32, 24);
        assert_eq!(composer.width(), 32);
        assert_eq!(composer.height(), 24);
        assert_eq!(composer.render_target1.width, 32);
        assert_eq!(composer.render_target1.height, 24);
        composer.set_pixel_ratio(2.0);
        assert_eq!(composer.pixel_ratio(), 2.0);
        assert_eq!(composer.effective_size(), (64, 48));
        assert_eq!(composer.render_target1.width, 64);
        assert_eq!(composer.render_target1.height, 48);
    }

    #[test]
    fn test_composer_reset() {
        let renderer = test_renderer();
        let mut composer = EffectComposer::new(&renderer, None);
        composer.set_size(32, 24);
        composer.swap_buffers();
        composer.reset(None);
        assert_eq!(composer.write_buffer_index, 0);
        assert_eq!(composer.render_target1.width, 32);
        assert_eq!(composer.render_target1.height, 24);
    }

    // --- numerical parity (JS EffectComposer) ---

    #[test]
    fn parity_effect_composer_write_read_buffers() {
        // JS: writeBuffer = renderTarget1; readBuffer = renderTarget2.
        let renderer = test_renderer();
        let composer = EffectComposer::new(&renderer, None);
        assert_eq!(composer.write_buffer_index, 0);
        assert!(std::ptr::eq(
            composer.write_buffer(),
            &composer.render_target1
        ));
        assert!(std::ptr::eq(
            composer.read_buffer(),
            &composer.render_target2
        ));
    }

    #[test]
    fn parity_effect_composer_is_last_enabled_pass() {
        // JS isLastEnabledPass scans forward for the first enabled pass.
        let renderer = test_renderer();
        let mut composer = EffectComposer::new(&renderer, None);
        let a: Box<dyn Pass> = Box::new(ClearPass::new(Color::RED));
        let b: Box<dyn Pass> = Box::new(ClearPass::new(Color::GREEN));
        let c: Box<dyn Pass> = Box::new(ClearPass::new(Color::BLUE));
        composer.add_pass(a);
        composer.add_pass(b);
        composer.add_pass(c);
        assert!(!composer.is_last_enabled_pass(0));
        assert!(!composer.is_last_enabled_pass(1));
        assert!(composer.is_last_enabled_pass(2));
        // Disable the last pass: index 1 becomes the last enabled one.
        composer.passes[2].set_enabled(false);
        assert!(!composer.is_last_enabled_pass(0));
        assert!(composer.is_last_enabled_pass(1));
        assert!(composer.is_last_enabled_pass(2));
    }

    #[test]
    fn parity_effect_composer_set_pixel_ratio_resizes() {
        // JS setPixelRatio stores the ratio then calls setSize(_width, _height).
        let renderer = test_renderer();
        let mut composer = EffectComposer::new(&renderer, None);
        composer.set_size(10, 10);
        composer.set_pixel_ratio(1.5);
        assert_eq!(composer.effective_size(), (15, 15));
    }

    // --- edge cases ---

    #[test]
    fn test_composer_zero_size_clamped() {
        let renderer = test_renderer();
        let mut composer = EffectComposer::new(&renderer, None);
        composer.set_size(0, 0);
        assert_eq!(composer.width(), 1);
        assert_eq!(composer.height(), 1);
        assert_eq!(composer.render_target1.width, 1);
        assert_eq!(composer.render_target1.height, 1);
    }

    #[test]
    fn test_composer_remove_missing_pass_is_noop() {
        let renderer = test_renderer();
        let mut composer = EffectComposer::new(&renderer, None);
        let ghost = ClearPass::new(Color::RED);
        composer.remove_pass(&ghost);
        assert!(composer.passes.is_empty());
    }

    #[test]
    fn test_composer_empty_render_is_noop() {
        let renderer = test_renderer();
        let mut composer = EffectComposer::new(&renderer, None);
        composer.render(0.016).expect("empty composer must render");
    }

    #[test]
    fn test_composer_dispose_is_idempotent() {
        let renderer = test_renderer();
        let mut composer = EffectComposer::new(&renderer, None);
        composer.dispose();
        composer.dispose();
    }

    // --- GPU round-trip ---

    #[test]
    fn test_composer_render_clears_to_screen() {
        let renderer = test_renderer();
        let mut composer = EffectComposer::new(&renderer, None);
        composer.add_pass(Box::new(ClearPass::new(Color {
            r: 1.0,
            g: 0.0,
            b: 0.0,
            a: 1.0,
        })));
        composer.render(0.016).expect("composer render");
        let pixels = composer.renderer.read_pixels().expect("read pixels");
        assert!(!pixels.is_empty());
        // The last pass renders to the screen target, which is shared with the
        // caller's renderer.
        let screen = composer.renderer.read_pixels().expect("read screen");
        assert_eq!(screen.len(), pixels.len());
        // Red channel dominant.
        let red = screen.chunks_exact(4).filter(|p| p[0] > 128).count();
        assert!(red > screen.len() / 4 / 2, "expected a red frame");
        let _ = renderer.render_target.view.clone();
    }

    /// The acceptance test required by `.three-rs/TASKS/v2_agent_40.json`.
    ///
    /// Exercises the full composer chain headlessly: a clearing pass followed
    /// by the [`crate::output_pass::OutputPass`], reading back a non-blank
    /// frame.
    #[test]
    fn postprocessing_passes() {
        let renderer = test_renderer();
        let mut composer = EffectComposer::new(&renderer, None);
        composer.add_pass(Box::new(ClearPass::new(Color {
            r: 0.25,
            g: 0.5,
            b: 0.75,
            a: 1.0,
        })));
        composer.add_pass(Box::new(crate::output_pass::OutputPass::new()));
        composer.render(0.016).expect("composer render");
        let pixels = composer.renderer.read_pixels().expect("read pixels");
        assert!(!pixels.is_empty(), "framebuffer must not be empty");
        // The clear colour must survive the output pass (linear → sRGB raises
        // the channel values, so the frame is definitely not black).
        let non_black = pixels
            .chunks_exact(4)
            .filter(|p| p[0] > 8 || p[1] > 8 || p[2] > 8)
            .count();
        assert!(
            non_black > pixels.len() / 4 / 2,
            "expected a non-blank frame, got {non_black} non-black pixels"
        );
    }
}
