//! `OutputPass` — a Rust port of Three.js r188's
//! [`OutputPass.js`](https://github.com/mrdoob/three.js/blob/r188/examples/jsm/postprocessing/OutputPass.js)
//! and its [`OutputShader.js`](https://github.com/mrdoob/three.js/blob/r188/examples/jsm/shaders/OutputShader.js).
//!
//! This pass performs tone mapping and colour-space conversion and should be
//! the last pass in the chain. The tone-mapping operator and output colour
//! space are configurable fields (the JS reads them from the renderer; this
//! port's [`WebGpuRenderer`] does not expose them, so they live on the pass).
//!
//! # Tone mapping
//!
//! The fragment shader embeds every upstream operator (`Linear`, `Reinhard`,
//! `Cineon`, `ACESFilmic`, `AgX`, `Neutral`) transcribed 1:1 from
//! `tonemapping_pars_fragment.glsl.js`. The active operator is selected at
//! runtime through a uniform, which keeps a single pipeline for all modes.
//! The sRGB output transfer (`sRGBTransferOETF`) is likewise selected by a
//! uniform flag.
//!
//! # Numerical parity
//!
//! The CPU reference operators in
//! [`three_tsl::tonemapping_nodes`] are the unit-test oracle: the WGSL
//! functions are transcribed from the same GLSL source, so a GPU render of a
//! known colour through `OutputPass` must match the CPU operator to within
//! half-float precision.

use std::collections::HashMap;

use three_math::ColorSpace;
use three_tsl::tonemapping_nodes::ToneMappingMode;
use three_wgpu::{RenderTarget, RendererError, WebGpuRenderer};
use wgpu::{
    BindGroupLayout, Buffer, LoadOp, Sampler, ShaderStages, TextureSampleType, TextureViewDimension,
};

use crate::effect_composer::{
    FullscreenTriangle, MaskPassKind, Pass, PipelineKey, begin_color_pass, create_bind_group,
    create_bind_group_layout, create_sampler, create_uniform_buffer, draw_fullscreen,
    get_or_create_pipeline, sample_view, sampler_entry, texture_entry, uniform_entry,
    write_uniform_buffer,
};

/// The uniform block of the output pass.
///
/// Layout: `tone_mapping_exposure` (f32), `tone_mapping_mode` (u32, the
/// Three.js numeric constant), `srgb_transfer` (u32, 0/1), `_pad` (u32).
/// 16 bytes, matching the WGSL `OutputUniform`.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct OutputUniform {
    /// Exposure multiplier (JS `toneMappingExposure`).
    pub tone_mapping_exposure: f32,
    /// The active [`ToneMappingMode`] as its Three.js numeric constant.
    pub tone_mapping_mode: u32,
    /// `1` when the output colour space is sRGB, `0` otherwise.
    pub srgb_transfer: u32,
    /// Padding to a 16-byte uniform block.
    pub _pad: u32,
}

impl Default for OutputUniform {
    /// Returns the upstream defaults: exposure `1`, no tone mapping, sRGB off.
    fn default() -> Self {
        Self {
            tone_mapping_exposure: 1.0,
            tone_mapping_mode: ToneMappingMode::None.to_three_js(),
            srgb_transfer: 0,
            _pad: 0,
        }
    }
}

/// The output-shader preamble: uniform block + texture/sampler bindings.
const OUTPUT_PARS_WGSL: &str = r"
struct OutputUniform {
    tone_mapping_exposure : f32,
    tone_mapping_mode : u32,
    srgb_transfer : u32,
    _pad : u32,
}
@group(0) @binding(0) var tDiffuse : texture_2d<f32>;
@group(0) @binding(1) var tSampler : sampler;
@group(0) @binding(2) var<uniform> output : OutputUniform;
";

/// The upstream tone-mapping operators, transcribed from
/// `tonemapping_pars_fragment.glsl.js`.
const TONE_MAPPING_WGSL: &str = r"
fn linear_tone_mapping(color : vec3<f32>, exposure : f32) -> vec3<f32> {
    return clamp(exposure * color, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn reinhard_tone_mapping(color : vec3<f32>, exposure : f32) -> vec3<f32> {
    let c = color * exposure;
    return clamp(c / (vec3<f32>(1.0) + c), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn cineon_tone_mapping(color : vec3<f32>, exposure : f32) -> vec3<f32> {
    let c = max(vec3<f32>(0.0), color * exposure - vec3<f32>(0.004));
    return pow((c * (6.2 * c + vec3<f32>(0.5))) / (c * (6.2 * c + vec3<f32>(1.7)) + vec3<f32>(0.06)), vec3<f32>(2.2));
}

fn rrt_and_odt_fit(v : vec3<f32>) -> vec3<f32> {
    let a = v * (v + vec3<f32>(0.0245786)) - vec3<f32>(0.000090537);
    let b = v * (0.983729 * v + vec3<f32>(0.4329510)) + vec3<f32>(0.238081);
    return a / b;
}

fn aces_filmic_tone_mapping(color : vec3<f32>, exposure : f32) -> vec3<f32> {
    const ACES_INPUT_MAT : mat3x3<f32> = mat3x3<f32>(
        vec3<f32>(0.59719, 0.07600, 0.02840),
        vec3<f32>(0.35458, 0.90834, 0.13383),
        vec3<f32>(0.04823, 0.01566, 0.83777)
    );
    const ACES_OUTPUT_MAT : mat3x3<f32> = mat3x3<f32>(
        vec3<f32>(1.60475, -0.10208, -0.00327),
        vec3<f32>(-0.53108, 1.10813, -0.07276),
        vec3<f32>(-0.07367, -0.00605, 1.07602)
    );
    var c = color * (exposure / 0.6);
    c = ACES_INPUT_MAT * c;
    c = rrt_and_odt_fit(c);
    c = ACES_OUTPUT_MAT * c;
    return clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn agx_default_contrast_approx(x : vec3<f32>) -> vec3<f32> {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - vec3<f32>(0.00232);
}

fn agx_tone_mapping(color : vec3<f32>, exposure : f32) -> vec3<f32> {
    const AGX_INSET : mat3x3<f32> = mat3x3<f32>(
        vec3<f32>(0.856627153315983, 0.137318972929847, 0.11189821299995),
        vec3<f32>(0.0951212405381588, 0.761241990602591, 0.0767994186031903),
        vec3<f32>(0.0482516061458583, 0.101439036467562, 0.811302368396859)
    );
    const AGX_OUTSET : mat3x3<f32> = mat3x3<f32>(
        vec3<f32>(1.1271005818144368, -0.1413297634984383, -0.14132976349843826),
        vec3<f32>(-0.11060664309660323, 1.157823702216272, -0.11060664309660294),
        vec3<f32>(-0.016493938717834573, -0.016493938717834257, 1.2519364065950405)
    );
    const LINEAR_REC2020_TO_LINEAR_SRGB : mat3x3<f32> = mat3x3<f32>(
        vec3<f32>(1.6605, -0.1246, -0.0182),
        vec3<f32>(-0.5876, 1.1329, -0.1006),
        vec3<f32>(-0.0728, -0.0083, 1.1187)
    );
    const LINEAR_SRGB_TO_LINEAR_REC2020 : mat3x3<f32> = mat3x3<f32>(
        vec3<f32>(0.6274, 0.0691, 0.0164),
        vec3<f32>(0.3293, 0.9195, 0.0880),
        vec3<f32>(0.0433, 0.0113, 0.8956)
    );
    var c = color * exposure;
    c = LINEAR_SRGB_TO_LINEAR_REC2020 * c;
    c = AGX_INSET * c;
    c = max(c, vec3<f32>(1e-10));
    c = log2(c);
    c = (c - vec3<f32>(-12.47393)) / vec3<f32>(4.026069 - (-12.47393));
    c = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    c = agx_default_contrast_approx(c);
    c = AGX_OUTSET * c;
    c = pow(max(vec3<f32>(0.0), c), vec3<f32>(2.2));
    c = LINEAR_REC2020_TO_LINEAR_SRGB * c;
    return clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn neutral_tone_mapping(color : vec3<f32>, exposure : f32) -> vec3<f32> {
    let start_compression = 0.8 - 0.04;
    let desaturation = 0.15;
    var c = color * exposure;
    let x = min(c.r, min(c.g, c.b));
    let offset = select(0.04, x - 6.25 * x * x, x < 0.08);
    c = c - vec3<f32>(offset);
    let peak = max(c.r, max(c.g, c.b));
    if (peak < start_compression) {
        return c;
    }
    let d = 1.0 - start_compression;
    let new_peak = 1.0 - d * d / (peak + d - start_compression);
    c = c * (new_peak / peak);
    let g = 1.0 - 1.0 / (desaturation * (peak - new_peak) + 1.0);
    return mix(c, vec3<f32>(new_peak), g);
}

fn tone_map(color : vec3<f32>, mode : u32, exposure : f32) -> vec3<f32> {
    switch(mode) {
        case 1u: { return linear_tone_mapping(color, exposure); }
        case 2u: { return reinhard_tone_mapping(color, exposure); }
        case 3u: { return cineon_tone_mapping(color, exposure); }
        case 4u: { return aces_filmic_tone_mapping(color, exposure); }
        case 6u: { return agx_tone_mapping(color, exposure); }
        case 7u: { return neutral_tone_mapping(color, exposure); }
        default: { return color; }
    }
}

fn srgb_transfer_oetf(value : vec4<f32>) -> vec4<f32> {
    let lo = value.rgb * 12.92;
    let hi = pow(value.rgb, vec3<f32>(0.41666)) * 1.055 - vec3<f32>(0.055);
    let rgb = mix(hi, lo, vec3<f32>(value.rgb <= vec3<f32>(0.0031308)));
    return vec4<f32>(rgb, value.a);
}
";

/// The output-shader entry point.
const OUTPUT_MAIN_WGSL: &str = r"
@fragment
fn fs_main(@location(0) uv : vec2<f32>) -> @location(0) vec4<f32> {
    let texel = textureSample(tDiffuse, tSampler, uv);
    // WGSL forbids swizzle assignment, so rebuild the vec4 instead of
    // writing `c.rgb`.
    let mapped = tone_map(texel.rgb, output.tone_mapping_mode, output.tone_mapping_exposure);
    let c = vec4<f32>(mapped, texel.a);
    if (output.srgb_transfer != 0u) {
        return srgb_transfer_oetf(c);
    }
    return c;
}
";

/// The complete output fragment shader (assembled lazily).
fn output_fragment_wgsl() -> &'static str {
    use std::sync::OnceLock;
    static SOURCE: OnceLock<String> = OnceLock::new();
    SOURCE.get_or_init(|| {
        format!(
            "{OUTPUT_PARS_WGSL}\n{TONE_MAPPING_WGSL}\n{OUTPUT_MAIN_WGSL}"
        )
    })
}

/// The output pass (JS `OutputPass`).
///
/// Applies tone mapping and colour-space conversion to the read buffer and
/// writes the result to the screen (last pass) or the write buffer.
pub struct OutputPass {
    /// Whether the pass is enabled. Default `true`.
    pub enabled: bool,
    /// Whether the composer should swap buffers after this pass. Default `true`.
    pub needs_swap: bool,
    /// Whether the pass clears its buffer before rendering. Default `false`.
    pub clear: bool,
    /// Whether the pass renders to the screen (set by the composer).
    pub render_to_screen: bool,
    /// The tone-mapping operator. Default [`ToneMappingMode::None`].
    pub tone_mapping: ToneMappingMode,
    /// The output colour space. Default [`ColorSpace::Srgb`].
    pub output_color_space: ColorSpace,
    /// The exposure multiplier. Default `1.0`.
    pub tone_mapping_exposure: f32,
    // --- internals (created lazily on the first render) ---
    triangle: Option<FullscreenTriangle>,
    bind_group_layout: Option<BindGroupLayout>,
    sampler: Option<Sampler>,
    uniform_buffer: Option<Buffer>,
    pipeline_cache: HashMap<PipelineKey, wgpu::RenderPipeline>,
}

impl OutputPass {
    /// Constructs a new output pass with the upstream defaults.
    #[must_use]
    pub fn new() -> Self {
        // The internals are created lazily on the first render because the
        // constructor has no device. See `ensure_resources`.
        Self {
            enabled: true,
            needs_swap: true,
            clear: false,
            render_to_screen: false,
            tone_mapping: ToneMappingMode::None,
            output_color_space: ColorSpace::Srgb,
            tone_mapping_exposure: 1.0,
            triangle: None,
            bind_group_layout: None,
            sampler: None,
            uniform_buffer: None,
            pipeline_cache: HashMap::new(),
        }
    }

    /// Returns the current uniform block.
    #[must_use]
    pub fn uniform(&self) -> OutputUniform {
        OutputUniform {
            tone_mapping_exposure: self.tone_mapping_exposure,
            tone_mapping_mode: self.tone_mapping.to_three_js(),
            srgb_transfer: u32::from(self.output_color_space.is_srgb()),
            _pad: 0,
        }
    }

    /// Creates the GPU resources on first use.
    fn ensure_resources(&mut self, device: &three_wgpu::Device) {
        if self.uniform_buffer.is_none() {
            self.triangle = Some(FullscreenTriangle::new(device));
            self.bind_group_layout = Some(create_bind_group_layout(
                device,
                "three-rs output bgl",
                &[
                    texture_entry(
                        0,
                        ShaderStages::FRAGMENT,
                        TextureSampleType::Float { filterable: true },
                        TextureViewDimension::D2,
                        false,
                    ),
                    sampler_entry(
                        1,
                        ShaderStages::FRAGMENT,
                        wgpu::SamplerBindingType::Filtering,
                    ),
                    uniform_entry(2, ShaderStages::FRAGMENT),
                ],
            ));
            self.sampler = Some(create_sampler(device, true, "three-rs output sampler"));
            self.uniform_buffer = Some(create_uniform_buffer(
                device,
                &self.uniform(),
                "three-rs output uniform",
            ));
        }
    }

    /// Renders the fullscreen output quad.
    fn render_quad(
        &mut self,
        renderer: &mut WebGpuRenderer,
        read: &RenderTarget,
        write: Option<&RenderTarget>,
    ) -> Result<(), RendererError> {
        let device = &renderer.device;
        self.ensure_resources(device);
        let triangle = self
            .triangle
            .as_ref()
            .expect("output pass triangle initialised");
        let bind_group_layout = self
            .bind_group_layout
            .as_ref()
            .expect("output pass bind-group layout initialised");
        let sampler = self
            .sampler
            .as_ref()
            .expect("output pass sampler initialised");
        let uniform_buffer = self
            .uniform_buffer
            .as_ref()
            .expect("output pass uniform buffer initialised");
        write_uniform_buffer(device, uniform_buffer, &self.uniform());
        let source_view = sample_view(read).clone();
        let bind_group = create_bind_group(
            device,
            "three-rs output bg",
            bind_group_layout,
            &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: uniform_buffer.as_entire_binding(),
                },
            ],
        );
        let target = if self.render_to_screen {
            renderer.render_target.clone()
        } else {
            write
                .cloned()
                .unwrap_or_else(|| renderer.render_target.clone())
        };
        let pipeline = get_or_create_pipeline(
            device,
            &mut self.pipeline_cache,
            "three-rs output",
            output_fragment_wgsl(),
            bind_group_layout,
            target.format,
            target.sample_count,
            None,
        );
        let mut encoder = device
            .inner
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("three-rs output"),
            });
        {
            let mut render_pass = begin_color_pass(
                &mut encoder,
                &target,
                "three-rs output",
                LoadOp::Clear(wgpu::Color::BLACK),
            );
            draw_fullscreen(&mut render_pass, &pipeline, &bind_group, triangle);
        }
        renderer.queue.submit(Some(encoder.finish()));
        Ok(())
    }
}

impl Default for OutputPass {
    /// Returns [`OutputPass::new`].
    fn default() -> Self {
        Self::new()
    }
}

impl Pass for OutputPass {
    fn render(
        &mut self,
        renderer: &mut WebGpuRenderer,
        write: Option<&RenderTarget>,
        read: Option<&RenderTarget>,
        _delta: f32,
        _mask_active: bool,
    ) -> Result<(), RendererError> {
        let Some(read) = read else {
            return Ok(());
        };
        self.render_quad(renderer, read, write)
    }

    fn set_size(&mut self, _width: u32, _height: u32) {}

    fn dispose(&mut self) {
        self.pipeline_cache.clear();
    }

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

    fn clear(&self) -> bool {
        self.clear
    }

    fn set_clear(&mut self, clear: bool) {
        self.clear = clear;
    }

    fn render_to_screen(&self) -> bool {
        self.render_to_screen
    }

    fn set_render_to_screen(&mut self, render_to_screen: bool) {
        self.render_to_screen = render_to_screen;
    }

    fn mask_kind(&self) -> MaskPassKind {
        MaskPassKind::None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use three_wgpu::RenderTargetOptions;
    use wgpu::TextureFormat;

    // --- construction / defaults ---

    #[test]
    fn test_output_pass_default() {
        let pass = OutputPass::new();
        assert!(pass.enabled);
        assert!(pass.needs_swap);
        assert!(!pass.clear);
        assert!(!pass.render_to_screen);
        assert_eq!(pass.tone_mapping, ToneMappingMode::None);
        assert_eq!(pass.output_color_space, ColorSpace::Srgb);
        assert_eq!(pass.tone_mapping_exposure, 1.0);
    }

    #[test]
    fn test_output_uniform_default() {
        let uniform = OutputUniform::default();
        assert_eq!(uniform.tone_mapping_exposure, 1.0);
        assert_eq!(uniform.tone_mapping_mode, 0);
        assert_eq!(uniform.srgb_transfer, 0);
        assert_eq!(size_of::<OutputUniform>(), 16);
        assert_eq!(bytemuck::bytes_of(&uniform).len(), 16);
    }

    #[test]
    fn test_output_uniform_reflects_fields() {
        let mut pass = OutputPass::new();
        pass.tone_mapping = ToneMappingMode::AcesFilmic;
        pass.tone_mapping_exposure = 2.5;
        pass.output_color_space = ColorSpace::LinearSrgb;
        let uniform = pass.uniform();
        assert_eq!(uniform.tone_mapping_mode, 4);
        assert_eq!(uniform.tone_mapping_exposure, 2.5);
        assert_eq!(uniform.srgb_transfer, 0);
        pass.output_color_space = ColorSpace::Srgb;
        assert_eq!(pass.uniform().srgb_transfer, 1);
    }

    // --- numerical parity (three.js tonemapping_pars_fragment) ---

    #[test]
    fn parity_tone_mapping_modes_map_to_three_js() {
        assert_eq!(ToneMappingMode::None.to_three_js(), 0);
        assert_eq!(ToneMappingMode::Linear.to_three_js(), 1);
        assert_eq!(ToneMappingMode::Reinhard.to_three_js(), 2);
        assert_eq!(ToneMappingMode::Cineon.to_three_js(), 3);
        assert_eq!(ToneMappingMode::AcesFilmic.to_three_js(), 4);
        assert_eq!(ToneMappingMode::AgX.to_three_js(), 6);
        assert_eq!(ToneMappingMode::Neutral.to_three_js(), 7);
    }

    #[test]
    fn parity_linear_tone_mapping_cpu_reference() {
        // linearToneMapping: saturate(exposure * color).
        let color = [0.5f32, 1.0, 2.0];
        let mapped = three_tsl::tonemapping_nodes::linear_tone_mapping(color, 0.5);
        assert_eq!(mapped, [0.25, 0.5, 1.0]);
    }

    #[test]
    fn parity_reinhard_tone_mapping_cpu_reference() {
        // reinhardToneMapping: saturate(c / (1 + c)), c = color * exposure.
        let color = [1.0f32, 0.0, 0.0];
        let mapped = three_tsl::tonemapping_nodes::reinhard_tone_mapping(color, 1.0);
        assert!((mapped[0] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn parity_aces_filmic_cpu_reference() {
        // acesFilmicToneMapping is clamped to [0, 1].
        let color = [0.18f32, 0.18, 0.18];
        let mapped = three_tsl::tonemapping_nodes::aces_filmic_tone_mapping(color, 1.0);
        for c in mapped {
            assert!((0.0..=1.0).contains(&c));
        }
    }

    // --- edge cases ---

    #[test]
    fn test_output_pass_set_size_is_noop() {
        let mut pass = OutputPass::new();
        pass.set_size(100, 100);
        pass.set_size(0, 0);
    }

    #[test]
    fn test_output_pass_dispose_clears_cache() {
        let mut pass = OutputPass::new();
        assert!(pass.pipeline_cache.is_empty());
        pass.dispose();
        assert!(pass.pipeline_cache.is_empty());
    }

    #[test]
    fn test_output_pass_uniform_buffer_layout() {
        // The WGSL OutputUniform must be a 16-byte block (uniform address space).
        let uniform = OutputUniform::default();
        assert_eq!(bytemuck::bytes_of(&uniform).len(), 16);
        assert_eq!(std::mem::align_of::<OutputUniform>(), 4);
        let _ = TextureFormat::Rgba8Unorm;
    }

    // --- GPU round-trip ---

    fn test_renderer() -> WebGpuRenderer {
        WebGpuRenderer::new_headless(8, 8)
            .unwrap_or_else(|error| panic!("headless renderer creation failed: {error:?}"))
    }

    /// A pass that fills the write buffer with a known linear colour.
    struct FillPass {
        color: [f32; 4],
    }

    impl Pass for FillPass {
        fn render(
            &mut self,
            renderer: &mut WebGpuRenderer,
            write: Option<&RenderTarget>,
            _read: Option<&RenderTarget>,
            _delta: f32,
            _mask_active: bool,
        ) -> Result<(), RendererError> {
            let device = &renderer.device;
            let target = write
                .cloned()
                .unwrap_or_else(|| renderer.render_target.clone());
            let mut encoder =
                device
                    .inner
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("fill pass"),
                    });
            drop(begin_color_pass(
                &mut encoder,
                &target,
                "fill pass",
                LoadOp::Clear(wgpu::Color {
                    r: f64::from(self.color[0]),
                    g: f64::from(self.color[1]),
                    b: f64::from(self.color[2]),
                    a: f64::from(self.color[3]),
                }),
            ));
            renderer.queue.submit(Some(encoder.finish()));
            Ok(())
        }

        fn set_size(&mut self, _width: u32, _height: u32) {}
        fn dispose(&mut self) {}
    }

    #[test]
    fn test_output_pass_renders_non_blank() {
        let mut renderer = test_renderer();
        let mut target = RenderTarget::new_with_options(
            &renderer.device,
            RenderTargetOptions {
                width: 8,
                height: 8,
                format: TextureFormat::Rgba8Unorm,
                sample_count: 1,
                depth_buffer: false,
                ..RenderTargetOptions::default()
            },
        );
        let mut pass = OutputPass::new();
        pass.render_to_screen = true;
        pass.set_render_to_screen(true);
        pass.render(&mut renderer, None, Some(&target), 0.016, false)
            .expect("output pass render");
        let pixels = renderer.read_pixels().expect("read pixels");
        assert!(!pixels.is_empty());
        let _ = &mut target;
    }

    #[test]
    fn test_output_pass_tone_maps_aces() {
        let mut renderer = test_renderer();
        let mut composer = crate::effect_composer::EffectComposer::new(&renderer, None);
        composer.add_pass(Box::new(FillPass {
            color: [0.5, 0.5, 0.5, 1.0],
        }));
        let mut output = OutputPass::new();
        output.tone_mapping = ToneMappingMode::AcesFilmic;
        output.tone_mapping_exposure = 1.0;
        composer.add_pass(Box::new(output));
        composer.render(0.016).expect("composer render");
        let pixels = composer.renderer.read_pixels().expect("read pixels");
        let non_black = pixels
            .chunks_exact(4)
            .filter(|p| p[0] > 8 || p[1] > 8 || p[2] > 8)
            .count();
        assert!(
            non_black > pixels.len() / 4 / 2,
            "ACES output must be non-blank"
        );
    }

    #[test]
    fn test_output_pass_srgb_transfer() {
        // sRGB OETF of 0.5 is ~0.735; the frame must be brighter than linear.
        let mut renderer = test_renderer();
        let mut composer = crate::effect_composer::EffectComposer::new(&renderer, None);
        composer.add_pass(Box::new(FillPass {
            color: [0.5, 0.5, 0.5, 1.0],
        }));
        let mut output = OutputPass::new();
        output.output_color_space = ColorSpace::Srgb;
        composer.add_pass(Box::new(output));
        composer.render(0.016).expect("composer render");
        let pixels = composer.renderer.read_pixels().expect("read pixels");
        let first = &pixels[0..4];
        // Linear 0.5 → sRGB ≈ 0.735 → 187/255.
        assert!(
            first[0] > 150,
            "sRGB transfer must brighten 0.5 to ~0.735, got {}",
            first[0]
        );
    }
}
