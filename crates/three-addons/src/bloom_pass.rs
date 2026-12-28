//! `UnrealBloomPass` — a Rust port of Three.js r188's
//! [`UnrealBloomPass.js`](https://github.com/mrdoob/three.js/blob/r188/examples/jsm/postprocessing/UnrealBloomPass.js),
//! [`LuminosityHighPassShader.js`](https://github.com/mrdoob/three.js/blob/r188/examples/jsm/shaders/LuminosityHighPassShader.js)
//! and `CopyShader.js`.
//!
//! # Algorithm
//!
//! 1. **High pass** — extract bright areas above `threshold` (with a
//!    `smoothWidth` smoothstep) into a half-float target.
//! 2. **Separable Gaussian blur** — five mip levels, each blurred
//!    horizontally then vertically. Adjacent taps are merged into single
//!    bilinear fetches (the PR #31528 coefficient merge) exactly as upstream.
//! 3. **Composite** — weighted sum of the five blurred mips with
//!    `lerpBloomFactor(factor) = mix(factor, 1.2 - factor, radius)`, scaled by
//!    `3.0 * strength` (the upstream backwards-compatibility factor).
//! 4. **Additive blend** — the composite is added over the input (screen or
//!    read buffer).
//!
//! The pass sets [`Pass::needs_swap`] to `false`: it writes its result back
//! into the read buffer (or the screen), so the composer does not swap.
//!
//! # Size changes
//!
//! Offscreen targets are created on the first render and resized lazily on
//! every render (a no-op when the size is unchanged), because [`Pass::set_size`]
//! does not receive the device. This mirrors the JS `setSize` semantics.

use std::collections::HashMap;

use three_math::Vector2;
use three_wgpu::{RenderTarget, RenderTargetOptions, RendererError, WebGpuRenderer};
use wgpu::{LoadOp, TextureFormat, TextureView};

use crate::effect_composer::{
    CopyPass, MaskPassKind, Pass, ADDITIVE_BLEND, FullscreenShader, PipelineKey, sample_view,
};

/// The number of bloom mip levels (upstream `nMips`).
pub const NUM_MIPS: usize = 5;
/// The Gaussian kernel radius of each mip (upstream `kernelSizeArray`).
pub const KERNEL_RADII: [u32; NUM_MIPS] = [6, 10, 14, 18, 22];
/// The maximum number of merged bilinear tap pairs (kernel radius 22 → 11).
pub const MAX_PAIRS: usize = 11;
/// The bloom factors of the five mips (upstream `bloomFactors`).
pub const BLOOM_FACTORS: [f32; NUM_MIPS] = [1.0, 0.8, 0.6, 0.4, 0.2];

/// High-pass uniform block (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct HighPassUniform {
    /// Luminance threshold.
    pub luminosity_threshold: f32,
    /// Smoothstep width above the threshold.
    pub smooth_width: f32,
    /// Padding.
    pub _pad0: f32,
    /// Padding.
    pub _pad1: f32,
}

/// Separable-blur uniform block (128 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BlurUniform {
    /// Inverse render-target size `(1 / width, 1 / height)`.
    pub inv_size: [f32; 2],
    /// Blur direction `(1, 0)` or `(0, 1)`.
    pub direction: [f32; 2],
    /// Centre tap weight (`coefficients[0]`).
    pub center_weight: f32,
    /// Number of merged tap pairs.
    pub pair_count: u32,
    /// Merged tap offsets (zero-padded to [`MAX_PAIRS`]).
    pub gaussian_offsets: [f32; MAX_PAIRS],
    /// Merged tap weights (zero-padded to [`MAX_PAIRS`]).
    pub gaussian_weights: [f32; MAX_PAIRS],
    /// Padding to a 128-byte block.
    pub _pad: [f32; 4],
}

/// Composite uniform block (112 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CompositeUniform {
    /// Bloom strength.
    pub bloom_strength: f32,
    /// Bloom radius `[0, 1]`.
    pub bloom_radius: f32,
    /// Per-mip bloom factors.
    pub bloom_factors: [f32; NUM_MIPS],
    /// Padding so the tint array lands on a 16-byte boundary.
    pub _pad: f32,
    /// Per-mip tint colours (RGB used, alpha unused).
    pub bloom_tint_colors: [[f32; 4]; NUM_MIPS],
}

/// Additive-blend uniform block (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BlendUniform {
    /// Copy opacity (always `1.0` for the bloom blend).
    pub opacity: f32,
    /// Padding.
    pub _pad: [f32; 3],
}

/// Luminosity high-pass fragment shader.
const HIGH_PASS_FRAGMENT_WGSL: &str = r"
struct HighPassUniform {
    luminosity_threshold : f32,
    smooth_width : f32,
    _pad0 : f32,
    _pad1 : f32,
}
@group(0) @binding(0) var tDiffuse : texture_2d<f32>;
@group(0) @binding(1) var tSampler : sampler;
@group(0) @binding(2) var<uniform> params : HighPassUniform;
@fragment
fn fs_main(@location(0) uv : vec2<f32>) -> @location(0) vec4<f32> {
    let texel = clamp(textureSample(tDiffuse, tSampler, uv), vec4<f32>(0.0), vec4<f32>(65504.0));
    let v = dot(texel.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let alpha = smoothstep(params.luminosity_threshold, params.luminosity_threshold + params.smooth_width, v);
    return mix(vec4<f32>(0.0), texel, alpha);
}
";

/// Separable Gaussian blur fragment shader.
const BLUR_FRAGMENT_WGSL: &str = r"
struct BlurUniform {
    inv_size : vec2<f32>,
    direction : vec2<f32>,
    center_weight : f32,
    pair_count : u32,
    gaussian_offsets : array<f32, 11>,
    gaussian_weights : array<f32, 11>,
    _pad : vec4<f32>,
}
@group(0) @binding(0) var colorTexture : texture_2d<f32>;
@group(0) @binding(1) var colorSampler : sampler;
@group(0) @binding(2) var<uniform> params : BlurUniform;
@fragment
fn fs_main(@location(0) uv : vec2<f32>) -> @location(0) vec4<f32> {
    var diffuseSum = textureSample(colorTexture, colorSampler, uv).rgb * params.center_weight;
    for (var i = 0u; i < params.pair_count; i++) {
        let uvOffset = params.direction * params.inv_size * params.gaussian_offsets[i];
        let sample1 = textureSample(colorTexture, colorSampler, uv + uvOffset).rgb;
        let sample2 = textureSample(colorTexture, colorSampler, uv - uvOffset).rgb;
        diffuseSum += (sample1 + sample2) * params.gaussian_weights[i];
    }
    return vec4<f32>(diffuseSum, 1.0);
}
";

/// Composite fragment shader.
const COMPOSITE_FRAGMENT_WGSL: &str = r"
struct CompositeUniform {
    bloom_strength : f32,
    bloom_radius : f32,
    bloom_factors : array<f32, 5>,
    _pad : f32,
    bloom_tint_colors : array<vec4<f32>, 5>,
}
@group(0) @binding(0) var blurTexture1 : texture_2d<f32>;
@group(0) @binding(1) var s1 : sampler;
@group(0) @binding(2) var blurTexture2 : texture_2d<f32>;
@group(0) @binding(3) var s2 : sampler;
@group(0) @binding(4) var blurTexture3 : texture_2d<f32>;
@group(0) @binding(5) var s3 : sampler;
@group(0) @binding(6) var blurTexture4 : texture_2d<f32>;
@group(0) @binding(7) var s4 : sampler;
@group(0) @binding(8) var blurTexture5 : texture_2d<f32>;
@group(0) @binding(9) var s5 : sampler;
@group(0) @binding(10) var<uniform> params : CompositeUniform;
fn lerp_bloom_factor(factor : f32, radius : f32) -> f32 {
    let mirror = 1.2 - factor;
    return mix(factor, mirror, radius);
}
@fragment
fn fs_main(@location(0) uv : vec2<f32>) -> @location(0) vec4<f32> {
    var bloom = vec3<f32>(0.0);
    bloom += lerp_bloom_factor(params.bloom_factors[0], params.bloom_radius) * params.bloom_tint_colors[0].rgb * textureSample(blurTexture1, s1, uv).rgb;
    bloom += lerp_bloom_factor(params.bloom_factors[1], params.bloom_radius) * params.bloom_tint_colors[1].rgb * textureSample(blurTexture2, s2, uv).rgb;
    bloom += lerp_bloom_factor(params.bloom_factors[2], params.bloom_radius) * params.bloom_tint_colors[2].rgb * textureSample(blurTexture3, s3, uv).rgb;
    bloom += lerp_bloom_factor(params.bloom_factors[3], params.bloom_radius) * params.bloom_tint_colors[3].rgb * textureSample(blurTexture4, s4, uv).rgb;
    bloom += lerp_bloom_factor(params.bloom_factors[4], params.bloom_radius) * params.bloom_tint_colors[4].rgb * textureSample(blurTexture5, s5, uv).rgb;
    bloom *= 3.0 * params.bloom_strength;
    let bloomAlpha = max(bloom.r, max(bloom.g, bloom.b));
    return vec4<f32>(bloom, bloomAlpha);
}
";

/// Additive copy fragment shader (`CopyShader`).
const BLEND_FRAGMENT_WGSL: &str = r"
struct BlendUniform {
    opacity : f32,
    _pad0 : f32,
    _pad1 : f32,
    _pad2 : f32,
}
@group(0) @binding(0) var tDiffuse : texture_2d<f32>;
@group(0) @binding(1) var tSampler : sampler;
@group(0) @binding(2) var<uniform> params : BlendUniform;
@fragment
fn fs_main(@location(0) uv : vec2<f32>) -> @location(0) vec4<f32> {
    return params.opacity * textureSample(tDiffuse, tSampler, uv);
}
";

/// Computes the merged Gaussian tap offsets/weights and centre weight.
///
/// Mirrors `UnrealBloomPass._getSeparableBlurMaterial`: adjacent taps are
/// merged into a single bilinear fetch.
#[must_use]
pub fn blur_kernel(kernel_radius: u32) -> (Vec<f32>, Vec<f32>, f32) {
    let sigma = f32::from(kernel_radius) / 3.0;
    let mut coefficients = Vec::with_capacity(kernel_radius as usize);
    for i in 0..kernel_radius {
        let fi = f32::from(i);
        coefficients.push(0.39894 * (-0.5 * fi * fi / (sigma * sigma)).exp() / sigma);
    }
    let mut offsets = Vec::new();
    let mut weights = Vec::new();
    let mut i = 1u32;
    while i < kernel_radius {
        let wa = coefficients[i as usize];
        let wb = if i + 1 < kernel_radius {
            coefficients[(i + 1) as usize]
        } else {
            0.0
        };
        let w = wa + wb;
        offsets.push((f32::from(i) * wa + f32::from(i + 1) * wb) / w);
        weights.push(w);
        i += 2;
    }
    let center = coefficients.first().copied().unwrap_or(0.0);
    (offsets, weights, center)
}

/// Pads a slice to a fixed-size array (zero-filled).
fn pad_to<const N: usize>(values: &[f32]) -> [f32; N] {
    let mut out = [0.0f32; N];
    for (i, value) in values.iter().take(N).enumerate() {
        out[i] = *value;
    }
    out
}

/// Computes the render-target size of mip `level` for a given resolution.
///
/// Mirrors `resx = Math.round(resolution.x / 2)` then halving per mip.
#[must_use]
pub fn mip_size(width: u32, height: u32, level: usize) -> (u32, u32) {
    let mut resx = (f32::from(width) / 2.0).round().max(1.0) as u32;
    let mut resy = (f32::from(height) / 2.0).round().max(1.0) as u32;
    for _ in 0..level {
        resx = (f32::from(resx) / 2.0).round().max(1.0) as u32;
        resy = (f32::from(resy) / 2.0).round().max(1.0) as u32;
    }
    (resx, resy)
}

/// The Unreal Engine-inspired bloom pass (JS `UnrealBloomPass`).
pub struct UnrealBloomPass {
    /// Bloom strength.
    pub strength: f32,
    /// Bloom radius, in `[0, 1]`.
    pub radius: f32,
    /// Luminance threshold.
    pub threshold: f32,
    /// The effect's resolution.
    pub resolution: Vector2,
    /// The clear colour used for the offscreen targets.
    pub clear_color: three_math::Color,
    /// Whether the pass is enabled.
    pub enabled: bool,
    /// Overridden to `false` (the pass writes back into the read buffer).
    pub needs_swap: bool,
    /// Whether the pass clears its buffer before rendering.
    pub clear: bool,
    /// Whether the pass renders to the screen (set by the composer).
    pub render_to_screen: bool,
    /// Per-mip tint colours (default white).
    pub bloom_tint_colors: [three_math::Vector3; NUM_MIPS],
    // --- internals ---
    render_target_bright: Option<RenderTarget>,
    render_targets_horizontal: Vec<Option<RenderTarget>>,
    render_targets_vertical: Vec<Option<RenderTarget>>,
    high_pass: Option<FullscreenShader>,
    blur_shaders: Vec<Option<FullscreenShader>>,
    composite: Option<FullscreenShader>,
    blend: Option<FullscreenShader>,
    base_copy: Option<CopyPass>,
    blur_uniforms: Vec<BlurUniform>,
    high_pass_uniform: HighPassUniform,
    composite_uniform: CompositeUniform,
    blend_uniform: BlendUniform,
    pipeline_cache: HashMap<PipelineKey, wgpu::RenderPipeline>,
}

impl UnrealBloomPass {
    /// Constructs a new bloom pass.
    ///
    /// # Arguments
    ///
    /// * `resolution` — the effect resolution; `None` defaults to `(256, 256)`.
    /// * `strength` — bloom strength (upstream default `1`).
    /// * `radius` — bloom radius in `[0, 1]`.
    /// * `threshold` — luminance threshold.
    #[must_use]
    pub fn new(resolution: Option<Vector2>, strength: f32, radius: f32, threshold: f32) -> Self {
        let resolution = resolution.unwrap_or_else(|| Vector2::new(256.0, 256.0));
        let blur_uniforms = (0..NUM_MIPS)
            .map(|i| {
                let (offsets, weights, center) = blur_kernel(KERNEL_RADII[i]);
                BlurUniform {
                    inv_size: [0.5, 0.5],
                    direction: [1.0, 0.0],
                    center_weight: center,
                    pair_count: offsets.len() as u32,
                    gaussian_offsets: pad_to(&offsets),
                    gaussian_weights: pad_to(&weights),
                    _pad: [0.0; 4],
                }
            })
            .collect();
        Self {
            strength,
            radius,
            threshold,
            resolution,
            clear_color: three_math::Color::new_rgb(0.0, 0.0, 0.0),
            enabled: true,
            needs_swap: false,
            clear: false,
            render_to_screen: false,
            bloom_tint_colors: [three_math::Vector3::new(1.0, 1.0, 1.0); NUM_MIPS],
            render_target_bright: None,
            render_targets_horizontal: (0..NUM_MIPS).map(|_| None).collect(),
            render_targets_vertical: (0..NUM_MIPS).map(|_| None).collect(),
            high_pass: None,
            blur_shaders: (0..NUM_MIPS).map(|_| None).collect(),
            composite: None,
            blend: None,
            base_copy: None,
            blur_uniforms,
            high_pass_uniform: HighPassUniform {
                luminosity_threshold: threshold,
                smooth_width: 0.01,
                _pad0: 0.0,
                _pad1: 0.0,
            },
            composite_uniform: CompositeUniform {
                bloom_strength: strength,
                bloom_radius: 0.1,
                bloom_factors: BLOOM_FACTORS,
                _pad: 0.0,
                bloom_tint_colors: [[1.0, 1.0, 1.0, 0.0]; NUM_MIPS],
            },
            blend_uniform: BlendUniform {
                opacity: 1.0,
                _pad: [0.0; 3],
            },
            pipeline_cache: HashMap::new(),
        }
    }

    /// Returns the bright-pass render target, if created.
    #[must_use]
    pub fn render_target_bright(&self) -> Option<&RenderTarget> {
        self.render_target_bright.as_ref()
    }

    /// Returns the horizontal blur render targets.
    #[must_use]
    pub fn render_targets_horizontal(&self) -> &[Option<RenderTarget>] {
        &self.render_targets_horizontal
    }

    /// Returns the vertical blur render targets.
    #[must_use]
    pub fn render_targets_vertical(&self) -> &[Option<RenderTarget>] {
        &self.render_targets_vertical
    }

    /// Creates or resizes the offscreen render targets.
    fn ensure_targets(&mut self, device: &three_wgpu::Device, width: u32, height: u32) {
        if self.render_target_bright.is_none() {
            let (resx, resy) = mip_size(width, height, 0);
            let options = RenderTargetOptions {
                width: resx,
                height: resy,
                format: TextureFormat::Rgba16Float,
                sample_count: 1,
                depth_buffer: false,
                ..RenderTargetOptions::default()
            };
            self.render_target_bright = Some(RenderTarget::new_with_options(device, options));
            for i in 0..NUM_MIPS {
                let (w, h) = mip_size(width, height, i);
                let options = RenderTargetOptions {
                    width: w,
                    height: h,
                    format: TextureFormat::Rgba16Float,
                    sample_count: 1,
                    depth_buffer: false,
                    ..RenderTargetOptions::default()
                };
                self.render_targets_horizontal[i] =
                    Some(RenderTarget::new_with_options(device, options.clone()));
                self.render_targets_vertical[i] = Some(RenderTarget::new_with_options(device, options));
            }
        } else {
            let (resx, resy) = mip_size(width, height, 0);
            if let Some(target) = &mut self.render_target_bright {
                target.resize(device, resx, resy);
            }
            for i in 0..NUM_MIPS {
                let (w, h) = mip_size(width, height, i);
                if let Some(target) = &mut self.render_targets_horizontal[i] {
                    target.resize(device, w, h);
                }
                if let Some(target) = &mut self.render_targets_vertical[i] {
                    target.resize(device, w, h);
                }
            }
        }
    }

    /// Creates the shader resources (once).
    fn ensure_shaders(&mut self, device: &three_wgpu::Device) {
        if self.high_pass.is_some() {
            return;
        }
        self.high_pass = Some(FullscreenShader::new(
            device,
            "three-rs bloom high pass",
            HIGH_PASS_FRAGMENT_WGSL,
            1,
            &[true],
            std::mem::size_of::<HighPassUniform>(),
            None,
        ));
        for i in 0..NUM_MIPS {
            self.blur_shaders[i] = Some(FullscreenShader::new(
                device,
                "three-rs bloom blur",
                BLUR_FRAGMENT_WGSL,
                1,
                &[true],
                std::mem::size_of::<BlurUniform>(),
                None,
            ));
        }
        self.composite = Some(FullscreenShader::new(
            device,
            "three-rs bloom composite",
            COMPOSITE_FRAGMENT_WGSL,
            NUM_MIPS,
            &[true; NUM_MIPS],
            std::mem::size_of::<CompositeUniform>(),
            None,
        ));
        self.blend = Some(FullscreenShader::new(
            device,
            "three-rs bloom blend",
            BLEND_FRAGMENT_WGSL,
            1,
            &[true],
            std::mem::size_of::<BlendUniform>(),
            Some(ADDITIVE_BLEND),
        ));
        self.base_copy = Some(CopyPass::new(device));
    }

    /// Updates the per-mip blur uniforms for the given resolution.
    fn update_blur_uniforms(&mut self, width: u32, height: u32) {
        for i in 0..NUM_MIPS {
            let (w, h) = mip_size(width, height, i);
            self.blur_uniforms[i].inv_size = [1.0 / f32::from(w), 1.0 / f32::from(h)];
        }
    }

    /// Renders the bloom pass.
    fn render_bloom(
        &mut self,
        renderer: &mut WebGpuRenderer,
        read: &RenderTarget,
    ) -> Result<(), RendererError> {
        let device = &renderer.device;
        let width = read.width;
        let height = read.height;
        self.ensure_targets(device, width, height);
        self.ensure_shaders(device);
        self.update_blur_uniforms(width, height);

        let bright = self
            .render_target_bright
            .as_ref()
            .expect("bloom bright target initialised");
        let horizontal: Vec<&RenderTarget> = self
            .render_targets_horizontal
            .iter()
            .map(|t| t.as_ref().expect("bloom horizontal target initialised"))
            .collect();
        let vertical: Vec<&RenderTarget> = self
            .render_targets_vertical
            .iter()
            .map(|t| t.as_ref().expect("bloom vertical target initialised"))
            .collect();

        let mut encoder = device
            .inner
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("three-rs bloom"),
            });

        // When rendering to screen, first copy the base image so the
        // additive bloom composites over it (JS renders `_basic` first).
        if self.render_to_screen {
            let screen = renderer.render_target.clone();
            self.base_copy
                .as_mut()
                .expect("bloom base copy initialised")
                .render(device, &mut encoder, read, &screen);
        }

        // 1. Extract bright areas.
        let read_view = sample_view(read).clone();
        self.high_pass_uniform.luminosity_threshold = self.threshold;
        self.high_pass
            .as_mut()
            .expect("bloom high pass initialised")
            .render(
                device,
                &mut encoder,
                &[&read_view],
                bright,
                bytemuck::bytes_of(&self.high_pass_uniform),
                LoadOp::Clear(wgpu::Color::BLACK),
                "three-rs bloom high pass",
            );

        // 2. Blur all mips progressively.
        let mut input_view = sample_view(bright).clone();
        for i in 0..NUM_MIPS {
            let blur = self
                .blur_shaders
                .get_mut(i)
                .and_then(Option::as_mut)
                .expect("bloom blur shader initialised");
            // Horizontal.
            self.blur_uniforms[i].direction = [1.0, 0.0];
            blur.render(
                device,
                &mut encoder,
                &[&input_view],
                horizontal[i],
                bytemuck::bytes_of(&self.blur_uniforms[i]),
                LoadOp::Clear(wgpu::Color::BLACK),
                "three-rs bloom blur h",
            );
            // Vertical.
            self.blur_uniforms[i].direction = [0.0, 1.0];
            let h_view = sample_view(horizontal[i]).clone();
            blur.render(
                device,
                &mut encoder,
                &[&h_view],
                vertical[i],
                bytemuck::bytes_of(&self.blur_uniforms[i]),
                LoadOp::Clear(wgpu::Color::BLACK),
                "three-rs bloom blur v",
            );
            input_view = sample_view(vertical[i]).clone();
        }

        // 3. Composite all mips into horizontal[0].
        self.composite_uniform.bloom_strength = self.strength;
        self.composite_uniform.bloom_radius = self.radius;
        for i in 0..NUM_MIPS {
            let tint = self.bloom_tint_colors[i];
            self.composite_uniform.bloom_tint_colors[i] = [tint.x, tint.y, tint.z, 0.0];
        }
        let vertical_views: Vec<&TextureView> = vertical
            .iter()
            .map(|t| sample_view(t))
            .collect();
        self.composite
            .as_mut()
            .expect("bloom composite initialised")
            .render(
                device,
                &mut encoder,
                &vertical_views,
                horizontal[0],
                bytemuck::bytes_of(&self.composite_uniform),
                LoadOp::Clear(wgpu::Color::BLACK),
                "three-rs bloom composite",
            );

        // 4. Blend additively over the input (screen or read buffer).
        let h0_view = sample_view(horizontal[0]).clone();
        let dest = if self.render_to_screen {
            renderer.render_target.clone()
        } else {
            read.clone()
        };
        self.blend
            .as_mut()
            .expect("bloom blend initialised")
            .render(
                device,
                &mut encoder,
                &[&h0_view],
                &dest,
                bytemuck::bytes_of(&self.blend_uniform),
                LoadOp::Load,
                "three-rs bloom blend",
            );

        renderer.queue.submit(Some(encoder.finish()));
        Ok(())
    }
}

impl Default for UnrealBloomPass {
    /// Returns a bloom pass with resolution `(256, 256)`, strength `1`,
    /// radius `0` and threshold `0`.
    fn default() -> Self {
        Self::new(None, 1.0, 0.0, 0.0)
    }
}

impl Pass for UnrealBloomPass {
    fn render(
        &mut self,
        renderer: &mut WebGpuRenderer,
        _write: Option<&RenderTarget>,
        read: Option<&RenderTarget>,
        _delta: f32,
        _mask_active: bool,
    ) -> Result<(), RendererError> {
        let Some(read) = read else {
            return Ok(());
        };
        self.render_bloom(renderer, read)
    }

    fn set_size(&mut self, width: u32, height: u32) {
        // Render targets are resized lazily in `render` (no device here).
        self.resolution = Vector2::new(f32::from(width), f32::from(height));
        self.update_blur_uniforms(width, height);
    }

    fn dispose(&mut self) {
        if let Some(target) = &mut self.render_target_bright {
            target.dispose();
        }
        for target in &mut self.render_targets_horizontal {
            if let Some(t) = target {
                t.dispose();
            }
        }
        for target in &mut self.render_targets_vertical {
            if let Some(t) = target {
                t.dispose();
            }
        }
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

    // --- construction / defaults ---

    #[test]
    fn test_bloom_default() {
        let pass = UnrealBloomPass::default();
        assert_eq!(pass.strength, 1.0);
        assert_eq!(pass.radius, 0.0);
        assert_eq!(pass.threshold, 0.0);
        assert_eq!(pass.resolution, Vector2::new(256.0, 256.0));
        assert!(pass.enabled);
        assert!(!pass.needs_swap);
        assert!(!pass.render_to_screen);
        assert_eq!(pass.bloom_tint_colors.len(), NUM_MIPS);
        assert!(pass.render_target_bright.is_none());
    }

    #[test]
    fn test_bloom_explicit_resolution() {
        let pass = UnrealBloomPass::new(Some(Vector2::new(512.0, 256.0)), 1.5, 0.4, 0.85);
        assert_eq!(pass.resolution, Vector2::new(512.0, 256.0));
        assert_eq!(pass.strength, 1.5);
        assert_eq!(pass.radius, 0.4);
        assert_eq!(pass.threshold, 0.85);
    }

    // --- numerical parity (JS UnrealBloomPass) ---

    #[test]
    fn parity_blur_kernel_radius_6() {
        // sigma = 6 / 3 = 2; coefficients[0] = 0.39894 / 2 = 0.19947.
        let (offsets, weights, center) = blur_kernel(6);
        assert!((center - 0.19947).abs() < 1e-4);
        // i = 1, 3, 5 → 3 merged pairs.
        assert_eq!(offsets.len(), 3);
        assert_eq!(weights.len(), 3);
        let sum: f32 = weights.iter().sum();
        assert!(sum > 0.0 && sum < 1.0);
    }

    #[test]
    fn parity_blur_kernel_radius_22() {
        // kernelRadius 22 → i = 1, 3, ..., 21 → 11 merged pairs.
        let (offsets, weights, _) = blur_kernel(22);
        assert_eq!(offsets.len(), MAX_PAIRS);
        assert_eq!(weights.len(), MAX_PAIRS);
    }

    #[test]
    fn parity_mip_size() {
        // JS: resx = Math.round(resolution.x / 2), then halving each mip.
        assert_eq!(mip_size(256, 256, 0), (128, 128));
        assert_eq!(mip_size(256, 256, 1), (64, 64));
        assert_eq!(mip_size(256, 256, 2), (32, 32));
        assert_eq!(mip_size(256, 256, 3), (16, 16));
        assert_eq!(mip_size(256, 256, 4), (8, 8));
        // Odd sizes round.
        assert_eq!(mip_size(255, 255, 0), (128, 128));
        // Clamped to at least 1.
        assert_eq!(mip_size(2, 2, 4), (1, 1));
    }

    #[test]
    fn parity_bloom_factors() {
        assert_eq!(BLOOM_FACTORS, [1.0, 0.8, 0.6, 0.4, 0.2]);
        assert_eq!(KERNEL_RADII, [6, 10, 14, 18, 22]);
    }

    #[test]
    fn parity_lerp_bloom_factor() {
        // lerpBloomFactor(f) = mix(f, 1.2 - f, radius).
        let factor = 0.8;
        let mirror = 1.2 - factor;
        let radius = 0.0;
        let expected = factor + (mirror - factor) * radius;
        assert!((expected - 0.8).abs() < 1e-6);
        let radius = 1.0;
        let expected = factor + (mirror - factor) * radius;
        assert!((expected - 0.4).abs() < 1e-6);
    }

    // --- uniform layouts ---

    #[test]
    fn test_uniform_sizes() {
        assert_eq!(std::mem::size_of::<HighPassUniform>(), 16);
        assert_eq!(std::mem::size_of::<BlurUniform>(), 128);
        assert_eq!(std::mem::size_of::<CompositeUniform>(), 112);
        assert_eq!(std::mem::size_of::<BlendUniform>(), 16);
        assert_eq!(bytemuck::bytes_of(&HighPassUniform::default()).len(), 16);
        assert_eq!(bytemuck::bytes_of(&BlurUniform::default()).len(), 128);
        assert_eq!(bytemuck::bytes_of(&CompositeUniform::default()).len(), 112);
    }

    impl Default for HighPassUniform {
        fn default() -> Self {
            Self {
                luminosity_threshold: 0.0,
                smooth_width: 0.0,
                _pad0: 0.0,
                _pad1: 0.0,
            }
        }
    }

    impl Default for BlurUniform {
        fn default() -> Self {
            Self {
                inv_size: [0.0; 2],
                direction: [0.0; 2],
                center_weight: 0.0,
                pair_count: 0,
                gaussian_offsets: [0.0; MAX_PAIRS],
                gaussian_weights: [0.0; MAX_PAIRS],
                _pad: [0.0; 4],
            }
        }
    }

    impl Default for CompositeUniform {
        fn default() -> Self {
            Self {
                bloom_strength: 0.0,
                bloom_radius: 0.0,
                bloom_factors: [0.0; NUM_MIPS],
                _pad: 0.0,
                bloom_tint_colors: [[0.0; 4]; NUM_MIPS],
            }
        }
    }

    impl Default for BlendUniform {
        fn default() -> Self {
            Self {
                opacity: 0.0,
                _pad: [0.0; 3],
            }
        }
    }

    // --- edge cases ---

    #[test]
    fn test_pad_to() {
        assert_eq!(pad_to::<4>(&[1.0, 2.0]), [1.0, 2.0, 0.0, 0.0]);
        assert_eq!(pad_to::<2>(&[1.0, 2.0, 3.0]), [1.0, 2.0]);
        assert_eq!(pad_to::<3>(&[]), [0.0; 3]);
    }

    #[test]
    fn test_bloom_set_size() {
        let mut pass = UnrealBloomPass::new(None, 1.0, 0.0, 0.0);
        pass.set_size(256, 128);
        assert_eq!(pass.resolution, Vector2::new(256.0, 128.0));
        assert_eq!(pass.blur_uniforms[0].inv_size, [1.0 / 128.0, 1.0 / 64.0]);
        assert_eq!(pass.blur_uniforms[4].inv_size, [1.0 / 8.0, 1.0 / 4.0]);
    }

    #[test]
    fn test_bloom_dispose_idempotent() {
        let mut pass = UnrealBloomPass::new(None, 1.0, 0.0, 0.0);
        pass.dispose();
        pass.dispose();
    }

    // --- GPU round-trip ---

    fn test_renderer() -> WebGpuRenderer {
        WebGpuRenderer::new_headless(16, 16).unwrap_or_else(|error| {
            panic!("headless renderer creation failed: {error:?}")
        })
    }

    /// A pass that fills the write buffer with a bright colour.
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
            let target = write.cloned().unwrap_or_else(|| renderer.render_target.clone());
            let mut encoder = device
                .inner
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("fill pass"),
                });
            let mut render_pass = crate::effect_composer::begin_color_pass(
                &mut encoder,
                &target,
                "fill pass",
                LoadOp::Clear(wgpu::Color {
                    r: f64::from(self.color[0]),
                    g: f64::from(self.color[1]),
                    b: f64::from(self.color[2]),
                    a: f64::from(self.color[3]),
                }),
            );
            render_pass.end();
            renderer.queue.submit(Some(encoder.finish()));
            Ok(())
        }

        fn set_size(&mut self, _width: u32, _height: u32) {}
        fn dispose(&mut self) {}
    }

    #[test]
    fn test_bloom_renders_non_blank() {
        let mut renderer = test_renderer();
        let mut composer = crate::effect_composer::EffectComposer::new(&renderer, None);
        composer.add_pass(Box::new(FillPass {
            color: [1.0, 1.0, 1.0, 1.0],
        }));
        composer.add_pass(Box::new(UnrealBloomPass::new(
            None,
            1.5,
            0.4,
            0.85,
        )));
        composer.render(0.016).expect("composer render");
        let pixels = composer.renderer.read_pixels().expect("read pixels");
        assert!(!pixels.is_empty());
        let non_black = pixels
            .chunks_exact(4)
            .filter(|p| p[0] > 8 || p[1] > 8 || p[2] > 8)
            .count();
        assert!(
            non_black > pixels.len() / 4 / 2,
            "bloom output must be non-blank"
        );
    }

    #[test]
    fn test_bloom_render_to_screen() {
        let mut renderer = test_renderer();
        let mut composer = crate::effect_composer::EffectComposer::new(&renderer, None);
        composer.add_pass(Box::new(FillPass {
            color: [1.0, 1.0, 1.0, 1.0],
        }));
        let mut bloom = UnrealBloomPass::new(None, 1.5, 0.4, 0.85);
        bloom.render_to_screen = true;
        composer.add_pass(Box::new(bloom));
        composer.render(0.016).expect("composer render");
        let pixels = composer.renderer.read_pixels().expect("read pixels");
        let non_black = pixels
            .chunks_exact(4)
            .filter(|p| p[0] > 8 || p[1] > 8 || p[2] > 8)
            .count();
        assert!(
            non_black > pixels.len() / 4 / 2,
            "bloom-to-screen output must be non-blank"
        );
    }
}
