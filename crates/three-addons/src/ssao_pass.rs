//! `SSAOPass` — a Rust port of Three.js r166's
//! [`SSAOPass.js`](https://github.com/mrdoob/three.js/blob/r166/examples/jsm/postprocessing/SSAOPass.js)
//! and [`SSAOShader.js`](https://github.com/mrdoob/three.js/blob/r166/examples/jsm/shaders/SSAOShader.js).
//!
//! # Upstream note
//!
//! `SSAOPass` was **removed from `examples/jsm/postprocessing` in r167** (the
//! WebGL post-processing stack was deprecated in favour of the TSL
//! [`SSAONode`](https://github.com/mrdoob/three.js/blob/r188/examples/jsm/tsl/display/SSAONode.js)).
//! This port targets the last WebGL implementation (r166), which is the
//! canonical SSAO pass. The contract (`CONTRACTS.md` §12) still lists
//! `SSAOPass`, so the r166 source is the reference.
//!
//! # Algorithm
//!
//! 1. **Normal + depth prepass** — the scene is rendered with a view-space
//!    normal shader into a half-float target with a depth attachment. Points
//!    and lines are skipped (upstream `overrideVisibility`).
//! 2. **SSAO** — the kernel is reoriented by a noise-driven tangent frame and
//!    projected to screen space; occluding samples increment the occlusion.
//! 3. **Blur** — a 5×5 box blur of the occlusion.
//! 4. **Output** — one of `Default` (multiplicative AO over the read buffer),
//!    `SSAO`, `Blur`, `Depth` or `Normal`.
//!
//! # Scene ownership (contract issue)
//!
//! The normal + depth prepass needs the scene graph, but [`Scene`] is not
//! `Clone` and [`Pass`] is `'static`, so [`SSAOPass`] **owns** the `Scene`
//! (moved into the constructor). This is the only ownership model that
//! satisfies the frozen `Vec<Box<dyn Pass>>` contract. See the report for the
//! contract-amendment note.

use std::collections::HashMap;

use three_core::{Camera, ObjectKind, Scene};
use three_geometries::{Attribute, BufferGeometry};
use three_math::{Matrix3, Matrix4, Vector3};
use three_wgpu::{RenderTarget, RenderTargetOptions, RendererError, WebGpuRenderer};
use wgpu::{
    BlendComponent, BlendFactor, BlendOperation, BlendState, LoadOp, TextureFormat, TextureView,
};

use crate::effect_composer::{
    MaskPassKind, Pass, FullscreenShader, PipelineKey, begin_color_pass, create_bind_group,
    create_bind_group_layout, create_sampler, create_uniform_buffer, draw_fullscreen,
    get_or_create_pipeline, sample_view, sampler_entry, texture_entry, uniform_entry,
};

/// The default SSAO kernel size (upstream `kernelSize = 32`).
pub const DEFAULT_KERNEL_SIZE: u32 = 32;
/// The maximum kernel size (the uniform array capacity).
pub const MAX_KERNEL_SIZE: usize = 32;
/// The noise texture size (upstream `4 × 4`).
pub const NOISE_SIZE: u32 = 4;
/// The default kernel radius (upstream `kernelRadius = 8`).
pub const DEFAULT_KERNEL_RADIUS: f32 = 8.0;
/// The default minimum distance (upstream `minDistance = 0.005`).
pub const DEFAULT_MIN_DISTANCE: f32 = 0.005;
/// The default maximum distance (upstream `maxDistance = 0.1`).
pub const DEFAULT_MAX_DISTANCE: f32 = 0.1;

/// The SSAO output mode (upstream `SSAOPass.OUTPUT`).
///
/// The numeric discriminants match the JS object: `Default = 0`, `SSAO = 1`,
/// `Blur = 2`, `Depth = 3`, `Normal = 4`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SSAOOutput {
    /// Multiplicative AO over the read buffer (default).
    #[default]
    Default = 0,
    /// Raw SSAO occlusion.
    SSAO = 1,
    /// Blurred SSAO.
    Blur = 2,
    /// Linear depth.
    Depth = 3,
    /// View-space normals.
    Normal = 4,
}

/// SSAO uniform block (672 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SsaoUniform {
    /// Camera near plane.
    pub camera_near: f32,
    /// Camera far plane.
    pub camera_far: f32,
    /// Kernel radius.
    pub kernel_radius: f32,
    /// Minimum distance (avoids neighbour artifacts).
    pub min_distance: f32,
    /// Maximum distance (limits far influence).
    pub max_distance: f32,
    /// Number of active kernel samples.
    pub kernel_size: u32,
    /// Render-target resolution.
    pub resolution: [f32; 2],
    /// Camera projection matrix (column-major).
    pub camera_projection_matrix: [[f32; 4]; 4],
    /// Camera inverse projection matrix (column-major).
    pub camera_inverse_projection_matrix: [[f32; 4]; 4],
    /// Sample kernel (XYZ used, W unused), zero-padded to [`MAX_KERNEL_SIZE`].
    pub kernel: [[f32; 4]; MAX_KERNEL_SIZE],
}

/// Normal-prepass uniform block (192 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct NormalUniform {
    /// View-projection matrix (column-major).
    pub view_proj: [[f32; 4]; 4],
    /// Model matrix (column-major).
    pub model: [[f32; 4]; 4],
    /// Normal matrix (inverse-transpose of model-view), column-major.
    pub normal_matrix: [[f32; 4]; 3],
    /// Padding to a 192-byte block.
    pub _pad: [[f32; 4]; 1],
}

/// Blur uniform block (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SsaoBlurUniform {
    /// Render-target resolution.
    pub resolution: [f32; 2],
    /// Padding.
    pub _pad: [f32; 2],
}

/// Depth uniform block (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DepthUniform {
    /// Camera near plane.
    pub camera_near: f32,
    /// Camera far plane.
    pub camera_far: f32,
    /// Padding.
    pub _pad: [f32; 2],
}

/// Multiplicative blend (JS `CustomBlending` with `DstColorFactor`/`ZeroFactor`).
pub(crate) const MULTIPLY_BLEND: BlendState = BlendState {
    color: BlendComponent {
        src_factor: BlendFactor::Dst,
        dst_factor: BlendFactor::Zero,
        operation: BlendOperation::Add,
    },
    alpha: BlendComponent {
        src_factor: BlendFactor::DstAlpha,
        dst_factor: BlendFactor::Zero,
        operation: BlendOperation::Add,
    },
};

/// Normal-prepass vertex + fragment shader.
const NORMAL_SHADER_WGSL: &str = r"
struct NormalUniform {
    view_proj : mat4x4<f32>,
    model : mat4x4<f32>,
    normal_matrix : mat3x3<f32>,
    _pad : vec4<f32>,
}
@group(0) @binding(0) var<uniform> params : NormalUniform;
struct VertexInput {
    @location(0) position : vec3<f32>,
    @location(1) normal : vec3<f32>,
}
struct VertexOutput {
    @builtin(position) clip_pos : vec4<f32>,
    @location(0) view_normal : vec3<f32>,
}
@vertex
fn vs_main(input : VertexInput) -> VertexOutput {
    let world_pos = params.model * vec4<f32>(input.position, 1.0);
    let view_normal = normalize(params.normal_matrix * input.normal);
    return VertexOutput(params.view_proj * world_pos, view_normal);
}
@fragment
fn fs_main(input : VertexOutput) -> @location(0) vec4<f32> {
    return vec4<f32>(input.view_normal * 0.5 + 0.5, 1.0);
}
";

/// SSAO fragment shader (`SSAOShader`).
const SSAO_FRAGMENT_WGSL: &str = r"
struct SsaoUniform {
    camera_near : f32,
    camera_far : f32,
    kernel_radius : f32,
    min_distance : f32,
    max_distance : f32,
    kernel_size : u32,
    resolution : vec2<f32>,
    camera_projection_matrix : mat4x4<f32>,
    camera_inverse_projection_matrix : mat4x4<f32>,
    kernel : array<vec4<f32>, 32>,
}
@group(0) @binding(0) var tNormal : texture_2d<f32>;
@group(0) @binding(1) var sNormal : sampler;
@group(0) @binding(2) var tDepth : texture_depth_2d;
@group(0) @binding(3) var sDepth : sampler;
@group(0) @binding(4) var tNoise : texture_2d<f32>;
@group(0) @binding(5) var sNoise : sampler;
@group(0) @binding(6) var<uniform> params : SsaoUniform;
fn perspective_depth_to_view_z(inv_clip_z : f32, near : f32, far : f32) -> f32 {
    return (near * far) / ((far - near) * inv_clip_z - far);
}
fn view_z_to_orthographic_depth(view_z : f32, near : f32, far : f32) -> f32 {
    return (view_z + near) / (near - far);
}
fn get_depth(screenPosition : vec2<f32>) -> f32 {
    // A `texture_depth_2d` samples to a scalar `f32` (not a vec4).
    return textureSampleLevel(tDepth, sDepth, screenPosition, 0u);
}
fn get_linear_depth(screenPosition : vec2<f32>) -> f32 {
    let fragCoordZ = textureSampleLevel(tDepth, sDepth, screenPosition, 0u);
    let viewZ = perspective_depth_to_view_z(fragCoordZ, params.camera_near, params.camera_far);
    return view_z_to_orthographic_depth(viewZ, params.camera_near, params.camera_far);
}
fn get_view_z(depth : f32) -> f32 {
    return perspective_depth_to_view_z(depth, params.camera_near, params.camera_far);
}
fn get_view_position(screenPosition : vec2<f32>, depth : f32, viewZ : f32) -> vec3<f32> {
    let clipW = params.camera_projection_matrix[2][3] * viewZ + params.camera_projection_matrix[3][3];
    var clipPosition = vec4<f32>((vec3<f32>(screenPosition, depth) - 0.5) * 2.0, 1.0);
    clipPosition = clipPosition * clipW;
    return (params.camera_inverse_projection_matrix * clipPosition).xyz;
}
fn get_view_normal(screenPosition : vec2<f32>) -> vec3<f32> {
    return normalize(textureSample(tNormal, sNormal, screenPosition).xyz * 2.0 - 1.0);
}
@fragment
fn fs_main(@location(0) uv : vec2<f32>) -> @location(0) vec4<f32> {
    let depth = get_depth(uv);
    if (depth == 1.0) {
        return vec4<f32>(1.0);
    } else {
        let viewZ = get_view_z(depth);
        let viewPosition = get_view_position(uv, depth, viewZ);
        let viewNormal = get_view_normal(uv);
        let noiseScale = vec2<f32>(params.resolution.x / 4.0, params.resolution.y / 4.0);
        let random = vec3<f32>(textureSample(tNoise, sNoise, uv * noiseScale).r);
        let tangent = normalize(random - viewNormal * dot(random, viewNormal));
        let bitangent = cross(viewNormal, tangent);
        let kernelMatrix = mat3x3<f32>(tangent, bitangent, viewNormal);
        var occlusion = 0.0;
        for (var i = 0u; i < params.kernel_size; i++) {
            let sampleVector = kernelMatrix * params.kernel[i].xyz;
            let samplePoint = viewPosition + (sampleVector * params.kernel_radius);
            var samplePointNDC = params.camera_projection_matrix * vec4<f32>(samplePoint, 1.0);
            samplePointNDC = samplePointNDC / samplePointNDC.w;
            let samplePointUv = samplePointNDC.xy * 0.5 + 0.5;
            let realDepth = get_linear_depth(samplePointUv);
            let sampleDepth = view_z_to_orthographic_depth(samplePoint.z, params.camera_near, params.camera_far);
            let delta = sampleDepth - realDepth;
            if (delta > params.min_distance && delta < params.max_distance) {
                occlusion += 1.0;
            }
        }
        occlusion = clamp(occlusion / f32(params.kernel_size), 0.0, 1.0);
        return vec4<f32>(vec3<f32>(1.0 - occlusion), 1.0);
    }
}
";

/// SSAO blur fragment shader (`SSAOBlurShader`).
const BLUR_FRAGMENT_WGSL: &str = r"
struct SsaoBlurUniform {
    resolution : vec2<f32>,
    _pad : vec2<f32>,
}
@group(0) @binding(0) var tDiffuse : texture_2d<f32>;
@group(0) @binding(1) var tSampler : sampler;
@group(0) @binding(2) var<storage, read> params : SsaoBlurUniform;
@fragment
fn fs_main(@location(0) uv : vec2<f32>) -> @location(0) vec4<f32> {
    let texelSize = 1.0 / params.resolution;
    var result = 0.0;
    for (var i = -2; i <= 2; i = i + 1) {
        for (var j = -2; j <= 2; j = j + 1) {
            let offset = vec2<f32>(f32(i), f32(j)) * texelSize;
            result += textureSample(tDiffuse, tSampler, uv + offset).r;
        }
    }
    return vec4<f32>(vec3<f32>(result / 25.0), 1.0);
}
";

/// Depth visualization fragment shader (`SSAODepthShader`).
const DEPTH_FRAGMENT_WGSL: &str = r"
struct DepthUniform {
    camera_near : f32,
    camera_far : f32,
    _pad0 : f32,
    _pad1 : f32,
}
@group(0) @binding(0) var tDepth : texture_depth_2d;
@group(0) @binding(1) var tSampler : sampler;
@group(0) @binding(2) var<storage, read> params : DepthUniform;
fn perspective_depth_to_view_z(inv_clip_z : f32, near : f32, far : f32) -> f32 {
    return (near * far) / ((far - near) * inv_clip_z - far);
}
fn view_z_to_orthographic_depth(view_z : f32, near : f32, far : f32) -> f32 {
    return (view_z + near) / (near - far);
}
@fragment
fn fs_main(@location(0) uv : vec2<f32>) -> @location(0) vec4<f32> {
    let fragCoordZ = textureSampleLevel(tDepth, tSampler, uv, 0u);
    let viewZ = perspective_depth_to_view_z(fragCoordZ, params.camera_near, params.camera_far);
    let depth = view_z_to_orthographic_depth(viewZ, params.camera_near, params.camera_far);
    return vec4<f32>(vec3<f32>(1.0 - depth), 1.0);
}
";

/// Copy fragment shader (`CopyShader`).
const COPY_FRAGMENT_WGSL: &str = r"
struct CopyUniform {
    opacity : f32,
    _pad0 : f32,
    _pad1 : f32,
    _pad2 : f32,
}
@group(0) @binding(0) var tDiffuse : texture_2d<f32>;
@group(0) @binding(1) var tSampler : sampler;
@group(0) @binding(2) var<storage, read> params : CopyUniform;
@fragment
fn fs_main(@location(0) uv : vec2<f32>) -> @location(0) vec4<f32> {
    return params.opacity * textureSample(tDiffuse, tSampler, uv);
}
";

/// A minimal seeded 3D simplex noise (port of `math/SimplexNoise.js`).
///
/// The upstream uses `Math.random()` for the permutation table, so exact
/// parity is impossible; a fixed seed makes the port deterministic.
struct SimplexNoise {
    perm: [u8; 512],
}

impl SimplexNoise {
    /// Creates a simplex noise with a seeded permutation table.
    fn new(seed: u64) -> Self {
        let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let mut p = [0u8; 256];
        for item in &mut p {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *item = ((state >> 33) & 0xff) as u8;
        }
        let mut perm = [0u8; 512];
        for i in 0..512 {
            perm[i] = p[i & 255];
        }
        Self { perm }
    }

    /// 3D simplex noise, returns a value in `[-1, 1]`.
    fn noise3d(&self, xin: f32, yin: f32, zin: f32) -> f32 {
        const GRAD3: [[f32; 3]; 12] = [
            [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0], [1.0, -1.0, 0.0], [-1.0, -1.0, 0.0],
            [1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 0.0, -1.0],
            [0.0, 1.0, 1.0], [0.0, -1.0, 1.0], [0.0, 1.0, -1.0], [0.0, -1.0, -1.0],
        ];
        let f3 = 1.0 / 3.0;
        let s = (xin + yin + zin) * f3;
        let i = (xin + s).floor() as i32;
        let j = (yin + s).floor() as i32;
        let k = (zin + s).floor() as i32;
        let g3 = 1.0 / 6.0;
        let t = (i + j + k) as f32 * g3;
        let x0 = xin - ((i) as f32 - t);
        let y0 = yin - ((j) as f32 - t);
        let z0 = zin - ((k) as f32 - t);
        let (i1, j1, k1, i2, j2, k2);
        if x0 >= y0 {
            if y0 >= z0 {
                (i1, j1, k1, i2, j2, k2) = (1, 0, 0, 1, 1, 0);
            } else if x0 >= z0 {
                (i1, j1, k1, i2, j2, k2) = (1, 0, 0, 1, 0, 1);
            } else {
                (i1, j1, k1, i2, j2, k2) = (0, 0, 1, 1, 0, 1);
            }
        } else if y0 < z0 {
            (i1, j1, k1, i2, j2, k2) = (0, 0, 1, 0, 1, 1);
        } else if x0 < z0 {
            (i1, j1, k1, i2, j2, k2) = (0, 1, 0, 0, 1, 1);
        } else {
            (i1, j1, k1, i2, j2, k2) = (0, 1, 0, 1, 1, 0);
        }
        let x1 = x0 - (i1) as f32 + g3;
        let y1 = y0 - (j1) as f32 + g3;
        let z1 = z0 - (k1) as f32 + g3;
        let x2 = x0 - (i2) as f32 + 2.0 * g3;
        let y2 = y0 - (j2) as f32 + 2.0 * g3;
        let z2 = z0 - (k2) as f32 + 2.0 * g3;
        let x3 = x0 - 1.0 + 3.0 * g3;
        let y3 = y0 - 1.0 + 3.0 * g3;
        let z3 = z0 - 1.0 + 3.0 * g3;
        let ii = i & 255;
        let jj = j & 255;
        let kk = k & 255;
        let gi0 = usize::from(self.perm[(ii) as usize + usize::from(self.perm[(jj) as usize + usize::from(self.perm[(kk) as usize])])]) % 12;
        let gi1 = usize::from(self.perm[(ii) as usize + (i1) as usize + usize::from(self.perm[(jj) as usize + (j1) as usize + usize::from(self.perm[(kk) as usize + (k1) as usize])])]) % 12;
        let gi2 = usize::from(self.perm[(ii) as usize + (i2) as usize + usize::from(self.perm[(jj) as usize + (j2) as usize + usize::from(self.perm[(kk) as usize + (k2) as usize])])]) % 12;
        let gi3 = usize::from(self.perm[(ii) as usize + 1 + usize::from(self.perm[(jj) as usize + 1 + usize::from(self.perm[(kk) as usize + 1])])]) % 12;
        let mut n0 = 0.0;
        let mut n1 = 0.0;
        let mut n2 = 0.0;
        let mut n3 = 0.0;
        let mut t0 = 0.6 - x0 * x0 - y0 * y0 - z0 * z0;
        if t0 > 0.0 {
            t0 *= t0;
            n0 = t0 * t0 * dot3(&GRAD3[gi0], x0, y0, z0);
        }
        let mut t1 = 0.6 - x1 * x1 - y1 * y1 - z1 * z1;
        if t1 > 0.0 {
            t1 *= t1;
            n1 = t1 * t1 * dot3(&GRAD3[gi1], x1, y1, z1);
        }
        let mut t2 = 0.6 - x2 * x2 - y2 * y2 - z2 * z2;
        if t2 > 0.0 {
            t2 *= t2;
            n2 = t2 * t2 * dot3(&GRAD3[gi2], x2, y2, z2);
        }
        let mut t3 = 0.6 - x3 * x3 - y3 * y3 - z3 * z3;
        if t3 > 0.0 {
            t3 *= t3;
            n3 = t3 * t3 * dot3(&GRAD3[gi3], x3, y3, z3);
        }
        32.0 * (n0 + n1 + n2 + n3)
    }
}

/// `dot(grad3, x, y, z)`.
fn dot3(g: &[f32; 3], x: f32, y: f32, z: f32) -> f32 {
    g[0] * x + g[1] * y + g[2] * z
}

/// GPU-side geometry (position + normal + index buffers).
#[derive(Clone)]
struct GpuGeometry {
    position_buffer: wgpu::Buffer,
    normal_buffer: wgpu::Buffer,
    index_buffer: Option<wgpu::Buffer>,
    vertex_count: u32,
    index_count: u32,
}

/// Extracts a `vec3` attribute into a `Vec<[f32; 3]>`.
fn extract_vec3(attribute: Option<&Attribute>, count: u32, default: [f32; 3]) -> Vec<[f32; 3]> {
    match attribute {
        Some(Attribute::V3(a)) => a.array.clone(),
        Some(Attribute::F32(a)) if a.item_size == 3 => a
            .array
            .chunks_exact(3)
            .map(|c| [c[0], c[1], c[2]])
            .collect(),
        Some(other) => (0..count)
            .map(|i| [other.get_x(i), other.get_y(i), other.get_z(i)])
            .collect(),
        None => vec![default; count as usize],
    }
}

/// The SSAO pass (JS `SSAOPass`).
///
/// Owns the `Scene` (see the [module documentation](self)).
pub struct SSAOPass {
    /// The render width.
    pub width: u32,
    /// The render height.
    pub height: u32,
    /// Whether the pass clears its buffer before rendering.
    pub clear: bool,
    /// Overridden to `false` (the pass writes back into the read buffer).
    pub needs_swap: bool,
    /// The scene rendered for the normal + depth prepass.
    pub scene: Scene,
    /// The camera used for the prepass and the SSAO uniforms.
    pub camera: Camera,
    /// Kernel radius.
    pub kernel_radius: f32,
    /// The sample kernel.
    pub kernel: Vec<Vector3>,
    /// Output mode.
    pub output: SSAOOutput,
    /// Minimum distance.
    pub min_distance: f32,
    /// Maximum distance.
    pub max_distance: f32,
    /// Whether the pass is enabled.
    pub enabled: bool,
    /// Whether the pass renders to the screen (set by the composer).
    pub render_to_screen: bool,
    // --- internals ---
    normal_target: Option<RenderTarget>,
    ssao_target: Option<RenderTarget>,
    blur_target: Option<RenderTarget>,
    normal_pipeline: Option<wgpu::RenderPipeline>,
    normal_bind_group_layout: Option<wgpu::BindGroupLayout>,
    ssao_bind_group_layout: Option<wgpu::BindGroupLayout>,
    ssao_shader: Option<FullscreenShader>,
    blur_shader: Option<FullscreenShader>,
    depth_shader: Option<FullscreenShader>,
    copy_shader: Option<FullscreenShader>,
    ao_blend_shader: Option<FullscreenShader>,
    noise_texture: Option<(wgpu::Texture, TextureView, wgpu::Sampler)>,
    geometry_cache: HashMap<three_core::GeometryHandle, GpuGeometry>,
    /// Per-frame object uniform buffers, kept alive until submission.
    frame_buffers: Vec<(wgpu::Buffer, wgpu::BindGroup)>,
    ssao_uniform: SsaoUniform,
    blur_uniform: SsaoBlurUniform,
    depth_uniform: DepthUniform,
    copy_uniform: [f32; 4],
    pipeline_cache: HashMap<PipelineKey, wgpu::RenderPipeline>,
}

impl SSAOPass {
    /// Constructs a new SSAO pass.
    ///
    /// # Arguments
    ///
    /// * `scene` — the scene rendered for the normal + depth prepass (moved in).
    /// * `camera` — the camera (its projection / inverse matrices are used).
    /// * `width` / `height` — initial render-target size.
    /// * `kernel_size` — number of SSAO samples (default 32, max 32).
    #[must_use]
    pub fn new(scene: Scene, camera: Camera, width: u32, height: u32, kernel_size: u32) -> Self {
        let kernel_size = kernel_size.clamp(1, MAX_KERNEL_SIZE as u32);
        let kernel = generate_sample_kernel(kernel_size);
        let mut ssao_uniform = SsaoUniform {
            camera_near: camera.near,
            camera_far: camera.far,
            kernel_radius: DEFAULT_KERNEL_RADIUS,
            min_distance: DEFAULT_MIN_DISTANCE,
            max_distance: DEFAULT_MAX_DISTANCE,
            kernel_size,
            resolution: [(width) as f32, (height) as f32],
            camera_projection_matrix: matrix4_to_cols(&camera.projection_matrix),
            camera_inverse_projection_matrix: matrix4_to_cols(&camera.projection_matrix_inverse),
            kernel: [[0.0; 4]; MAX_KERNEL_SIZE],
        };
        for (i, sample) in kernel.iter().enumerate() {
            ssao_uniform.kernel[i] = [sample.x, sample.y, sample.z, 0.0];
        }
        Self {
            width,
            height,
            clear: true,
            needs_swap: false,
            scene,
            camera,
            kernel_radius: DEFAULT_KERNEL_RADIUS,
            kernel,
            output: SSAOOutput::Default,
            min_distance: DEFAULT_MIN_DISTANCE,
            max_distance: DEFAULT_MAX_DISTANCE,
            enabled: true,
            render_to_screen: false,
            normal_target: None,
            ssao_target: None,
            blur_target: None,
            normal_pipeline: None,
            normal_bind_group_layout: None,
            ssao_bind_group_layout: None,
            ssao_shader: None,
            blur_shader: None,
            depth_shader: None,
            copy_shader: None,
            ao_blend_shader: None,
            noise_texture: None,
            geometry_cache: HashMap::new(),
            frame_buffers: Vec::new(),
            ssao_uniform,
            blur_uniform: SsaoBlurUniform {
                resolution: [(width) as f32, (height) as f32],
                _pad: [0.0; 2],
            },
            depth_uniform: DepthUniform {
                camera_near: camera.near,
                camera_far: camera.far,
                _pad: [0.0; 2],
            },
            copy_uniform: [1.0, 0.0, 0.0, 0.0],
            pipeline_cache: HashMap::new(),
        }
    }

    /// Returns the normal + depth render target, if created.
    #[must_use]
    pub fn normal_target(&self) -> Option<&RenderTarget> {
        self.normal_target.as_ref()
    }

    /// Returns the SSAO render target, if created.
    #[must_use]
    pub fn ssao_target(&self) -> Option<&RenderTarget> {
        self.ssao_target.as_ref()
    }

    /// Returns the blur render target, if created.
    #[must_use]
    pub fn blur_target(&self) -> Option<&RenderTarget> {
        self.blur_target.as_ref()
    }

    /// Creates or resizes the offscreen targets and shader resources.
    fn ensure_resources(&mut self, device: &three_wgpu::Device, width: u32, height: u32) {
        let normal_options = RenderTargetOptions {
            width,
            height,
            format: TextureFormat::Rgba16Float,
            sample_count: 1,
            depth_buffer: true,
            ..RenderTargetOptions::default()
        };
        match &mut self.normal_target {
            Some(target) => target.resize(device, width, height),
            None => self.normal_target = Some(RenderTarget::new_with_options(device, normal_options)),
        }
        let color_options = RenderTargetOptions {
            width,
            height,
            format: TextureFormat::Rgba16Float,
            sample_count: 1,
            depth_buffer: false,
            ..RenderTargetOptions::default()
        };
        match &mut self.ssao_target {
            Some(target) => target.resize(device, width, height),
            None => self.ssao_target = Some(RenderTarget::new_with_options(device, color_options.clone())),
        }
        match &mut self.blur_target {
            Some(target) => target.resize(device, width, height),
            None => self.blur_target = Some(RenderTarget::new_with_options(device, color_options)),
        }
        self.ssao_uniform.resolution = [(width) as f32, (height) as f32];
        self.blur_uniform.resolution = [(width) as f32, (height) as f32];
        if self.normal_pipeline.is_none() {
            self.create_normal_pipeline(device);
        }
        if self.ssao_shader.is_none() {
            self.ssao_shader = Some(FullscreenShader::new(
                device,
                "three-rs ssao",
                SSAO_FRAGMENT_WGSL,
                3,
                &[true, true, true],
                size_of::<SsaoUniform>(),
                None,
            ));
            self.blur_shader = Some(FullscreenShader::new(
                device,
                "three-rs ssao blur",
                BLUR_FRAGMENT_WGSL,
                1,
                &[true],
                size_of::<SsaoBlurUniform>(),
                None,
            ));
            self.depth_shader = Some(FullscreenShader::new(
                device,
                "three-rs ssao depth",
                DEPTH_FRAGMENT_WGSL,
                1,
                &[false],
                size_of::<DepthUniform>(),
                None,
            ));
            self.copy_shader = Some(FullscreenShader::new(
                device,
                "three-rs ssao copy",
                COPY_FRAGMENT_WGSL,
                1,
                &[true],
                size_of::<[f32; 4]>(),
                None,
            ));
            self.ao_blend_shader = Some(FullscreenShader::new(
                device,
                "three-rs ssao ao blend",
                COPY_FRAGMENT_WGSL,
                1,
                &[true],
                size_of::<[f32; 4]>(),
                Some(MULTIPLY_BLEND),
            ));
        }
        if self.noise_texture.is_none() {
            let noise = generate_noise();
            let mut data = Vec::with_capacity((NOISE_SIZE * NOISE_SIZE * 4) as usize);
            for value in noise {
                data.extend_from_slice(&[value, value, value, 1.0]);
            }
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("three-rs ssao noise"),
                size: wgpu::Extent3d {
                    width: NOISE_SIZE,
                    height: NOISE_SIZE,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            let bytes: Vec<u8> = data
                .iter()
                .flat_map(|v| {
                    let scaled = (v.clamp(0.0, 1.0) * 255.0) as u8;
                    [scaled; 4]
                })
                .collect();
            device.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(NOISE_SIZE * 4),
                    rows_per_image: Some(NOISE_SIZE),
                },
                wgpu::Extent3d {
                    width: NOISE_SIZE,
                    height: NOISE_SIZE,
                    depth_or_array_layers: 1,
                },
            );
            let sampler = create_sampler(device, false, "three-rs ssao noise sampler");
            self.noise_texture = Some((texture, view, sampler));
        }
    }

    /// Creates the normal-prepass pipeline.
    fn create_normal_pipeline(&mut self, device: &three_wgpu::Device) {
        let module = device.inner.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("three-rs ssao normal"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(NORMAL_SHADER_WGSL)),
        });
        let bind_group_layout = create_bind_group_layout(
            device,
            "three-rs ssao normal bgl",
            &[uniform_entry(0, wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT)],
        );
        let pipeline_layout = device.inner.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("three-rs ssao normal layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let position_attribute = wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x3,
            offset: 0,
            shader_location: 0,
        };
        let normal_attribute = wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x3,
            offset: 0,
            shader_location: 1,
        };
        let position_buffer = wgpu::VertexBufferLayout {
            array_stride: 12,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[position_attribute],
        };
        let normal_buffer = wgpu::VertexBufferLayout {
            array_stride: 12,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[normal_attribute],
        };
        let depth_format = TextureFormat::Depth24Plus;
        let pipeline = device.inner.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("three-rs ssao normal"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(position_buffer), Some(normal_buffer)],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: TextureFormat::Rgba16Float,
                    blend: None,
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
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: 1,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview_mask: None,
            cache: None,
        });
        self.normal_pipeline = Some(pipeline);
        self.normal_bind_group_layout = Some(bind_group_layout);
    }

    /// Uploads a geometry to the GPU (cached by handle).
    ///
    /// Takes the vertex data by value so the caller can release its borrow of
    /// the scene before the mutable cache access.
    fn ensure_geometry(
        &mut self,
        device: &three_wgpu::Device,
        handle: three_core::GeometryHandle,
        position_data: Vec<[f32; 3]>,
        normal_data: Vec<[f32; 3]>,
        indices: Option<Vec<u32>>,
    ) -> Result<GpuGeometry, RendererError> {
        if let Some(gpu) = self.geometry_cache.get(&handle) {
            return Ok(gpu.clone());
        }
        let vertex_count = position_data.len() as u32;
        let position_bytes: Vec<f32> = position_data.iter().flat_map(|v| v.to_vec()).collect();
        let normal_bytes: Vec<f32> = normal_data.iter().flat_map(|v| v.to_vec()).collect();
        let position_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("three-rs ssao position"),
            size: (position_bytes.len() * 4) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        device
            .queue
            .write_buffer(&position_buffer, 0, bytemuck::cast_slice(&position_bytes));
        let normal_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("three-rs ssao normal"),
            size: (normal_bytes.len() * 4) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        device
            .queue
            .write_buffer(&normal_buffer, 0, bytemuck::cast_slice(&normal_bytes));
        let (index_buffer, index_count) = match indices {
            Some(indices) => {
                let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("three-rs ssao index"),
                    size: (indices.len() * 4) as u64,
                    usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                device
                    .queue
                    .write_buffer(&buffer, 0, bytemuck::cast_slice(&indices));
                (Some(buffer), indices.len() as u32)
            }
            None => (None, 0),
        };
        let gpu = GpuGeometry {
            position_buffer,
            normal_buffer,
            index_buffer,
            vertex_count,
            index_count,
        };
        self.geometry_cache.insert(handle, gpu.clone());
        Ok(gpu)
    }

    /// Renders the normal + depth prepass.
    fn render_normals(
        &mut self,
        device: &three_wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        target: &RenderTarget,
    ) -> Result<(), RendererError> {
        self.scene.update_matrix_world(true);
        let view_proj = {
            let mut matrix = Matrix4::identity();
            matrix.multiply_matrices(&self.camera.projection_matrix, &self.camera.matrix_world_inverse);
            matrix
        };
        // Collect visible meshes (points / lines are skipped).
        let mut meshes = Vec::new();
        let root = self.scene.root();
        self.scene.traverse(root, &mut |object| {
            if object.visible {
                if let ObjectKind::Mesh(handle) = object.kind {
                    meshes.push((object.matrix_world, handle));
                }
            }
        });
        let pipeline = self
            .normal_pipeline
            .clone()
            .expect("normal pipeline initialised");
        let bind_group_layout = self
            .normal_bind_group_layout
            .clone()
            .expect("normal bind-group layout initialised");
        let color_view = target.view.clone();
        let depth_attachment = target.depth_view.as_ref().map(|view| {
            wgpu::RenderPassDepthStencilAttachment {
                view,
                depth_ops: Some(wgpu::Operations {
                    load: LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }
        });
        let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("three-rs ssao normals"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &color_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: depth_attachment,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        // Per-object uniform buffers are created fresh each frame and kept
        // alive until submission.
        let mut frame_buffers = Vec::new();
        for (model, mesh_handle) in meshes {
            // Extract the vertex data into owned vectors first so the scene
            // borrow ends before the mutable geometry-cache access.
            let geometry_handle = {
                let mesh = self
                    .scene
                    .world
                    .mesh(mesh_handle)
                    .ok_or_else(|| RendererError::InvalidState("stale mesh handle".to_string()))?;
                mesh.geometry
            };
            let (position_data, normal_data, indices) = {
                let geometry = self
                    .scene
                    .world
                    .geometry::<BufferGeometry>(geometry_handle)
                    .ok_or_else(|| RendererError::InvalidState("stale geometry handle".to_string()))?;
                let positions = geometry.get_attribute("position").ok_or_else(|| {
                    RendererError::InvalidState("SSAO geometry has no position".to_string())
                })?;
                let count = positions.count();
                let position_data = extract_vec3(Some(positions), count, [0.0; 3]);
                let normal_data =
                    extract_vec3(geometry.get_attribute("normal"), count, [0.0, 1.0, 0.0]);
                let indices = geometry.index().map(|index| index.to_vec());
                (position_data, normal_data, indices)
            };
            let gpu = self.ensure_geometry(
                device,
                geometry_handle,
                position_data,
                normal_data,
                indices,
            )?;
            let mut model_view = Matrix4::identity();
            model_view.multiply_matrices(&self.camera.matrix_world_inverse, &model);
            let mut normal_matrix = Matrix3::identity();
            normal_matrix.set_from_matrix4(&model_view);
            normal_matrix.invert();
            normal_matrix.transpose();
            let e = normal_matrix.elements;
            let uniform = NormalUniform {
                view_proj: matrix4_to_cols(&view_proj),
                model: matrix4_to_cols(&model),
                normal_matrix: [
                    [e[0], e[1], e[2], 0.0],
                    [e[3], e[4], e[5], 0.0],
                    [e[6], e[7], e[8], 0.0],
                ],
                _pad: [[0.0; 4]; 1],
            };
            let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("three-rs ssao object uniform"),
                size: size_of::<NormalUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            device
                .queue
                .write_buffer(&uniform_buffer, 0, bytemuck::bytes_of(&uniform));
            let bind_group = create_bind_group(
                device,
                "three-rs ssao object bg",
                &bind_group_layout,
                &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                }],
            );
            render_pass.set_pipeline(&pipeline);
            render_pass.set_bind_group(0, &bind_group, &[]);
            render_pass.set_vertex_buffer(0, gpu.position_buffer.slice(..));
            render_pass.set_vertex_buffer(1, gpu.normal_buffer.slice(..));
            if let Some(index_buffer) = &gpu.index_buffer {
                render_pass.set_index_buffer(index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                render_pass.draw_indexed(0..gpu.index_count, 0, 0..1);
            } else {
                render_pass.draw(0..gpu.vertex_count, 0..1);
            }
            frame_buffers.push((uniform_buffer, bind_group));
        }
        drop(render_pass);
        // Keep the buffers alive until the encoder is submitted.
        self.frame_buffers = frame_buffers;
        Ok(())
    }

    /// Renders the SSAO pass.
    fn render_ssao(
        &mut self,
        renderer: &mut WebGpuRenderer,
        read: &RenderTarget,
        write: Option<&RenderTarget>,
    ) -> Result<(), RendererError> {
        let device = &renderer.device;
        let width = read.width;
        let height = read.height;
        self.ensure_resources(device, width, height);
        let normal_target = self
            .normal_target
            .as_ref()
            .expect("ssao normal target initialised")
            .clone();
        let ssao_target = self
            .ssao_target
            .as_ref()
            .expect("ssao target initialised")
            .clone();
        let blur_target = self
            .blur_target
            .as_ref()
            .expect("ssao blur target initialised")
            .clone();

        let mut encoder = device
            .inner
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("three-rs ssao"),
            });

        // 1. Normal + depth prepass.
        self.render_normals(device, &mut encoder, &normal_target)?;

        // 2. SSAO.
        let normal_view = sample_view(&normal_target).clone();
        let depth_view = normal_target
            .depth_view
            .clone()
            .expect("ssao normal target has depth");
        let noise_view = self
            .noise_texture
            .as_ref()
            .expect("ssao noise texture initialised")
            .1
            .clone();
        self.ssao_uniform.camera_near = self.camera.near;
        self.ssao_uniform.camera_far = self.camera.far;
        self.ssao_uniform.kernel_radius = self.kernel_radius;
        self.ssao_uniform.min_distance = self.min_distance;
        self.ssao_uniform.max_distance = self.max_distance;
        self.ssao_uniform.camera_projection_matrix = matrix4_to_cols(&self.camera.projection_matrix);
        self.ssao_uniform.camera_inverse_projection_matrix =
            matrix4_to_cols(&self.camera.projection_matrix_inverse);
        for (i, sample) in self.kernel.iter().enumerate() {
            self.ssao_uniform.kernel[i] = [sample.x, sample.y, sample.z, 0.0];
        }
        // The SSAO shader needs a depth-sampled binding, so it is drawn with a
        // dedicated bind group rather than `FullscreenShader`.
        self.draw_ssao(
            device,
            &mut encoder,
            &normal_view,
            &depth_view,
            &noise_view,
            &ssao_target,
        )?;

        // 3. Blur.
        let ssao_view = sample_view(&ssao_target).clone();
        self.blur_shader
            .as_mut()
            .expect("ssao blur shader initialised")
            .render(
                device,
                &mut encoder,
                &[&ssao_view],
                &blur_target,
                bytemuck::bytes_of(&self.blur_uniform),
                LoadOp::Clear(wgpu::Color::BLACK),
                "three-rs ssao blur",
            );

        // 4. Output.
        let blur_view = sample_view(&blur_target).clone();
        let dest = if self.render_to_screen {
            renderer.render_target.clone()
        } else {
            write.cloned().unwrap_or_else(|| renderer.render_target.clone())
        };
        match self.output {
            SSAOOutput::Default => {
                self.ao_blend_shader
                    .as_mut()
                    .expect("ssao ao blend shader initialised")
                    .render(
                        device,
                        &mut encoder,
                        &[&blur_view],
                        &dest,
                        bytemuck::bytes_of(&self.copy_uniform),
                        LoadOp::Load,
                        "three-rs ssao default",
                    );
            }
            SSAOOutput::SSAO => {
                let ssao_view = sample_view(&ssao_target).clone();
                self.copy_shader
                    .as_mut()
                    .expect("ssao copy shader initialised")
                    .render(
                        device,
                        &mut encoder,
                        &[&ssao_view],
                        &dest,
                        bytemuck::bytes_of(&self.copy_uniform),
                        LoadOp::Clear(wgpu::Color::BLACK),
                        "three-rs ssao output",
                    );
            }
            SSAOOutput::Blur => {
                self.copy_shader
                    .as_mut()
                    .expect("ssao copy shader initialised")
                    .render(
                        device,
                        &mut encoder,
                        &[&blur_view],
                        &dest,
                        bytemuck::bytes_of(&self.copy_uniform),
                        LoadOp::Clear(wgpu::Color::BLACK),
                        "three-rs ssao output",
                    );
            }
            SSAOOutput::Depth => {
                let depth_view = normal_target
                    .depth_view
                    .clone()
                    .expect("ssao normal target has depth");
                self.depth_shader
                    .as_mut()
                    .expect("ssao depth shader initialised")
                    .render(
                        device,
                        &mut encoder,
                        &[&depth_view],
                        &dest,
                        bytemuck::bytes_of(&self.depth_uniform),
                        LoadOp::Clear(wgpu::Color::BLACK),
                        "three-rs ssao depth",
                    );
            }
            SSAOOutput::Normal => {
                self.copy_shader
                    .as_mut()
                    .expect("ssao copy shader initialised")
                    .render(
                        device,
                        &mut encoder,
                        &[&normal_view],
                        &dest,
                        bytemuck::bytes_of(&self.copy_uniform),
                        LoadOp::Clear(wgpu::Color::BLACK),
                        "three-rs ssao output",
                    );
            }
        }

        renderer.queue.submit(Some(encoder.finish()));
        self.frame_buffers.clear();
        Ok(())
    }

    /// Draws the SSAO fullscreen quad with the depth-sampled bind group.
    fn draw_ssao(
        &mut self,
        device: &three_wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        normal_view: &TextureView,
        depth_view: &TextureView,
        noise_view: &TextureView,
        dest: &RenderTarget,
    ) -> Result<(), RendererError> {
        // The SSAO shader needs a depth-sampled binding, so it uses a
        // dedicated bind-group layout (cached) rather than `FullscreenShader`'s.
        if self.ssao_bind_group_layout.is_none() {
            self.ssao_bind_group_layout = Some(create_bind_group_layout(
                device,
                "three-rs ssao bgl",
                &[
                    texture_entry(0, wgpu::ShaderStages::FRAGMENT, wgpu::TextureSampleType::Float { filterable: true }, wgpu::TextureViewDimension::D2, false),
                    sampler_entry(1, wgpu::ShaderStages::FRAGMENT, wgpu::SamplerBindingType::Filtering),
                    texture_entry(2, wgpu::ShaderStages::FRAGMENT, wgpu::TextureSampleType::Depth, wgpu::TextureViewDimension::D2, false),
                    sampler_entry(3, wgpu::ShaderStages::FRAGMENT, wgpu::SamplerBindingType::NonFiltering),
                    texture_entry(4, wgpu::ShaderStages::FRAGMENT, wgpu::TextureSampleType::Float { filterable: true }, wgpu::TextureViewDimension::D2, false),
                    sampler_entry(5, wgpu::ShaderStages::FRAGMENT, wgpu::SamplerBindingType::Filtering),
                    uniform_entry(6, wgpu::ShaderStages::FRAGMENT),
                ],
            ));
        }
        let bind_group_layout = self
            .ssao_bind_group_layout
            .clone()
            .expect("ssao bind-group layout initialised");
        let shader = self
            .ssao_shader
            .as_mut()
            .expect("ssao shader initialised");
        let normal_sampler = create_sampler(device, true, "three-rs ssao normal sampler");
        let depth_sampler = create_sampler(device, false, "three-rs ssao depth sampler");
        let noise_sampler = create_sampler(device, true, "three-rs ssao noise sampler");
        let uniform_buffer = create_uniform_buffer(device, &self.ssao_uniform, "three-rs ssao uniform");
        let bind_group = create_bind_group(
            device,
            "three-rs ssao bg",
            &bind_group_layout,
            &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(normal_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&normal_sampler) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(depth_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&depth_sampler) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(noise_view) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&noise_sampler) },
                wgpu::BindGroupEntry { binding: 6, resource: uniform_buffer.as_entire_binding() },
            ],
        );
        let pipeline = get_or_create_pipeline(
            device,
            &mut shader.pipeline_cache,
            "three-rs ssao",
            SSAO_FRAGMENT_WGSL,
            &bind_group_layout,
            dest.format,
            dest.sample_count,
            None,
        );
        let mut render_pass = begin_color_pass(
            encoder,
            dest,
            "three-rs ssao",
            LoadOp::Clear(wgpu::Color::BLACK),
        );
        draw_fullscreen(&mut render_pass, &pipeline, &bind_group, &shader.triangle);
        Ok(())
    }
}

/// Converts a `Matrix4` (column-major `[f32; 16]`) to WGSL `[[f32; 4]; 4]`.
fn matrix4_to_cols(matrix: &Matrix4) -> [[f32; 4]; 4] {
    let e = &matrix.elements;
    [
        [e[0], e[1], e[2], e[3]],
        [e[4], e[5], e[6], e[7]],
        [e[8], e[9], e[10], e[11]],
        [e[12], e[13], e[14], e[15]],
    ]
}

/// Generates the SSAO sample kernel (upstream `generateSampleKernel`).
fn generate_sample_kernel(kernel_size: u32) -> Vec<Vector3> {
    let mut kernel = Vec::with_capacity(kernel_size as usize);
    let mut state = 0x1234_5678_9abc_def0u64;
    for i in 0..kernel_size {
        let x = next_random(&mut state) * 2.0 - 1.0;
        let y = next_random(&mut state) * 2.0 - 1.0;
        let z = next_random(&mut state);
        let scale = i as f32 / kernel_size as f32;
        let scale = 0.1 + (1.0 - 0.1) * (scale * scale);
        // normalize() and multiply_scalar() take self by value (JS parity).
        let sample = Vector3::new(x, y, z).normalize().multiply_scalar(scale);
        kernel.push(sample);
    }
    kernel
}

/// A deterministic uniform random in `[0, 1)`.
fn next_random(state: &mut u64) -> f32 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*state >> 33) as f32) / ((1u64 << 31) as f32)
}

/// Generates the 4×4 noise texture (upstream `generateRandomKernelRotations`).
fn generate_noise() -> Vec<f32> {
    let simplex = SimplexNoise::new(0x5eed_1234_abcd_5678);
    let mut state = 0xdead_beef_1234_5678u64;
    let mut data = Vec::with_capacity((NOISE_SIZE * NOISE_SIZE) as usize);
    for _ in 0..(NOISE_SIZE * NOISE_SIZE) {
        let x = next_random(&mut state) * 2.0 - 1.0;
        let y = next_random(&mut state) * 2.0 - 1.0;
        data.push(simplex.noise3d(x, y, 0.0));
    }
    data
}

impl Default for SSAOPass {
    /// Returns an SSAO pass with an empty scene, default camera, `512 × 512`
    /// and a 32-sample kernel.
    fn default() -> Self {
        Self::new(Scene::new(), Camera::new(), 512, 512, DEFAULT_KERNEL_SIZE)
    }
}

impl Pass for SSAOPass {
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
        self.render_ssao(renderer, read, write)
    }

    fn set_size(&mut self, width: u32, height: u32) {
        self.width = width;
        self.height = height;
        self.ssao_uniform.resolution = [(width) as f32, (height) as f32];
        self.blur_uniform.resolution = [(width) as f32, (height) as f32];
    }

    fn dispose(&mut self) {
        if let Some(target) = &mut self.normal_target {
            target.dispose();
        }
        if let Some(target) = &mut self.ssao_target {
            target.dispose();
        }
        if let Some(target) = &mut self.blur_target {
            target.dispose();
        }
        self.geometry_cache.clear();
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
    fn test_ssao_default() {
        let pass = SSAOPass::default();
        assert_eq!(pass.width, 512);
        assert_eq!(pass.height, 512);
        assert!(pass.clear);
        assert!(!pass.needs_swap);
        assert_eq!(pass.kernel.len(), DEFAULT_KERNEL_SIZE as usize);
        assert_eq!(pass.kernel_radius, DEFAULT_KERNEL_RADIUS);
        assert_eq!(pass.min_distance, DEFAULT_MIN_DISTANCE);
        assert_eq!(pass.max_distance, DEFAULT_MAX_DISTANCE);
        assert_eq!(pass.output, SSAOOutput::Default);
        assert!(pass.enabled);
    }

    #[test]
    fn test_ssao_explicit() {
        let scene = Scene::new();
        let camera = Camera::new();
        let pass = SSAOPass::new(scene, camera, 256, 128, 16);
        assert_eq!(pass.width, 256);
        assert_eq!(pass.height, 128);
        assert_eq!(pass.kernel.len(), 16);
        assert_eq!(pass.ssao_uniform.kernel_size, 16);
    }

    // --- numerical parity (JS SSAOPass) ---

    #[test]
    fn parity_ssao_output_discriminants() {
        assert_eq!(SSAOOutput::Default as i32, 0);
        assert_eq!(SSAOOutput::SSAO as i32, 1);
        assert_eq!(SSAOOutput::Blur as i32, 2);
        assert_eq!(SSAOOutput::Depth as i32, 3);
        assert_eq!(SSAOOutput::Normal as i32, 4);
    }

    #[test]
    fn parity_sample_kernel_scaling() {
        // generateSampleKernel: sample = normalize(rand*2-1, rand*2-1, rand),
        // then scale = lerp(0.1, 1, (i/kernelSize)^2).
        let kernel = generate_sample_kernel(32);
        assert_eq!(kernel.len(), 32);
        for (i, sample) in kernel.iter().enumerate() {
            let length = sample.length();
            let expected_scale = 0.1 + 0.9 * ((i as u32) as f32 / 32.0).powi(2);
            assert!((length - expected_scale).abs() < 1e-4, "sample {i} length {length}");
        }
    }

    #[test]
    fn parity_noise_texture_size() {
        let noise = generate_noise();
        assert_eq!(noise.len(), (NOISE_SIZE * NOISE_SIZE) as usize);
        for value in &noise {
            assert!(value.is_finite());
            assert!((*value >= -1.0) && (*value <= 1.0));
        }
    }

    #[test]
    fn parity_simplex_noise_deterministic() {
        let a = SimplexNoise::new(42);
        let b = SimplexNoise::new(42);
        assert_eq!(a.noise3d(0.5, 0.25, 0.125), b.noise3d(0.5, 0.25, 0.125));
        let c = SimplexNoise::new(43);
        assert_ne!(a.noise3d(0.5, 0.25, 0.125), c.noise3d(0.5, 0.25, 0.125));
    }

    #[test]
    fn parity_simplex_noise_range() {
        let simplex = SimplexNoise::new(7);
        for i in 0..100 {
            let x = (i) as f32 * 0.37;
            let value = simplex.noise3d(x, x * 0.5, x * 0.25);
            assert!((-1.0..=1.0).contains(&value), "value {value}");
        }
    }

    #[test]
    fn parity_uniform_sizes() {
        assert_eq!(size_of::<SsaoUniform>(), 672);
        assert_eq!(size_of::<NormalUniform>(), 192);
        assert_eq!(size_of::<SsaoBlurUniform>(), 16);
        assert_eq!(size_of::<DepthUniform>(), 16);
        assert_eq!(bytemuck::bytes_of(&SsaoUniform::default()).len(), 672);
    }

    impl Default for SsaoUniform {
        fn default() -> Self {
            Self {
                camera_near: 0.0,
                camera_far: 0.0,
                kernel_radius: 0.0,
                min_distance: 0.0,
                max_distance: 0.0,
                kernel_size: 0,
                resolution: [0.0; 2],
                camera_projection_matrix: [[0.0; 4]; 4],
                camera_inverse_projection_matrix: [[0.0; 4]; 4],
                kernel: [[0.0; 4]; MAX_KERNEL_SIZE],
            }
        }
    }

    impl Default for NormalUniform {
        fn default() -> Self {
            Self {
                view_proj: [[0.0; 4]; 4],
                model: [[0.0; 4]; 4],
                normal_matrix: [[0.0; 4]; 3],
                _pad: [[0.0; 4]; 1],
            }
        }
    }

    impl Default for SsaoBlurUniform {
        fn default() -> Self {
            Self {
                resolution: [0.0; 2],
                _pad: [0.0; 2],
            }
        }
    }

    impl Default for DepthUniform {
        fn default() -> Self {
            Self {
                camera_near: 0.0,
                camera_far: 0.0,
                _pad: [0.0; 2],
            }
        }
    }

    // --- edge cases ---

    #[test]
    fn test_ssao_kernel_size_clamped() {
        let scene = Scene::new();
        let camera = Camera::new();
        let pass = SSAOPass::new(scene, camera, 64, 64, 0);
        assert_eq!(pass.kernel.len(), 1);
        let scene = Scene::new();
        let camera = Camera::new();
        let pass = SSAOPass::new(scene, camera, 64, 64, 1000);
        assert_eq!(pass.kernel.len(), MAX_KERNEL_SIZE);
    }

    #[test]
    fn test_ssao_set_size() {
        let mut pass = SSAOPass::default();
        pass.set_size(128, 64);
        assert_eq!(pass.width, 128);
        assert_eq!(pass.height, 64);
        assert_eq!(pass.ssao_uniform.resolution, [128.0, 64.0]);
        assert_eq!(pass.blur_uniform.resolution, [128.0, 64.0]);
    }

    #[test]
    fn test_ssao_dispose_idempotent() {
        let mut pass = SSAOPass::default();
        pass.dispose();
        pass.dispose();
    }

    #[test]
    fn test_matrix4_to_cols_identity() {
        let identity = Matrix4::identity();
        let cols = matrix4_to_cols(&identity);
        assert_eq!(cols[0], [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(cols[3], [0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn test_extract_vec3_default() {
        let data = extract_vec3(None, 3, [0.0, 1.0, 0.0]);
        assert_eq!(data, vec![[0.0, 1.0, 0.0]; 3]);
    }

    // --- GPU round-trip ---

    fn test_renderer() -> WebGpuRenderer {
        WebGpuRenderer::new_headless(16, 16).unwrap_or_else(|error| {
            panic!("headless renderer creation failed: {error:?}")
        })
    }

    /// A pass that fills the write buffer with a colour.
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
    fn test_ssao_renders_non_blank() {
        let renderer = test_renderer();
        let mut composer = crate::effect_composer::EffectComposer::new(&renderer, None);
        composer.add_pass(Box::new(FillPass {
            color: [0.5, 0.5, 0.5, 1.0],
        }));
        let scene = Scene::new();
        let camera = Camera::new();
        // SSAO is not the last pass: its Default output multiplies the AO
        // over the read buffer, then OutputPass presents it.
        composer.add_pass(Box::new(SSAOPass::new(scene, camera, 16, 16, 32)));
        composer.add_pass(Box::new(crate::output_pass::OutputPass::new()));
        composer.render(0.016).expect("composer render");
        let pixels = composer.renderer.read_pixels().expect("read pixels");
        assert!(!pixels.is_empty());
        let non_black = pixels
            .chunks_exact(4)
            .filter(|p| p[0] > 8 || p[1] > 8 || p[2] > 8)
            .count();
        assert!(
            non_black > pixels.len() / 4 / 2,
            "ssao output must be non-blank"
        );
    }

    #[test]
    fn test_ssao_render_to_screen() {
        let renderer = test_renderer();
        let mut composer = crate::effect_composer::EffectComposer::new(&renderer, None);
        composer.add_pass(Box::new(FillPass {
            color: [0.5, 0.5, 0.5, 1.0],
        }));
        let scene = Scene::new();
        let camera = Camera::new();
        let mut ssao = SSAOPass::new(scene, camera, 16, 16, 32);
        // Copy mode: the raw SSAO texture (white for an empty scene) is
        // presented directly to the screen.
        ssao.output = SSAOOutput::SSAO;
        ssao.render_to_screen = true;
        composer.add_pass(Box::new(ssao));
        composer.render(0.016).expect("composer render");
        let pixels = composer.renderer.read_pixels().expect("read pixels");
        let non_black = pixels
            .chunks_exact(4)
            .filter(|p| p[0] > 8 || p[1] > 8 || p[2] > 8)
            .count();
        assert!(
            non_black > pixels.len() / 4 / 2,
            "ssao-to-screen output must be non-blank"
        );
    }
}
