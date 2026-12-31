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
//! ## Instancing and multi-draw-indirect
//!
//! [`RenderList::batch_instanced`] groups contiguous pipeline-compatible
//! items without sorting or copying them. Runs of two or more items are
//! submitted with `RenderPass::multi_draw_(indexed_)indirect`; singleton runs
//! and capability fallbacks use direct draws. Object transforms, material
//! colours, draw groups, draw ranges and instance counts are encoded in GPU
//! storage/indirect buffers, so batching does not collapse draws onto the last
//! object's uniforms.
//!
//! The storage shader indexes `draw_ids[instance_index]` to select a
//! [`DrawObject`] and `instances[instance_index]` to select an
//! [`InstanceData`]. Nonzero indirect `first_instance` offsets therefore map
//! every draw to its own object and instances without requiring the optional
//! `draw_index` builtin. `instanceMatrix` and `instanceColor` geometry
//! attributes provide per-instance transforms/colours; missing attributes use
//! identity/white. The legacy uniform shader repeats direct draws to preserve
//! `instance_count` on adapters without vertex storage.
//!
//! wgpu 31 names the optional native feature
//! `Features::MULTI_DRAW_INDIRECT_COUNT`; [`MULTI_DRAW_INDIRECT`] is the
//! compatibility alias used by this module. The feature is requested when
//! supported but is not required: wgpu emulates multi-draw, and devices
//! without indirect execution or `INDIRECT_FIRST_INSTANCE` automatically use
//! the direct path.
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

use std::{collections::HashMap, fmt, future::Future, mem::size_of};

// `web_time` is a drop-in for `std::time` that also works on `wasm32`, where
// `std::time::Instant::now()` / `SystemTime::now()` panic ("time not
// implemented on this platform").
use web_time::{Instant, SystemTime, UNIX_EPOCH};

#[cfg(test)]
use std::mem::align_of;

use three_core::{
    Camera, GeometryHandle, LightKind, MaterialHandle, MeshHandle, ObjectKind, Scene, TextureHandle,
    World,
};
use three_geometries::{Attribute, BufferGeometry, InstancedBufferGeometry};
use three_materials::{
    DataTexture, LineBasicMaterial, LineDashedMaterial, MeshBasicMaterial, MeshLambertMaterial,
    MeshMatcapMaterial, MeshPhongMaterial, MeshPhysicalMaterial, MeshStandardMaterial,
    MeshToonMaterial, PointsMaterial, ShadowMaterial, SpriteMaterial, Texture, TextureData,
};
use three_math::{
    Color, ColorManagement, ColorSpace, Matrix3, Matrix4, Vector2, Vector3, Vector4,
};
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupLayout, BindGroupLayoutDescriptor, BindGroupLayoutEntry,
    BindingType, Buffer, BufferBindingType, BufferDescriptor, BufferUsages, CurrentSurfaceTexture,
    Extent3d, Face,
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
    request_adapter_async, request_device, request_device_async, supported_features,
};
use crate::headless::Frame;
use crate::msaa::Msaa;
use crate::pipeline_cache::{PipelineCache, VertexBufferLayout, VertexLayout};
use crate::render_list::{RenderItem, RenderList, batch_instanced};
use crate::render_target::{
    RenderTarget, RenderTargetHandle, RenderTargetOptions, hdr_format_for,
};
use crate::shadow_pass::ShadowPass;
use crate::texture::{
    bytes_per_texel, get_mip_levels, is_rgba8_format, sampler_descriptor, texture_format, GpuTexture,
    GpuTextureDescriptor, MipmapGenerator, TextureSize,
};

/// The WGSL shader used by the main render pass.
///
/// A compact metallic-roughness PBR shader (Three.js r188
/// `MeshStandardMaterial` parity): the vertex stage transforms positions by
/// `model` / `view_proj` and passes the world-space normal; the fragment
/// stage evaluates the Cook-Torrance GGX BRDF for a directional key/fill rig
/// plus an ambient (indirect diffuse) term, modulated by the material colour.
/// `MeshBasicMaterial` takes an unlit early-out. The intensities, directions
/// and colours come from the global [`LightUniform`] (binding 3) so the
/// browser demo can adjust them live; the defaults reproduce the historical
/// hard-coded lighting exactly. This is the minimal shader needed to produce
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
    morph_influences : vec4<f32>,
}

struct MaterialUniform {
    color : vec4<f32>,
    emissive : vec4<f32>,
    roughness_metalness : vec2<f32>,
    opacity_alpha_test : vec2<f32>,
    shading : vec4<f32>,
}

struct LightUniform {
    ambient : f32,
    key_intensity : f32,
    fill_intensity : f32,
    _pad : f32,
    key_direction : vec3<f32>,
    fill_direction : vec3<f32>,
    key_color : vec3<f32>,
    fill_color : vec3<f32>,
    ambient_color : vec3<f32>,
}

@group(0) @binding(0) var<uniform> camera : CameraUniform;
@group(0) @binding(1) var<uniform> object : ObjectUniform;
@group(0) @binding(2) var<uniform> material : MaterialUniform;
@group(0) @binding(3) var<uniform> light : LightUniform;

// Base-color texture (material.map) + sampler, and the prefiltered
// equirectangular environment map (material.envMap) + sampler. The main
// shader binds this layout at group 1; the storage shader binds the same
// layout at group 2 (its group 1 holds the storage buffers). The environment
// bindings always exist: materials without an env map bind a shared 1x1 black
// fallback and the IBL block is gated on `shading.y > 0.0`.
@group(1) @binding(0) var base_color : texture_2d<f32>;
@group(1) @binding(1) var base_color_sampler : sampler;
@group(1) @binding(2) var env_map : texture_2d<f32>;
@group(1) @binding(3) var env_sampler : sampler;
// Emissive map (material.emissiveMap). Always present: materials without one
// bind the shared 1x1 white fallback so `emissive * white == emissive`.
@group(1) @binding(4) var emissive_map : texture_2d<f32>;
@group(1) @binding(5) var emissive_sampler : sampler;

struct VertexInput {
    @location(0) position : vec3<f32>,
    @location(1) normal : vec3<f32>,
    @location(2) uv : vec2<f32>,
    // Morph-target deltas (vertex buffer 1, 96-byte stride): four
    // interleaved (position, normal) pairs. Missing targets upload zeros.
    @location(3) morph0_pos : vec3<f32>,
    @location(4) morph0_nrm : vec3<f32>,
    @location(5) morph1_pos : vec3<f32>,
    @location(6) morph1_nrm : vec3<f32>,
    @location(7) morph2_pos : vec3<f32>,
    @location(8) morph2_nrm : vec3<f32>,
    @location(9) morph3_pos : vec3<f32>,
    @location(10) morph3_nrm : vec3<f32>,
}

struct VertexOutput {
    @builtin(position) clip_pos : vec4<f32>,
    @location(0) world_normal : vec3<f32>,
    @location(1) world_pos : vec3<f32>,
    @location(2) uv : vec2<f32>,
}

@vertex
fn vs_main(input : VertexInput) -> VertexOutput {
    var output : VertexOutput;
    // Morph-target blend (three.js morphtarget_vertex.glsl): the uploaded
    // deltas are already relative to the base attribute, so a weighted sum
    // reproduces both `morphTargetsRelative` modes.
    let w0 = object.morph_influences.x;
    let w1 = object.morph_influences.y;
    let w2 = object.morph_influences.z;
    let w3 = object.morph_influences.w;
    let pos = input.position
        + input.morph0_pos * w0 + input.morph1_pos * w1
        + input.morph2_pos * w2 + input.morph3_pos * w3;
    let nrm = input.normal
        + input.morph0_nrm * w0 + input.morph1_nrm * w1
        + input.morph2_nrm * w2 + input.morph3_nrm * w3;
    let world_pos = object.model * vec4<f32>(pos, 1.0);
    output.clip_pos = camera.view_proj * world_pos;
    output.world_normal = normalize((object.normal * vec4<f32>(nrm, 0.0)).xyz);
    output.world_pos = world_pos.xyz;
    output.uv = input.uv;
    return output;
}

// ── Cook-Torrance metallic-roughness BRDF (Three.js r188 parity) ──────────
const RECIPROCAL_PI : f32 = 0.3183098861837907;

fn distribution_ggx(n : vec3<f32>, h : vec3<f32>, roughness : f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let ndh = max(dot(n, h), 0.0);
    let ndh2 = ndh * ndh;
    let denom = ndh2 * (a2 - 1.0) + 1.0;
    return a2 / (3.141592653589793 * denom * denom);
}

fn geometry_schlick_ggx(ndotx : f32, roughness : f32) -> f32 {
    let r = roughness + 1.0;
    let k = r * r / 8.0;
    return ndotx / (ndotx * (1.0 - k) + k);
}

fn geometry_smith(n : vec3<f32>, v : vec3<f32>, l : vec3<f32>, roughness : f32) -> f32 {
    let ndv = max(dot(n, v), 0.0);
    let ndl = max(dot(n, l), 0.0);
    return geometry_schlick_ggx(ndv, roughness) * geometry_schlick_ggx(ndl, roughness);
}

fn fresnel_schlick(cos_theta : f32, f0 : vec3<f32>) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow(vec3<f32>(1.0 - cos_theta), vec3<f32>(5.0));
}

fn direct_pbr(n : vec3<f32>, v : vec3<f32>, l : vec3<f32>, light_color : vec3<f32>, diffuse_color : vec3<f32>, f0 : vec3<f32>, roughness : f32, ndotv : f32) -> vec3<f32> {
    let ndotl = max(dot(n, l), 0.0);
    if (ndotl <= 0.0) { return vec3<f32>(0.0); }
    let h = normalize(l + v);
    let vdh = max(dot(v, h), 0.0);
    let d = distribution_ggx(n, h, roughness);
    let g = geometry_smith(n, v, l, roughness);
    let f = fresnel_schlick(vdh, f0);
    let spec = d * g * f * ndotl / (4.0 * ndotl * ndotv + 0.0001);
    let irradiance = light_color * ndotl;
    return diffuse_color * irradiance * RECIPROCAL_PI + spec * light_color;
}

// ── Image-based lighting (Three.js r188 parity) ───────────────────────────
// The environment map is a prefiltered equirectangular texture: the highest
// mip is the diffuse irradiance (already averaged over the sphere) and the
// mip selected by `roughness` is the specular radiance. `PI` cancels against
// the Lambertian `RECIPROCAL_PI` in the diffuse term, matching
// `getIBLIrradiance` / `getIBLRadiance` in Three.js.
const PI : f32 = 3.141592653589793;

fn equirect_uv(dir : vec3<f32>) -> vec2<f32> {
    let u = atan2(dir.z, dir.x) / (2.0 * PI) + 0.5;
    let v = asin(clamp(dir.y, -1.0, 1.0)) / PI + 0.5;
    return vec2<f32>(u, v);
}

@fragment
fn fs_main(input : VertexOutput) -> @location(0) vec4<f32> {
    let n = normalize(input.world_normal);
    let v = normalize(camera.position.xyz - input.world_pos);
    let tex = textureSample(base_color, base_color_sampler, input.uv);
    // Emissive map: sampled here (uniform control flow) because textureSample
    // may not be called after the non-uniform discard / early-return branches.
    let emissive_tex = textureSample(emissive_map, emissive_sampler, input.uv);
    let alpha = material.color.a * object.color.a * tex.a;
    let alpha_test = material.opacity_alpha_test.y;
    if (alpha_test > 0.0 && alpha < alpha_test) {
        discard;
    }
    let base = material.color.rgb * object.color.rgb * tex.rgb;
    if (material.shading.x > 0.5) {
        return vec4<f32>(base, alpha);
    }
    let metallic = clamp(material.roughness_metalness.y, 0.0, 1.0);
    let roughness = max(material.roughness_metalness.x, 0.0525);
    let diffuse_color = base * (1.0 - metallic);
    let f0 = mix(vec3<f32>(0.04), base, vec3<f32>(metallic));
    let ndotv = max(dot(n, v), 0.0);
    var lit = diffuse_color * (light.ambient_color * light.ambient) * RECIPROCAL_PI;
    lit += direct_pbr(n, v, normalize(light.key_direction), light.key_color * light.key_intensity, diffuse_color, f0, roughness, ndotv);
    lit += direct_pbr(n, v, normalize(light.fill_direction), light.fill_color * light.fill_intensity, diffuse_color, f0, roughness, ndotv);
    if (material.shading.y > 0.0) {
        let max_lod = f32(textureNumLevels(env_map)) - 1.0;
        let irradiance = textureSampleLevel(env_map, env_sampler, equirect_uv(n), max_lod).rgb;
        lit += diffuse_color * irradiance * material.shading.y;
        let r = reflect(-v, n);
        let radiance = textureSampleLevel(env_map, env_sampler, equirect_uv(r), roughness * max_lod).rgb;
        lit += radiance * material.shading.y * fresnel_schlick(ndotv, f0);
    }
    lit += material.emissive.rgb * emissive_tex.rgb;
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
    morph_influences : vec4<f32>,
}

struct MaterialUniform {
    color : vec4<f32>,
    emissive : vec4<f32>,
    roughness_metalness : vec2<f32>,
    opacity_alpha_test : vec2<f32>,
    shading : vec4<f32>,
}

struct LightUniform {
    ambient : f32,
    key_intensity : f32,
    fill_intensity : f32,
    _pad : f32,
    key_direction : vec3<f32>,
    fill_direction : vec3<f32>,
    key_color : vec3<f32>,
    fill_color : vec3<f32>,
    ambient_color : vec3<f32>,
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
@group(0) @binding(3) var<uniform> light : LightUniform;

@group(1) @binding(0) var<storage, read> draw_ids : array<u32>;
@group(1) @binding(1) var<storage, read> draw_objects : array<DrawObject>;
@group(1) @binding(2) var<storage, read> instances : array<InstanceData>;

// Base-color texture (material.map) + sampler, and the prefiltered
// equirectangular environment map (material.envMap) + sampler. The storage
// shader binds this layout at group 2 (group 1 holds the storage buffers
// above); the main shader binds the same layout at group 1. The environment
// bindings always exist: materials without an env map bind a shared 1x1
// black fallback and the IBL block is gated on `shading.y > 0.0`.
@group(2) @binding(0) var base_color : texture_2d<f32>;
@group(2) @binding(1) var base_color_sampler : sampler;
@group(2) @binding(2) var env_map : texture_2d<f32>;
@group(2) @binding(3) var env_sampler : sampler;
// Emissive map (material.emissiveMap). Always present: materials without one
// bind the shared 1x1 white fallback so `emissive * white == emissive`.
@group(2) @binding(4) var emissive_map : texture_2d<f32>;
@group(2) @binding(5) var emissive_sampler : sampler;

struct VertexInput {
    @location(0) position : vec3<f32>,
    @location(1) normal : vec3<f32>,
    @location(2) uv : vec2<f32>,
    // Morph-target deltas (vertex buffer 1, 96-byte stride): four
    // interleaved (position, normal) pairs. Missing targets upload zeros.
    @location(3) morph0_pos : vec3<f32>,
    @location(4) morph0_nrm : vec3<f32>,
    @location(5) morph1_pos : vec3<f32>,
    @location(6) morph1_nrm : vec3<f32>,
    @location(7) morph2_pos : vec3<f32>,
    @location(8) morph2_nrm : vec3<f32>,
    @location(9) morph3_pos : vec3<f32>,
    @location(10) morph3_nrm : vec3<f32>,
}

struct VertexOutput {
    @builtin(position) clip_pos : vec4<f32>,
    @location(0) world_normal : vec3<f32>,
    @location(1) world_pos : vec3<f32>,
    @location(2) base_color : vec4<f32>,
    @location(3) emissive : vec4<f32>,
    @location(4) uv : vec2<f32>,
    @location(5) alpha_test : f32,
    @location(6) roughness_metalness : vec2<f32>,
    @location(7) shading : vec4<f32>,
}

@vertex
fn vs_main(
    input : VertexInput,
    @builtin(instance_index) instance_index : u32,
) -> VertexOutput {
    var output : VertexOutput;
    let draw_object = draw_objects[draw_ids[instance_index]];
    let instance = instances[instance_index];
    // Morph-target blend (three.js morphtarget_vertex.glsl). The storage
    // shader reads the influences from the per-draw record, not the uniform.
    let infl = draw_object.object.morph_influences;
    let pos = input.position
        + input.morph0_pos * infl.x + input.morph1_pos * infl.y
        + input.morph2_pos * infl.z + input.morph3_pos * infl.w;
    let nrm = input.normal
        + input.morph0_nrm * infl.x + input.morph1_nrm * infl.y
        + input.morph2_nrm * infl.z + input.morph3_nrm * infl.w;
    // v0.3.0: right-associate the transform chain. `model * instance * pos`
    // left-associates to a per-vertex mat4xmat4 (112 ops); forcing
    // `model * (instance * pos)` makes it two mat4xvec4 (56 ops) — ~60% less
    // vertex ALU, the dominant cost for large instanced batches.
    let world_pos = draw_object.object.model * (instance.matrix * vec4<f32>(pos, 1.0));
    output.clip_pos = camera.view_proj * world_pos;
    output.world_normal = normalize((draw_object.object.normal * (instance.matrix * vec4<f32>(nrm, 0.0))).xyz);
    output.world_pos = world_pos.xyz;
    output.base_color = draw_object.material.color * draw_object.object.color * instance.color;
    output.emissive = draw_object.material.emissive;
    output.uv = input.uv;
    output.alpha_test = draw_object.material.opacity_alpha_test.y;
    output.roughness_metalness = draw_object.material.roughness_metalness;
    output.shading = draw_object.material.shading;
    return output;
}

// ── Cook-Torrance metallic-roughness BRDF (Three.js r188 parity) ──────────
const RECIPROCAL_PI : f32 = 0.3183098861837907;

fn distribution_ggx(n : vec3<f32>, h : vec3<f32>, roughness : f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let ndh = max(dot(n, h), 0.0);
    let ndh2 = ndh * ndh;
    let denom = ndh2 * (a2 - 1.0) + 1.0;
    return a2 / (3.141592653589793 * denom * denom);
}

fn geometry_schlick_ggx(ndotx : f32, roughness : f32) -> f32 {
    let r = roughness + 1.0;
    let k = r * r / 8.0;
    return ndotx / (ndotx * (1.0 - k) + k);
}

fn geometry_smith(n : vec3<f32>, v : vec3<f32>, l : vec3<f32>, roughness : f32) -> f32 {
    let ndv = max(dot(n, v), 0.0);
    let ndl = max(dot(n, l), 0.0);
    return geometry_schlick_ggx(ndv, roughness) * geometry_schlick_ggx(ndl, roughness);
}

fn fresnel_schlick(cos_theta : f32, f0 : vec3<f32>) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow(vec3<f32>(1.0 - cos_theta), vec3<f32>(5.0));
}

fn direct_pbr(n : vec3<f32>, v : vec3<f32>, l : vec3<f32>, light_color : vec3<f32>, diffuse_color : vec3<f32>, f0 : vec3<f32>, roughness : f32, ndotv : f32) -> vec3<f32> {
    let ndotl = max(dot(n, l), 0.0);
    if (ndotl <= 0.0) { return vec3<f32>(0.0); }
    let h = normalize(l + v);
    let vdh = max(dot(v, h), 0.0);
    let d = distribution_ggx(n, h, roughness);
    let g = geometry_smith(n, v, l, roughness);
    let f = fresnel_schlick(vdh, f0);
    let spec = d * g * f * ndotl / (4.0 * ndotl * ndotv + 0.0001);
    let irradiance = light_color * ndotl;
    return diffuse_color * irradiance * RECIPROCAL_PI + spec * light_color;
}

// ── Image-based lighting (Three.js r188 parity) ───────────────────────────
// See MAIN_SHADER_WGSL: the highest mip is the diffuse irradiance and the
// roughness-selected mip is the specular radiance. `PI` cancels against the
// Lambertian `RECIPROCAL_PI` in the diffuse term.
const PI : f32 = 3.141592653589793;

fn equirect_uv(dir : vec3<f32>) -> vec2<f32> {
    let u = atan2(dir.z, dir.x) / (2.0 * PI) + 0.5;
    let v = asin(clamp(dir.y, -1.0, 1.0)) / PI + 0.5;
    return vec2<f32>(u, v);
}

@fragment
fn fs_main(input : VertexOutput) -> @location(0) vec4<f32> {
    let n = normalize(input.world_normal);
    let v = normalize(camera.position.xyz - input.world_pos);
    let tex = textureSample(base_color, base_color_sampler, input.uv);
    // Emissive map: sampled here (uniform control flow) because textureSample
    // may not be called after the non-uniform discard / early-return branches.
    let emissive_tex = textureSample(emissive_map, emissive_sampler, input.uv);
    let alpha = input.base_color.a * tex.a;
    if (input.alpha_test > 0.0 && alpha < input.alpha_test) {
        discard;
    }
    let base = input.base_color.rgb * tex.rgb;
    if (input.shading.x > 0.5) {
        return vec4<f32>(base, alpha);
    }
    let metallic = clamp(input.roughness_metalness.y, 0.0, 1.0);
    let roughness = max(input.roughness_metalness.x, 0.0525);
    let diffuse_color = base * (1.0 - metallic);
    let f0 = mix(vec3<f32>(0.04), base, vec3<f32>(metallic));
    let ndotv = max(dot(n, v), 0.0);
    var lit = diffuse_color * (light.ambient_color * light.ambient) * RECIPROCAL_PI;
    lit += direct_pbr(n, v, normalize(light.key_direction), light.key_color * light.key_intensity, diffuse_color, f0, roughness, ndotv);
    lit += direct_pbr(n, v, normalize(light.fill_direction), light.fill_color * light.fill_intensity, diffuse_color, f0, roughness, ndotv);
    if (input.shading.y > 0.0) {
        let max_lod = f32(textureNumLevels(env_map)) - 1.0;
        let irradiance = textureSampleLevel(env_map, env_sampler, equirect_uv(n), max_lod).rgb;
        lit += diffuse_color * irradiance * input.shading.y;
        let r = reflect(-v, n);
        let radiance = textureSampleLevel(env_map, env_sampler, equirect_uv(r), roughness * max_lod).rgb;
        lit += radiance * input.shading.y * fresnel_schlick(ndotv, f0);
    }
    lit += input.emissive.rgb * emissive_tex.rgb;
    return vec4<f32>(lit, alpha);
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
/// Bytes per non-indexed indirect argument record (four `u32` fields).
const DRAW_INDIRECT_ARGS_SIZE: usize = size_of::<wgpu::util::DrawIndirectArgs>();
/// Bytes per indexed indirect argument record (five `u32` fields).
const DRAW_INDEXED_INDIRECT_ARGS_SIZE: usize = size_of::<wgpu::util::DrawIndexedIndirectArgs>();
/// Maximum indirect argument record size, used for buffer capacity. Actual
/// non-indexed commands remain tightly packed at `DRAW_INDIRECT_ARGS_SIZE`.
const INDIRECT_ARGS_SIZE: usize = if DRAW_INDIRECT_ARGS_SIZE > DRAW_INDEXED_INDIRECT_ARGS_SIZE {
    DRAW_INDIRECT_ARGS_SIZE
} else {
    DRAW_INDEXED_INDIRECT_ARGS_SIZE
};

/// Number of morph targets uploaded per vertex. WebGPU's `max_vertex_attributes`
/// is 16; the 3 base attributes plus 8 morph attributes (4 targets × position
/// + normal) use 11, leaving headroom for the other pipelines' attributes.
const MORPH_TARGET_SLOTS: usize = 4;
/// Bytes per vertex in the morph-target buffer: [`MORPH_TARGET_SLOTS`] ×
/// (position delta + normal delta), each a `vec3<f32>`.
const MORPH_VERTEX_STRIDE: u64 = 96;
/// First shader location of the morph-target buffer. Locations 0-2 belong to
/// the interleaved position/normal/uv buffer (vertex buffer 0).
const MORPH_FIRST_LOCATION: u32 = 3;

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

/// Global light rig shared by every material.
///
/// CPU mirror of the WGSL `LightUniform` struct bound at
/// `@group(0) @binding(3)` in both [`MAIN_SHADER_WGSL`] and
/// [`STORAGE_SHADER_WGSL`]. Unlike the camera / object / material uniforms it
/// is a plain (non-dynamic-offset) binding: one 96-byte buffer is shared by
/// every draw in the frame. The default values reproduce the historical
/// hard-coded lighting exactly, so existing scenes look identical.
///
/// `key_direction` / `fill_direction` point FROM the surface TOWARD the light
/// (normalized); `key_color` / `fill_color` / `ambient_color` are the
/// per-light colours. [`WebGpuRenderer::sync_light_uniform_from_scene`] fills
/// them from the scene's directional lights.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct LightUniform {
    /// Ambient term (default `0.45`).
    pub ambient: f32,
    /// Key-light intensity (default `0.75`).
    pub key_intensity: f32,
    /// Fill-light intensity (default `0.3`).
    pub fill_intensity: f32,
    /// Padding to the 16-byte WGSL struct alignment.
    pub pad: f32,
    /// Normalized direction from the surface toward the key light.
    pub key_direction: [f32; 3],
    /// Padding for the WGSL `vec3<f32>` alignment.
    pub key_direction_pad: f32,
    /// Normalized direction from the surface toward the fill light.
    pub fill_direction: [f32; 3],
    /// Padding for the WGSL `vec3<f32>` alignment.
    pub fill_direction_pad: f32,
    /// Key-light colour (linear rgb).
    pub key_color: [f32; 3],
    /// Padding for the WGSL `vec3<f32>` alignment.
    pub key_color_pad: f32,
    /// Fill-light colour (linear rgb).
    pub fill_color: [f32; 3],
    /// Padding for the WGSL `vec3<f32>` alignment.
    pub fill_color_pad: f32,
    /// Ambient colour (linear rgb).
    pub ambient_color: [f32; 3],
    /// Padding for the WGSL `vec3<f32>` alignment.
    pub ambient_color_pad: f32,
}

impl Default for LightUniform {
    fn default() -> Self {
        let key_direction = Vector3::new(0.5, 1.0, 0.75).normalize();
        let fill_direction = Vector3::new(-0.7, 0.35, -0.6).normalize();
        Self {
            ambient: 0.45,
            key_intensity: 0.75,
            fill_intensity: 0.3,
            pad: 0.0,
            key_direction: key_direction.to_array(),
            key_direction_pad: 0.0,
            fill_direction: fill_direction.to_array(),
            fill_direction_pad: 0.0,
            key_color: [1.0, 1.0, 1.0],
            key_color_pad: 0.0,
            fill_color: [1.0, 1.0, 1.0],
            fill_color_pad: 0.0,
            ambient_color: [1.0, 1.0, 1.0],
            ambient_color_pad: 0.0,
        }
    }
}

impl LightUniform {
    /// The WGSL struct size in bytes (96).
    pub const SIZE: usize = 96;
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

/// Fingerprint of the CPU geometry data uploaded to a `GeometryGpu`.
///
/// The version fields are bumped by `needs_update()`; the UUID distinguishes
/// handles from different scenes that happen to reuse the same arena slot.
#[derive(Clone, Debug, PartialEq, Eq)]
struct GeometrySignature {
    uuid_hash: u64,
    position_version: u32,
    normal_version: Option<u32>,
    uv_version: Option<u32>,
    index_version: Option<u32>,
    position_count: u32,
    normal_count: Option<u32>,
    uv_count: Option<u32>,
    index_count: Option<u32>,
    /// Fingerprint of the morph-target attributes (target count, versions and
    /// backing allocations) plus `morph_targets_relative`. Zero when the
    /// geometry has no morph targets.
    morph_hash: u64,
}

/// GPU-side geometry buffers (interleaved position + normal + uv).
#[derive(Clone, Debug)]
pub struct GeometryGpu {
    /// The interleaved vertex buffer (position + normal + uv).
    pub vertex_buffer: Buffer,
    /// The optional morph-target buffer (vertex buffer slot 1): four
    /// interleaved `(position delta, normal delta)` pairs per vertex. `None`
    /// when the geometry has no morph targets; draws then bind the renderer's
    /// shared zero-filled buffer.
    pub morph_buffer: Option<Buffer>,
    /// The optional index buffer.
    pub index_buffer: Option<Buffer>,
    /// The index format.
    pub index_format: IndexFormat,
    /// The vertex count.
    pub vertex_count: u32,
    /// The index count.
    pub index_count: u32,
    /// Signature of the CPU data this upload was built from.
    signature: GeometrySignature,
}

/// One queued storage-path draw command (a direct draw or an indirect batch).
#[derive(Clone, Copy, Debug)]
struct DrawPlan {
    /// Geometry whose vertex/index buffers are bound.
    geometry: GeometryHandle,
    /// Base-color map handle captured during staging (`None` = white).
    texture: Option<TextureHandle>,
    /// Environment-map handle captured during staging (`None` = black fallback).
    env_map: Option<TextureHandle>,
    /// Emissive-map handle captured during staging (`None` = white fallback).
    emissive_map: Option<TextureHandle>,
    /// Draw range start (indices or vertices) for a direct draw.
    start: u32,
    /// Draw range count for a direct draw.
    count: u32,
    /// Global first instance index for a direct draw.
    instance_offset: u32,
    /// Instance count for a direct draw.
    instance_count: u32,
    /// Byte offset into the indirect argument buffer for a batch.
    indirect_offset: u64,
    /// Number of draws encoded in an indirect batch.
    indirect_count: u32,
    /// Whether the geometry uses an index buffer.
    indexed: bool,
    /// Whether the command is a multi-draw-indirect batch.
    indirect: bool,
    /// Whether the object transform is mirrored (flip front-face winding).
    mirrored: bool,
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

/// A cached textured bind group: the base-color GPU texture view + sampler and
/// the prefiltered environment-map view + sampler wrapped in one bind group,
/// tagged with the source texture identities so a runtime `set_needs_update`
/// re-upload replaces it.
///
/// The cache key is the composite `(base_color, env_map, emissive_map)` handle
/// triple: one bind group serves all three texture slots, so a material that
/// changes any map gets a fresh group.
struct TextureBinding {
    /// The CPU base-color texture identity (version + UUID), or `None` when
    /// the base color is the shared 1×1 white fallback.
    map_identity: Option<(u32, three_core::Uuid)>,
    /// The CPU environment-map texture identity (version + UUID), or `None`
    /// when the environment is the shared 1×1 black fallback.
    env_identity: Option<(u32, three_core::Uuid)>,
    /// The CPU emissive-map texture identity (version + UUID), or `None` when
    /// the emissive is the shared 1×1 white fallback.
    emissive_identity: Option<(u32, three_core::Uuid)>,
    /// The bind group holding the base-color + env + emissive views/samplers.
    bind_group: BindGroup,
}

/// Cache key for [`TextureBinding`]: `(base_color, env_map, emissive_map)` handles.
type TextureBindingKey = (
    Option<TextureHandle>,
    Option<TextureHandle>,
    Option<TextureHandle>,
);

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
    /// Whether the shadow pass runs (Three.js `renderer.shadowMap.enabled`).
    pub enable_shadows: bool,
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
    /// Legacy (non-storage) main pipeline, used for single-instance items.
    ///
    /// The storage-backed instancing path stages its per-object data *inside*
    /// the render pass, which only works for a single instanced mesh (every
    /// `write_buffer` targets offset 0, so a multi-item frame would collapse to
    /// the last object). Singletons therefore use this legacy pipeline, whose
    /// object/material uniforms are staged in a pre-pass (`stage_uniforms`) and
    /// bound via dynamic offsets — correct for any number of draws.
    legacy_pipeline: Option<RenderPipeline>,
    /// Pipeline layout (bind-group-0 only) shared by the legacy main + HDR
    /// pipelines.
    legacy_pipeline_layout: Option<PipelineLayout>,
    /// Legacy main pipeline for the HDR (floating-point) colour target.
    legacy_hdr_pipeline: Option<RenderPipeline>,
    /// Storage pipeline with flipped front-face winding for mirrored transforms.
    pipeline_mirrored: Option<RenderPipeline>,
    /// Legacy pipeline with flipped front-face winding for mirrored transforms.
    legacy_pipeline_mirrored: Option<RenderPipeline>,
    /// HDR storage pipeline with flipped front-face winding.
    hdr_pipeline_mirrored: Option<RenderPipeline>,
    /// Legacy HDR pipeline with flipped front-face winding.
    legacy_hdr_pipeline_mirrored: Option<RenderPipeline>,
    bind_group_layout: Option<BindGroupLayout>,
    pipeline_layout: Option<PipelineLayout>,
    storage_bind_group_layout: Option<BindGroupLayout>,
    /// Bind group layout for the base-color + environment textures. Shared by
    /// the main pipeline (group 1) and the storage pipeline (group 2).
    texture_bind_group_layout: Option<BindGroupLayout>,
    /// Cached per-`(base_color, env_map)` handle-pair bind groups.
    texture_bind_groups: HashMap<TextureBindingKey, TextureBinding>,
    /// Shared 1×1 white fallback texture (base color when a material has no
    /// `map`).
    white_texture: Option<GpuTexture>,
    /// Shared sampler for the white fallback texture.
    white_sampler: Option<Sampler>,
    /// Shared 1×1 white fallback bind group, bound when a material has no
    /// `map` and no `envMap` so untextured draws multiply by `(1, 1, 1, 1)`
    /// and are byte-identical to the untextured path. Its environment slot is
    /// a 1×1 black texture so the (always-present) env bindings sample zero.
    white_bind_group: Option<BindGroup>,
    /// Shared 1×1 black environment fallback texture (sampled when a material
    /// has no `env_map`; the IBL block is gated on `shading.y > 0.0`).
    black_env_texture: Option<GpuTexture>,
    /// Linear sampler for the black environment fallback.
    env_fallback_sampler: Option<Sampler>,
    /// Lazily-created GPU mipmap generator used to prefilter environment maps.
    /// Owns a cloned `wgpu::Device` handle (see [`MipmapGenerator`]).
    mipmap_generator: Option<MipmapGenerator>,
    camera_buffer: Option<Buffer>,
    dynamic_uniform_buffer: Option<Buffer>,
    dynamic_uniform_slots: usize,
    /// Global light uniform (group 0, binding 3). Uploaded when
    /// [`WebGpuRenderer::set_ambient`] / `set_key_intensity` /
    /// `set_fill_intensity` mark it dirty.
    light_buffer: Option<Buffer>,
    light_uniform: LightUniform,
    light_dirty: bool,
    draw_id_buffer: Option<Buffer>,
    draw_object_buffer: Option<Buffer>,
    instance_data_buffer: Option<Buffer>,
    indirect_buffer: Option<Buffer>,
    bind_group: Option<BindGroup>,
    storage_bind_group: Option<BindGroup>,
    /// 3-slot staging ring for frame readback (`MAP_READ | COPY_DST`). Buffers
    /// are reused across frames (no per-frame `create_buffer`); the ring lets
    /// the GPU pipeline copies while the CPU maps a previously-submitted slot.
    readback_ring: Vec<Buffer>,
    readback_ring_index: usize,
    geometry_cache: HashMap<GeometryHandle, GeometryGpu>,
    /// Zero-filled vertex buffer bound at slot 1 for geometries without morph
    /// targets (the pipeline always declares the morph buffer). Grown on
    /// demand; `morph_zero_vertex_count` is its capacity in vertices.
    morph_zero_buffer: Option<Buffer>,
    morph_zero_vertex_count: u32,
    /// Reusable per-frame storage-path draw plans (one per direct draw/batch).
    plans: Vec<DrawPlan>,
    draw_ids: Vec<u32>,
    draw_objects: Vec<DrawObject>,
    instance_data: Vec<InstanceData>,
    /// Cache key for the device-resident instance stream: `(geometry, count)`.
    /// When unchanged, `prepare_direct_storage` skips the per-frame
    /// re-collection + re-upload of the (static) instance matrix buffer — the
    /// single biggest instancing win for static scenes.
    cached_instance: Option<(GeometryHandle, u32)>,
    /// Cached instance stream for single-item storage frames (keyed by the
    /// geometry UUID/handle, instance count and instance attribute versions).
    cached_instance_key: Option<u64>,
    cached_instance_data: Vec<InstanceData>,
    indirect_data: Vec<u8>,
    /// CPU-side staging ring for the dynamic object/material uniforms. All
    /// per-item uniforms are written here (host memory) and uploaded with a
    /// SINGLE `queue.write_buffer` per frame — this is the zero-allocation
    /// uniform ring that replaces the v0.2.0 per-draw `write_buffer` calls.
    uniform_ring: Vec<u8>,
    uniform_ring_slots: usize,
    multidraw_capabilities: MultidrawCapabilities,
    storage_pipeline: bool,
    frame_batches: u32,
    frame_indirect_draws: u32,
    frame_instances: u32,
    colour_format: TextureFormat,
    sort_objects: bool,
    disposed: bool,
    /// When `true`, `render()` emits a per-phase millisecond breakdown to
    /// stderr (render-list build, uniform staging, shadow pass, main pass,
    /// submit). Used by the benchmark profiler.
    profile_render: bool,
    /// Number of draw calls recorded in the current frame (profiling only).
    draw_call_count: u32,
    /// Per-phase millisecond breakdown of the last rendered frame
    /// (build, stage, shadow, pass_encode, finish, submit, total), for the
    /// JS-exposed profiler. Zero when profiling is off.
    last_profile_ms: [f64; 7],
    /// Number of wgpu render-pass calls issued in the last frame (profiling
    /// only): set_pipeline + set_bind_group + set_vertex_buffer +
    /// set_index_buffer + draw*.
    draw_path_calls: u32,
    // --- HDR output (tone mapping) state ---
    hdr_target: Option<RenderTarget>,
    hdr_pipeline: Option<RenderPipeline>,
    hdr_pipeline_key: Option<(TextureFormat, TextureFormat, u32)>,
    post_pipeline: Option<RenderPipeline>,
    post_pipeline_layout: Option<PipelineLayout>,
    post_bind_group_layout: Option<BindGroupLayout>,
    post_bind_group: Option<BindGroup>,
    post_uniform_buffer: Option<Buffer>,
    post_sampler: Option<Sampler>,
    post_key: Option<(TextureFormat, u32)>,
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
    let (inner, queue, features) = match request_device(&adapter, features, limits.clone()) {
        Ok((inner, queue)) => (inner, queue, features),
        Err(error) => {
            // Optional native features must never make an otherwise usable
            // adapter unavailable. Retry with the plain WebGPU feature set and
            // preserve the original error if that also fails.
            let fallback_features = supported_features(&adapter)
                & !(wgpu::Features::INDIRECT_FIRST_INSTANCE | MULTI_DRAW_INDIRECT);
            if fallback_features == features {
                return Err(error.into());
            }
            match request_device(&adapter, fallback_features, limits.clone()) {
                Ok((inner, queue)) => (inner, queue, fallback_features),
                Err(_) => return Err(error.into()),
            }
        }
    };
    let info = adapter.get_info();
    Ok(Device::from_parts(
        inner, adapter, instance, queue, features, limits, info,
    ))
}

/// Async variant of [`create_renderer_device`].
///
/// Identical feature selection, but `.await`s the adapter/device requests so it
/// is safe to call from a browser main thread (no `pollster::block_on`).
async fn create_renderer_device_async(
    config: &RendererConfig,
) -> Result<Device, RendererError> {
    let instance = create_instance(config.backends);
    let adapter = request_adapter_async(&instance, config.backends, config.power_preference).await?;
    let mut features = supported_features(&adapter);
    if config.enable_multidraw {
        let optional = wgpu::Features::INDIRECT_FIRST_INSTANCE | MULTI_DRAW_INDIRECT;
        features |= adapter.features() & optional;
    }
    let limits = default_limits();
    let (inner, queue, features) = match request_device_async(&adapter, features, limits.clone()).await {
        Ok((inner, queue)) => (inner, queue, features),
        Err(error) => {
            let fallback_features = supported_features(&adapter)
                & !(wgpu::Features::INDIRECT_FIRST_INSTANCE | MULTI_DRAW_INDIRECT);
            if fallback_features == features {
                return Err(error.into());
            }
            match request_device_async(&adapter, fallback_features, limits.clone()).await {
                Ok((inner, queue)) => (inner, queue, fallback_features),
                Err(_) => return Err(error.into()),
            }
        }
    };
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

/// Vertex layout of the morph-target buffer (vertex buffer slot 1).
///
/// One `vec3<f32>` position delta followed by one `vec3<f32>` normal delta per
/// target slot, interleaved per vertex with a 96-byte stride. Geometries
/// without morph targets bind a zero-filled buffer of the same shape, so the
/// pipeline always declares the buffer.
fn morph_vertex_buffer_layout() -> VertexBufferLayout {
    let mut layout = VertexBufferLayout::new(MORPH_VERTEX_STRIDE, VertexStepMode::Vertex);
    for target in 0..MORPH_TARGET_SLOTS {
        let offset = (target * 24) as u64;
        let location = MORPH_FIRST_LOCATION + (target * 2) as u32;
        layout.push_attribute(VertexAttribute {
            format: VertexFormat::Float32x3,
            offset,
            shader_location: location,
        });
        layout.push_attribute(VertexAttribute {
            format: VertexFormat::Float32x3,
            offset: offset + 12,
            shader_location: location + 1,
        });
    }
    layout
}

impl WebGpuRenderer {
    /// Creates a new renderer from a configuration.
    ///
    /// Async on every target: the adapter/device requests are `.await`ed, so
    /// this is safe to call from a browser main thread. On native it is
    /// equivalent to [`WebGpuRenderer::new_headless`] but with a configurable
    /// [`RendererConfig`].
    pub async fn new(config: RendererConfig) -> Result<Self, RendererError> {
        let device = create_renderer_device_async(&config).await?;
        Self::from_device(device, config, None)
    }

    /// Creates a renderer that presents to an existing `surface` (e.g. a
    /// browser `<canvas>`).
    ///
    /// The adapter is requested with `compatible_surface: Some(&surface)` so the
    /// browser returns a swapchain-capable adapter. Async (browser-safe).
    pub async fn from_surface(
        instance: &wgpu::Instance,
        surface: Surface,
        config: RendererConfig,
    ) -> Result<Self, RendererError> {
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: config.power_preference,
                force_fallback_adapter: false,
                compatible_surface: Some(&surface),
                apply_limit_buckets: false,
            })
            .await
            .map_err(|error| {
                RendererError::NotSupported(format!(
                    "no WebGPU adapter compatible with the canvas surface: {error}"
                ))
            })?;
        let mut features = supported_features(&adapter);
        if config.enable_multidraw {
            let optional = wgpu::Features::INDIRECT_FIRST_INSTANCE | MULTI_DRAW_INDIRECT;
            features |= adapter.features() & optional;
        }
        let limits = default_limits();
        let (inner, queue) = request_device_async(&adapter, features, limits.clone())
            .await
            .map_err(RendererError::from)?;
        let info = adapter.get_info();
        let device = Device::from_parts(
            inner,
            adapter,
            instance.clone(),
            queue,
            features,
            limits,
            info,
        );
        Self::from_device(device, config, Some(surface))
    }

    /// Creates a new headless renderer (no surface).
    pub fn new_headless(width: u32, height: u32) -> Result<Self, RendererError> {
        let config = RendererConfig {
            width,
            height,
            backends: wgpu::Backends::VULKAN | wgpu::Backends::DX12 | wgpu::Backends::GL,
            power_preference: wgpu::PowerPreference::HighPerformance,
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
            // `COPY_DST` is required so `present_frame` can blit the resolved
            // render target into the swapchain texture (matches windowed.rs).
            // Without it the copy is a wgpu validation error -> black canvas.
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_DST,
            format: colour_format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width,
            height,
            present_mode: wgpu::PresentMode::AutoNoVsync,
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
            legacy_pipeline: None,
            legacy_pipeline_layout: None,
            legacy_hdr_pipeline: None,
            pipeline_mirrored: None,
            legacy_pipeline_mirrored: None,
            hdr_pipeline_mirrored: None,
            legacy_hdr_pipeline_mirrored: None,
            bind_group_layout: None,
            pipeline_layout: None,
            storage_bind_group_layout: None,
            texture_bind_group_layout: None,
            texture_bind_groups: HashMap::new(),
            white_texture: None,
            white_sampler: None,
            white_bind_group: None,
            black_env_texture: None,
            env_fallback_sampler: None,
            mipmap_generator: None,
            camera_buffer: None,
            dynamic_uniform_buffer: None,
            dynamic_uniform_slots: 0,
            light_buffer: None,
            light_uniform: LightUniform::default(),
            light_dirty: true,
            draw_id_buffer: None,
            draw_object_buffer: None,
            instance_data_buffer: None,
            indirect_buffer: None,
            bind_group: None,
            storage_bind_group: None,
            readback_ring: Vec::new(),
            readback_ring_index: 0,
            geometry_cache: HashMap::new(),
            morph_zero_buffer: None,
            morph_zero_vertex_count: 0,
            plans: Vec::new(),
            draw_ids: Vec::new(),
            draw_objects: Vec::new(),
            instance_data: Vec::new(),
            cached_instance: None,
            cached_instance_key: None,
            cached_instance_data: Vec::new(),
            indirect_data: Vec::new(),
            uniform_ring: Vec::new(),
            uniform_ring_slots: 0,
            multidraw_capabilities,
            storage_pipeline: false,
            frame_batches: 0,
            frame_indirect_draws: 0,
            frame_instances: 0,
            colour_format,
            sort_objects: true,
            enable_shadows: config.enable_shadows,
            disposed: false,
            profile_render: false,
            draw_call_count: 0,
            last_profile_ms: [0.0; 7],
            draw_path_calls: 0,
            tone_mapping: ToneMappingMode::None,
            tone_mapping_exposure: 1.0,
            output_color_space: ColorSpace::Srgb,
            hdr_target: None,
            hdr_pipeline: None,
            hdr_pipeline_key: None,
            post_pipeline: None,
            post_pipeline_layout: None,
            post_bind_group_layout: None,
            post_bind_group: None,
            post_uniform_buffer: None,
            post_sampler: None,
            post_key: None,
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

    /// Returns the internal floating-point (HDR) render target, if one has
    /// been allocated.
    ///
    /// The target is created lazily by [`WebGpuRenderer::render`] when
    /// [`WebGpuRenderer::needs_output_transform`] is `true`; it is dropped by
    /// [`WebGpuRenderer::set_size`], [`WebGpuRenderer::set_pixel_ratio`] and
    /// [`WebGpuRenderer::dispose`].
    #[must_use]
    pub fn hdr_target(&self) -> Option<&RenderTarget> {
        self.hdr_target.as_ref()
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
        let prof = self.profile_render;
        let t_start = Instant::now();
        self.draw_call_count = 0;
        self.draw_path_calls = 0;
        if self.disposed {
            return Err(RendererError::InvalidState(
                "renderer has been disposed".to_string(),
            ));
        }

        self.ensure_pipeline();
        self.ensure_bind_group()?;
        // Three.js parity: the scene lights drive the global light uniform.
        self.sync_light_uniform_from_scene(scene);
        // Upload the global light uniform if a setter changed it since the
        // last frame (16 bytes, one write_buffer).
        self.upload_light_uniform();

        // 1. Build the render list.
        self.render_list.build(scene, camera, &self.device);
        if self.sort_objects {
            self.render_list.sort();
        }
        let t_build = Instant::now();

        // Statistics.
        self.info.begin_frame();
        self.info.calls = self.info.calls.wrapping_add(1);
        self.info.render.calls = self.info.render.calls.wrapping_add(1);
        self.info.render.frame_calls = self.info.render.frame_calls.wrapping_add(1);

        // 2. Update the camera uniform.
        self.update_camera_uniform(camera);

        // Move the buckets out (no Vec clone per frame); restore them even on
        // the error path so the render list keeps its allocated capacity.
        let opaque = std::mem::take(&mut self.render_list.opaque);
        let transparent = std::mem::take(&mut self.render_list.transparent);
        let transmissive = std::mem::take(&mut self.render_list.transmissive);
        let result = self.render_buckets(
            scene,
            camera,
            &opaque,
            &transparent,
            &transmissive,
            prof,
            t_start,
            t_build,
        );
        self.render_list.opaque = opaque;
        self.render_list.transparent = transparent;
        self.render_list.transmissive = transmissive;
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn render_buckets(
        &mut self,
        scene: &Scene,
        camera: &Camera,
        opaque: &[RenderItem],
        transparent: &[RenderItem],
        transmissive: &[RenderItem],
        prof: bool,
        t_start: Instant,
        t_build: Instant,
    ) -> Result<(), RendererError> {
        let total_slots = u32::try_from(opaque.len() + transparent.len() + transmissive.len())
            .map_err(|_| {
                RendererError::InvalidState("render list exceeds the u32 draw-item limit".to_string())
            })?;
        let storage_path = self.storage_pipeline;
        let prepared_stats = if storage_path {
            Some(self.prepare_storage_frame(
                scene,
                camera,
                &[opaque, transparent, transmissive],
            )?)
        } else {
            self.ensure_uniform_capacity(total_slots as usize)?;
            // Legacy uniform ring: stage every item's uniforms into the CPU
            // ring and upload once (1 write_buffer) before the render pass.
            let mut ring_slot = 0u32;
            self.stage_uniforms(opaque, scene, camera, &mut ring_slot)?;
            self.stage_uniforms(transparent, scene, camera, &mut ring_slot)?;
            self.stage_uniforms(transmissive, scene, camera, &mut ring_slot)?;
            self.flush_uniform_ring()?;
            None
        };
        let t_stage = Instant::now();

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("three-rs frame"),
            });

        // 3. Shadow pass (the render-list traversal already collected lights).
        let lights = std::mem::take(&mut self.render_list.lights);
        if self.enable_shadows {
            self.shadow_pass.render(&mut encoder, scene, &lights, camera);
        }
        self.render_list.lights = lights;
        let t_shadow = Instant::now();

        // 4. Main pass. When an output transform is active the scene is
        // rendered into an internal floating-point (HDR) target and a
        // fullscreen post pass applies exposure + tone mapping + colour-space
        // conversion before the 8-bit default framebuffer (mirrors Three.js
        // `Renderer.js#needsFrameBufferTarget`).
        let clear = self.clear_color_wgpu();
        let mut next_slot = 0u32;
        let draw_stats = if self.needs_output_transform() {
            self.ensure_hdr_target();
            self.ensure_hdr_pipeline();
            self.ensure_post_pipeline();
            self.ensure_post_bind_group()?;
            let hdr_pipeline = self
                .hdr_pipeline
                .clone()
                .ok_or_else(|| RendererError::InvalidState("HDR pipeline not initialised".to_string()))?;
            let hdr_pipeline_mirrored = self.hdr_pipeline_mirrored.clone();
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
            let stats = if let Some(stats) = prepared_stats {
                self.draw_storage_plans(
                    &mut render_pass,
                    scene,
                    &hdr_pipeline,
                    hdr_pipeline_mirrored.as_ref(),
                )?;
                stats
            } else {
                self.draw_scene_with(
                    hdr_pipeline,
                    &mut render_pass,
                    scene,
                    camera,
                    opaque,
                    transparent,
                    transmissive,
                    &mut next_slot,
                )?
            };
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
            let stats = if let Some(stats) = prepared_stats {
                let pipeline = self
                    .pipeline
                    .clone()
                    .ok_or_else(|| RendererError::InvalidState("pipeline not initialised".to_string()))?;
                let mirrored = self.pipeline_mirrored.clone();
                self.draw_storage_plans(&mut render_pass, scene, &pipeline, mirrored.as_ref())?;
                stats
            } else {
                self.draw_scene(
                    &mut render_pass,
                    scene,
                    camera,
                    opaque,
                    transparent,
                    transmissive,
                    &mut next_slot,
                )?
            };
            drop(render_pass);
            stats
        };
        let t_main = Instant::now();

        let command_buffer = encoder.finish();
        let t_finish = Instant::now();
        self.queue.submit(Some(command_buffer));
        let t_submit = Instant::now();

        if prof {
            let ms = |a: Instant, b: Instant| a.duration_since(b).as_secs_f64() * 1000.0;
            let build = ms(t_build, t_start);
            let stage = ms(t_stage, t_build);
            let shadow = ms(t_shadow, t_stage);
            let pass_encode = ms(t_main, t_shadow);
            let finish = ms(t_finish, t_main);
            let submit = ms(t_submit, t_finish);
            let total = ms(t_submit, t_start);
            self.last_profile_ms = [build, stage, shadow, pass_encode, finish, submit, total];
            eprintln!(
                "[profile] items={total_slots} draws={} build={build:.3} stage={stage:.3} shadow={shadow:.3} pass_encode={pass_encode:.3} finish={finish:.3} submit={submit:.3} total={total:.3} ms",
                self.draw_call_count
            );
        }

        let actual_draw_calls = total_slots
            .saturating_sub(draw_stats.indirect_draws)
            .saturating_add(draw_stats.batches);
        self.info.render.draw_calls = self
            .info
            .render
            .draw_calls
            .wrapping_add(actual_draw_calls);
        self.info.render.triangles = self
            .info
            .render
            .triangles
            .wrapping_add(draw_stats.triangles);
        self.frame_batches = draw_stats.batches;
        self.frame_indirect_draws = draw_stats.indirect_draws;
        self.frame_instances = draw_stats.instances;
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

    /// Returns the next buffer from the 3-slot readback staging ring, creating
    /// or growing it as needed. Buffers are reused across frames (no per-frame
    /// `create_buffer`), and the ring lets the GPU pipeline copies while the
    /// CPU maps a previously-submitted slot.
    fn next_readback_buffer(&mut self, size: u64) -> Result<Buffer, RendererError> {
        const SLOTS: usize = 3;
        let index = self.readback_ring_index % SLOTS;
        self.readback_ring_index = (self.readback_ring_index + 1) % SLOTS;
        while self.readback_ring.len() < SLOTS {
            let buffer = self.device.create_buffer(&BufferDescriptor {
                label: Some("three-rs readback ring"),
                size,
                usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            self.readback_ring.push(buffer);
        }
        if self.readback_ring[index].size() < size {
            let buffer = self.device.create_buffer(&BufferDescriptor {
                label: Some("three-rs readback ring"),
                size,
                usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            self.readback_ring[index] = buffer;
        }
        Ok(self.readback_ring[index].clone())
    }

    /// Reads back the colour buffer as RGBA8 bytes.
    ///
    /// The GPU-side rows are padded to a 256-byte multiple (the
    /// `COPY_BUFFER_ALIGNMENT` requirement of `copy_texture_to_buffer`);
    /// the returned Vec is tightly packed RGBA8.
    pub fn read_pixels(&mut self) -> Result<Vec<u8>, RendererError> {
        let mut data = Vec::new();
        self.read_pixels_into(&mut data)?;
        Ok(data)
    }

    /// Reads back into a caller-supplied buffer, reusing its allocation and
    /// already-faulted pages across calls.
    fn read_pixels_into(&mut self, out: &mut Vec<u8>) -> Result<(), RendererError> {
        let width = self.render_target.width;
        let height = self.render_target.height;
        let row_bytes = u64::from(width) * 4;
        // `bytes_per_row` must be a multiple of 256.
        let bytes_per_row = row_bytes.div_ceil(256) * 256;
        let buffer_size = bytes_per_row * u64::from(height);

        // v0.3.0: reuse a 3-slot staging ring (no per-frame create_buffer).
        let buffer = self.next_readback_buffer(buffer_size)?;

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
        let prof = self.profile_render;
        let t0 = Instant::now();
        self.queue.submit(Some(encoder.finish()));
        let t_submit = Instant::now();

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
        let t_poll = Instant::now();
        let map_result = receiver
            .recv()
            .map_err(|_| RendererError::Gpu("map callback channel closed".to_string()))?;
        map_result
            .map_err(|error| RendererError::Gpu(format!("buffer map failed: {error}")))?;
        let t_map = Instant::now();

        {
            let view = buffer_slice
                .get_mapped_range()
                .map_err(|error| RendererError::Gpu(format!("buffer map failed: {error}")))?;
            let source = view.as_ref();
            let tight_len = (row_bytes * u64::from(height)) as usize;
            out.clear();
            if bytes_per_row == row_bytes {
                // Width*4 is already 256-byte aligned (e.g. 1920x1080): copy
                // the mapped staging buffer straight into the result without a
                // zero-initialised intermediate or per-row loop.
                out.extend_from_slice(source.get(..tight_len).unwrap_or(source));
            } else {
                // De-pad: copy `row_bytes` from each padded GPU row into the
                // tightly-packed output.
                for row in 0..height {
                    let src_start = (u64::from(row) * bytes_per_row) as usize;
                    let src_end = src_start + row_bytes as usize;
                    if src_end <= source.len() {
                        out.extend_from_slice(&source[src_start..src_end]);
                    }
                }
            }
            drop(view);
        }
        buffer.unmap();
        if prof {
            let ms = |a: Instant, b: Instant| a.duration_since(b).as_secs_f64() * 1000.0;
            eprintln!(
                "[profile-readback] submit={:.3} poll={:.3} map={:.3} copy={:.3} total={:.3} ms",
                ms(t_submit, t0),
                ms(t_poll, t_submit),
                ms(t_map, t_poll),
                ms(Instant::now(), t_map),
                ms(Instant::now(), t0)
            );
        }
        // The buffer handle is owned by the 3-slot ring (next_readback_buffer
        // returned a clone); it is reused on the next capture.
        if self.colour_format == TextureFormat::Bgra8Unorm {
            // Browser canvases prefer BGRA8; Three.js `readRenderTargetPixels`
            // returns RGBA8, so swap the R/B channels for parity.
            Self::bgra_to_rgba(out);
        }
        Ok(())
    }

    /// Swaps the R and B channels of a tightly-packed BGRA8 buffer in place.
    fn bgra_to_rgba(pixels: &mut [u8]) {
        for chunk in pixels.chunks_exact_mut(4) {
            chunk.swap(0, 2);
        }
    }

    /// Yields to the JS event loop with a macrotask (`setTimeout(0)`).
    ///
    /// A microtask yield (`Promise.resolve().then`) would starve the browser's
    /// task queue, so the WebGPU completion notification that resolves the
    /// buffer mapping would never be delivered. A macrotask yield lets the
    /// browser process both the GPU completion and the timeout.
    #[cfg(target_arch = "wasm32")]
    async fn yield_to_js_event_loop() {
        use wasm_bindgen::JsCast;
        let Some(window) = web_sys::window() else {
            return;
        };
        let promise = js_sys::Promise::new(&mut |resolve, _| {
            let resolve = (*resolve).clone().unchecked_into::<js_sys::Function>();
            let callback = wasm_bindgen::closure::Closure::once_into_js(move || {
                let _ = resolve.call0(&wasm_bindgen::JsValue::NULL);
            })
            .unchecked_into::<js_sys::Function>();
            let _ = window.set_timeout_with_callback_and_timeout_and_arguments_0(&callback, 0);
        });
        let _ = wasm_bindgen_futures::JsFuture::from(promise).await;
    }

    /// Asynchronous readback of the colour buffer as tightly-packed RGBA8 bytes.
    ///
    /// On `wasm32` the synchronous [`WebGpuRenderer::read_pixels`] deadlocks:
    /// the single-threaded wasm main thread cannot block in
    /// `device.poll(wait_indefinitely)`. This future instead encodes the
    /// copy, submits it, and polls the device with `Maintain::Poll` while
    /// yielding to the JS event loop until the buffer mapping completes
    /// (Three.js `readRenderTargetPixelsAsync` parity). The returned future
    /// owns cloned wgpu handles, so it is `'static` and does not borrow the
    /// renderer.
    ///
    /// Await it before issuing another readback that reuses the same 3-slot
    /// staging-ring buffer.
    #[cfg(target_arch = "wasm32")]
    pub fn read_pixels_async(
        &mut self,
    ) -> impl Future<Output = Result<Vec<u8>, RendererError>> + 'static {
        let width = self.render_target.width;
        let height = self.render_target.height;
        let row_bytes = u64::from(width) * 4;
        // `bytes_per_row` must be a multiple of 256 (COPY_BUFFER_ALIGNMENT).
        let bytes_per_row = row_bytes.div_ceil(256) * 256;
        let buffer_size = bytes_per_row * u64::from(height);
        let buffer = self.next_readback_buffer(buffer_size);
        // Resolve the readback texture (the single-sample resolve target when
        // MSAA is active, otherwise the colour texture itself).
        let readback_texture = self
            .render_target
            .resolve_target
            .as_ref()
            .map_or_else(|| self.render_target.texture.clone(), |view| view.texture().clone());
        let device = self.device.inner.clone();
        let queue = self.device.queue.clone();
        let bgra = self.colour_format == TextureFormat::Bgra8Unorm;
        async move {
            let buffer = buffer.map_err(|error| {
                RendererError::Gpu(format!("readback buffer allocation failed: {error}"))
            })?;
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("three-rs async readback"),
            });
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
            queue.submit(Some(encoder.finish()));

            let buffer_slice = buffer.slice(..);
            let (sender, receiver) = std::sync::mpsc::channel();
            buffer_slice.map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
            // Pump the device and yield to the JS event loop until the mapping
            // callback fires. `Maintain::Wait` would park the only wasm thread
            // and deadlock. The yield must be a *macrotask* (`setTimeout`): a
            // microtask-only loop would starve the browser's task queue, so the
            // WebGPU completion notification that resolves the mapping would
            // never be delivered.
            loop {
                let _ = device.poll(wgpu::PollType::Poll);
                match receiver.try_recv() {
                    Ok(Ok(())) => break,
                    Ok(Err(error)) => {
                        return Err(RendererError::Gpu(format!("buffer map failed: {error}")));
                    }
                    Err(std::sync::mpsc::TryRecvError::Empty) => {
                        Self::yield_to_js_event_loop().await;
                    }
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        return Err(RendererError::Gpu(
                            "map callback channel closed".to_string(),
                        ));
                    }
                }
            }
            let mut out = Vec::new();
            {
                let view = buffer_slice
                    .get_mapped_range()
                    .map_err(|error| RendererError::Gpu(format!("buffer map failed: {error}")))?;
                let source = view.as_ref();
                let tight_len = (row_bytes * u64::from(height)) as usize;
                if bytes_per_row == row_bytes {
                    out.extend_from_slice(source.get(..tight_len).unwrap_or(source));
                } else {
                    for row in 0..height {
                        let src_start = (u64::from(row) * bytes_per_row) as usize;
                        let src_end = src_start + row_bytes as usize;
                        if src_end <= source.len() {
                            out.extend_from_slice(&source[src_start..src_end]);
                        }
                    }
                }
            }
            buffer.unmap();
            if bgra {
                Self::bgra_to_rgba(&mut out);
            }
            Ok(out)
        }
    }

    /// Native convenience wrapper around [`WebGpuRenderer::read_pixels`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_pixels_async(
        &mut self,
    ) -> impl Future<Output = Result<Vec<u8>, RendererError>> + 'static {
        std::future::ready(self.read_pixels())
    }

    /// Presents the current offscreen render target to the configured surface.
    ///
    /// Acquires the next swapchain texture, blits the resolved (single-sampled)
    /// render target into it, and presents. This is the browser `<canvas>`
    /// equivalent of [`crate::windowed::WindowedRenderer::render_frame`]'s
    /// present step, without the winit window loop.
    ///
    /// A `Timeout` / `Occluded` / `Outdated` swapchain is not an error: the
    /// frame is skipped and `Ok(())` is returned (the caller simply retries on
    /// the next animation frame).
    pub fn present_frame(&mut self) -> Result<(), RendererError> {
        let surface = self.surface.as_ref().ok_or_else(|| {
            RendererError::InvalidState(
                "renderer has no surface; use capture_frame/read_pixels for offscreen".to_string(),
            )
        })?;
        let frame = match surface.get_current_texture() {
            CurrentSurfaceTexture::Success(frame) | CurrentSurfaceTexture::Suboptimal(frame) => frame,
            CurrentSurfaceTexture::Timeout
            | CurrentSurfaceTexture::Occluded
            | CurrentSurfaceTexture::Outdated => return Ok(()),
            CurrentSurfaceTexture::Lost => {
                return Err(RendererError::Surface("the swapchain was lost".to_string()))
            }
            CurrentSurfaceTexture::Validation => {
                return Err(RendererError::Surface(
                    "swapchain validation error".to_string(),
                ))
            }
        };
        let source = self
            .render_target
            .resolve_target
            .as_ref()
            .map_or_else(|| self.render_target.texture.clone(), |view| view.texture().clone());
        let size = Extent3d {
            width: self.render_target.width.min(frame.texture.width()),
            height: self.render_target.height.min(frame.texture.height()),
            depth_or_array_layers: 1,
        };
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("three-rs present"),
        });
        encoder.copy_texture_to_texture(
            TexelCopyTextureInfo {
                texture: &source,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            TexelCopyTextureInfo {
                texture: &frame.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            size,
        );
        self.queue.submit(Some(encoder.finish()));
        self.queue.present(frame);
        Ok(())
    }

    /// Renders `scene` with `camera` and presents the result to the surface.
    ///
    /// Convenience wrapper around [`WebGpuRenderer::render`] +
    /// [`WebGpuRenderer::present_frame`] for the browser animation loop.
    pub fn render_and_present(
        &mut self,
        scene: &Scene,
        camera: &Camera,
    ) -> Result<(), RendererError> {
        self.render(scene, camera)?;
        self.present_frame()
    }

    /// Captures the current frame as a [`Frame`].
    pub fn capture_frame(&mut self) -> Result<Frame, RendererError> {
        let mut rgba = crate::headless::acquire_frame_buffer();
        self.read_pixels_into(&mut rgba)?;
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

    /// Clears scene-specific GPU caches so a different [`Scene`] can be swapped
    /// in without stale handle collisions.
    ///
    /// Each `Scene` owns an independent generational arena, so `GeometryHandle`
    /// values from two scenes can collide. The renderer's geometry upload cache
    /// and the device-resident instance stream are keyed by those handles; this
    /// drops them (plus the cached draw buffers) so the next `render` re-uploads
    /// from the new scene. Persistent resources (device, pipelines, uniform
    /// ring) are kept. Call this when switching the active scene.
    pub fn clear_scene_caches(&mut self) {
        self.geometry_cache.clear();
        self.plans.clear();
        self.cached_instance = None;
        self.cached_instance_key = None;
        self.cached_instance_data.clear();
        self.draw_ids.clear();
        self.draw_objects.clear();
        self.instance_data.clear();
        self.indirect_data.clear();
        self.texture_bind_groups.clear();
        self.render_list.clear();
    }

    /// Enables or disables vsync by switching the surface present mode.
    ///
    /// * `true`  → [`wgpu::PresentMode::Fifo`] (frame-rate locked to the display).
    /// * `false` → [`wgpu::PresentMode::AutoNoVsync`] (uncapped: Immediate /
    ///   Mailbox, may tear).
    ///
    /// The surface is reconfigured so the change takes effect immediately.
    pub fn set_vsync(&mut self, enabled: bool) {
        self.config.present_mode = if enabled {
            wgpu::PresentMode::Fifo
        } else {
            wgpu::PresentMode::AutoNoVsync
        };
        if let Some(surface) = &self.surface {
            let config = self.config.clone();
            surface.configure(&self.device.inner, &config);
        }
    }

    /// Disposes the renderer, freeing GPU resources.
    pub fn dispose(&mut self) {
        if self.disposed {
            return;
        }
        self.pipelines.clear();
        self.bind_groups.clear();
        self.geometry_cache.clear();
        self.morph_zero_buffer = None;
        self.morph_zero_vertex_count = 0;
        self.pipeline = None;
        self.legacy_pipeline = None;
        self.legacy_pipeline_layout = None;
        self.legacy_hdr_pipeline = None;
        self.pipeline_mirrored = None;
        self.legacy_pipeline_mirrored = None;
        self.hdr_pipeline_mirrored = None;
        self.legacy_hdr_pipeline_mirrored = None;
        self.bind_group_layout = None;
        self.pipeline_layout = None;
        self.storage_bind_group_layout = None;
        self.texture_bind_group_layout = None;
        self.texture_bind_groups.clear();
        self.white_texture = None;
        self.white_sampler = None;
        self.white_bind_group = None;
        self.black_env_texture = None;
        self.env_fallback_sampler = None;
        self.mipmap_generator = None;
        self.camera_buffer = None;
        self.dynamic_uniform_buffer = None;
        self.dynamic_uniform_slots = 0;
        self.light_buffer = None;
        self.light_dirty = false;
        self.draw_id_buffer = None;
        self.draw_object_buffer = None;
        self.instance_data_buffer = None;
        self.indirect_buffer = None;
        self.bind_group = None;
        self.storage_bind_group = None;
        self.readback_ring.clear();
        self.readback_ring_index = 0;
        self.draw_ids.clear();
        self.draw_objects.clear();
        self.instance_data.clear();
        self.cached_instance_data.clear();
        self.cached_instance_key = None;
        self.indirect_data.clear();
        self.plans.clear();
        self.uniform_ring.clear();
        self.uniform_ring_slots = 0;
        self.cached_instance = None;
        self.frame_batches = 0;
        self.frame_indirect_draws = 0;
        self.frame_instances = 0;
        self.hdr_target = None;
        self.hdr_pipeline = None;
        self.hdr_pipeline_key = None;
        self.post_pipeline = None;
        self.post_pipeline_layout = None;
        self.post_bind_group_layout = None;
        self.post_bind_group = None;
        self.post_uniform_buffer = None;
        self.post_sampler = None;
        self.post_key = None;
        self.disposed = true;
    }

    /// Returns `true` if the renderer has been disposed.
    #[must_use]
    pub fn is_disposed(&self) -> bool {
        self.disposed
    }

    /// Enables/disables per-phase render profiling (a millisecond breakdown
    /// printed to stderr on every `render()` call).
    pub fn set_profile_render(&mut self, enabled: bool) {
        self.profile_render = enabled;
    }

    /// Returns the per-phase millisecond breakdown of the last rendered frame
    /// (`build, stage, shadow, pass_encode, finish, submit, total`). All zero
    /// unless [`WebGpuRenderer::set_profile_render`] was enabled for that frame.
    #[must_use]
    pub const fn last_profile_ms(&self) -> [f64; 7] {
        self.last_profile_ms
    }

    /// Returns the number of wgpu render-pass calls issued in the last frame
    /// (profiling only).
    #[must_use]
    pub const fn draw_path_calls(&self) -> u32 {
        self.draw_path_calls
    }

    /// Returns the adapter name, backend, device type and driver version —
    /// confirms whether the renderer is on the NVIDIA RTX 4050 Vulkan adapter
    /// (vs the Intel iGPU / WARP / llvmpipe).
    #[must_use]
    pub fn adapter_info(&self) -> String {
        let info = &self.device.info;
        format!(
            "{} | backend={:?} | device_type={:?} | driver={} | pci={} | vendor=0x{:04x} device=0x{:04x}",
            info.name, info.backend, info.device_type, info.driver, info.device_pci_bus_id, info.vendor, info.device
        )
    }

    /// Sets the global ambient light intensity (default `0.45`).
    ///
    /// The value is uploaded to the shared [`LightUniform`] buffer on the
    /// next [`WebGpuRenderer::render`] call, so every material responds
    /// immediately. Not clamped; negative values darken the scene.
    pub fn set_ambient(&mut self, value: f32) {
        self.light_uniform.ambient = value;
        self.light_dirty = true;
    }

    /// Sets the global key-light intensity (default `0.75`).
    ///
    /// See [`WebGpuRenderer::set_ambient`].
    pub fn set_key_intensity(&mut self, value: f32) {
        self.light_uniform.key_intensity = value;
        self.light_dirty = true;
    }

    /// Sets the global fill-light intensity (default `0.3`).
    ///
    /// See [`WebGpuRenderer::set_ambient`].
    pub fn set_fill_intensity(&mut self, value: f32) {
        self.light_uniform.fill_intensity = value;
        self.light_dirty = true;
    }

    /// Derives the global light rig from the scene's lights (Three.js parity:
    /// the scene lights drive the lighting, not renderer defaults).
    ///
    /// Ambient lights sum into the ambient term, hemisphere lights split between
    /// ambient and fill, and the strongest directional light sets the key term,
    /// its world-space direction (surface toward light) and its colour. When the
    /// scene has no ambient / hemisphere / directional lights the current
    /// uniform is left untouched, so the historical defaults and `set_ambient`
    /// keep working for unlit or point/spot-only scenes.
    fn sync_light_uniform_from_scene(&mut self, scene: &Scene) {
        let mut ambient_sum = 0.0f32;
        let mut key_max = 0.0f32;
        let mut hemi_fill = 0.0f32;
        let mut has_ambient = false;
        let mut has_directional = false;
        let mut has_hemisphere = false;
        let mut key_direction: Option<Vector3> = None;
        let mut key_color: Option<Color> = None;
        // Iterate the object graph (not the lights arena, which is padded to
        // object indices and would yield default padding lights).
        for (_, object) in scene.world.objects.iter() {
            let ObjectKind::Light(handle) = object.kind else {
                continue;
            };
            let Some(light) = scene.world.light(handle) else {
                continue;
            };
            match light.kind {
                LightKind::Ambient => {
                    ambient_sum += light.intensity;
                    has_ambient = true;
                }
                LightKind::Hemisphere => {
                    ambient_sum += light.intensity * 0.5;
                    hemi_fill += light.intensity * 0.5;
                    has_ambient = true;
                    has_hemisphere = true;
                }
                LightKind::Directional => {
                    // Track the strongest directional light's direction/colour.
                    // Three.js derives the direction as
                    // `normalize(lightWorldPosition - targetWorldPosition)`; the
                    // arena payload has no target field (documented contract
                    // gap), so the target is the world origin. A light parked
                    // at the origin falls back to the historical key direction.
                    if key_direction.is_none() || light.intensity > key_max {
                        key_max = light.intensity;
                        let light_pos = object.matrix_world.extract_position();
                        let direction = light_pos.sub(&Vector3::ZERO);
                        key_direction = Some(if direction.length_sq() < f32::EPSILON {
                            Vector3::new(0.5, 1.0, 0.75).normalize()
                        } else {
                            direction.normalize()
                        });
                        key_color = Some(light.color);
                    }
                    has_directional = true;
                }
                LightKind::Point | LightKind::Spot | LightKind::RectArea | LightKind::LightProbe => {}
            }
        }
        if has_directional {
            // Ambient + directional scene (Three.js-like): drive all three
            // terms. A hemisphere light supplies the fill; otherwise fill is 0
            // (Three.js has no fill light unless one is added).
            self.light_uniform.ambient = if has_ambient { ambient_sum } else { 0.0 };
            self.light_uniform.key_intensity = key_max;
            self.light_uniform.fill_intensity = if has_hemisphere { hemi_fill } else { 0.0 };
            if let Some(direction) = key_direction {
                self.light_uniform.key_direction = direction.to_array();
            }
            if let Some(color) = key_color {
                self.light_uniform.key_color = [color.r, color.g, color.b];
            }
            self.light_uniform.fill_color = [1.0, 1.0, 1.0];
            self.light_uniform.ambient_color = [1.0, 1.0, 1.0];
            self.light_dirty = true;
        } else if has_ambient {
            // No directional key: only the ambient term is representable. Keep
            // the default key/fill so point/spot-lit scenes stay shaded.
            self.light_uniform.ambient = ambient_sum;
            self.light_dirty = true;
        }
    }

    /// Returns the current global light intensities.
    #[must_use]
    pub const fn light_uniform(&self) -> LightUniform {
        self.light_uniform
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
                target.depth_view.clone(),
                target.resolve_target.clone(),
            ),
            None => (
                self.render_target.view.clone(),
                self.render_target.depth_view.clone(),
                self.render_target.resolve_target.clone(),
            ),
        }
    }

    /// Lazily creates the fullscreen post-process pipeline.
    ///
    /// The pipeline renders a single fullscreen triangle into the 8-bit
    /// default framebuffer; its target format and multisample count are taken
    /// from the *current* [`WebGpuRenderer::render_target`] (which a
    /// post-processing composer may replace) and cached, so a pipeline is
    /// only rebuilt when that key changes.
    fn ensure_post_pipeline(&mut self) {
        let key = (self.render_target.format, self.render_target.sample_count);
        if self.post_pipeline.is_some() && self.post_key == Some(key) {
            return;
        }
        let (format, samples) = key;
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
                    format,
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
                count: samples.max(1),
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview_mask: None,
            cache: None,
        });
        self.post_bind_group_layout = Some(bind_group_layout);
        self.post_pipeline_layout = Some(pipeline_layout);
        self.post_pipeline = Some(pipeline);
        self.post_key = Some(key);
        // The bind-group layout was rebuilt.
        self.post_bind_group = None;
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
                // Global light intensities: a plain (non-dynamic) uniform
                // buffer shared by every draw. Added after the frozen
                // camera/object/material entries so their dynamic offsets are
                // untouched.
                BindGroupLayoutEntry {
                    binding: 3,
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
        let storage_bind_group_layout = if self.storage_pipeline {
            Some(create_storage_bind_group_layout(device))
        } else {
            None
        };
        // Base-color texture + sampler layout. The main / legacy pipelines bind
        // it at group 1; the storage pipeline binds the same layout at group 2
        // (its group 1 holds the storage buffers). One layout object is shared
        // so the cached bind groups validate against every pipeline.
        let texture_bind_group_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("three-rs base color + env texture bgl"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Sampler(SamplerBindingType::Filtering),
                    count: None,
                },
                // Prefiltered equirectangular environment map (material.envMap).
                // Always present: materials without one bind the 1x1 black
                // fallback and the shader gates IBL on `shading.y > 0.0`.
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 3,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Sampler(SamplerBindingType::Filtering),
                    count: None,
                },
                // Emissive map (material.emissiveMap). Always present:
                // materials without one bind the shared 1x1 white fallback so
                // `emissive * white == emissive` (the historical behaviour).
                BindGroupLayoutEntry {
                    binding: 4,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 5,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Sampler(SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let bind_group_layouts: &[Option<&BindGroupLayout>] =
            if let Some(storage_layout) = &storage_bind_group_layout {
                &[
                    Some(&bind_group_layout),
                    Some(storage_layout),
                    Some(&texture_bind_group_layout),
                ]
            } else {
                &[Some(&bind_group_layout), Some(&texture_bind_group_layout)]
            };
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("three-rs main layout"),
            bind_group_layouts,
            immediate_size: 0,
        });
        // Match the render target's depth format (the sibling `RenderTarget`
        // defaults to `Depth24Plus`); a mismatch is a wgpu validation error.
        let depth_format = self
            .render_target
            .depth_format()
            .unwrap_or(TextureFormat::Depth24Plus);
        let pipeline = Self::build_main_pipeline(
            device,
            &shader,
            &pipeline_layout,
            label,
            self.colour_format,
            depth_format,
            self.msaa.samples.max(1),
            wgpu::FrontFace::Ccw,
        );
        let pipeline_mirrored = Self::build_main_pipeline(
            device,
            &shader,
            &pipeline_layout,
            "three-rs storage main mirrored",
            self.colour_format,
            depth_format,
            self.msaa.samples.max(1),
            wgpu::FrontFace::Cw,
        );
        // Legacy pipeline (singletons): the same bind-group-0 layout, but no
        // storage bind group. Its object/material uniforms are staged in the
        // pre-pass and bound via dynamic offsets — correct for multi-draw.
        let legacy_shader = device.create_shader_module_from_wgsl("three-rs legacy main", MAIN_SHADER_WGSL);
        let legacy_pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("three-rs legacy layout"),
            bind_group_layouts: &[Some(&bind_group_layout), Some(&texture_bind_group_layout)],
            immediate_size: 0,
        });
        let legacy_pipeline = Self::build_main_pipeline(
            device,
            &legacy_shader,
            &legacy_pipeline_layout,
            "three-rs legacy main",
            self.colour_format,
            depth_format,
            self.msaa.samples.max(1),
            wgpu::FrontFace::Ccw,
        );
        let legacy_pipeline_mirrored = Self::build_main_pipeline(
            device,
            &legacy_shader,
            &legacy_pipeline_layout,
            "three-rs legacy main mirrored",
            self.colour_format,
            depth_format,
            self.msaa.samples.max(1),
            wgpu::FrontFace::Cw,
        );
        self.bind_group_layout = Some(bind_group_layout);
        self.pipeline_layout = Some(pipeline_layout);
        self.storage_bind_group_layout = storage_bind_group_layout;
        self.texture_bind_group_layout = Some(texture_bind_group_layout);
        self.pipeline = Some(pipeline);
        self.pipeline_mirrored = Some(pipeline_mirrored);
        self.legacy_pipeline = Some(legacy_pipeline);
        self.legacy_pipeline_mirrored = Some(legacy_pipeline_mirrored);
        self.legacy_pipeline_layout = Some(legacy_pipeline_layout);
    }

    /// Builds a main-pass render pipeline for the given colour / depth formats.
    ///
    /// The vertex layout (position + normal + uv, 32-byte stride, plus the
    /// 96-byte morph-target buffer at slot 1), primitive state, depth-stencil
    /// state and multisample state are shared with
    /// [`WebGpuRenderer::ensure_pipeline`]; only the colour-target format, the
    /// depth-stencil format and the sample count differ. The HDR pass uses
    /// this with the floating-point target format.
    fn build_main_pipeline(
        device: &Device,
        shader: &wgpu::ShaderModule,
        pipeline_layout: &PipelineLayout,
        label: &'static str,
        format: TextureFormat,
        depth_format: TextureFormat,
        samples: u32,
        front_face: wgpu::FrontFace,
    ) -> RenderPipeline {
        // Position (location 0) + normal (location 1) + uv (location 2),
        // 32-byte stride, then the morph-target deltas (locations 3-10).
        let vertex_layout = VertexLayout::new()
            .with_buffer(
                VertexBufferLayout::new(32, VertexStepMode::Vertex)
                    .with_attribute(VertexAttribute {
                        format: VertexFormat::Float32x3,
                        offset: 0,
                        shader_location: 0,
                    })
                    .with_attribute(VertexAttribute {
                        format: VertexFormat::Float32x3,
                        offset: 12,
                        shader_location: 1,
                    })
                    .with_attribute(VertexAttribute {
                        format: VertexFormat::Float32x2,
                        offset: 24,
                        shader_location: 2,
                    }),
            )
            .with_buffer(morph_vertex_buffer_layout());
        let buffers = vertex_layout.to_wgpu_options();
        device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(pipeline_layout),
            vertex: wgpu::VertexState {
                module: shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &buffers,
            },
            fragment: Some(wgpu::FragmentState {
                module: shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: PrimitiveState {
                topology: PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face,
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
                count: samples,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview_mask: None,
            cache: None,
        })
    }

    /// Ensures the HDR-pass render pipeline exists for the current HDR target.
    ///
    /// The pipeline shares the main bind-group / pipeline layouts but targets
    /// the floating-point HDR format (and the HDR target's depth format and
    /// sample count). It is rebuilt when that key changes.
    fn ensure_hdr_pipeline(&mut self) {
        let Some(hdr_target) = self.hdr_target.clone() else {
            return;
        };
        let format = hdr_target.format;
        let depth_format = hdr_target
            .depth_format()
            .unwrap_or(TextureFormat::Depth24Plus);
        let samples = hdr_target.sample_count.max(1);
        let key = (format, depth_format, samples);
        if self.hdr_pipeline.is_some() && self.hdr_pipeline_key == Some(key) {
            return;
        }
        let Some(pipeline_layout) = self.pipeline_layout.clone() else {
            return;
        };
        let device = &self.device;
        let (shader_source, label) = if self.storage_pipeline {
            (STORAGE_SHADER_WGSL, "three-rs storage hdr")
        } else {
            (MAIN_SHADER_WGSL, "three-rs hdr")
        };
        let shader = device.create_shader_module_from_wgsl(label, shader_source);
        let pipeline = Self::build_main_pipeline(
            device,
            &shader,
            &pipeline_layout,
            label,
            format,
            depth_format,
            samples,
            wgpu::FrontFace::Ccw,
        );
        let pipeline_mirrored = Self::build_main_pipeline(
            device,
            &shader,
            &pipeline_layout,
            "three-rs hdr mirrored",
            format,
            depth_format,
            samples,
            wgpu::FrontFace::Cw,
        );
        // Legacy (singleton) HDR pipeline: same HDR target, bind-group-0 only.
        let legacy_hdr = if let Some(legacy_layout) = self.legacy_pipeline_layout.clone() {
            let legacy_shader =
                device.create_shader_module_from_wgsl("three-rs legacy hdr", MAIN_SHADER_WGSL);
            Some(Self::build_main_pipeline(
                device,
                &legacy_shader,
                &legacy_layout,
                "three-rs legacy hdr",
                format,
                depth_format,
                samples,
                wgpu::FrontFace::Ccw,
            ))
        } else {
            None
        };
        let legacy_hdr_mirrored = if let (Some(legacy_layout), Some(legacy_shader_hdr)) =
            (self.legacy_pipeline_layout.clone(), legacy_hdr.as_ref())
        {
            let _ = legacy_shader_hdr;
            let legacy_shader =
                device.create_shader_module_from_wgsl("three-rs legacy hdr mirrored", MAIN_SHADER_WGSL);
            Some(Self::build_main_pipeline(
                device,
                &legacy_shader,
                &legacy_layout,
                "three-rs legacy hdr mirrored",
                format,
                depth_format,
                samples,
                wgpu::FrontFace::Cw,
            ))
        } else {
            None
        };
        self.hdr_pipeline = Some(pipeline);
        self.hdr_pipeline_mirrored = Some(pipeline_mirrored);
        self.legacy_hdr_pipeline = legacy_hdr;
        self.legacy_hdr_pipeline_mirrored = legacy_hdr_mirrored;
        self.hdr_pipeline_key = Some(key);
    }

    /// Draws the scene with an explicit `pipeline`.
    ///
    /// Used by the HDR pass, whose colour format differs from the default
    /// render target. The pipeline is swapped in for the duration of the
    /// draw and restored afterwards (including on the error path).
    #[allow(clippy::too_many_arguments)]
    fn draw_scene_with(
        &mut self,
        pipeline: RenderPipeline,
        render_pass: &mut RenderPass<'_>,
        scene: &Scene,
        camera: &Camera,
        opaque: &[RenderItem],
        transparent: &[RenderItem],
        transmissive: &[RenderItem],
        next_slot: &mut u32,
    ) -> Result<DrawStats, RendererError> {
        let saved = self.pipeline.replace(pipeline);
        let result = self.draw_scene(
            render_pass,
            scene,
            camera,
            opaque,
            transparent,
            transmissive,
            next_slot,
        );
        self.pipeline = saved;
        result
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
        let light_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("three-rs light uniform"),
            size: LightUniform::SIZE as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.camera_buffer = Some(camera_buffer);
        self.dynamic_uniform_buffer = Some(dynamic_uniform_buffer);
        self.dynamic_uniform_slots = 1;
        self.light_buffer = Some(light_buffer);
        // Force the first `render` to upload the current intensities.
        self.light_dirty = true;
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
        let light_buffer = self
            .light_buffer
            .clone()
            .ok_or_else(|| RendererError::InvalidState("light buffer not initialised".to_string()))?;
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
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &dynamic_uniform_buffer,
                        offset: 0,
                        size: Some(
                            std::num::NonZeroU64::new(ObjectUniform::SIZE as u64)
                                .unwrap_or(std::num::NonZeroU64::MIN),
                        ),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &dynamic_uniform_buffer,
                        offset: 0,
                        size: Some(
                            std::num::NonZeroU64::new(MaterialUniform::SIZE as u64)
                                .unwrap_or(std::num::NonZeroU64::MIN),
                        ),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: light_buffer.as_entire_binding(),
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
        // Resize the CPU staging ring to match (host-memory, zero GPU cost).
        let ring_bytes = required_slots
            .checked_mul(UNIFORM_SLOT_BYTES as usize)
            .ok_or_else(|| {
                RendererError::InvalidState("uniform ring capacity overflow".to_string())
            })?;
        self.uniform_ring.resize(ring_bytes, 0);
        self.uniform_ring_slots = required_slots;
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

    /// Uploads the global light uniform when a setter marked it dirty.
    ///
    /// Called once per frame from [`WebGpuRenderer::render`] (after the
    /// buffer exists), so a slider change is visible on the very next frame.
    fn upload_light_uniform(&mut self) {
        if !self.light_dirty {
            return;
        }
        if let Some(buffer) = self.light_buffer.clone() {
            self.queue
                .write_buffer(&buffer, 0, bytemuck::bytes_of(&self.light_uniform));
        }
        self.light_dirty = false;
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

    /// Builds the per-frame storage-path arrays and draw plans.
    ///
    /// Every render item is staged exactly once: object/material uniforms and
    /// instance data are appended to contiguous vectors (single `write_buffer`
    /// per array), direct draws and compatible multi-draw runs are recorded as
    /// [`DrawPlan`]s in submission order, and removed scene resources prune the
    /// GPU caches. No per-item heap allocation occurs.
    fn prepare_storage_frame(
        &mut self,
        scene: &Scene,
        camera: &Camera,
        buckets: &[&[RenderItem]],
    ) -> Result<DrawStats, RendererError> {
        // Drop GPU buffers/textures whose arena handles were removed (or
        // reused across scene swaps), keeping the caches bounded.
        let world = &scene.world;
        if self.geometry_cache.len() > world.geometries.len() {
            self.geometry_cache
                .retain(|handle, _| world.geometries.contains_handle(handle.get()));
        }
        if self.texture_bind_groups.len() > world.textures.len() {
            self.texture_bind_groups.retain(|(map, env, emissive), _| {
                map.is_none_or(|handle| world.textures.contains_handle(handle.get()))
                    && env.is_none_or(|handle| world.textures.contains_handle(handle.get()))
                    && emissive.is_none_or(|handle| world.textures.contains_handle(handle.get()))
            });
        }

        self.plans.clear();
        self.draw_objects.clear();
        self.draw_ids.clear();
        self.indirect_data.clear();
        self.cached_instance = None;

        let total_items: usize = buckets.iter().map(|items| items.len()).sum();
        let single_key = if total_items == 1 {
            buckets
                .iter()
                .find_map(|items| items.first())
                .and_then(|item| {
                    single_instance_cache_key(world, item.geometry, item.instance_count)
                })
        } else {
            None
        };
        let reuse_single = single_key.is_some() && self.cached_instance_key == single_key;
        if reuse_single {
            self.instance_data = std::mem::take(&mut self.cached_instance_data);
        } else {
            self.instance_data.clear();
            self.cached_instance_data.clear();
            self.cached_instance_key = None;
        }
        let skip_instance_collect = reuse_single;
        let skip_instance_upload = reuse_single;

        let stage_clock = Instant::now();
        let mut stats = DrawStats::default();
        let mut material_cache: Option<
            (
                MaterialHandle,
                MaterialUniform,
                Option<TextureHandle>,
                Option<TextureHandle>,
                Option<TextureHandle>,
            ),
        > = None;
        let mut geometry_gpu_cache: Option<(GeometryHandle, bool, u32, (u32, u32))> = None;
        let mut instance_flags_cache: Option<(GeometryHandle, bool)> = None;

        for items in buckets {
            let mut run_start = 0usize;
            while run_start < items.len() {
                let key = items[run_start].batch_key();
                let mut run_end = run_start + 1;
                while run_end < items.len() && items[run_end].batch_key() == key {
                    run_end += 1;
                }
                let run = &items[run_start..run_end];
                let use_batch = self.multidraw_active() && run.len() >= 2;
                let indirect_offset = if use_batch {
                    u64::try_from(self.indirect_data.len()).map_err(|_| {
                        RendererError::InvalidState("indirect buffer offset overflow".to_string())
                    })?
                } else {
                    0
                };
                let mut run_texture = (None, None, None);
                let mut run_indexed = false;
                let mut run_triangles = 0u32;
                let mut run_instances = 0u32;
                let mut run_first_instance = 0u32;
                let mut direct_plan = None;

                for (run_index, item) in run.iter().enumerate() {
                    let object = world
                        .object(item.object)
                        .ok_or_else(|| RendererError::InvalidState("stale object handle".to_string()))?;
                    let (material_uniform, map, env_map, emissive_map) = match material_cache {
                        Some((handle, uniform, map, env_map, emissive_map)) if handle == item.material => {
                            (uniform, map, env_map, emissive_map)
                        }
                        _ => {
                            let uniform = make_material_uniform(world, item.material);
                            let map = material_map_handle(world, item.material);
                            let env_map = material_env_map_handle(world, item.material);
                            let emissive_map = material_emissive_map_handle(world, item.material);
                            material_cache = Some((item.material, uniform, map, env_map, emissive_map));
                            (uniform, map, env_map, emissive_map)
                        }
                    };
                    if run_index == 0 {
                        run_texture = (map, env_map, emissive_map);
                    }
                    let object_uniform = make_object_uniform(
                        camera,
                        object.matrix_world,
                        mesh_morph_influences(world, item.mesh),
                    );
                    let draw_index = u32::try_from(self.draw_objects.len()).map_err(|_| {
                        RendererError::InvalidState("draw object count exceeds u32".to_string())
                    })?;
                    self.draw_objects
                        .push(DrawObject::new(object_uniform, material_uniform));

                    let instance_offset = if skip_instance_collect {
                        0
                    } else {
                        u32::try_from(self.instance_data.len()).map_err(|_| {
                            RendererError::InvalidState("instance count exceeds u32".to_string())
                        })?
                    };
                    if run_index == 0 {
                        run_first_instance = instance_offset;
                    }
                    let has_instance_attributes = match instance_flags_cache {
                        Some((handle, has)) if handle == item.geometry => has,
                        _ => {
                            let geometry = geometry_view(world, item.geometry).ok_or_else(|| {
                                RendererError::InvalidState("stale geometry handle".to_string())
                            })?;
                            let has = geometry.has_attribute("instanceMatrix")
                                || geometry.has_attribute("instanceColor");
                            instance_flags_cache = Some((item.geometry, has));
                            has
                        }
                    };
                    if !skip_instance_collect {
                        if !has_instance_attributes && item.instance_count == 1 {
                            self.instance_data
                                .push(InstanceData::from_matrix(Matrix4::IDENTITY));
                        } else {
                            collect_instance_data_for_geometry(
                                world,
                                item.geometry,
                                item.instance_count,
                                &mut self.instance_data,
                            );
                        }
                    }
                    if item.instance_count == 1 {
                        self.draw_ids.push(draw_index);
                    } else {
                        let draw_id_count = usize::try_from(item.instance_count).map_err(|_| {
                            RendererError::InvalidState("instance count exceeds usize".to_string())
                        })?;
                        let draw_id_len = self
                            .draw_ids
                            .len()
                            .checked_add(draw_id_count)
                            .ok_or_else(|| {
                                RendererError::InvalidState(
                                    "draw-id storage capacity overflow".to_string(),
                                )
                            })?;
                        self.draw_ids.resize(draw_id_len, draw_index);
                    }

                    let (indexed, total, geometry_range) = match geometry_gpu_cache {
                        Some((handle, indexed, total, geometry_range)) if handle == item.geometry => {
                            (indexed, total, geometry_range)
                        }
                        _ => {
                            let geometry = geometry_view(world, item.geometry).ok_or_else(|| {
                                RendererError::InvalidState("stale geometry handle".to_string())
                            })?;
                            let gpu = self.ensure_geometry(item.geometry, geometry)?;
                            let indexed = gpu.index_buffer.is_some();
                            let total = geometry_draw_count(&gpu);
                            let geometry_range = geometry.draw_range;
                            geometry_gpu_cache =
                                Some((item.geometry, indexed, total, geometry_range));
                            (indexed, total, geometry_range)
                        }
                    };
                    if run_index == 0 {
                        run_indexed = indexed;
                    }
                    let (start, count) = draw_range_for(
                        item.mesh_draw_range,
                        geometry_range,
                        item,
                        total,
                    );
                    if use_batch {
                        if indexed {
                            let args = wgpu::util::DrawIndexedIndirectArgs {
                                index_count: count,
                                instance_count: item.instance_count,
                                first_index: start,
                                base_vertex: 0,
                                first_instance: instance_offset,
                            };
                            self.indirect_data.extend_from_slice(args.as_bytes());
                        } else {
                            let args = wgpu::util::DrawIndirectArgs {
                                vertex_count: count,
                                instance_count: item.instance_count,
                                first_vertex: start,
                                first_instance: instance_offset,
                            };
                            self.indirect_data.extend_from_slice(args.as_bytes());
                        }
                    } else {
                        direct_plan = Some(DrawPlan {
                            geometry: item.geometry,
                            texture: map,
                            env_map,
                            emissive_map,
                            start,
                            count,
                            instance_offset,
                            instance_count: item.instance_count,
                            indirect_offset: 0,
                            indirect_count: 0,
                            indexed,
                            indirect: false,
                            mirrored: item.mirrored,
                        });
                    }
                    run_triangles = run_triangles.saturating_add(
                        count
                            .saturating_div(3)
                            .saturating_mul(item.instance_count),
                    );
                    run_instances = run_instances.saturating_add(item.instance_count);
                }

                if use_batch {
                    let indirect_count = u32::try_from(run.len()).map_err(|_| {
                        RendererError::InvalidState("draw count exceeds u32".to_string())
                    })?;
                    self.plans.push(DrawPlan {
                        geometry: key.geometry,
                        texture: run_texture.0,
                        env_map: run_texture.1,
                        emissive_map: run_texture.2,
                        start: 0,
                        count: 0,
                        instance_offset: run_first_instance,
                        instance_count: run_instances,
                        indirect_offset,
                        indirect_count,
                        indexed: run_indexed,
                        indirect: true,
                        mirrored: key.mirrored,
                    });
                    stats.batches = stats.batches.saturating_add(1);
                    stats.indirect_draws = stats.indirect_draws.saturating_add(indirect_count);
                } else if let Some(plan) = direct_plan {
                    self.plans.push(plan);
                }
                stats.triangles = stats.triangles.saturating_add(run_triangles);
                stats.instances = stats.instances.saturating_add(run_instances);
                run_start = run_end;
            }
        }

        // Storage bind groups require non-empty buffers even for an empty
        // scene (no draw plan is recorded, so these values are never read).
        if self.draw_objects.is_empty() {
            self.draw_objects.push(DrawObject::default());
        }
        if self.instance_data.is_empty() {
            self.instance_data
                .push(InstanceData::from_matrix(Matrix4::IDENTITY));
        }
        if self.draw_ids.is_empty() {
            self.draw_ids.push(0);
        }
        let stage_loop_done = Instant::now();
        self.ensure_indirect_resources(self.draw_objects.len(), self.instance_data.len())?;
        let stage_res_done = Instant::now();
        if !self.plans.is_empty() {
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
            if !skip_instance_upload {
                self.queue.write_buffer(
                    &instance_data_buffer,
                    0,
                    bytemuck::cast_slice(&self.instance_data),
                );
            }
            if !self.indirect_data.is_empty() {
                let indirect_buffer = self.indirect_buffer.clone().ok_or_else(|| {
                    RendererError::InvalidState("indirect buffer not initialised".to_string())
                })?;
                self.queue
                    .write_buffer(&indirect_buffer, 0, &self.indirect_data);
            }
        }
        if self.profile_render {
            let ms = |a: Instant, b: Instant| a.duration_since(b).as_secs_f64() * 1000.0;
            eprintln!(
                "[profile-stage] loop={:.3} resources={:.3} upload={:.3} ms draws={} instances={} plans={}",
                ms(stage_loop_done, stage_clock),
                ms(stage_res_done, stage_loop_done),
                ms(Instant::now(), stage_res_done),
                self.draw_objects.len(),
                self.instance_data.len(),
                self.plans.len(),
            );
        }
        if total_items == 1
            && let Some(key) = single_key
            && !self.instance_data.is_empty()
        {
            self.cached_instance_key = Some(key);
            self.cached_instance_data = std::mem::take(&mut self.instance_data);
        }
        Ok(stats)
    }

    /// Records the prebuilt storage-path plans into `render_pass`.
    fn draw_storage_plans(
        &mut self,
        render_pass: &mut RenderPass<'_>,
        scene: &Scene,
        pipeline: &RenderPipeline,
        mirrored_pipeline: Option<&RenderPipeline>,
    ) -> Result<(), RendererError> {
        if self.plans.is_empty() {
            return Ok(());
        }
        let bind_group = self.bind_group.clone().ok_or_else(|| {
            RendererError::InvalidState("bind group not initialised".to_string())
        })?;
        let storage_bind_group = self.storage_bind_group.clone().ok_or_else(|| {
            RendererError::InvalidState("storage bind group not initialised".to_string())
        })?;
        let indirect_buffer = self.indirect_buffer.clone();
        render_pass.set_pipeline(pipeline);
        // The storage shader reads per-draw transforms from storage buffers;
        // the dynamic uniform offsets can stay at zero (one bind group bind).
        render_pass.set_bind_group(0, &bind_group, &[0, 0]);
        render_pass.set_bind_group(1, &storage_bind_group, &[]);
        let world = &scene.world;
        let mut mirrored_active = false;
        let mut last_geometry: Option<GeometryHandle> = None;
        let mut last_texture: Option<TextureBindingKey> = None;
        let mut last_texture_version = 0u32;
        let mut last_env_version = 0u32;
        let mut last_emissive_version = 0u32;
        for index in 0..self.plans.len() {
            let plan = self.plans[index];
            if plan.mirrored != mirrored_active {
                if let Some(mirrored) = mirrored_pipeline {
                    render_pass.set_pipeline(if plan.mirrored { mirrored } else { pipeline });
                }
                mirrored_active = plan.mirrored;
            }
            let texture_key: TextureBindingKey = (plan.texture, plan.env_map, plan.emissive_map);
            let texture_version = plan
                .texture
                .and_then(|handle| world_texture_identity(world, handle))
                .map_or(0, |(version, _)| version);
            let env_version = plan
                .env_map
                .and_then(|handle| world_texture_identity(world, handle))
                .map_or(0, |(version, _)| version);
            let emissive_version = plan
                .emissive_map
                .and_then(|handle| world_texture_identity(world, handle))
                .map_or(0, |(version, _)| version);
            if last_texture != Some(texture_key)
                || (plan.texture.is_some() && texture_version != last_texture_version)
                || (plan.env_map.is_some() && env_version != last_env_version)
                || (plan.emissive_map.is_some() && emissive_version != last_emissive_version)
            {
                let texture_group = self.texture_bind_group(
                    world,
                    plan.texture,
                    plan.env_map,
                    plan.emissive_map,
                )?;
                render_pass.set_bind_group(2, &texture_group, &[]);
                last_texture = Some(texture_key);
                last_texture_version = texture_version;
                last_env_version = env_version;
                last_emissive_version = emissive_version;
            }
            if last_geometry != Some(plan.geometry) {
                // Clone the handles out of the cache first: binding the morph
                // buffer needs `&mut self` (it may grow the zero buffer).
                let (vertex_buffer, index_buffer, index_format, morph_buffer, vertex_count) = {
                    let gpu = self.geometry_cache.get(&plan.geometry).ok_or_else(|| {
                        RendererError::InvalidState("geometry not uploaded".to_string())
                    })?;
                    (
                        gpu.vertex_buffer.clone(),
                        gpu.index_buffer.clone(),
                        gpu.index_format,
                        gpu.morph_buffer.clone(),
                        gpu.vertex_count,
                    )
                };
                render_pass.set_vertex_buffer(0, vertex_buffer.slice(..));
                if let Some(index_buffer) = index_buffer {
                    render_pass.set_index_buffer(index_buffer.slice(..), index_format);
                }
                self.bind_morph_vertex_buffer(render_pass, morph_buffer.as_ref(), vertex_count)?;
                last_geometry = Some(plan.geometry);
            }
            if plan.indirect {
                let buffer = indirect_buffer.as_ref().ok_or_else(|| {
                    RendererError::InvalidState("indirect buffer not initialised".to_string())
                })?;
                if plan.indexed {
                    render_pass.multi_draw_indexed_indirect(
                        buffer,
                        plan.indirect_offset,
                        plan.indirect_count,
                    );
                } else {
                    render_pass.multi_draw_indirect(
                        buffer,
                        plan.indirect_offset,
                        plan.indirect_count,
                    );
                }
            } else {
                let end = plan.start.saturating_add(plan.count);
                let instances = plan.instance_offset..plan.instance_offset.saturating_add(plan.instance_count);
                if plan.indexed {
                    render_pass.draw_indexed(plan.start..end, 0, instances);
                } else {
                    render_pass.draw(plan.start..end, instances);
                }
                self.draw_path_calls = self.draw_path_calls.wrapping_add(1);
            }
            self.draw_call_count = self.draw_call_count.wrapping_add(1);
        }
        Ok(())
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
        // v0.3.0: uniforms are staged in the pre-pass (`stage_uniforms`) and
        // bound here via the dynamic offset only — no per-draw uniform write.
        // They are still computed here for the storage-backed instancing path.
        let object_uniform = make_object_uniform(
            camera,
            object.matrix_world,
            &mesh.morph_target_influences,
        );
        let material_uniform = make_material_uniform(&scene.world, mesh.material);

        // Geometry buffers.
        let gpu = self.ensure_geometry(item.geometry, geometry)?;
        let (start, count) = draw_range(mesh, geometry, &item, geometry_draw_count(&gpu));
        // Storage-backed instancing is only correct for a *single* instanced
        // mesh (its per-object data is staged inside the render pass, so a
        // multi-item frame would collapse to the last object). Singletons use
        // the legacy pipeline, whose uniforms are pre-staged — correct for any
        // number of draws. See `legacy_pipeline` / `legacy_hdr_pipeline`.
        let use_storage = self.storage_pipeline && item.instance_count > 1;
        let pipeline = if use_storage {
            if item.mirrored {
                self.pipeline_mirrored.clone().or_else(|| self.pipeline.clone())
            } else {
                self.pipeline.clone()
            }
        } else if self.needs_output_transform() {
            let hdr = if item.mirrored {
                self.legacy_hdr_pipeline_mirrored
                    .clone()
                    .or_else(|| self.legacy_hdr_pipeline.clone())
            } else {
                self.legacy_hdr_pipeline.clone()
            };
            hdr.or_else(|| {
                if item.mirrored {
                    self.legacy_pipeline_mirrored.clone()
                } else {
                    self.legacy_pipeline.clone()
                }
            })
        } else if item.mirrored {
            self.legacy_pipeline_mirrored.clone()
        } else {
            self.legacy_pipeline.clone()
        }
        .or_else(|| self.pipeline.clone())
        .ok_or_else(|| RendererError::InvalidState("pipeline not initialised".to_string()))?;
        // The base-color texture bind group lives at group 2 for the storage
        // shader (its group 1 holds the storage buffers) and at group 1 for
        // the main shader. `ensure_pipeline` always builds the legacy
        // pipeline, so the storage pipeline is only selected via `use_storage`.
        let texture_group = if use_storage { 2 } else { 1 };
        render_pass.set_pipeline(&pipeline);
        self.draw_path_calls = self.draw_path_calls.wrapping_add(1);
        self.set_uniform_bind_group(render_pass, uniform_slot)?;
        let texture_bind_group = self.base_color_bind_group(&scene.world, mesh.material)?;
        render_pass.set_bind_group(texture_group, &texture_bind_group, &[]);
        self.draw_path_calls = self.draw_path_calls.wrapping_add(1);
        render_pass.set_vertex_buffer(0, gpu.vertex_buffer.slice(..));
        self.draw_path_calls = self.draw_path_calls.wrapping_add(1);
        if let Some(index_buffer) = gpu.index_buffer.clone() {
            render_pass.set_index_buffer(index_buffer.slice(..), gpu.index_format);
            self.draw_path_calls = self.draw_path_calls.wrapping_add(1);
        }
        self.bind_morph_vertex_buffer(render_pass, gpu.morph_buffer.as_ref(), gpu.vertex_count)?;

        if use_storage {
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
            self.draw_path_calls = self.draw_path_calls.wrapping_add(1);
            self.draw_call_count += 1;
        } else if gpu.index_buffer.is_some() {
            // Legacy: singletons draw once; when storage is unavailable an
            // instanced mesh repeats the draw to preserve instance_count.
            for _ in 0..item.instance_count {
                render_pass.draw_indexed(start..start.saturating_add(count), 0, 0..1);
            }
            self.draw_path_calls = self.draw_path_calls.wrapping_add(item.instance_count);
            self.draw_call_count += item.instance_count;
        } else {
            for _ in 0..item.instance_count {
                render_pass.draw(start..start.saturating_add(count), 0..1);
            }
            self.draw_path_calls = self.draw_path_calls.wrapping_add(item.instance_count);
            self.draw_call_count += item.instance_count;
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
        self.draw_objects.clear();
        self.draw_objects
            .push(DrawObject::new(*object_uniform, *material_uniform));

        // v0.3.0: cache the device-resident instance stream. For a static
        // scene the per-instance matrices never change, so skip the per-frame
        // re-collection + re-upload — the single biggest instancing win.
        let cache_key = (mesh.geometry, item.instance_count);
        let cache_hit = self.cached_instance == Some(cache_key);
        if !cache_hit {
            self.instance_data.clear();
            self.instance_data
                .extend(collect_instance_data(world, mesh, item.instance_count));
            if self.instance_data.is_empty() {
                self.instance_data
                    .push(InstanceData::from_matrix(Matrix4::IDENTITY));
            }
            // One draw-id entry per instance (all draw 0) so the storage
            // shader's `draw_ids[instance_index]` stays in-bounds for true
            // instancing (previously a 1-entry out-of-bounds read).
            self.draw_ids.clear();
            self.draw_ids.resize(item.instance_count as usize, 0);
        }
        self.ensure_indirect_resources(1, item.instance_count.max(1) as usize)?;

        let draw_object_buffer = self.draw_object_buffer.clone().ok_or_else(|| {
            RendererError::InvalidState("draw-object buffer not initialised".to_string())
        })?;
        // draw_object changes every frame (camera); always uploaded.
        self.queue.write_buffer(
            &draw_object_buffer,
            0,
            bytemuck::cast_slice(&self.draw_objects),
        );
        if !cache_hit {
            // draw_ids + instance_data are static for a fixed geometry; upload
            // only on a cache miss.
            let draw_id_buffer = self.draw_id_buffer.clone().ok_or_else(|| {
                RendererError::InvalidState("draw-id buffer not initialised".to_string())
            })?;
            self.queue
                .write_buffer(&draw_id_buffer, 0, bytemuck::cast_slice(&self.draw_ids));
            let instance_data_buffer = self.instance_data_buffer.clone().ok_or_else(|| {
                RendererError::InvalidState("instance buffer not initialised".to_string())
            })?;
            self.queue.write_buffer(
                &instance_data_buffer,
                0,
                bytemuck::cast_slice(&self.instance_data),
            );
            self.cached_instance = Some(cache_key);
        }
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
        // draw_batch rebuilds the instance stream from scratch; invalidate the
        // draw_item instance cache so it re-uploads next time.
        self.cached_instance = None;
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
            let object_uniform = make_object_uniform(
                camera,
                object.matrix_world,
                &mesh.morph_target_influences,
            );
            let material_uniform = make_material_uniform(&scene.world, mesh.material);
            // v0.3.0: uniforms are staged in the pre-pass (`stage_uniforms`);
            // the batch binds them via the dynamic offset only.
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
        // Every item in the batch shares one material (`InstancedBatchKey`
        // includes the material handle), so one base-color texture bind group
        // serves the whole multi-draw. The storage shader binds it at group 2.
        let texture_bind_group = self.base_color_bind_group(&scene.world, items[0].material)?;
        render_pass.set_bind_group(2, &texture_bind_group, &[]);
        render_pass.set_vertex_buffer(0, first_gpu.vertex_buffer.slice(..));
        self.bind_morph_vertex_buffer(
            render_pass,
            first_gpu.morph_buffer.as_ref(),
            first_gpu.vertex_count,
        )?;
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
        // v0.3.0: write to the CPU staging ring (host memory), NOT a per-draw
        // queue.write_buffer. The ring is uploaded once per frame by
        // `flush_uniform_ring`, cutting N draw calls down to 1 buffer write.
        let object_offset = object_uniform_offset(slot) as usize;
        let material_offset = material_uniform_offset(slot) as usize;
        let object_bytes = bytemuck::bytes_of(object_uniform);
        let material_bytes = bytemuck::bytes_of(material_uniform);
        if object_offset + object_bytes.len() > self.uniform_ring.len()
            || material_offset + material_bytes.len() > self.uniform_ring.len()
        {
            return Err(RendererError::InvalidState(
                "uniform ring slot out of bounds".to_string(),
            ));
        }
        self.uniform_ring[object_offset..object_offset + object_bytes.len()]
            .copy_from_slice(object_bytes);
        self.uniform_ring[material_offset..material_offset + material_bytes.len()]
            .copy_from_slice(material_bytes);
        Ok(())
    }

    /// Uploads the staged uniform ring with a SINGLE `queue.write_buffer`.
    fn flush_uniform_ring(&mut self) -> Result<(), RendererError> {
        let buffer = self.dynamic_uniform_buffer.clone().ok_or_else(|| {
            RendererError::InvalidState("uniform buffer not initialised".to_string())
        })?;
        self.queue.write_buffer(&buffer, 0, &self.uniform_ring);
        Ok(())
    }

    /// Pre-pass: stages every item's uniforms into the CPU ring (no GPU work),
    /// then uploads the ring once. Called before the render pass so the single
    /// `write_buffer` is ordered ahead of all draws.
    fn stage_uniforms(
        &mut self,
        items: &[RenderItem],
        scene: &Scene,
        camera: &Camera,
        next_slot: &mut u32,
    ) -> Result<(), RendererError> {
        for item in items {
            let slot = *next_slot;
            let object = scene
                .world
                .object(item.object)
                .ok_or_else(|| RendererError::InvalidState("stale object handle".to_string()))?;
            let mesh = scene
                .world
                .mesh(item.mesh)
                .ok_or_else(|| RendererError::InvalidState("stale mesh handle".to_string()))?;
            let object_uniform = make_object_uniform(
                camera,
                object.matrix_world,
                &mesh.morph_target_influences,
            );
            let material_uniform = make_material_uniform(&scene.world, mesh.material);
            self.write_item_uniforms(slot, &object_uniform, &material_uniform)?;
            *next_slot = next_slot.checked_add(1).ok_or_else(|| {
                RendererError::InvalidState("dynamic uniform slot overflow".to_string())
            })?;
        }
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

    /// Returns the textured bind group for `material`'s `map` + `envMap`.
    ///
    /// Materials without a `map` (and stale texture handles) bind the shared
    /// 1×1 white fallback, so untextured draws multiply by `(1, 1, 1, 1)` and
    /// are byte-identical to the untextured path. Materials without an
    /// `envMap` bind the shared 1×1 black environment fallback; the shader
    /// gates IBL on `shading.y > 0.0`, so the black sample contributes
    /// exactly zero. Bind groups are cached per `(base_color, env_map)` handle
    /// pair and re-created when either texture version changes.
    fn base_color_bind_group(
        &mut self,
        world: &World,
        material: MaterialHandle,
    ) -> Result<BindGroup, RendererError> {
        let map = material_map_handle(world, material);
        let env_map = material_env_map_handle(world, material);
        let emissive_map = material_emissive_map_handle(world, material);
        self.texture_bind_group(world, map, env_map, emissive_map)
    }

    /// Shared implementation of [`Self::base_color_bind_group`] (the storage
    /// path calls it directly with the plan's captured handles).
    fn texture_bind_group(
        &mut self,
        world: &World,
        map: Option<TextureHandle>,
        env_map: Option<TextureHandle>,
        emissive_map: Option<TextureHandle>,
    ) -> Result<BindGroup, RendererError> {
        // No textures at all: the shared white-base / black-env / white-emissive
        // fallback.
        if map.is_none() && env_map.is_none() && emissive_map.is_none() {
            return self.white_bind_group();
        }
        let map_identity = map.and_then(|handle| world_texture_identity(world, handle));
        let env_identity = env_map.and_then(|handle| world_texture_identity(world, handle));
        let emissive_identity = emissive_map.and_then(|handle| world_texture_identity(world, handle));
        // A stale base-color handle cannot be recovered: use the white fallback.
        if map.is_some() && map_identity.is_none() {
            return self.white_bind_group();
        }
        let key: TextureBindingKey = (map, env_map, emissive_map);
        if let Some(binding) = self.texture_bind_groups.get(&key)
            && binding.map_identity == map_identity
            && binding.env_identity == env_identity
            && binding.emissive_identity == emissive_identity
        {
            return Ok(binding.bind_group.clone());
        }
        let Some(bind_group) =
            self.create_texture_bind_group(world, map, env_map, emissive_map)?
        else {
            return self.white_bind_group();
        };
        self.texture_bind_groups.insert(
            key,
            TextureBinding {
                map_identity,
                env_identity,
                emissive_identity,
                bind_group: bind_group.clone(),
            },
        );
        Ok(bind_group)
    }

    /// Creates the GPU textures + samplers + bind group for an optional
    /// base-color [`TextureHandle`], optional environment map and optional
    /// emissive map, or `None` when the base-color handle is not a 2D texture.
    ///
    /// A missing base color binds the shared 1×1 white texture; a missing (or
    /// unsupported) environment map binds the shared 1×1 black texture; a
    /// missing emissive map binds the shared 1×1 white texture (so
    /// `emissive * white == emissive`).
    fn create_texture_bind_group(
        &mut self,
        world: &World,
        map: Option<TextureHandle>,
        env_map: Option<TextureHandle>,
        emissive_map: Option<TextureHandle>,
    ) -> Result<Option<BindGroup>, RendererError> {
        let layout = self.texture_bind_group_layout.clone().ok_or_else(|| {
            RendererError::InvalidState("texture bind group layout not initialised".to_string())
        })?;
        let (view, sampler) = match map {
            Some(handle) => {
                if let Some(texture) = world.texture::<Texture>(handle) {
                    let gpu = upload_base_color_texture(&self.device, &self.queue, texture)?;
                    (gpu.view, base_color_sampler(&self.device, texture))
                } else if let Some(data_texture) = world.texture::<DataTexture>(handle) {
                    let gpu =
                        upload_base_color_data_texture(&self.device, &self.queue, data_texture)?;
                    (
                        gpu.view,
                        base_color_sampler(&self.device, &data_texture.texture),
                    )
                } else {
                    return Ok(None);
                }
            }
            None => self.white_resources()?,
        };
        let (env_view, env_sampler) = match env_map {
            Some(env_handle) => match self.env_bind_resources(world, env_handle)? {
                Some(resources) => resources,
                None => (self.black_env_view()?, self.env_fallback_sampler()?),
            },
            None => (self.black_env_view()?, self.env_fallback_sampler()?),
        };
        // Emissive map: level-0 upload only (no prefiltering needed — it is
        // sampled at UV, not by direction). Missing/unsupported -> white.
        let (emissive_view, emissive_sampler) = match emissive_map {
            Some(handle) => {
                if let Some(texture) = world.texture::<Texture>(handle) {
                    let gpu = upload_base_color_texture(&self.device, &self.queue, texture)?;
                    (gpu.view, base_color_sampler(&self.device, texture))
                } else if let Some(data_texture) = world.texture::<DataTexture>(handle) {
                    let gpu =
                        upload_base_color_data_texture(&self.device, &self.queue, data_texture)?;
                    (
                        gpu.view,
                        base_color_sampler(&self.device, &data_texture.texture),
                    )
                } else {
                    self.white_resources()?
                }
            }
            None => self.white_resources()?,
        };
        let bind_group = self.device.create_bind_group(&BindGroupDescriptor {
            label: Some("three-rs base color + env + emissive bg"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&env_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&env_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&emissive_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Sampler(&emissive_sampler),
                },
            ],
        });
        Ok(Some(bind_group))
    }

    /// Uploads the environment texture `handle` and returns its view +
    /// sampler. `None` when the handle is not a 2D image / data texture (e.g.
    /// a cube map, which this minimal IBL path does not support).
    fn env_bind_resources(
        &mut self,
        world: &World,
        handle: TextureHandle,
    ) -> Result<Option<(TextureView, Sampler)>, RendererError> {
        if let Some(texture) = world.texture::<Texture>(handle) {
            let Some(gpu) = self.upload_env_texture(texture)? else {
                return Ok(None);
            };
            let sampler = env_sampler(&self.device, texture);
            Ok(Some((gpu.view, sampler)))
        } else if let Some(data_texture) = world.texture::<DataTexture>(handle) {
            let Some(gpu) = self.upload_env_data_texture(data_texture)? else {
                return Ok(None);
            };
            let sampler = env_sampler(&self.device, &data_texture.texture);
            Ok(Some((gpu.view, sampler)))
        } else {
            Ok(None)
        }
    }

    /// Uploads an image-backed environment [`Texture`] with a full prefiltered
    /// mip chain (see [`upload_env_texture`]).
    fn upload_env_texture(
        &mut self,
        texture: &Texture,
    ) -> Result<Option<GpuTexture>, RendererError> {
        self.ensure_mipmap_generator();
        let generator = self
            .mipmap_generator
            .as_mut()
            .expect("mipmap generator is initialised");
        upload_env_texture(&self.device, &self.queue, texture, generator)
    }

    /// Uploads a [`DataTexture`] environment map with a full prefiltered mip
    /// chain (see [`upload_env_data_texture`]).
    fn upload_env_data_texture(
        &mut self,
        data_texture: &DataTexture,
    ) -> Result<Option<GpuTexture>, RendererError> {
        self.ensure_mipmap_generator();
        let generator = self
            .mipmap_generator
            .as_mut()
            .expect("mipmap generator is initialised");
        upload_env_data_texture(&self.device, &self.queue, data_texture, generator)
    }

    /// Creates the mipmap generator on first use, compiling the blit
    /// pipelines.
    fn ensure_mipmap_generator(&mut self) {
        if self.mipmap_generator.is_none() {
            let device = self.device.inner.clone();
            self.mipmap_generator = Some(MipmapGenerator::new(device, &self.queue));
        }
    }

    /// Returns the shared 1×1 black environment fallback view, creating it on
    /// first use.
    fn black_env_view(&mut self) -> Result<TextureView, RendererError> {
        if self.black_env_texture.is_none() {
            let descriptor = GpuTextureDescriptor::new(TextureFormat::Rgba8Unorm, TextureSize::one())
                .with_label("three-rs black env fallback");
            let gpu = GpuTexture::new(&self.device, &descriptor);
            gpu.write_rgba8(&self.queue, &[0u8; 4], 1, 1, false, 0, 0)
                .map_err(|error| {
                    RendererError::InvalidState(format!(
                        "black env fallback upload failed: {error}"
                    ))
                })?;
            self.black_env_texture = Some(gpu);
        }
        Ok(self
            .black_env_texture
            .as_ref()
            .expect("black env fallback is initialised")
            .view
            .clone())
    }

    /// Returns the shared linear sampler for the black environment fallback.
    fn env_fallback_sampler(&mut self) -> Result<Sampler, RendererError> {
        if let Some(sampler) = &self.env_fallback_sampler {
            return Ok(sampler.clone());
        }
        let sampler = self.device.create_sampler(&SamplerDescriptor {
            label: Some("three-rs env fallback sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            lod_min_clamp: 0.0,
            lod_max_clamp: 32.0,
            compare: None,
            anisotropy_clamp: 1,
            border_color: None,
        });
        self.env_fallback_sampler = Some(sampler.clone());
        Ok(sampler)
    }

    /// Returns the shared 1×1 white fallback texture view + sampler, creating
    /// them on first use (upstream `WebGPUTextureUtils._getDefaultTextureGPU`).
    fn white_resources(&mut self) -> Result<(TextureView, Sampler), RendererError> {
        if self.white_texture.is_none() {
            let descriptor = GpuTextureDescriptor::new(TextureFormat::Rgba8Unorm, TextureSize::one())
                .with_label("three-rs white fallback");
            let gpu = GpuTexture::new(&self.device, &descriptor);
            gpu.write_rgba8(&self.queue, &[255u8; 4], 1, 1, false, 0, 0)
                .map_err(|error| {
                    RendererError::InvalidState(format!("white fallback upload failed: {error}"))
                })?;
            self.white_texture = Some(gpu);
        }
        if self.white_sampler.is_none() {
            let sampler = self.device.create_sampler(&SamplerDescriptor {
                label: Some("three-rs white fallback sampler"),
                address_mode_u: wgpu::AddressMode::Repeat,
                address_mode_v: wgpu::AddressMode::Repeat,
                address_mode_w: wgpu::AddressMode::Repeat,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Nearest,
                lod_min_clamp: 0.0,
                lod_max_clamp: 0.0,
                compare: None,
                anisotropy_clamp: 1,
                border_color: None,
            });
            self.white_sampler = Some(sampler);
        }
        Ok((
            self.white_texture
                .as_ref()
                .expect("white fallback is initialised")
                .view
                .clone(),
            self.white_sampler
                .clone()
                .expect("white fallback sampler is initialised"),
        ))
    }

    /// Returns the shared 1×1 white fallback bind group, creating it on first
    /// use (upstream `WebGPUTextureUtils._getDefaultTextureGPU`). The
    /// environment slot binds the 1×1 black fallback so the always-present
    /// env bindings sample zero; the emissive slot binds the same white
    /// fallback so `emissive * white == emissive`.
    fn white_bind_group(&mut self) -> Result<BindGroup, RendererError> {
        if let Some(bind_group) = &self.white_bind_group {
            return Ok(bind_group.clone());
        }
        let layout = self.texture_bind_group_layout.clone().ok_or_else(|| {
            RendererError::InvalidState("texture bind group layout not initialised".to_string())
        })?;
        let (view, sampler) = self.white_resources()?;
        let env_view = self.black_env_view()?;
        let env_sampler = self.env_fallback_sampler()?;
        let bind_group = self.device.create_bind_group(&BindGroupDescriptor {
            label: Some("three-rs white fallback bg"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&env_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&env_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });
        self.white_bind_group = Some(bind_group.clone());
        Ok(bind_group)
    }

    /// Returns a zero-filled vertex buffer of at least `vertex_count` vertices
    /// (96 bytes each), recreating it when it must grow.
    ///
    /// The main / storage pipelines always declare the morph-target buffer at
    /// vertex slot 1, so every draw — including geometries without morph
    /// targets — must bind something there. Binding a shared zero buffer keeps
    /// the shader's `pos = position + 0 * influence` identity exact.
    fn morph_zero_buffer(&mut self, vertex_count: u32) -> Result<Buffer, RendererError> {
        if self.morph_zero_vertex_count < vertex_count || self.morph_zero_buffer.is_none() {
            let needed = u64::from(vertex_count)
                .checked_mul(MORPH_VERTEX_STRIDE)
                .ok_or_else(|| {
                    RendererError::InvalidState("morph zero buffer capacity overflow".to_string())
                })?;
            let size = needed.max(4);
            let buffer = self.device.create_buffer(&BufferDescriptor {
                label: Some("three-rs morph zero buffer"),
                size,
                usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let zeros = vec![0u8; size as usize];
            self.queue.write_buffer(&buffer, 0, &zeros);
            self.morph_zero_vertex_count = vertex_count;
            self.morph_zero_buffer = Some(buffer);
        }
        self.morph_zero_buffer
            .clone()
            .ok_or_else(|| RendererError::InvalidState("morph zero buffer not initialised".to_string()))
    }

    /// Binds vertex buffer slot 1 (morph-target deltas) for one draw.
    ///
    /// Geometries without morph targets bind the shared zero-filled buffer
    /// sized to the draw's vertex count.
    fn bind_morph_vertex_buffer(
        &mut self,
        render_pass: &mut RenderPass<'_>,
        morph_buffer: Option<&Buffer>,
        vertex_count: u32,
    ) -> Result<(), RendererError> {
        match morph_buffer {
            Some(buffer) => render_pass.set_vertex_buffer(1, buffer.slice(..)),
            None => {
                let buffer = self.morph_zero_buffer(vertex_count)?;
                render_pass.set_vertex_buffer(1, buffer.slice(..));
            }
        }
        self.draw_path_calls = self.draw_path_calls.wrapping_add(1);
        Ok(())
    }

    fn ensure_geometry(
        &mut self,
        handle: GeometryHandle,
        geometry: &BufferGeometry,
    ) -> Result<GeometryGpu, RendererError> {
        let positions = geometry
            .get_attribute("position")
            .ok_or_else(|| RendererError::InvalidState("geometry has no position attribute".to_string()))?;
        let normals = geometry.get_attribute("normal");
        let uvs = geometry.get_attribute("uv");
        let signature = GeometrySignature {
            uuid_hash: fnv1a_str(&geometry.uuid),
            position_version: positions.version(),
            normal_version: normals.map(|attribute| attribute.version()),
            uv_version: uvs.map(|attribute| attribute.version()),
            index_version: geometry.index().map(|index| index.version()),
            position_count: positions.count(),
            normal_count: normals.map(|attribute| attribute.count()),
            uv_count: uvs.map(|attribute| attribute.count()),
            index_count: geometry.index().map(|index| index.count()),
            morph_hash: morph_signature(geometry),
        };
        if let Some(gpu) = self.geometry_cache.get(&handle)
            && gpu.signature == signature
        {
            return Ok(gpu.clone());
        }
        let count = positions.count();

        let mut vertices = Vec::with_capacity(count as usize * 8);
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
            // UVs (TEXCOORD_0 -> "uv"); glTF's flip_y=false convention matches
            // wgpu's texture coordinates, so no V flip is applied.
            if let Some(uvs) = uvs
                && uvs.item_size() >= 2
            {
                vertices.push(uvs.get_x(index));
                vertices.push(uvs.get_y(index));
            } else {
                vertices.extend_from_slice(&[0.0, 0.0]);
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

        // Morph-target deltas: one interleaved (position, normal) pair per
        // target slot and vertex. `None` when the geometry has no morph
        // attributes (draws then bind the shared zero buffer).
        let morph_buffer = match morph_target_deltas(geometry, positions, normals, count) {
            Some(deltas) => {
                let buffer = self.device.create_buffer(&BufferDescriptor {
                    label: Some("three-rs morph target buffer"),
                    size: bytemuck::cast_slice::<f32, u8>(&deltas).len() as u64,
                    usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.queue
                    .write_buffer(&buffer, 0, bytemuck::cast_slice(&deltas));
                Some(buffer)
            }
            None => None,
        };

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
            morph_buffer,
            index_buffer,
            index_format,
            vertex_count: count,
            index_count,
            signature,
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
        MeshStandardMaterial,
        MeshPhysicalMaterial,
        MeshBasicMaterial,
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

/// Returns the base-color texture handle (`material.map`) for `handle`, or
/// `None` when the material has no map (or is an unmapped material type).
///
/// Mirrors [`material_color`]'s type-dispatch pattern.
fn material_map_handle(world: &World, handle: MaterialHandle) -> Option<TextureHandle> {
    macro_rules! try_map {
        ($($ty:ty),* $(,)?) => {
            $(
                if let Some(material) = world.material::<$ty>(handle) {
                    return material.parameters.map;
                }
            )*
        };
    }
    try_map!(
        MeshStandardMaterial,
        MeshPhysicalMaterial,
        MeshBasicMaterial,
        MeshLambertMaterial,
        MeshPhongMaterial,
        MeshToonMaterial,
        PointsMaterial,
        SpriteMaterial,
        LineBasicMaterial,
    );
    None
}

/// Returns the environment-map texture handle (`material.envMap`) for
/// `handle`, or `None` when the material has no env map (or is an unmapped /
/// unlit material type).
///
/// Only the metallic-roughness materials drive the PBR IBL path; every other
/// material falls back to the shared black environment (zero contribution).
fn material_env_map_handle(world: &World, handle: MaterialHandle) -> Option<TextureHandle> {
    macro_rules! try_env_map {
        ($($ty:ty),* $(,)?) => {
            $(
                if let Some(material) = world.material::<$ty>(handle) {
                    return material.parameters.env_map;
                }
            )*
        };
    }
    try_env_map!(MeshStandardMaterial, MeshPhysicalMaterial);
    None
}

/// Returns the emissive-map [`TextureHandle`] of `handle`'s material, or
/// `None` when the material has no emissive map (the shader then samples the
/// shared 1×1 white fallback, so `emissive * white == emissive`).
fn material_emissive_map_handle(world: &World, handle: MaterialHandle) -> Option<TextureHandle> {
    macro_rules! try_emissive_map {
        ($($ty:ty),* $(,)?) => {
            $(
                if let Some(material) = world.material::<$ty>(handle) {
                    return material.parameters.emissive_map;
                }
            )*
        };
    }
    try_emissive_map!(MeshStandardMaterial, MeshPhysicalMaterial);
    None
}

/// Returns the CPU version and UUID of the World texture `handle`, or `None`
/// when the handle is stale or does not address a 2D base-color texture.
fn world_texture_identity(world: &World, handle: TextureHandle) -> Option<(u32, three_core::Uuid)> {
    if let Some(texture) = world.texture::<Texture>(handle) {
        Some((texture.version, texture.uuid))
    } else {
        world
            .texture::<DataTexture>(handle)
            .map(|texture| (texture.texture.version, texture.texture.uuid))
    }
}

/// Builds the base-color sampler for `texture`.
///
/// The base-color bind group layout declares a *filtering* sampler, so the
/// sampler is always linear-filterable: nearest-filtered textures are
/// upgraded to linear (a WebGPU binding cannot express both sampler types at
/// one slot). Wrap modes come from the texture. Mipmaps are clamped to level
/// 0 because the minimal textured path uploads a single mip level.
fn base_color_sampler(device: &Device, texture: &Texture) -> Sampler {
    let mut descriptor = sampler_descriptor(texture);
    descriptor.mag_filter = wgpu::FilterMode::Linear;
    descriptor.min_filter = wgpu::FilterMode::Linear;
    descriptor.mipmap_filter = wgpu::MipmapFilterMode::Nearest;
    descriptor.lod_max_clamp = 0.0;
    device.create_sampler(&descriptor)
}

/// Uploads an image-backed base-color [`Texture`] to a single-mip GPU texture.
///
/// The renderer's minimal textured path does not run the mipmap generator, so
/// the texture is uploaded with exactly one mip level: the sampler's mipmap
/// filter then clamps to level 0 and the base image is always sampled.
fn upload_base_color_texture(
    device: &Device,
    queue: &wgpu::Queue,
    texture: &Texture,
) -> Result<GpuTexture, RendererError> {
    let format = texture_format(texture.format, texture.type_, texture.color_space).map_err(
        |error| RendererError::InvalidState(format!("unsupported base color texture: {error}")),
    )?;
    let size = TextureSize::from_texture(texture);
    let descriptor = GpuTextureDescriptor::new(format, size)
        .with_label(texture.name.as_str())
        .with_mipmaps(1);
    let gpu = GpuTexture::new(device, &descriptor);
    if let TextureData::Image(image) = texture.image() {
        gpu.write_dynamic_image(queue, image, texture.flip_y, texture.premultiply_alpha, 0, 0)
            .map_err(|error| {
                RendererError::InvalidState(format!("base color texture upload failed: {error}"))
            })?;
    }
    Ok(gpu)
}

/// Uploads a [`DataTexture`] to a single-mip GPU texture
/// (see [`upload_base_color_texture`]).
fn upload_base_color_data_texture(
    device: &Device,
    queue: &wgpu::Queue,
    data_texture: &DataTexture,
) -> Result<GpuTexture, RendererError> {
    let texture = &data_texture.texture;
    let format = texture_format(texture.format, texture.type_, texture.color_space).map_err(
        |error| RendererError::InvalidState(format!("unsupported base color texture: {error}")),
    )?;
    let size = TextureSize::from_data_texture(data_texture);
    let descriptor = GpuTextureDescriptor::new(format, size)
        .with_label(texture.name.as_str())
        .with_mipmaps(1);
    let gpu = GpuTexture::new(device, &descriptor);
    let bytes_per_texel = bytes_per_texel(format).ok_or_else(|| {
        RendererError::InvalidState(format!(
            "unsupported base color texture format: {format:?}"
        ))
    })?;
    let bytes_per_row = data_texture.width.saturating_mul(bytes_per_texel);
    gpu.write_texture(
        queue,
        &data_texture.data,
        TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(bytes_per_row),
            rows_per_image: None,
        },
        Extent3d {
            width: data_texture.width,
            height: data_texture.height,
            depth_or_array_layers: 1,
        },
        0,
        0,
    )
    .map_err(|error| {
        RendererError::InvalidState(format!("base color texture upload failed: {error}"))
    })?;
    Ok(gpu)
}

/// Builds the sampler for an environment map: linear minification /
/// magnification with a linear mipmap filter and the full LOD range, so the
/// shader can select the prefiltered mip by roughness.
fn env_sampler(device: &Device, texture: &Texture) -> Sampler {
    let mut descriptor = sampler_descriptor(texture);
    descriptor.mag_filter = wgpu::FilterMode::Linear;
    descriptor.min_filter = wgpu::FilterMode::Linear;
    descriptor.mipmap_filter = wgpu::MipmapFilterMode::Linear;
    descriptor.lod_min_clamp = 0.0;
    descriptor.lod_max_clamp = 32.0;
    device.create_sampler(&descriptor)
}

/// Uploads an image-backed environment [`Texture`] with a full prefiltered
/// mip chain.
///
/// The base level is uploaded from the decoded image (applying `flip_y` /
/// `premultiply_alpha` on the CPU), then the GPU mipmap blit generates every
/// remaining level. The resulting chain is sampled by the PBR shader as
/// equirectangular irradiance (max LOD) / radiance (roughness LOD).
///
/// Returns `Ok(None)` for texture data this minimal path cannot upload
/// (non-8-bit-RGBA formats, or a bare `TextureData::Data` without dimensions).
fn upload_env_texture(
    device: &Device,
    queue: &wgpu::Queue,
    texture: &Texture,
    generator: &mut MipmapGenerator,
) -> Result<Option<GpuTexture>, RendererError> {
    let format = texture_format(texture.format, texture.type_, texture.color_space).map_err(
        |error| RendererError::InvalidState(format!("unsupported env map texture: {error}")),
    )?;
    if !is_rgba8_format(format) {
        return Ok(None);
    }
    let size = TextureSize::from_texture(texture);
    let TextureData::Image(image) = texture.image() else {
        return Ok(None);
    };
    let mut gpu = create_env_gpu_texture(device, texture.name.as_str(), format, size);
    // `MipmapGenerator` selects its flip uniform from `GpuTexture::version`;
    // the CPU upload already applied `flip_y`, so force the no-flip blit.
    gpu.version = texture.version.max(1);
    gpu.write_dynamic_image(queue, image, texture.flip_y, texture.premultiply_alpha, 0, 0)
        .map_err(|error| {
            RendererError::InvalidState(format!("env map texture upload failed: {error}"))
        })?;
    generate_env_mipmaps(&gpu, generator, queue)?;
    Ok(Some(gpu))
}

/// Uploads a [`DataTexture`] environment map with a full prefiltered mip chain.
fn upload_env_data_texture(
    device: &Device,
    queue: &wgpu::Queue,
    data_texture: &DataTexture,
    generator: &mut MipmapGenerator,
) -> Result<Option<GpuTexture>, RendererError> {
    let texture = &data_texture.texture;
    let format = texture_format(texture.format, texture.type_, texture.color_space).map_err(
        |error| RendererError::InvalidState(format!("unsupported env map texture: {error}")),
    )?;
    if !is_rgba8_format(format) {
        return Ok(None);
    }
    let size = TextureSize::from_data_texture(data_texture);
    let mut gpu = create_env_gpu_texture(device, texture.name.as_str(), format, size);
    gpu.version = texture.version.max(1);
    let bytes_per_row = data_texture.width.saturating_mul(4);
    gpu.write_texture(
        queue,
        &data_texture.data,
        TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(bytes_per_row),
            rows_per_image: None,
        },
        Extent3d {
            width: data_texture.width,
            height: data_texture.height,
            depth_or_array_layers: 1,
        },
        0,
        0,
    )
    .map_err(|error| {
        RendererError::InvalidState(format!("env map texture upload failed: {error}"))
    })?;
    generate_env_mipmaps(&gpu, generator, queue)?;
    Ok(Some(gpu))
}

/// Creates the GPU texture for an environment map: a full mip chain
/// (`floor(log2(max_dim)) + 1` levels) with the usages required by the mipmap
/// blit (`TEXTURE_BINDING | COPY_DST | COPY_SRC | RENDER_ATTACHMENT`).
fn create_env_gpu_texture(
    device: &Device,
    label: &str,
    format: TextureFormat,
    size: TextureSize,
) -> GpuTexture {
    let mip_levels = get_mip_levels(&[], size.width, size.height);
    let descriptor = GpuTextureDescriptor::new(format, size)
        .with_label(label)
        .with_mipmaps(mip_levels)
        .with_usage(
            TextureUsages::TEXTURE_BINDING
                | TextureUsages::COPY_DST
                | TextureUsages::COPY_SRC
                | TextureUsages::RENDER_ATTACHMENT,
        );
    GpuTexture::new(device, &descriptor)
}

/// Generates the prefiltered mip chain after the base level upload.
///
/// A 1×1 texture has a single level and is already fully filtered.
fn generate_env_mipmaps(
    gpu: &GpuTexture,
    generator: &mut MipmapGenerator,
    queue: &wgpu::Queue,
) -> Result<(), RendererError> {
    if gpu.mip_level_count <= 1 {
        return Ok(());
    }
    gpu.generate_mipmaps(generator, queue)
        .map_err(|error| {
            RendererError::InvalidState(format!("env map mipmap generation failed: {error}"))
        })
}

/// Fast 64-bit FNV-1a hash of a string (used for cache fingerprints).
fn fnv1a_str(value: &str) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &byte in value.as_bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Returns the base `BufferGeometry` for either supported geometry resource type.
fn geometry_view(world: &World, handle: GeometryHandle) -> Option<&BufferGeometry> {
    if let Some(geometry) = world.geometry::<BufferGeometry>(handle) {
        return Some(geometry);
    }
    world
        .geometry::<InstancedBufferGeometry>(handle)
        .map(|geometry| &geometry.geometry)
}

/// Returns the mesh's morph-target influences (empty when the handle is stale).
fn mesh_morph_influences(world: &World, mesh: MeshHandle) -> &[f32] {
    world
        .mesh(mesh)
        .map_or(&[], |mesh| mesh.morph_target_influences.as_slice())
}

/// Builds the object uniform for `model` and `camera`.
///
/// `morph_influences` are the mesh's morph-target weights (Three.js
/// `morphTargetInfluences`); the first four are packed into the uniform's
/// `morph_influences` vec4 (zero-padded), matching the shader's four target
/// slots.
fn make_object_uniform(camera: &Camera, model: Matrix4, morph_influences: &[f32]) -> ObjectUniform {
    let mut model_view = Matrix4::identity();
    model_view.multiply_matrices(&camera.matrix_world_inverse, &model);
    let mut influences = [0.0f32; 4];
    for (slot, influence) in morph_influences.iter().take(4).enumerate() {
        influences[slot] = *influence;
    }
    // World-space normals require the inverse transpose of the model's upper
    // 3x3 so non-uniform scales and mirrored (negative determinant) transforms
    // do not skew or invert lighting. Translation-only models keep the identity
    // normal matrix, which is the common hot path.
    let e = &model.elements;
    let normal = if e[0] == 1.0
        && e[1] == 0.0
        && e[2] == 0.0
        && e[4] == 0.0
        && e[5] == 1.0
        && e[6] == 0.0
        && e[8] == 0.0
        && e[9] == 0.0
        && e[10] == 1.0
    {
        let mut identity = Matrix4::identity();
        identity.elements[12] = e[12];
        identity.elements[13] = e[13];
        identity.elements[14] = e[14];
        identity
    } else {
        let mut normal3 = Matrix3::IDENTITY;
        normal3.get_normal_matrix(&model);
        let n = &normal3.elements;
        let mut normal = Matrix4::identity();
        normal.elements[0] = n[0];
        normal.elements[1] = n[1];
        normal.elements[2] = n[2];
        normal.elements[4] = n[3];
        normal.elements[5] = n[4];
        normal.elements[6] = n[5];
        normal.elements[8] = n[6];
        normal.elements[9] = n[7];
        normal.elements[10] = n[8];
        normal
    };
    ObjectUniform {
        model,
        model_view,
        normal,
        color: Vector4::new(1.0, 1.0, 1.0, 1.0),
        morph_influences: Vector4::new(
            influences[0],
            influences[1],
            influences[2],
            influences[3],
        ),
    }
}

/// Builds the material uniform for `handle`, reading the metallic-roughness
/// shading parameters from the concrete material type.
///
/// `MeshStandardMaterial` / `MeshPhysicalMaterial` drive the PBR path;
/// `MeshBasicMaterial` is flagged unlit; every other material falls back to a
/// diffuse-only standard surface (roughness 1, metalness 0).
fn make_material_uniform(world: &World, handle: MaterialHandle) -> MaterialUniform {
    macro_rules! try_pbr {
        ($($ty:ty),* $(,)?) => {
            $(
                if let Some(material) = world.material::<$ty>(handle) {
                    let p = &material.parameters;
                    return MaterialUniform {
                        color: Vector4::new(p.color.r, p.color.g, p.color.b, p.opacity),
                        emissive: Vector4::new(
                            p.emissive.r * p.emissive_intensity,
                            p.emissive.g * p.emissive_intensity,
                            p.emissive.b * p.emissive_intensity,
                            1.0,
                        ),
                        roughness_metalness: Vector2::new(p.roughness, p.metalness),
                        opacity_alpha_test: Vector2::new(p.opacity, p.alpha_test),
                        shading: Vector4::new(0.0, p.env_map_intensity, 0.0, 0.0),
                    };
                }
            )*
        };
    }
    try_pbr!(MeshStandardMaterial, MeshPhysicalMaterial);
    if let Some(material) = world.material::<MeshBasicMaterial>(handle) {
        let p = &material.parameters;
        return MaterialUniform {
            color: Vector4::new(p.color.r, p.color.g, p.color.b, p.opacity),
            emissive: Vector4::new(0.0, 0.0, 0.0, 1.0),
            roughness_metalness: Vector2::new(1.0, 0.0),
            opacity_alpha_test: Vector2::new(p.opacity, p.alpha_test),
            shading: Vector4::new(1.0, 1.0, 0.0, 0.0),
        };
    }
    make_material_uniform_from_color(material_color(world, handle))
}

/// Builds a material uniform from an already-resolved base colour.
///
/// Used as the fallback for materials without metallic-roughness parameters
/// (`ShaderMaterial` and unmapped handles): a diffuse-only standard surface.
fn make_material_uniform_from_color(colour: Color) -> MaterialUniform {
    MaterialUniform {
        color: Vector4::new(colour.r, colour.g, colour.b, 1.0),
        emissive: Vector4::new(0.0, 0.0, 0.0, 1.0),
        roughness_metalness: Vector2::new(1.0, 0.0),
        opacity_alpha_test: Vector2::new(1.0, 0.0),
        shading: Vector4::new(0.0, 1.0, 0.0, 0.0),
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
    draw_range_for(mesh.draw_range, geometry.draw_range, item, total)
}

/// `draw_range` with the mesh and geometry ranges passed explicitly so hot
/// loops can cache them without re-downcasting resources.
fn draw_range_for(
    mesh_range: (u32, u32),
    geometry_range: (u32, u32),
    item: &RenderItem,
    total: u32,
) -> (u32, u32) {
    let (start, count) = if let Some(group) = item.group {
        (group.start, group.count)
    } else if mesh_range != (0, u32::MAX) {
        mesh_range
    } else {
        geometry_range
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
/// Feeds `value` into a cache fingerprint hash.
fn mix_hash(mut hash: u64, value: u64) -> u64 {
    hash ^= value.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    hash.rotate_left(27).wrapping_mul(0x3c79_ac49_2ba7_b653)
}

/// Fingerprints an instance attribute's layout, version and backing allocation.
fn attribute_fingerprint(attribute: &Attribute) -> u64 {
    macro_rules! buffer_fingerprint {
        ($buffer:expr) => {{
            let buffer = $buffer;
            let mut hash = mix_hash(
                buffer.version as u64,
                buffer.count() as u64,
            );
            hash = mix_hash(hash, buffer.array.as_ptr() as usize as u64);
            mix_hash(hash, buffer.item_size as u64)
        }};
    }
    match attribute {
        Attribute::F32(buffer) => buffer_fingerprint!(buffer),
        Attribute::V2(buffer) => buffer_fingerprint!(buffer),
        Attribute::V3(buffer) => buffer_fingerprint!(buffer),
        Attribute::V4(buffer) => buffer_fingerprint!(buffer),
        Attribute::U8(buffer) => buffer_fingerprint!(buffer),
        Attribute::U16(buffer) => buffer_fingerprint!(buffer),
        Attribute::U32(buffer) => buffer_fingerprint!(buffer),
        Attribute::I8(buffer) => buffer_fingerprint!(buffer),
        Attribute::I16(buffer) => buffer_fingerprint!(buffer),
        Attribute::I32(buffer) => buffer_fingerprint!(buffer),
        Attribute::NormU8(buffer) => buffer_fingerprint!(buffer),
        Attribute::NormU16(buffer) => buffer_fingerprint!(buffer),
        Attribute::Interleaved(attribute) => {
            let data = &attribute.data;
            let mut hash = mix_hash(data.version as u64, data.array.len() as u64);
            hash = mix_hash(hash, data.array.as_ptr() as usize as u64);
            mix_hash(
                hash,
                ((attribute.item_size as u64) << 32) | u64::from(attribute.offset),
            )
        }
    }
}

/// Fingerprints the morph-target attributes uploaded by
/// [`morph_target_deltas`]: the target count, each attribute's version and
/// backing allocation, and `morph_targets_relative`. Returns `0` when the
/// geometry has no morph targets (so the signature is stable across scenes
/// that reuse an arena slot).
fn morph_signature(geometry: &BufferGeometry) -> u64 {
    let mut hash = mix_hash(0, u64::from(geometry.morph_targets_relative));
    let mut targets = 0u64;
    for key in ["position", "normal"] {
        hash = mix_hash(hash, fnv1a_str(key));
        match geometry.morph_attributes.get(key) {
            Some(attributes) => {
                targets = targets.max(attributes.len() as u64);
                hash = mix_hash(hash, attributes.len() as u64);
                for attribute in attributes.iter().take(MORPH_TARGET_SLOTS) {
                    hash = mix_hash(hash, attribute_fingerprint(attribute));
                }
            }
            None => {
                // Distinguish "absent" from "present but empty".
                hash = mix_hash(hash, u64::MAX);
            }
        }
    }
    if targets == 0 {
        return 0;
    }
    mix_hash(hash, targets)
}

/// Builds the interleaved morph-target delta stream for vertex buffer slot 1:
/// for each vertex, [`MORPH_TARGET_SLOTS`] × (position delta, normal delta).
/// Returns `None` when the geometry has no morph targets.
///
/// Delta rule (three.js `morphtarget_vertex.glsl`): with
/// `morph_targets_relative == false` the attribute holds absolute target
/// values, so `delta = target - base`; otherwise the attribute is already a
/// relative offset. Missing targets / attributes upload zeros, and a missing
/// base normal defaults to `(0, 1, 0)` — the same fallback as the base vertex
/// buffer. Targets past [`MORPH_TARGET_SLOTS`] are ignored: four targets use
/// 11 of the 16 `max_vertex_attributes` slots (3 base + 8 morph).
fn morph_target_deltas(
    geometry: &BufferGeometry,
    positions: &Attribute,
    normals: Option<&Attribute>,
    count: u32,
) -> Option<Vec<f32>> {
    let morph_positions = geometry.morph_attributes.get("position");
    let morph_normals = geometry.morph_attributes.get("normal");
    let target_count = morph_positions
        .map_or(0, Vec::len)
        .max(morph_normals.map_or(0, Vec::len));
    if target_count == 0 {
        return None;
    }
    let slots = target_count.min(MORPH_TARGET_SLOTS);
    let relative = geometry.morph_targets_relative;
    let mut deltas = vec![0.0f32; count as usize * MORPH_TARGET_SLOTS * 6];
    for index in 0..count {
        let base = [
            positions.get_x(index),
            positions.get_y(index),
            positions.get_z(index),
        ];
        let normal = normals.map_or([0.0, 1.0, 0.0], |attribute| {
            [
                attribute.get_x(index),
                attribute.get_y(index),
                attribute.get_z(index),
            ]
        });
        let vertex = index as usize * MORPH_TARGET_SLOTS * 6;
        for slot in 0..slots {
            let offset = vertex + slot * 6;
            if let Some(attribute) = morph_positions.and_then(|targets| targets.get(slot))
                && index < attribute.count()
                && attribute.item_size() >= 3
            {
                for component in 0..3 {
                    let value = attribute.get_component(index, component);
                    let base_value = if relative { 0.0 } else { base[component as usize] };
                    deltas[offset + component as usize] = value - base_value;
                }
            }
            if let Some(attribute) = morph_normals.and_then(|targets| targets.get(slot))
                && index < attribute.count()
                && attribute.item_size() >= 3
            {
                for component in 0..3 {
                    let value = attribute.get_component(index, component);
                    let base_value = if relative { 0.0 } else { normal[component as usize] };
                    deltas[offset + 3 + component as usize] = value - base_value;
                }
            }
        }
    }
    Some(deltas)
}

/// Builds a cache key for the single-item instance stream, returning `None`
/// when the geometry has no `instanceMatrix` attribute.
fn single_instance_cache_key(
    world: &World,
    geometry_handle: GeometryHandle,
    instance_count: u32,
) -> Option<u64> {
    let geometry = geometry_view(world, geometry_handle)?;
    let matrices = geometry.get_attribute("instanceMatrix")?;
    let mut hash = fnv1a_str(&geometry.uuid);
    let raw = geometry_handle.get();
    hash = mix_hash(hash, u64::from(raw.index));
    hash = mix_hash(hash, u64::from(raw.generation));
    hash = mix_hash(hash, u64::from(instance_count));
    hash = mix_hash(hash, attribute_fingerprint(matrices));
    if let Some(colors) = geometry.get_attribute("instanceColor") {
        hash = mix_hash(hash, attribute_fingerprint(colors));
    }
    Some(hash)
}

/// Collects per-instance matrices and optional colours for `instance_count`,
/// appending into `data` without allocating a temporary `Vec`.
fn collect_instance_data_for_geometry(
    world: &World,
    geometry_handle: GeometryHandle,
    instance_count: u32,
    data: &mut Vec<InstanceData>,
) {
    let Some(geometry) = geometry_view(world, geometry_handle) else {
        return;
    };
    let matrices = geometry.get_attribute("instanceMatrix");
    let colors = geometry.get_attribute("instanceColor");
    data.reserve(instance_count as usize);
    // Fast path for the standard Float32x16 instance matrix stream: copy the
    // 16-float rows directly instead of per-component enum dispatch.
    if let Some(Attribute::F32(matrices)) = matrices
        && matrices.item_size == 16
        && matrices.array.len() >= instance_count as usize * 16
    {
        let has_colors = colors.is_some();
        for index in 0..instance_count {
            let start = index as usize * 16;
            let mut elements = [0.0f32; 16];
            elements.copy_from_slice(&matrices.array[start..start + 16]);
            let mut instance = InstanceData::from_matrix(Matrix4::from_array(&elements));
            if has_colors
                && let Some(color) = read_instance_color(colors, index)
            {
                instance.color = color;
            }
            data.push(instance);
        }
        return;
    }
    for index in 0..instance_count {
        let matrix = read_instance_matrix(matrices, index).unwrap_or(Matrix4::IDENTITY);
        let mut instance = InstanceData::from_matrix(matrix);
        if let Some(color) = read_instance_color(colors, index) {
            instance.color = color;
        }
        data.push(instance);
    }
}

fn collect_instance_data(
    world: &World,
    mesh: &three_core::Mesh,
    instance_count: u32,
) -> Vec<InstanceData> {
    let Some(geometry) = geometry_view(world, mesh.geometry) else {
        return Vec::new();
    };
    let mut data = Vec::with_capacity(instance_count as usize);
    let matrices = geometry.get_attribute("instanceMatrix");
    let colors = geometry.get_attribute("instanceColor");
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

/// Returns `true` when an interleaved view can be indexed without reading
/// outside its backing array.
fn interleaved_layout_is_valid(
    attribute: &three_geometries::InterleavedBufferAttribute,
    item_size: u32,
) -> bool {
    attribute.item_size == item_size
        && attribute.data.stride >= item_size
        && attribute.offset <= attribute.data.stride - item_size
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
                let row = base + (component / 4) as u32;
                *element = attribute.get_component(row, (component % 4) as u32);
            }
            Some(Matrix4::from_array(&elements))
        }
        Attribute::Interleaved(attribute) if interleaved_layout_is_valid(attribute, 16) => {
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
        Attribute::Interleaved(attribute) if interleaved_layout_is_valid(attribute, 3) => {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline_cache::{LayoutKey, PipelineKey};
    use crate::render_list::RenderItem;
    use three_core::{CameraHandle, MeshHandle, ObjectHandle, ObjectKind};
    use three_geometries::{Attribute, BufferGeometry, IndexArray};
    use three_materials::{
        MeshBasicMaterial, MeshBasicMaterialParameters, MeshStandardMaterialParameters,
    };
    use three_math::{Color, ColorSpace, Matrix4};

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

    // --- global light uniform -------------------------------------------------

    #[test]
    fn light_uniform_defaults_match_hard_coded_lighting() {
        // The defaults must reproduce the historical shader constants exactly
        // (ambient 0.45 / key 0.75 / fill 0.3) so existing scenes — and the
        // hdr_tests CPU parity reference — are unchanged. The directions are
        // the historical hard-coded key/fill normals, normalized.
        let light = LightUniform::default();
        assert_eq!(light.ambient, 0.45);
        assert_eq!(light.key_intensity, 0.75);
        assert_eq!(light.fill_intensity, 0.3);
        assert_eq!(light.pad, 0.0);
        let key_len = light
            .key_direction
            .iter()
            .map(|c| c * c)
            .sum::<f32>()
            .sqrt();
        let fill_len = light
            .fill_direction
            .iter()
            .map(|c| c * c)
            .sum::<f32>()
            .sqrt();
        assert!((key_len - 1.0).abs() < 1e-5, "key direction must be normalized");
        assert!((fill_len - 1.0).abs() < 1e-5, "fill direction must be normalized");
        assert_eq!(light.key_color, [1.0, 1.0, 1.0]);
        assert_eq!(light.fill_color, [1.0, 1.0, 1.0]);
        assert_eq!(light.ambient_color, [1.0, 1.0, 1.0]);
        assert_eq!(LightUniform::SIZE, 96);
        assert_eq!(size_of::<LightUniform>(), LightUniform::SIZE);
        assert_eq!(align_of::<LightUniform>(), 16);
        assert_eq!(bytemuck::bytes_of(&light).len(), LightUniform::SIZE);
    }

    #[test]
    fn light_setters_mark_dirty_and_upload() {
        let mut renderer = WebGpuRenderer::new_headless(64, 64).expect("headless renderer");
        // Freshly constructed renderers upload on the first frame.
        assert!(renderer.light_dirty);
        renderer.upload_light_uniform();
        assert!(!renderer.light_dirty, "upload clears the dirty flag");
        // No buffer yet (nothing rendered), so the upload is a no-op.
        assert!(renderer.light_buffer.is_none());

        renderer.set_ambient(0.1);
        renderer.set_key_intensity(1.5);
        renderer.set_fill_intensity(0.2);
        assert_eq!(renderer.light_uniform().ambient, 0.1);
        assert_eq!(renderer.light_uniform().key_intensity, 1.5);
        assert_eq!(renderer.light_uniform().fill_intensity, 0.2);
        assert!(renderer.light_dirty, "setters mark the uniform dirty");
    }

    #[test]
    fn light_setters_are_uploaded_on_render() {
        let mut renderer = WebGpuRenderer::new_headless(64, 64).expect("headless renderer");
        let (scene, camera_handle) = build_test_scene();
        let camera = scene.camera(camera_handle);
        // First render creates the light buffer and uploads the defaults.
        renderer.render(&scene, camera).expect("render");
        assert!(renderer.light_buffer.is_some());
        assert!(!renderer.light_dirty);
        // A setter change is uploaded by the next render.
        renderer.set_ambient(0.0);
        assert!(renderer.light_dirty);
        renderer.render(&scene, camera).expect("render");
        assert!(!renderer.light_dirty);
    }

    #[test]
    fn test_vertex_layout_position_normal_uv() {
        let layout = VertexLayout::new().with_buffer(
            VertexBufferLayout::new(32, VertexStepMode::Vertex)
                .with_attribute(VertexAttribute {
                    format: VertexFormat::Float32x3,
                    offset: 0,
                    shader_location: 0,
                })
                .with_attribute(VertexAttribute {
                    format: VertexFormat::Float32x3,
                    offset: 12,
                    shader_location: 1,
                })
                .with_attribute(VertexAttribute {
                    format: VertexFormat::Float32x2,
                    offset: 24,
                    shader_location: 2,
                }),
        );
        assert_eq!(layout.buffers.len(), 1);
        assert_eq!(layout.buffers[0].array_stride, 32);
        assert_eq!(layout.buffers[0].attributes.len(), 3);
        assert_eq!(layout.buffers[0].attributes[0].shader_location, 0);
        assert_eq!(layout.buffers[0].attributes[0].offset, 0);
        assert_eq!(layout.buffers[0].attributes[1].shader_location, 1);
        assert_eq!(layout.buffers[0].attributes[1].offset, 12);
        assert_eq!(layout.buffers[0].attributes[2].shader_location, 2);
        assert_eq!(layout.buffers[0].attributes[2].offset, 24);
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

    /// Builds a scene with one procedural primitive mesh, mirroring the JS
    /// bridge's `Scene::add` path (the geometry is cloned on insert).
    fn build_primitive_scene(geometry: BufferGeometry) -> (Scene, CameraHandle) {
        let mut scene = Scene::new();
        let geometry_handle = scene.world.insert_geometry(geometry);
        let material = MeshBasicMaterial::new(MeshBasicMaterialParameters {
            color: Color::new_hex(0x00_ff_00),
            ..Default::default()
        });
        let material_handle = scene.world.insert_material(material);
        let mesh_handle = scene.create_mesh(geometry_handle, material_handle);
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
        let matrix_world = scene.world.object(object_handle).unwrap().matrix_world;
        scene
            .world
            .camera_mut(camera_handle)
            .unwrap()
            .update_matrix_world_inverse(&matrix_world);
        (scene, camera_handle)
    }

    /// Regression: a procedural `BoxGeometry` (indexed, six material groups)
    /// must render when added through the same clone path the JS bridge uses.
    #[test]
    fn test_renderer_render_procedural_box() {
        let Some(mut renderer) = headless_renderer() else {
            return;
        };
        let box_geometry = three_geometries::BoxGeometry::new(
            three_geometries::BoxGeometryParameters::default(),
        );
        // The bridge clones the inner BufferGeometry on `Scene::add`.
        let geometry = box_geometry.geometry.clone();
        let (scene, camera_handle) = build_primitive_scene(geometry);
        let camera = scene.camera(camera_handle);
        renderer.render(&scene, camera).expect("render");
        let frame = renderer.capture_frame().expect("capture frame");
        assert!(
            !frame.is_blank(0),
            "procedural box must render (calls={}, draws={})",
            renderer.info.render.calls,
            renderer.info.render.draw_calls
        );
    }

    /// Control: a non-indexed, group-less custom geometry must render.
    #[test]
    fn test_renderer_render_custom_geometry() {
        let Some(mut renderer) = headless_renderer() else {
            return;
        };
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
        let (scene, camera_handle) = build_primitive_scene(geometry);
        let camera = scene.camera(camera_handle);
        renderer.render(&scene, camera).expect("render");
        let frame = renderer.capture_frame().expect("capture frame");
        assert!(
            !frame.is_blank(0),
            "custom geometry must render (calls={}, draws={})",
            renderer.info.render.calls,
            renderer.info.render.draw_calls
        );
    }

    /// Builds a scene with one quad whose single morph target translates it by
    /// `+1` in x. Returns the scene, camera and mesh handle so the test can
    /// drive `morph_target_influences`.
    ///
    /// With `relative == false` the morph attribute holds absolute target
    /// values (the three.js default); with `relative == true` it holds deltas.
    fn build_morph_quad_scene(relative: bool) -> (Scene, CameraHandle, MeshHandle) {
        let mut scene = Scene::new();
        let half = 0.5f32;
        let positions = vec![
            [-half, -half, 0.0],
            [half, -half, 0.0],
            [-half, half, 0.0],
            [half, -half, 0.0],
            [half, half, 0.0],
            [-half, half, 0.0],
        ];
        let morph: Vec<[f32; 3]> = positions
            .iter()
            .map(|position| {
                if relative {
                    [1.0, 0.0, 0.0]
                } else {
                    [position[0] + 1.0, position[1], position[2]]
                }
            })
            .collect();
        let mut geometry = BufferGeometry::new();
        geometry.set_attribute("position", Attribute::v3(positions));
        geometry.set_attribute("normal", Attribute::v3(vec![[0.0, 0.0, 1.0]; 6]));
        geometry
            .morph_attributes
            .insert("position".to_string(), vec![Attribute::v3(morph)]);
        geometry.morph_targets_relative = relative;
        geometry.compute_bounding_sphere();
        let geometry_handle = scene.world.insert_geometry(geometry);
        let material_handle = scene.world.insert_material(MeshBasicMaterial::new(
            MeshBasicMaterialParameters {
                color: Color::new_hex(0x00_ff_00),
                ..Default::default()
            },
        ));
        let mesh_handle = scene.create_mesh(geometry_handle, material_handle);
        scene.add(mesh_handle);
        // The morph moves the quad outside its (unmorphed) bounding sphere.
        scene.object_mut(mesh_handle.into()).frustum_culled = false;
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
        let matrix_world = scene.world.object(object_handle).unwrap().matrix_world;
        scene
            .world
            .camera_mut(camera_handle)
            .unwrap()
            .update_matrix_world_inverse(&matrix_world);
        (scene, camera_handle, mesh_handle)
    }

    /// Morph targets must actually move vertices: influence 0 is the bind
    /// pose, influence 1 applies the target delta. Both the absolute
    /// (`morphTargetsRelative = false`) and relative glTF modes are covered.
    #[test]
    fn morph_target_influence_changes_render() {
        for relative in [false, true] {
            let Some(mut renderer) = headless_renderer() else {
                return;
            };
            let (mut scene, camera_handle, mesh_handle) = build_morph_quad_scene(relative);
            let geometry_handle = scene.world.mesh(mesh_handle).unwrap().geometry;

            // Bind pose (no influences at all).
            renderer
                .render(&scene, scene.camera(camera_handle))
                .expect("bind pose render");
            let bind_pose = renderer.capture_frame().expect("bind pose frame");
            assert!(
                !bind_pose.is_blank(0),
                "bind pose must render (relative={relative})"
            );
            let has_morph_buffer = renderer
                .geometry_cache
                .get(&geometry_handle)
                .expect("geometry must be uploaded")
                .morph_buffer
                .is_some();
            assert!(
                has_morph_buffer,
                "morph geometry must upload a morph buffer (relative={relative})"
            );

            // An explicit zero influence is byte-identical to the bind pose.
            scene.mesh_mut(mesh_handle).morph_target_influences = vec![0.0];
            renderer
                .render(&scene, scene.camera(camera_handle))
                .expect("zero influence render");
            let zero = renderer.capture_frame().expect("zero influence frame");
            assert_eq!(
                bind_pose.rgba, zero.rgba,
                "influence 0 must equal the bind pose (relative={relative})"
            );

            // Full influence must move the quad.
            scene.mesh_mut(mesh_handle).morph_target_influences = vec![1.0];
            renderer
                .render(&scene, scene.camera(camera_handle))
                .expect("influence render");
            let full = renderer.capture_frame().expect("influence frame");
            assert!(
                bind_pose.rgba != full.rgba,
                "influence 1 must change the pixels (relative={relative})"
            );
            assert!(
                !full.is_blank(0),
                "morphed quad must still render (relative={relative})"
            );
        }
    }

    /// The delta rule (three.js `morphtarget_vertex.glsl`): absolute targets
    /// subtract the base attribute, relative targets are used verbatim.
    /// Missing targets / attributes upload zeros, and targets past the
    /// four-slot cap are dropped.
    #[test]
    fn morph_target_deltas_relative_and_absolute() {
        fn build(relative: bool) -> BufferGeometry {
            let mut geometry = BufferGeometry::new();
            geometry.set_attribute(
                "position",
                Attribute::v3(vec![[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]]),
            );
            geometry.set_attribute(
                "normal",
                Attribute::v3(vec![[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]),
            );
            let target: Vec<[f32; 3]> = vec![[1.0, 0.0, 0.0], [3.0, 2.0, 3.0]];
            geometry
                .morph_attributes
                .insert("position".to_string(), vec![Attribute::v3(target)]);
            geometry
                .morph_attributes
                .insert(
                    "normal".to_string(),
                    vec![Attribute::v3(vec![
                        [0.0, 0.0, 0.0],
                        [0.0, -1.0, 0.0],
                    ])],
                );
            geometry.morph_targets_relative = relative;
            geometry
        }
        for relative in [false, true] {
            let geometry = build(relative);
            let deltas = morph_target_deltas(
                &geometry,
                geometry.get_attribute("position").unwrap(),
                geometry.get_attribute("normal"),
                2,
            )
            .expect("morph deltas");
            // 2 vertices x 4 target slots x (position + normal) vec3s.
            assert_eq!(deltas.len(), 2 * 4 * 6);
            // Vertex 0, slot 0: position delta then normal delta.
            let vertex0 = if relative {
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            } else {
                [1.0, 0.0, 0.0, 0.0, 0.0, -1.0]
            };
            assert_eq!(
                &deltas[0..6],
                vertex0.as_slice(),
                "relative={relative}"
            );
            // Vertex 1, slot 0.
            let vertex1 = if relative {
                [3.0, 2.0, 3.0, 0.0, -1.0, 0.0]
            } else {
                [2.0, 0.0, 0.0, 0.0, -2.0, 0.0]
            };
            assert_eq!(
                &deltas[24..30],
                vertex1.as_slice(),
                "relative={relative}"
            );
            // Slots 1-3 are zero-padded for both vertices.
            let zeros = [0.0f32; 18];
            assert_eq!(
                &deltas[6..24],
                zeros.as_slice(),
                "relative={relative}"
            );
            assert_eq!(
                &deltas[30..48],
                zeros.as_slice(),
                "relative={relative}"
            );
        }
    }

    /// A geometry without morph attributes uploads no morph buffer; a
    /// normal-only morph target still produces one.
    #[test]
    fn morph_target_deltas_absent_and_normal_only() {
        let mut geometry = BufferGeometry::new();
        geometry.set_attribute(
            "position",
            Attribute::v3(vec![[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]),
        );
        assert_eq!(
            morph_target_deltas(
                &geometry,
                geometry.get_attribute("position").unwrap(),
                None,
                2
            ),
            None
        );
        geometry
            .morph_attributes
            .insert("normal".to_string(), vec![Attribute::v3(vec![
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
            ])]);
        let deltas = morph_target_deltas(
            &geometry,
            geometry.get_attribute("position").unwrap(),
            None,
            2,
        )
        .expect("normal-only morph deltas");
        // The default base normal is (0, 1, 0), so the absolute normal delta
        // is (0, -1, 1) for both vertices.
        assert_eq!(deltas.len(), 2 * 4 * 6);
        let expected = [0.0f32, 0.0, 0.0, 0.0, -1.0, 1.0];
        assert_eq!(&deltas[0..6], expected.as_slice());
        assert_eq!(&deltas[24..30], expected.as_slice());
    }

    /// The morph-target vertex buffer layout: 96-byte stride, eight Float32x3
    /// attributes at locations 3-10, interleaved (position, normal) per slot.
    #[test]
    fn test_vertex_layout_morph_targets() {
        let layout = VertexLayout::new()
            .with_buffer(
                VertexBufferLayout::new(32, VertexStepMode::Vertex)
                    .with_attribute(VertexAttribute {
                        format: VertexFormat::Float32x3,
                        offset: 0,
                        shader_location: 0,
                    })
                    .with_attribute(VertexAttribute {
                        format: VertexFormat::Float32x3,
                        offset: 12,
                        shader_location: 1,
                    })
                    .with_attribute(VertexAttribute {
                        format: VertexFormat::Float32x2,
                        offset: 24,
                        shader_location: 2,
                    }),
            )
            .with_buffer(morph_vertex_buffer_layout());
        assert_eq!(layout.buffers.len(), 2);
        let morph = &layout.buffers[1];
        assert_eq!(morph.array_stride, 96);
        assert_eq!(morph.step_mode, VertexStepMode::Vertex);
        assert_eq!(morph.attributes.len(), 8);
        for (index, attribute) in morph.attributes.iter().enumerate() {
            assert_eq!(attribute.format, VertexFormat::Float32x3);
            assert_eq!(attribute.shader_location, MORPH_FIRST_LOCATION + index as u32);
            assert_eq!(
                attribute.offset,
                (index as u64 / 2) * 24 + (index as u64 % 2) * 12
            );
        }
        assert_eq!(layout.to_wgpu().len(), 2);
    }

    /// Builds a scene with one instanced mesh of `count` identity instances,
    /// mirroring the JS bridge's `Scene::add_instanced` path.
    fn build_instanced_scene(count: u32) -> (Scene, CameraHandle) {
        let mut scene = Scene::new();
        let box_geometry = three_geometries::BoxGeometry::new(
            three_geometries::BoxGeometryParameters::default(),
        );
        let mut instanced = InstancedBufferGeometry::from_buffer_geometry(
            box_geometry.geometry.clone(),
        );
        let mut matrices = vec![0.0f32; count as usize * 16];
        for i in 0..count as usize {
            let o = i * 16;
            matrices[o] = 1.0;
            matrices[o + 5] = 1.0;
            matrices[o + 10] = 1.0;
            matrices[o + 15] = 1.0;
        }
        instanced.set_attribute("instanceMatrix", Attribute::f32(matrices, 16));
        instanced.set_instance_count(count);
        let geometry_handle = scene.world.insert_geometry(instanced);
        let material = MeshBasicMaterial::new(MeshBasicMaterialParameters {
            color: Color::new_hex(0x00_ff_00),
            ..Default::default()
        });
        let material_handle = scene.world.insert_material(material);
        let mesh_handle = scene.create_mesh(geometry_handle, material_handle);
        scene.mesh_mut(mesh_handle).instance_count = count;
        scene.add(mesh_handle);
        scene.object_mut(mesh_handle.into()).frustum_culled = false;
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
        let matrix_world = scene.world.object(object_handle).unwrap().matrix_world;
        scene
            .world
            .camera_mut(camera_handle)
            .unwrap()
            .update_matrix_world_inverse(&matrix_world);
        (scene, camera_handle)
    }

    /// Regression: an instanced mesh with `count == 1` must render.
    #[test]
    fn test_renderer_render_instanced_count_one() {
        let Some(mut renderer) = headless_renderer() else {
            return;
        };
        let (scene, camera_handle) = build_instanced_scene(1);
        let camera = scene.camera(camera_handle);
        renderer.render(&scene, camera).expect("render");
        let frame = renderer.capture_frame().expect("capture frame");
        assert!(
            !frame.is_blank(0),
            "instanced count==1 must render (calls={}, draws={})",
            renderer.info.render.calls,
            renderer.info.render.draw_calls
        );
    }

    /// Control: an instanced mesh with `count == 4` must render.
    #[test]
    fn test_renderer_render_instanced_count_four() {
        let Some(mut renderer) = headless_renderer() else {
            return;
        };
        let (scene, camera_handle) = build_instanced_scene(4);
        let camera = scene.camera(camera_handle);
        renderer.render(&scene, camera).expect("render");
        let frame = renderer.capture_frame().expect("capture frame");
        assert!(
            !frame.is_blank(0),
            "instanced count==4 must render (calls={}, draws={})",
            renderer.info.render.calls,
            renderer.info.render.draw_calls
        );
    }

    /// The scene lights drive the global light uniform (Three.js parity).
    #[test]
    fn test_light_uniform_syncs_from_scene_lights() {
        let Some(mut renderer) = headless_renderer() else {
            return;
        };
        let (mut scene, camera_handle) = build_test_scene();
        let amb = scene.create_light();
        {
            let light = scene.world.light_mut(amb).unwrap();
            light.kind = LightKind::Ambient;
            light.intensity = 0.5;
        }
        scene.add(amb);
        let dir = scene.create_light();
        {
            let light = scene.world.light_mut(dir).unwrap();
            light.kind = LightKind::Directional;
            light.intensity = 1.2;
            light.color = Color::new_hex(0xff_f2_e0);
        }
        // Harness-style key light at (4, 8, 6) aimed at the world origin.
        scene.set_position(dir, 4.0, 8.0, 6.0);
        scene.add(dir);
        scene.update_matrix_world(true);
        let camera = scene.camera(camera_handle);
        renderer.render(&scene, camera).expect("render");
        let uniform = renderer.light_uniform();
        assert_eq!(uniform.ambient, 0.5, "ambient from the scene AmbientLight");
        assert_eq!(uniform.key_intensity, 1.2, "key from the scene DirectionalLight");
        assert_eq!(uniform.fill_intensity, 0.0, "no fill without a hemisphere light");
        // Direction = normalize(light_position - origin).
        let len = (4.0f32 * 4.0 + 8.0 * 8.0 + 6.0 * 6.0).sqrt();
        let expected = [4.0 / len, 8.0 / len, 6.0 / len];
        for axis in 0..3 {
            assert!(
                (uniform.key_direction[axis] - expected[axis]).abs() < 1e-5,
                "key_direction[{axis}] = {} (expected {expected:?})",
                uniform.key_direction[axis]
            );
        }
        let color = Color::new_hex(0xff_f2_e0);
        assert_eq!(uniform.key_color, [color.r, color.g, color.b]);
        assert_eq!(uniform.fill_color, [1.0, 1.0, 1.0]);
        assert_eq!(uniform.ambient_color, [1.0, 1.0, 1.0]);
    }

    /// Without scene lights the historical defaults are preserved.
    #[test]
    fn test_light_uniform_keeps_defaults_without_scene_lights() {
        let Some(mut renderer) = headless_renderer() else {
            return;
        };
        let (scene, camera_handle) = build_test_scene();
        let camera = scene.camera(camera_handle);
        renderer.render(&scene, camera).expect("render");
        let uniform = renderer.light_uniform();
        assert_eq!(uniform.ambient, 0.45);
        assert_eq!(uniform.key_intensity, 0.75);
        assert_eq!(uniform.fill_intensity, 0.3);
    }

    /// Reproduces the comparison harness's instanced cube: a
    /// `MeshStandardMaterial(0xccd6e8)` under ambient 0.5 + directional 1.2.
    /// The lit cube must not clip to pure white.
    #[test]
    fn test_instanced_standard_material_not_white() {
        let Some(mut renderer) = headless_renderer() else {
            return;
        };
        // The harness uses ACES filmic tone mapping (set_tone_mapping(4)).
        renderer.set_tone_mapping(ToneMappingMode::AcesFilmic);
        renderer.set_tone_mapping_exposure(1.0);
        let mut scene = Scene::new();
        let box_geometry = three_geometries::BoxGeometry::new(
            three_geometries::BoxGeometryParameters::default(),
        );
        let mut instanced = InstancedBufferGeometry::from_buffer_geometry(
            box_geometry.geometry.clone(),
        );
        let mut matrices = vec![0.0f32; 16];
        matrices[0] = 1.0;
        matrices[5] = 1.0;
        matrices[10] = 1.0;
        matrices[15] = 1.0;
        instanced.set_attribute("instanceMatrix", Attribute::f32(matrices, 16));
        instanced.set_instance_count(1);
        let geometry_handle = scene.world.insert_geometry(instanced);
        let material = MeshStandardMaterial::new(MeshStandardMaterialParameters {
            color: Color::new_hex(0xcc_d6_e8),
            roughness: 0.45,
            metalness: 0.35,
            ..Default::default()
        });
        let material_handle = scene.world.insert_material(material);
        let mesh_handle = scene.create_mesh(geometry_handle, material_handle);
        scene.mesh_mut(mesh_handle).instance_count = 1;
        scene.add(mesh_handle);
        scene.object_mut(mesh_handle.into()).frustum_culled = false;
        // Harness lighting: ambient 0.5 + directional 1.2 (the sync reads these).
        let amb = scene.create_light();
        {
            let light = scene.world.light_mut(amb).unwrap();
            light.kind = LightKind::Ambient;
            light.intensity = 0.5;
        }
        scene.add(amb);
        let dir = scene.create_light();
        {
            let light = scene.world.light_mut(dir).unwrap();
            light.kind = LightKind::Directional;
            light.intensity = 1.2;
        }
        scene.add(dir);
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
        let matrix_world = scene.world.object(object_handle).unwrap().matrix_world;
        scene
            .world
            .camera_mut(camera_handle)
            .unwrap()
            .update_matrix_world_inverse(&matrix_world);
        let camera = scene.camera(camera_handle);
        renderer.render(&scene, camera).expect("render");
        let uniform = renderer.light_uniform();
        eprintln!(
            "sync light uniform: ambient={} key={} fill={}",
            uniform.ambient, uniform.key_intensity, uniform.fill_intensity
        );
        let frame = renderer.capture_frame().expect("frame");
        let center = frame.pixel(32, 32).expect("center");
        eprintln!("instanced standard center pixel: {center:?}");
        assert!(
            center[0] < 250 || center[1] < 250 || center[2] < 250,
            "lit 0xccd6e8 cube must not clip to pure white: {center:?}"
        );
    }

    /// The dense 50x40x50 lattice (the comparison's instanced_100k scene) must
    /// not render pure white. Mirrors the wasm reproduction exactly.
    #[test]
    fn test_instanced_dense_lattice_not_white() {
        let Some(mut renderer) = headless_renderer() else {
            return;
        };
        renderer.set_tone_mapping(ToneMappingMode::AcesFilmic);
        renderer.set_tone_mapping_exposure(1.0);
        let mut scene = Scene::new();
        let box_geometry = three_geometries::BoxGeometry::new(
            three_geometries::BoxGeometryParameters {
                width: 0.12,
                height: 0.12,
                depth: 0.12,
                ..Default::default()
            },
        );
        let mut instanced = InstancedBufferGeometry::from_buffer_geometry(
            box_geometry.geometry.clone(),
        );
        let (nx, ny, nz, sp) = (50u32, 40u32, 50u32, 0.25f32);
        let total = (nx * ny * nz) as usize;
        let mut matrices = vec![0.0f32; total * 16];
        let mut i = 0usize;
        for x in 0..nx {
            for y in 0..ny {
                for z in 0..nz {
                    let o = i * 16;
                    matrices[o] = 1.0;
                    matrices[o + 5] = 1.0;
                    matrices[o + 10] = 1.0;
                    matrices[o + 15] = 1.0;
                    matrices[o + 12] = (x as f32 - (nx as f32 - 1.0) / 2.0) * sp;
                    matrices[o + 13] = (y as f32 - (ny as f32 - 1.0) / 2.0) * sp;
                    matrices[o + 14] = (z as f32 - (nz as f32 - 1.0) / 2.0) * sp;
                    i += 1;
                }
            }
        }
        instanced.set_attribute("instanceMatrix", Attribute::f32(matrices, 16));
        instanced.set_instance_count(total as u32);
        let geometry_handle = scene.world.insert_geometry(instanced);
        let material = MeshBasicMaterial::new(MeshBasicMaterialParameters {
            color: Color::new_hex(0xcc_d6_e8),
            ..Default::default()
        });
        let material_handle = scene.world.insert_material(material);
        let mesh_handle = scene.create_mesh(geometry_handle, material_handle);
        scene.mesh_mut(mesh_handle).instance_count = total as u32;
        scene.add(mesh_handle);
        scene.object_mut(mesh_handle.into()).frustum_culled = false;
        let camera_handle = scene.create_camera();
        scene.add(camera_handle);
        {
            let camera = scene.world.camera_mut(camera_handle).unwrap();
            camera.kind = three_core::CameraKind::Perspective { fov: 50.0, aspect: 1.6 };
            camera.near = 0.1;
            camera.far = 500.0;
            camera.update_projection_matrix();
        }
        let object_handle: ObjectHandle = camera_handle.into();
        scene.set_position(object_handle, 0.0, 6.0, 12.0);
        scene.look_at(object_handle, Vector3::new(0.0, 0.0, 0.0));
        scene.update_matrix_world(true);
        let matrix_world = scene.world.object(object_handle).unwrap().matrix_world;
        scene
            .world
            .camera_mut(camera_handle)
            .unwrap()
            .update_matrix_world_inverse(&matrix_world);
        // Mirror the wasm debug page / harness scene: ambient 0.5 + directional
        // 1.2. Without these the test silently renders with the historical
        // default light uniform (0.45/0.75/0.3) and cannot be compared with the
        // wasm/WebGPU reproduction.
        let amb = scene.create_light();
        {
            let light = scene.world.light_mut(amb).unwrap();
            light.kind = LightKind::Ambient;
            light.intensity = 0.5;
        }
        scene.add(amb);
        let dir = scene.create_light();
        {
            let light = scene.world.light_mut(dir).unwrap();
            light.kind = LightKind::Directional;
            light.intensity = 1.2;
        }
        scene.add(dir);
        let camera = scene.camera(camera_handle);
        renderer.render(&scene, camera).expect("render");
        let frame = renderer.capture_frame().expect("frame");
        let center = frame.pixel(32, 32).expect("center");
        eprintln!("dense lattice center pixel (multidraw on): {center:?}");
        assert!(
            center[0] < 250 || center[1] < 250 || center[2] < 250,
            "dense lattice must not clip to pure white: {center:?}"
        );
        // WebGPU has no multi_draw_indirect, so wasm always uses direct draws.
        // Reproduce that path natively: disabling multidraw must stay correct.
        renderer.set_multidraw(false);
        renderer.render(&scene, camera).expect("render direct");
        let frame2 = renderer.capture_frame().expect("frame direct");
        let center2 = frame2.pixel(32, 32).expect("center direct");
        eprintln!("dense lattice center pixel (multidraw off): {center2:?}");
        assert!(
            center2[0] < 250 || center2[1] < 250 || center2[2] < 250,
            "dense lattice direct-draw path must not clip to pure white: {center2:?}"
        );
    }

    /// Builds a full-viewport quad scene (perspective camera, quad at z = 0).
    ///
    /// When `textured` is set the white `MeshStandardMaterial` samples a 2×2
    /// `DataTexture` (left column red, right column green); otherwise the quad
    /// uses `color` with no map (the untextured control draw). The quad is
    /// sized to exactly fill the fov-60 frustum at z = 0 (camera at z = 3).
    fn build_quad_scene(textured: bool, color: Color) -> (Scene, CameraHandle) {
        let mut scene = Scene::new();
        let mut geometry = BufferGeometry::new();
        let half = 3.0 * (30.0_f32.to_radians()).tan();
        geometry.set_attribute(
            "position",
            Attribute::v3(vec![
                [-half, -half, 0.0],
                [half, -half, 0.0],
                [-half, half, 0.0],
                [half, -half, 0.0],
                [half, half, 0.0],
                [-half, half, 0.0],
            ]),
        );
        geometry.set_attribute("normal", Attribute::v3(vec![[0.0, 0.0, 1.0]; 6]));
        geometry.set_attribute(
            "uv",
            Attribute::v2(vec![
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [1.0, 0.0],
                [1.0, 1.0],
                [0.0, 1.0],
            ]),
        );
        geometry.compute_bounding_sphere();
        let geometry_handle = scene.world.insert_geometry(geometry);
        // flip_y = false (DataTexture default): row 0 is V = 0.
        let map = if textured {
            let data_texture = DataTexture::new(
                vec![
                    255, 0, 0, 255, // (0, 0) red
                    0, 255, 0, 255, // (1, 0) green
                    255, 0, 0, 255, // (0, 1) red
                    0, 255, 0, 255, // (1, 1) green
                ],
                2,
                2,
            );
            Some(scene.world.insert_texture(data_texture))
        } else {
            None
        };
        let material_handle = scene.world.insert_material(MeshStandardMaterial::new(
            MeshStandardMaterialParameters {
                color,
                map,
                ..Default::default()
            },
        ));
        let mesh_handle = scene.create_mesh(geometry_handle, material_handle);
        scene.add(mesh_handle);
        scene.set_position(mesh_handle, 0.0, 0.0, 0.0);

        let camera_handle = scene.create_camera();
        scene.add(camera_handle);
        {
            let camera = scene.world.camera_mut(camera_handle).unwrap();
            camera.kind = three_core::CameraKind::Perspective {
                fov: 60.0,
                aspect: 1.0,
            };
            camera.near = 0.1;
            camera.far = 10.0;
            camera.update_projection_matrix();
        }
        let object_handle: ObjectHandle = camera_handle.into();
        scene.set_position(object_handle, 0.0, 0.0, 3.0);
        scene.update_matrix_world(true);
        let matrix_world = scene.world.object(object_handle).unwrap().matrix_world;
        scene
            .world
            .camera_mut(camera_handle)
            .unwrap()
            .update_matrix_world_inverse(&matrix_world);
        (scene, camera_handle)
    }

    /// Asserts the left / right quarters of `frame` sample the red / green
    /// texels of the 2×2 test texture. The metallic-roughness BRDF scales the
    /// texel by ~0.28 linear (ambient + key irradiance / PI), so the dominant
    /// channel lands near 144 after sRGB encoding and near 69 on the linear
    /// (no post-pass) path, while the other channels stay near 0-8.
    fn assert_red_green(frame: &Frame, context: &str) {
        let left = frame.pixel(16, 32).expect("left pixel");
        let right = frame.pixel(48, 32).expect("right pixel");
        assert!(
            left[0] > 40 && left[1] < 60 && left[2] < 60,
            "{context}: left quarter should sample the red texel, got {left:?}"
        );
        assert!(
            right[1] > 40 && right[0] < 60 && right[2] < 60,
            "{context}: right quarter should sample the green texel, got {right:?}"
        );
    }

    #[test]
    fn test_renderer_textured_quad() {
        let Some(mut renderer) = headless_renderer() else {
            return;
        };
        // Textured draw (default HDR / output-transform path).
        let (scene, camera_handle) = build_quad_scene(true, Color::WHITE);
        let camera = scene.camera(camera_handle);
        renderer.render(&scene, camera).expect("textured render");
        let frame = renderer.capture_frame().expect("textured frame");
        assert_red_green(&frame, "textured hdr");

        // Untextured control: blue material × white fallback must stay blue
        // (the 1×1 white texture multiplies by exactly 1).
        let (scene, camera_handle) = build_quad_scene(false, Color::new_hex(0x00_00_ff));
        let camera = scene.camera(camera_handle);
        renderer.render(&scene, camera).expect("untextured render");
        let frame = renderer.capture_frame().expect("untextured frame");
        let center = frame.pixel(32, 32).expect("center pixel");
        assert!(
            center[2] > 100 && center[0] < 60 && center[1] < 60,
            "untextured blue quad should stay blue, got {center:?}"
        );

        // Textured draw on the plain (non-HDR) legacy pipeline: disabling the
        // output colour space drops the post pass, so the main shader writes
        // the framebuffer directly.
        renderer.output_color_space = ColorSpace::LinearSrgb;
        let (scene, camera_handle) = build_quad_scene(true, Color::WHITE);
        let camera = scene.camera(camera_handle);
        renderer.render(&scene, camera).expect("plain textured render");
        let frame = renderer.capture_frame().expect("plain textured frame");
        assert_red_green(&frame, "textured plain");
    }

    /// Renders the shared quad scene with a `MeshStandardMaterial` and returns
    /// the centre pixel.
    fn quad_center_with_material(
        renderer: &mut WebGpuRenderer,
        roughness: f32,
        metalness: f32,
    ) -> [u8; 4] {
        let (mut scene, camera_handle) = build_quad_scene(false, Color::new_hex(0xcc_d6_e8));
        let mesh = first_mesh(&scene);
        let material = scene.world.insert_material(MeshStandardMaterial::new(
            MeshStandardMaterialParameters {
                color: Color::new_hex(0xcc_d6_e8),
                roughness,
                metalness,
                ..Default::default()
            },
        ));
        scene.world.mesh_mut(mesh).expect("mesh").material = material;
        scene.update_matrix_world(true);
        let camera = scene.camera(camera_handle);
        renderer.render(&scene, camera).expect("render");
        let frame = renderer.capture_frame().expect("frame");
        frame.pixel(32, 32).expect("center")
    }

    /// The metallic-roughness BRDF must be active: the same base colour under
    /// the same light renders differently for a smooth metal and a rough
    /// dielectric.
    #[test]
    fn test_standard_material_metalness_changes_brdf() {
        let Some(mut renderer) = headless_renderer() else {
            return;
        };
        let metal = quad_center_with_material(&mut renderer, 0.2, 1.0);
        let dielectric = quad_center_with_material(&mut renderer, 1.0, 0.0);
        assert_ne!(
            metal, dielectric,
            "metalness=1/roughness=0.2 must differ from metalness=0/roughness=1: {metal:?} vs {dielectric:?}"
        );
        let max_delta = metal
            .iter()
            .zip(dielectric.iter())
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(0);
        assert!(
            max_delta > 8,
            "BRDF must visibly change the pixel: {metal:?} vs {dielectric:?}"
        );
    }

    /// Builds a full-viewport quad with a white `MeshStandardMaterial`
    /// (roughness / metalness / env-map intensity parameterised) and an
    /// optional equirectangular environment map.
    fn build_ibl_quad_scene(
        env: Option<DataTexture>,
        roughness: f32,
        metalness: f32,
        env_map_intensity: f32,
    ) -> (Scene, CameraHandle) {
        let (mut scene, camera_handle) = build_quad_scene(false, Color::WHITE);
        let env_handle = env.map(|texture| scene.world.insert_texture(texture));
        let mesh = first_mesh(&scene);
        let material = scene.world.insert_material(MeshStandardMaterial::new(
            MeshStandardMaterialParameters {
                color: Color::WHITE,
                roughness,
                metalness,
                env_map: env_handle,
                env_map_intensity,
                ..Default::default()
            },
        ));
        scene.world.mesh_mut(mesh).expect("mesh").material = material;
        scene.update_matrix_world(true);
        (scene, camera_handle)
    }

    /// The 4×4 equirectangular test environment as RGBA8 bytes: a bright top
    /// half (red on the left, blue on the right) and a black bottom half. A
    /// `+Z` normal reflects to equirect UV `(0.75, 0.5)` — the black
    /// bottom-right texel at LOD 0, the non-zero chain average at the highest
    /// LOD.
    fn ibl_env_bytes() -> Vec<u8> {
        let mut data = vec![0u8; 4 * 4 * 4];
        for y in 0..4 {
            for x in 0..4 {
                let offset = ((y * 4 + x) * 4) as usize;
                let texel = if y < 2 {
                    if x < 2 {
                        [255, 0, 0, 255]
                    } else {
                        [0, 0, 255, 255]
                    }
                } else {
                    [0, 0, 0, 255]
                };
                data[offset..offset + 4].copy_from_slice(&texel);
            }
        }
        data
    }

    fn ibl_env_texture() -> DataTexture {
        DataTexture::new(ibl_env_bytes(), 4, 4)
    }

    fn ibl_env_image() -> image::DynamicImage {
        image::DynamicImage::ImageRgba8(
            image::ImageBuffer::from_raw(4, 4, ibl_env_bytes()).expect("4x4 rgba8"),
        )
    }

    /// The environment map must light a metallic-roughness material: the same
    /// scene with and without `envMap` produces different pixels.
    #[test]
    fn test_env_map_ibl_lights_scene() {
        let Some(mut renderer) = headless_renderer() else {
            return;
        };
        let (scene, camera_handle) = build_ibl_quad_scene(None, 0.2, 1.0, 1.0);
        let camera = scene.camera(camera_handle);
        renderer.render(&scene, camera).expect("control render");
        let control = renderer.capture_frame().expect("control frame");

        renderer.clear_scene_caches();
        let (scene, camera_handle) = build_ibl_quad_scene(Some(ibl_env_texture()), 0.2, 1.0, 1.0);
        let camera = scene.camera(camera_handle);
        renderer.render(&scene, camera).expect("env render");
        let lit = renderer.capture_frame().expect("env frame");
        assert_ne!(
            control.rgba, lit.rgba,
            "env map must change the PBR output (IBL active)"
        );
    }

    /// The image-backed (`Texture`) environment path must also light the
    /// scene (exercises `write_dynamic_image` + the GPU mipmap chain).
    #[test]
    fn test_env_map_image_texture_lights_scene() {
        let Some(mut renderer) = headless_renderer() else {
            return;
        };
        let (scene, camera_handle) = build_ibl_quad_scene(None, 0.2, 1.0, 1.0);
        let camera = scene.camera(camera_handle);
        renderer.render(&scene, camera).expect("control render");
        let control = renderer.capture_frame().expect("control frame");

        renderer.clear_scene_caches();
        let (mut scene, camera_handle) = build_ibl_quad_scene(None, 0.2, 1.0, 1.0);
        let mesh = first_mesh(&scene);
        let mut texture = Texture::with_image(ibl_env_image());
        texture.flip_y = false;
        texture.mark_needs_update();
        let env_handle = scene.world.insert_texture(texture);
        let material = scene.world.insert_material(MeshStandardMaterial::new(
            MeshStandardMaterialParameters {
                color: Color::WHITE,
                roughness: 0.2,
                metalness: 1.0,
                env_map: Some(env_handle),
                ..Default::default()
            },
        ));
        scene.world.mesh_mut(mesh).expect("mesh").material = material;
        scene.update_matrix_world(true);
        let camera = scene.camera(camera_handle);
        renderer.render(&scene, camera).expect("env render");
        let lit = renderer.capture_frame().expect("env frame");
        assert_ne!(
            control.rgba, lit.rgba,
            "image-backed env map must light the scene"
        );
    }

    /// Roughness selects the prefiltered mip level: a smooth metal samples
    /// LOD 0 while a rough metal samples the fully-blurred chain average.
    #[test]
    fn test_env_map_roughness_selects_mip_level() {
        let Some(mut renderer) = headless_renderer() else {
            return;
        };
        let (scene, camera_handle) = build_ibl_quad_scene(Some(ibl_env_texture()), 0.0, 1.0, 1.0);
        let camera = scene.camera(camera_handle);
        renderer.render(&scene, camera).expect("smooth render");
        let smooth = renderer.capture_frame().expect("smooth frame");

        renderer.clear_scene_caches();
        let (scene, camera_handle) = build_ibl_quad_scene(Some(ibl_env_texture()), 1.0, 1.0, 1.0);
        let camera = scene.camera(camera_handle);
        renderer.render(&scene, camera).expect("rough render");
        let rough = renderer.capture_frame().expect("rough frame");
        assert_ne!(
            smooth.rgba, rough.rgba,
            "roughness must select a different prefiltered mip level"
        );
    }

    /// `env_map_intensity = 0` must be byte-identical to no environment map:
    /// the IBL block is gated on `shading.y > 0.0`.
    #[test]
    fn test_env_map_intensity_zero_is_identical_to_no_env_map() {
        let Some(mut renderer) = headless_renderer() else {
            return;
        };
        let (scene, camera_handle) = build_ibl_quad_scene(None, 0.2, 1.0, 1.0);
        let camera = scene.camera(camera_handle);
        renderer.render(&scene, camera).expect("control render");
        let control = renderer.capture_frame().expect("control frame");

        renderer.clear_scene_caches();
        let (scene, camera_handle) = build_ibl_quad_scene(Some(ibl_env_texture()), 0.2, 1.0, 0.0);
        let camera = scene.camera(camera_handle);
        renderer.render(&scene, camera).expect("zero-intensity render");
        let zero = renderer.capture_frame().expect("zero-intensity frame");
        assert_eq!(
            control.rgba, zero.rgba,
            "env_map_intensity = 0 must be identical to no env map"
        );
    }

    /// The emissive map must modulate the emissive term: a white emissive
    /// factor with a black emissive map renders black (the map zeroes the
    /// term), while the same material without a map samples the white
    /// fallback and renders the factor.
    #[test]
    fn test_emissive_map_modulates_emissive_term() {
        let Some(mut renderer) = headless_renderer() else {
            return;
        };
        // Control: white emissive factor, no map (white fallback).
        let (scene, camera_handle) = build_emissive_quad_scene(None);
        let camera = scene.camera(camera_handle);
        renderer.render(&scene, camera).expect("control render");
        let control = renderer.capture_frame().expect("control frame");

        renderer.clear_scene_caches();
        // Black emissive map -> the emissive term vanishes.
        let (scene, camera_handle) = build_emissive_quad_scene(Some(black_emissive_texture()));
        let camera = scene.camera(camera_handle);
        renderer.render(&scene, camera).expect("emissive render");
        let mapped = renderer.capture_frame().expect("emissive frame");
        assert_ne!(
            control.rgba, mapped.rgba,
            "emissive map must modulate the emissive term"
        );
    }

    /// Builds a full-viewport quad with a white emissive factor and an optional
    /// emissive map (base colour black so only the emissive term contributes).
    fn build_emissive_quad_scene(emissive: Option<DataTexture>) -> (Scene, CameraHandle) {
        let (mut scene, camera_handle) = build_quad_scene(false, Color::BLACK);
        let emissive_handle = emissive.map(|texture| scene.world.insert_texture(texture));
        let mesh = first_mesh(&scene);
        let material = scene.world.insert_material(MeshStandardMaterial::new(
            MeshStandardMaterialParameters {
                color: Color::BLACK,
                roughness: 1.0,
                metalness: 0.0,
                emissive: Color::WHITE,
                emissive_intensity: 1.0,
                emissive_map: emissive_handle,
                ..Default::default()
            },
        ));
        scene.world.mesh_mut(mesh).expect("mesh").material = material;
        scene.update_matrix_world(true);
        (scene, camera_handle)
    }

    /// A 4x4 fully-black RGBA8 data texture (zeroes the emissive term).
    fn black_emissive_texture() -> DataTexture {
        DataTexture::new(vec![0u8; 4 * 4 * 4], 4, 4)
    }

    /// `MeshBasicMaterial` is unlit: its colour is independent of the light
    /// rig (zeroing every intensity must not change the pixel).
    #[test]
    fn test_basic_material_is_unlit() {
        let Some(mut renderer) = headless_renderer() else {
            return;
        };
        let (mut scene, camera_handle) = build_quad_scene(false, Color::new_hex(0xcc_d6_e8));
        let mesh = first_mesh(&scene);
        let material = scene.world.insert_material(MeshBasicMaterial::new(
            MeshBasicMaterialParameters {
                color: Color::new_hex(0xcc_d6_e8),
                ..Default::default()
            },
        ));
        scene.world.mesh_mut(mesh).expect("mesh").material = material;
        scene.update_matrix_world(true);
        let camera = scene.camera(camera_handle);
        renderer.render(&scene, camera).expect("render lit");
        let lit = renderer
            .capture_frame()
            .expect("frame lit")
            .pixel(32, 32)
            .expect("center");
        renderer.set_ambient(0.0);
        renderer.set_key_intensity(0.0);
        renderer.set_fill_intensity(0.0);
        renderer.render(&scene, camera).expect("render dark");
        let dark = renderer
            .capture_frame()
            .expect("frame dark")
            .pixel(32, 32)
            .expect("center");
        assert_eq!(
            lit, dark,
            "MeshBasicMaterial must be unlit: {lit:?} vs {dark:?}"
        );
        assert!(lit[0] > 100, "unlit quad must not be black: {lit:?}");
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

    #[test]
    fn geometry_needs_update_reuploads_gpu_buffer() {
        let Some(mut renderer) = headless_renderer() else {
            return;
        };
        let (mut scene, camera_handle) = build_test_scene();
        let mesh = first_mesh(&scene);
        let geometry_handle = scene.world.mesh(mesh).expect("mesh").geometry;
        let camera = scene.camera(camera_handle).clone();
        renderer.render(&scene, &camera).expect("render");
        let before = renderer.capture_frame().expect("frame");
        let centre_before = before.pixel(32, 32).expect("centre");
        assert!(
            centre_before[1] > centre_before[0] && centre_before[1] > centre_before[2],
            "triangle should be green before mutation: {centre_before:?}"
        );
        {
            let geometry = scene
                .world
                .geometry_mut::<BufferGeometry>(geometry_handle)
                .expect("geometry");
            if let Some(Attribute::V3(attr)) = geometry.get_attribute_mut("position") {
                for vertex in &mut attr.array {
                    vertex[0] += 10.0;
                }
                attr.needs_update();
            }
        }
        renderer.render(&scene, &camera).expect("render 2");
        let after = renderer.capture_frame().expect("frame 2");
        let centre_after = after.pixel(32, 32).expect("centre");
        assert_ne!(
            centre_after, centre_before,
            "versioned needs_update must re-upload the moved triangle"
        );
        assert_eq!(renderer.geometry_cache.len(), 1);
    }

    #[test]
    fn geometry_cache_prunes_removed_and_reused_handles() {
        let Some(mut renderer) = headless_renderer() else {
            return;
        };
        let (mut scene, camera_handle) = build_test_scene();
        let mesh = first_mesh(&scene);
        let object: ObjectHandle = mesh.into();
        let old_geometry = scene.world.mesh(mesh).expect("mesh").geometry;
        let camera = scene.camera(camera_handle).clone();
        renderer.render(&scene, &camera).expect("render");
        assert_eq!(renderer.geometry_cache.len(), 1);
        assert!(renderer.geometry_cache.contains_key(&old_geometry));

        // Remove the object (cascading its mesh) and the geometry resource.
        scene.world.remove_object(object);
        let _ = scene.world.remove_geometry(old_geometry);
        scene.update_matrix_world(true);
        renderer.render(&scene, &camera).expect("empty render");
        assert!(
            renderer.geometry_cache.is_empty(),
            "removed geometry buffers must be pruned"
        );

        // Reinsert at the same arena slot: the new handle has a new generation
        // and must not hit the old GPU buffer.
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
            Attribute::v3(vec![[0.0, 0.0, 1.0]; 3]),
        );
        let new_geometry = scene.world.insert_geometry(geometry);
        assert_eq!(new_geometry.index(), old_geometry.index());
        assert_ne!(new_geometry, old_geometry, "generation must bump");
        let blue = scene.world.insert_material(MeshBasicMaterial::new(
            MeshBasicMaterialParameters {
                color: Color::new_hex(0x00_00_ff),
                ..Default::default()
            },
        ));
        let new_mesh = scene.create_mesh(new_geometry, blue);
        scene.add(new_mesh);
        scene.update_matrix_world(true);
        renderer.render(&scene, &camera).expect("reinsert render");
        assert!(renderer.geometry_cache.contains_key(&new_geometry));
        assert!(!renderer.geometry_cache.contains_key(&old_geometry));
        assert_eq!(renderer.geometry_cache.len(), 1);
        let frame = renderer.capture_frame().expect("frame");
        let centre = frame.pixel(32, 32).expect("centre");
        assert!(
            centre[2] > centre[0] && centre[2] > centre[1],
            "new blue geometry must render instead of stale green data: {centre:?}"
        );
    }

    #[test]
    fn culled_meshes_do_not_upload_geometry() {
        let Some(mut renderer) = headless_renderer() else {
            return;
        };
        let (mut scene, camera_handle) = build_test_scene();
        let on_screen = first_mesh(&scene);
        let on_geometry = scene.world.mesh(on_screen).expect("mesh").geometry;
        let material = scene.world.mesh(on_screen).expect("mesh").material;

        let mut off_geometry = BufferGeometry::new();
        off_geometry.set_attribute(
            "position",
            Attribute::v3(vec![
                [-0.5, -0.5, 0.0],
                [0.5, -0.5, 0.0],
                [0.0, 0.5, 0.0],
            ]),
        );
        off_geometry.set_attribute(
            "normal",
            Attribute::v3(vec![[0.0, 0.0, 1.0]; 3]),
        );
        let off_geometry_handle = scene.world.insert_geometry(off_geometry);
        let off_mesh = scene.create_mesh(off_geometry_handle, material);
        scene.add(off_mesh);
        scene.set_position(off_mesh, 100.0, 0.0, 0.0);
        let off_object: ObjectHandle = off_mesh.into();
        let index = off_object.index();
        scene.world.bounding_spheres[index] = three_math::Sphere {
            center: Vector3::ZERO,
            radius: 0.5,
        };
        scene.update_matrix_world(true);
        let camera = scene.camera(camera_handle);
        renderer.render(&scene, camera).expect("render");
        assert_eq!(renderer.render_list.opaque.len(), 1);
        assert!(renderer.geometry_cache.contains_key(&on_geometry));
        assert!(
            !renderer.geometry_cache.contains_key(&off_geometry_handle),
            "off-screen geometry must not touch GPU upload buffers"
        );
    }

    #[test]
    fn negative_scale_mirrored_mesh_is_not_backface_culled() {
        let Some(mut renderer) = headless_renderer() else {
            return;
        };
        let (mut scene, camera_handle) = build_test_scene();
        let mesh = first_mesh(&scene);
        scene.set_scale(mesh, -1.0, 1.0, 1.0);
        scene.update_matrix_world(true);
        let camera = scene.camera(camera_handle);
        renderer.render(&scene, camera).expect("render");
        let frame = renderer.capture_frame().expect("frame");
        let centre = frame.pixel(32, 32).expect("centre");
        assert!(
            centre[1] > centre[0] && centre[1] > centre[2] && centre[1] > 20,
            "mirrored triangle should remain visible (flipped front face): {centre:?}"
        );
    }

    #[test]
    fn cached_single_instance_stream_invalidates_on_needs_update() {
        let Some(mut renderer) = headless_renderer() else {
            return;
        };
        let (mut scene, camera_handle) = build_instanced_test_scene();
        let mesh = first_mesh(&scene);
        let geometry_handle = scene.world.mesh(mesh).expect("mesh").geometry;
        let camera = scene.camera(camera_handle).clone();
        renderer.render(&scene, &camera).expect("render 1");
        renderer.render(&scene, &camera).expect("render 2 (cache hit)");
        assert!(renderer.cached_instance_key.is_some());
        let before = renderer.capture_frame().expect("frame 1");
        {
            let geometry = scene
                .world
                .geometry_mut::<BufferGeometry>(geometry_handle)
                .expect("geometry");
            if let Some(Attribute::F32(attr)) = geometry.get_attribute_mut("instanceMatrix") {
                for (i, value) in attr.array.iter_mut().enumerate() {
                    if i % 16 == 12 {
                        *value += 10.0;
                    }
                }
                attr.needs_update();
            }
        }
        renderer.render(&scene, &camera).expect("render 3");
        let after = renderer.capture_frame().expect("frame 2");
        assert!(
            !before.is_blank(2),
            "instanced scene should produce pixels before mutation"
        );
        assert_ne!(
            before.rgba, after.rgba,
            "instance needs_update must invalidate the cached stream"
        );
    }

    #[test]
    fn multiple_storage_batches_keep_distinct_draw_data() {
        let Some(mut renderer) = headless_renderer() else {
            return;
        };
        let (mut scene, camera_handle) = build_quad_scene(false, Color::new_hex(0xff_00_00));
        let base_mesh = first_mesh(&scene);
        let geometry = scene.world.mesh(base_mesh).expect("mesh").geometry;
        let red_material = scene.world.mesh(base_mesh).expect("mesh").material;
        scene.set_position(base_mesh, -1.0, 0.0, 0.0);
        let red_second = scene.create_mesh(geometry, red_material);
        scene.add(red_second);
        scene.set_position(red_second, -1.0, 0.0, 0.01);

        let green_material = scene.world.insert_material(MeshStandardMaterial::new(
            MeshStandardMaterialParameters {
                color: Color::new_hex(0x00_ff_00),
                ..Default::default()
            },
        ));
        for z in [0.0_f32, 0.01] {
            let mesh = scene.create_mesh(geometry, green_material);
            scene.add(mesh);
            scene.set_position(mesh, 1.0, 0.0, z);
        }
        scene.update_matrix_world(true);
        let camera = scene.camera(camera_handle);
        renderer.render(&scene, camera).expect("render");
        let frame = renderer.capture_frame().expect("frame");
        // Left-only region (world x ~ -1.3) must be red; right-only green.
        let left = frame.pixel(8, 32).expect("left");
        let right = frame.pixel(56, 32).expect("right");
        assert!(
            left[0] > 100 && left[1] < 60,
            "left batch should remain red: {left:?}"
        );
        assert!(
            right[1] > 100 && right[0] < 60,
            "right batch should remain green: {right:?}"
        );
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

    // --- instancing / multi-draw-indirect (agent 21) ---

    /// Returns the first mesh payload in `scene`.
    fn first_mesh(scene: &Scene) -> MeshHandle {
        scene
            .world
            .objects
            .iter()
            .find_map(|(_, object)| match object.kind {
                ObjectKind::Mesh(mesh) => Some(mesh),
                _ => None,
            })
            .expect("test scene mesh")
    }

    /// Builds a scene with two draws sharing geometry, material and pipeline.
    fn build_batch_test_scene() -> (Scene, CameraHandle) {
        let (mut scene, camera_handle) = build_test_scene();
        let first = first_mesh(&scene);
        let (geometry, material) = {
            let mesh = scene.world.mesh(first).expect("first mesh");
            (mesh.geometry, mesh.material)
        };
        let second = scene.create_mesh(geometry, material);
        scene.add(second);
        scene.set_position(second, 0.25, 0.0, 0.0);
        scene.update_matrix_world(true);
        (scene, camera_handle)
    }

    /// Builds a three-instance scene with distinct transforms and colours.
    fn build_instanced_test_scene() -> (Scene, CameraHandle) {
        let (mut scene, camera_handle) = build_test_scene();
        let mesh = first_mesh(&scene);
        let geometry = scene.world.mesh(mesh).expect("mesh").geometry;
        scene.world.mesh_mut(mesh).expect("mesh").instance_count = 3;
        let mut matrices = Vec::new();
        for x in [-0.6, 0.0, 0.6] {
            matrices.extend_from_slice(&Matrix4::make_translation(x, 0.0, 0.0).elements);
        }
        let geometry = scene.world.geometry_mut::<BufferGeometry>(geometry).expect("geometry");
        geometry.set_attribute("instanceMatrix", Attribute::f32(matrices, 16));
        geometry.set_attribute(
            "instanceColor",
            Attribute::v3(vec![
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ]),
        );
        scene.update_matrix_world(true);
        (scene, camera_handle)
    }

    #[test]
    fn multidraw_capabilities_fallback() {
        let base = MultidrawCapabilities {
            enabled: true,
            indirect_execution: true,
            vertex_storage: true,
            first_instance: true,
            native: false,
        };
        assert!(base.active());
        assert!(base.storage_instancing());
        assert!(!base.native);

        for capabilities in [
            MultidrawCapabilities {
                enabled: false,
                ..base
            },
            MultidrawCapabilities {
                indirect_execution: false,
                ..base
            },
            MultidrawCapabilities {
                vertex_storage: false,
                ..base
            },
            MultidrawCapabilities {
                first_instance: false,
                ..base
            },
        ] {
            assert!(!capabilities.active());
        }
        let no_storage = MultidrawCapabilities {
            vertex_storage: false,
            ..base
        };
        assert!(!no_storage.storage_instancing());
    }

    #[test]
    fn multidraw_indirect() {
        let mut renderer = WebGpuRenderer::new_headless(64, 64).expect("headless renderer");
        let (scene, camera_handle) = build_batch_test_scene();
        let camera = scene.camera(camera_handle);
        renderer.render(&scene, camera).expect("indirect render");

        assert_eq!(renderer.render_list.opaque.len(), 2);
        assert_eq!(renderer.frame_instances(), 2);
        if renderer.multidraw_active() {
            assert_eq!(renderer.frame_batches(), 1);
            assert_eq!(renderer.frame_indirect_draws(), 2);
            assert_eq!(renderer.info.render.draw_calls, 1);
            assert_eq!(renderer.info.render.triangles, 2);
        } else {
            assert_eq!(renderer.frame_batches(), 0);
            assert_eq!(renderer.frame_indirect_draws(), 0);
            assert_eq!(renderer.info.render.draw_calls, 2);
            assert_eq!(renderer.info.render.triangles, 2);
        }

        // Runtime disable is a real direct-draw fallback, not just a flag.
        renderer.set_multidraw(false);
        renderer.render(&scene, camera).expect("fallback render");
        assert_eq!(renderer.frame_batches(), 0);
        assert_eq!(renderer.frame_indirect_draws(), 0);
        assert_eq!(renderer.info.render.draw_calls, 2);
    }

    #[test]
    fn multidraw_indexed_indirect() {
        let mut renderer = WebGpuRenderer::new_headless(64, 64).expect("headless renderer");
        let (mut scene, camera_handle) = build_batch_test_scene();
        let mesh = first_mesh(&scene);
        let geometry = scene.world.mesh(mesh).expect("mesh").geometry;
        scene
            .world
            .geometry_mut::<BufferGeometry>(geometry)
            .expect("geometry")
            .set_index(IndexArray::from_slice(&[0, 1, 2]));
        let camera = scene.camera(camera_handle);
        renderer.render(&scene, camera).expect("indexed indirect render");

        assert_eq!(renderer.render_list.opaque.len(), 2);
        if renderer.multidraw_active() {
            assert_eq!(renderer.frame_batches(), 1);
            assert_eq!(renderer.frame_indirect_draws(), 2);
            assert_eq!(renderer.info.render.draw_calls, 1);
        } else {
            assert_eq!(renderer.info.render.draw_calls, 2);
        }
        assert_eq!(renderer.info.render.triangles, 2);
    }

    #[test]
    fn instanced_batch() {
        let mut renderer = WebGpuRenderer::new_headless(64, 64).expect("headless renderer");
        let (mut scene, camera_handle) = build_instanced_test_scene();
        let mesh = first_mesh(&scene);
        let (geometry_handle, mesh) = {
            let mesh = scene.world.mesh(mesh).expect("mesh");
            (mesh.geometry, mesh.clone())
        };
        let data = collect_instance_data(&scene.world, &mesh, 3);
        assert_eq!(data.len(), 3);
        for (index, x) in [-0.6, 0.0, 0.6].into_iter().enumerate() {
            assert_eq!(data[index].matrix.matrix, Matrix4::make_translation(x, 0.0, 0.0));
            assert_eq!(data[index].color.w, 1.0);
        }
        assert!((data[0].color.x - 1.0).abs() < 1e-6);
        assert!((data[1].color.y - 1.0).abs() < 1e-6);
        assert!((data[2].color.z - 1.0).abs() < 1e-6);

        let camera = scene.camera(camera_handle);
        renderer.render(&scene, camera).expect("instanced render");
        assert_eq!(renderer.render_list.opaque.len(), 1);
        assert_eq!(renderer.render_list.opaque[0].instance_count, 3);
        assert_eq!(renderer.frame_instances(), 3);
        assert_eq!(renderer.info.render.triangles, 3);
        assert_eq!(renderer.info.render.draw_calls, 1);
        let frame = renderer.capture_frame().expect("instanced capture");
        assert!(!frame.is_blank(0), "instances must produce pixels");

        // The same data path accepts InstancedBufferGeometry resources.
        let mut instanced = InstancedBufferGeometry::new();
        instanced.set_attribute("instanceMatrix", Attribute::f32(vec![1.0], 16));
        let handle = scene.world.insert_geometry(instanced);
        assert!(geometry_view(&scene.world, handle).is_some());
        assert!(geometry_view(&scene.world, geometry_handle).is_some());
    }

    #[test]
    fn instance_data_layouts_and_indirect_arguments() {
        assert_eq!(DrawObject::SIZE, 288);
        assert_eq!(size_of::<DrawObject>(), DrawObject::SIZE);
        assert_eq!(align_of::<DrawObject>(), 16);
        assert_eq!(InstanceMatrix::SIZE, 64);
        assert_eq!(size_of::<InstanceMatrix>(), 64);
        assert_eq!(align_of::<InstanceMatrix>(), 16);
        assert_eq!(InstanceData::SIZE, 80);
        assert_eq!(size_of::<InstanceData>(), 80);
        assert_eq!(align_of::<InstanceData>(), 16);
        assert_eq!(size_of::<wgpu::util::DrawIndirectArgs>(), 16);
        assert_eq!(DRAW_INDIRECT_ARGS_SIZE, 16);
        assert_eq!(size_of::<wgpu::util::DrawIndexedIndirectArgs>(), 20);
        assert_eq!(DRAW_INDEXED_INDIRECT_ARGS_SIZE, 20);
        assert_eq!(INDIRECT_ARGS_SIZE, 20);
        assert_eq!(MULTI_DRAW_INDIRECT, wgpu::Features::MULTI_DRAW_INDIRECT_COUNT);
    }

    #[test]
    fn draw_ranges_and_uniform_slots_are_aligned() {
        let mut geometry = BufferGeometry::new();
        geometry.draw_range = (3, u32::MAX);
        let mut item = RenderItem::new(
            ObjectHandle::NULL,
            MeshHandle::NULL,
            GeometryHandle::NULL,
            MaterialHandle::NULL,
            0.0,
            0,
            0,
            0,
            0,
        );
        let mesh = three_core::Mesh::default();
        assert_eq!(draw_range(&mesh, &geometry, &item, 12), (3, 9));

        item.group = Some(three_geometries::Group::new(4, 6, 0));
        assert_eq!(draw_range(&mesh, &geometry, &item, 12), (4, 6));
        item.group = Some(three_geometries::Group::new(20, 3, 0));
        assert_eq!(draw_range(&mesh, &geometry, &item, 12), (12, 0));
        item.group = Some(three_geometries::Group::new(2, u32::MAX, 0));
        assert_eq!(draw_range(&mesh, &geometry, &item, 12), (2, 10));

        let mut mesh = three_core::Mesh::default();
        mesh.draw_range = (1, 2);
        item.group = None;
        assert_eq!(draw_range(&mesh, &geometry, &item, 12), (1, 2));

        assert_eq!(object_uniform_offset(0), 0);
        assert_eq!(material_uniform_offset(0), 256);
        assert_eq!(object_uniform_offset(2), 1024);
        assert_eq!(material_uniform_offset(2), 1280);
        assert_eq!(object_uniform_offset(2) % 256, 0);
        assert_eq!(material_uniform_offset(2) % 256, 0);
    }

    #[test]
    fn instance_attribute_layouts_and_fallbacks() {
        let mut world = World::new();
        let mut geometry = BufferGeometry::new();
        let mut flat = Matrix4::make_translation(2.0, 3.0, 4.0).elements.to_vec();
        flat.extend_from_slice(&Matrix4::IDENTITY.elements);
        geometry.set_attribute("instanceMatrix", Attribute::f32(flat, 16));
        let handle = world.insert_geometry(geometry);
        let mesh = three_core::Mesh {
            geometry: handle,
            ..three_core::Mesh::default()
        };
        let data = collect_instance_data(&world, &mesh, 3);
        assert_eq!(data.len(), 3);
        assert_eq!(data[0].matrix.matrix, Matrix4::make_translation(2.0, 3.0, 4.0));
        assert_eq!(data[1].matrix.matrix, Matrix4::IDENTITY);
        assert_eq!(data[2].matrix.matrix, Matrix4::IDENTITY);
        assert_eq!(data[2].color, Vector4::new(1.0, 1.0, 1.0, 1.0));

        // The V4 representation stores four vec4 rows per matrix.
        let flat: Vec<[f32; 4]> = Matrix4::make_translation(5.0, 6.0, 7.0)
            .elements
            .chunks_exact(4)
            .map(|chunk| [chunk[0], chunk[1], chunk[2], chunk[3]])
            .collect();
        let attribute = Attribute::V4(three_geometries::BufferAttribute::new(flat, 4));
        let matrix = read_instance_matrix(Some(&attribute), 0).expect("V4 matrix");
        assert_eq!(matrix, Matrix4::make_translation(5.0, 6.0, 7.0));
        assert!(read_instance_matrix(Some(&attribute), 1).is_none());
        assert!(read_instance_matrix(None, 0).is_none());
        let malformed = Attribute::f32(vec![1.0], 16);
        assert!(read_instance_matrix(Some(&malformed), 0).is_none());
        let invalid_interleaved = Attribute::interleaved(
            three_geometries::InterleavedBuffer::new(vec![0.0], 1),
            16,
            0,
        );
        assert!(read_instance_matrix(Some(&invalid_interleaved), 0).is_none());
    }

    #[test]
    fn storage_shaders_validate_with_naga() {
        for source in [MAIN_SHADER_WGSL, STORAGE_SHADER_WGSL] {
            let module = naga::front::wgsl::parse_str(source).expect("WGSL parse failed");
            let mut validator = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            );
            validator.validate(&module).expect("WGSL validation failed");
            // The global light uniform must be declared in both shaders and
            // drive the PBR illumination (not the historical hard-coded values).
            assert!(
                source.contains("@group(0) @binding(3) var<uniform> light : LightUniform;"),
                "missing LightUniform binding 3"
            );
            assert!(
                source.contains("light.key_color * light.key_intensity"),
                "lighting must read the LightUniform intensities/colours"
            );
            assert!(
                source.contains("fn direct_pbr("),
                "metallic-roughness BRDF helper missing"
            );
            assert!(
                source.contains("const RECIPROCAL_PI : f32 = 0.3183098861837907;"),
                "1/PI BRDF factor missing"
            );
            assert!(!source.contains("let ambient = 0.45;"), "hard-coded ambient left behind");
            // Image-based lighting: the prefiltered equirectangular env map
            // bindings and the equirect / irradiance / radiance helpers.
            assert!(
                source.contains("var env_map : texture_2d<f32>;"),
                "environment map texture binding missing"
            );
            assert!(
                source.contains("var env_sampler : sampler;"),
                "environment map sampler binding missing"
            );
            assert!(
                source.contains("fn equirect_uv("),
                "equirectangular UV helper missing"
            );
            assert!(
                source.contains("textureNumLevels(env_map)"),
                "IBL max-LOD query missing"
            );
            assert!(
                source.contains("textureSampleLevel(env_map, env_sampler, equirect_uv(n), max_lod)"),
                "diffuse irradiance sample missing"
            );
            assert!(
                source.contains("reflect(-v, n)"),
                "specular reflection vector missing"
            );
        }
        assert!(!STORAGE_SHADER_WGSL.contains("@builtin(draw_index)"));
        assert!(STORAGE_SHADER_WGSL.contains("@builtin(instance_index)"));
        assert!(STORAGE_SHADER_WGSL.contains("var<storage, read> draw_ids"));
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
    fn renderer_bgra_to_rgba_swaps_channels() {
        // Browser canvases prefer BGRA8; the readback must return RGBA8 for
        // Three.js `readRenderTargetPixels` parity.
        let mut pixels = vec![96u8, 64, 32, 255, 10, 20, 30, 40];
        WebGpuRenderer::bgra_to_rgba(&mut pixels);
        assert_eq!(pixels, vec![32u8, 64, 96, 255, 30, 20, 10, 40]);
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

// ============================================================================
// HDR tone mapping (agent 23 — wgpu-hdr-tonemapping)
// ============================================================================
//
// Three.js r188 applies tone mapping and output colour-space conversion in
// `RenderOutputNode` (wrapped by `RenderPipeline` / the deprecated
// `PostProcessing`). The renderer-side state lives on `WebGPURenderer`
// (`toneMapping`, `toneMappingExposure`, `outputColorSpace`); when any of them
// requires a transform, `Renderer.js#needsFrameBufferTarget` allocates an
// internal floating-point target and the scene is rendered into it before the
// final fullscreen pass.
//
// This section provides:
//
// * [`ToneMappingMode`] — the `ToneMapping` constants (`NoToneMapping = 0` …
//   `NeutralToneMapping = 7`).
// * CPU reference implementations of every operator (the numerical parity
//   reference; the WGSL in [`POST_SHADER_WGSL`] is a 1:1 transcription of the
//   upstream GLSL `tonemapping_pars_fragment.glsl.js`).
// * [`PostUniform`] — the 16-byte uniform buffer uploaded to the post pass.
// * [`POST_SHADER_WGSL`] — the fullscreen post-process shader.

/// Tone mapping operator, mirroring the upstream `ToneMapping` constants.
///
/// The numeric discriminants match Three.js `constants.js`:
/// `NoToneMapping = 0`, `LinearToneMapping = 1`, `ReinhardToneMapping = 2`,
/// `CineonToneMapping = 3`, `ACESFilmicToneMapping = 4`,
/// `CustomToneMapping = 5` (unsupported), `AgXToneMapping = 6`,
/// `NeutralToneMapping = 7`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ToneMappingMode {
    /// No tone mapping (`NoToneMapping = 0`). The colour is passed through.
    #[default]
    None,
    /// Exposure only, clamped to `[0, 1]` (`LinearToneMapping = 1`).
    Linear,
    /// `c / (c + 1)`, clamped (`ReinhardToneMapping = 2`).
    Reinhard,
    /// Jim Hejl / Richard Burgess-Dawson filmic operator (`CineonToneMapping = 3`).
    Cineon,
    /// ACES RRT/ODT fit (`ACESFilmicToneMapping = 4`).
    AcesFilmic,
    /// AgX logarithmic tone mapper (`AgXToneMapping = 6`).
    AgX,
    /// Khronos PBR neutral tone mapper (`NeutralToneMapping = 7`).
    Neutral,
}

impl ToneMappingMode {
    /// Converts a Three.js numeric `ToneMapping` constant to a mode.
    ///
    /// Returns `None` for unknown values and for `CustomToneMapping = 5`
    /// (there is no generic custom operator in this port).
    ///
    /// # Examples
    ///
    /// ```
    /// use three_wgpu::ToneMappingMode;
    /// assert_eq!(ToneMappingMode::from_three_js(4), Some(ToneMappingMode::AcesFilmic));
    /// assert_eq!(ToneMappingMode::from_three_js(5), None);
    /// ```
    #[must_use]
    pub fn from_three_js(value: u32) -> Option<Self> {
        match value {
            0 => Some(Self::None),
            1 => Some(Self::Linear),
            2 => Some(Self::Reinhard),
            3 => Some(Self::Cineon),
            4 => Some(Self::AcesFilmic),
            6 => Some(Self::AgX),
            7 => Some(Self::Neutral),
            _ => None,
        }
    }

    /// Converts a mode to its Three.js numeric `ToneMapping` constant.
    ///
    /// # Examples
    ///
    /// ```
    /// use three_wgpu::ToneMappingMode;
    /// assert_eq!(ToneMappingMode::AgX.to_three_js(), 6);
    /// ```
    #[must_use]
    pub const fn to_three_js(self) -> u32 {
        match self {
            Self::None => 0,
            Self::Linear => 1,
            Self::Reinhard => 2,
            Self::Cineon => 3,
            Self::AcesFilmic => 4,
            Self::AgX => 6,
            Self::Neutral => 7,
        }
    }

    /// Returns the upstream constant name (`"NoToneMapping"`, ...).
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "NoToneMapping",
            Self::Linear => "LinearToneMapping",
            Self::Reinhard => "ReinhardToneMapping",
            Self::Cineon => "CineonToneMapping",
            Self::AcesFilmic => "ACESFilmicToneMapping",
            Self::AgX => "AgXToneMapping",
            Self::Neutral => "NeutralToneMapping",
        }
    }

    /// Returns `true` for [`None`](Self::None) (pass-through).
    #[must_use]
    pub const fn is_none(self) -> bool {
        matches!(self, Self::None)
    }
}

/// Applies `f` component-wise to an RGB triple.
fn map3(value: [f32; 3], f: impl Fn(f32) -> f32) -> [f32; 3] {
    [f(value[0]), f(value[1]), f(value[2])]
}

/// Multiplies a **row-major** 3×3 matrix by a vec3.
fn mat3_mul_vec3(matrix: &[f32; 9], vector: [f32; 3]) -> [f32; 3] {
    [
        matrix[0] * vector[0] + matrix[1] * vector[1] + matrix[2] * vector[2],
        matrix[3] * vector[0] + matrix[4] * vector[1] + matrix[5] * vector[2],
        matrix[6] * vector[0] + matrix[7] * vector[1] + matrix[8] * vector[2],
    ]
}

/// Linear tone mapping: `clamp(color * exposure, 0, 1)`.
///
/// Upstream `linearToneMapping`.
#[must_use]
pub fn linear_tone_mapping(color: [f32; 3], exposure: f32) -> [f32; 3] {
    map3(color, |c| (c * exposure).clamp(0.0, 1.0))
}

/// Reinhard tone mapping: `clamp(c / (c + 1), 0, 1)` with `c = color * exposure`.
///
/// Upstream `reinhardToneMapping`.
#[must_use]
pub fn reinhard_tone_mapping(color: [f32; 3], exposure: f32) -> [f32; 3] {
    map3(color, |c| {
        let c = c * exposure;
        (c / (c + 1.0)).clamp(0.0, 1.0)
    })
}

/// Cineon tone mapping (Hejl / Burgess-Dawson filmic operator).
///
/// Upstream `cineonToneMapping`.
#[must_use]
pub fn cineon_tone_mapping(color: [f32; 3], exposure: f32) -> [f32; 3] {
    map3(color, |c| {
        let c = (c * exposure - 0.004).max(0.0);
        let a = c * (c * 6.2 + 0.5);
        let b = c * (c * 6.2 + 1.7) + 0.06;
        (a / b).powf(2.2)
    })
}

/// The ACES RRT/ODT fit, applied after the ACES input matrix.
///
/// Upstream `RRTAndODTFit`.
#[must_use]
pub fn rrt_and_odt_fit(color: [f32; 3]) -> [f32; 3] {
    map3(color, |c| {
        let a = c * (c + 0.024_578_6) - 0.000_090_537;
        let b = c * (c * 0.983_729 + 0.432_951_0) + 0.238_081;
        a / b
    })
}

/// ACES input matrix (sRGB → XYZ D65 → D60 → AP1 → RRT_SAT), row-major.
const ACES_INPUT_MATRIX: [f32; 9] = [
    0.597_19, 0.354_58, 0.048_23, 0.076_00, 0.908_34, 0.015_66, 0.028_40, 0.133_83, 0.837_77,
];

/// ACES output matrix (ODT_SAT → XYZ → D60 → D65 → sRGB), row-major.
const ACES_OUTPUT_MATRIX: [f32; 9] = [
    1.604_75, -0.531_08, -0.073_67, -0.102_08, 1.108_13, -0.006_05, -0.003_27, -0.072_76, 1.076_02,
];

/// ACES Filmic tone mapping (Three.js RRT/ODT fit).
///
/// Upstream `acesFilmicToneMapping`.
#[must_use]
pub fn aces_filmic_tone_mapping(color: [f32; 3], exposure: f32) -> [f32; 3] {
    let scaled = map3(color, |c| c * exposure / 0.6);
    let input = mat3_mul_vec3(&ACES_INPUT_MATRIX, scaled);
    let fitted = rrt_and_odt_fit(input);
    let output = mat3_mul_vec3(&ACES_OUTPUT_MATRIX, fitted);
    map3(output, |c| c.clamp(0.0, 1.0))
}

/// AgX inset matrix (linear sRGB → AgX log space), row-major.
///
/// The upstream `mat3(vec3, vec3, vec3)` arguments are columns; they are
/// transposed here into row-major storage.
const AGX_INSET_MATRIX: [f32; 9] = [
    0.856_627_153_315_983,
    0.095_121_240_538_158_8,
    0.048_251_606_145_858_3,
    0.137_318_972_929_847,
    0.761_241_990_602_591,
    0.101_439_036_467_562,
    0.111_898_212_999_95,
    0.076_799_418_603_190_3,
    0.811_302_368_396_859,
];

/// AgX outset matrix (AgX log space → linear sRGB), row-major.
const AGX_OUTSET_MATRIX: [f32; 9] = [
    1.127_100_581_814_436_8,
    -0.110_606_643_096_603_23,
    -0.016_493_938_717_834_573,
    -0.141_329_763_498_438_3,
    1.157_823_702_216_272,
    -0.016_493_938_717_834_257,
    -0.141_329_763_498_438_26,
    -0.110_606_643_096_602_94,
    1.251_936_406_595_040_5,
];

/// Linear REC2020 → linear sRGB, row-major.
const LINEAR_REC2020_TO_LINEAR_SRGB: [f32; 9] = [
    1.660_5, -0.587_6, -0.072_8, -0.124_6, 1.132_9, -0.008_3, -0.018_2, -0.100_6, 1.118_7,
];

/// Linear sRGB → linear REC2020, row-major.
const LINEAR_SRGB_TO_LINEAR_REC2020: [f32; 9] = [
    0.627_4, 0.329_3, 0.043_3, 0.069_1, 0.919_5, 0.011_3, 0.016_4, 0.088_0, 0.895_6,
];

/// AgX minimum EV (`AgxMinEv`).
const AGX_MIN_EV: f32 = -12.473_93;

/// AgX maximum EV (`AgxMaxEv`).
const AGX_MAX_EV: f32 = 4.026_069;

/// AgX default contrast approximation, applied in the `[0, 1]` log-EV domain.
///
/// Upstream `agxDefaultContrastApprox`.
#[must_use]
pub fn agx_default_contrast_approx(x: [f32; 3]) -> [f32; 3] {
    map3(x, |v| {
        let x2 = v * v;
        let x4 = x2 * x2;
        15.5 * (x4 * x2) - 40.14 * (x4 * v)
            + (31.96 * x4 - 6.868 * (x2 * v) + (0.429_8 * x2 + (0.119_1 * v - 0.002_32)))
    })
}

/// AgX tone mapping.
///
/// Upstream `agxToneMapping`.
#[must_use]
pub fn agx_tone_mapping(color: [f32; 3], exposure: f32) -> [f32; 3] {
    let mut c = map3(color, |v| v * exposure);
    c = mat3_mul_vec3(&LINEAR_SRGB_TO_LINEAR_REC2020, c);
    c = mat3_mul_vec3(&AGX_INSET_MATRIX, c);
    c = map3(c, |v| v.max(1e-10));
    c = map3(c, f32::log2);
    c = map3(c, |v| (v - AGX_MIN_EV) / (AGX_MAX_EV - AGX_MIN_EV));
    c = map3(c, |v| v.clamp(0.0, 1.0));
    c = agx_default_contrast_approx(c);
    c = mat3_mul_vec3(&AGX_OUTSET_MATRIX, c);
    c = map3(c, |v| v.max(0.0).powf(2.2));
    c = mat3_mul_vec3(&LINEAR_REC2020_TO_LINEAR_SRGB, c);
    map3(c, |v| v.clamp(0.0, 1.0))
}

/// Neutral tone mapping start compression (`0.8 - 0.04`).
const NEUTRAL_START_COMPRESSION: f32 = 0.8 - 0.04;

/// Neutral tone mapping desaturation (`0.15`).
const NEUTRAL_DESATURATION: f32 = 0.15;

/// Neutral tone mapping (Khronos PBR neutral).
///
/// Upstream `neutralToneMapping`.
#[must_use]
pub fn neutral_tone_mapping(color: [f32; 3], exposure: f32) -> [f32; 3] {
    let mut c = map3(color, |v| v * exposure);
    let x = c[0].min(c[1]).min(c[2]);
    let offset = if x < 0.08 { x - 6.25 * x * x } else { 0.04 };
    c = map3(c, |v| v - offset);
    let peak = c[0].max(c[1]).max(c[2]);
    if peak < NEUTRAL_START_COMPRESSION {
        return c;
    }
    let d = 1.0 - NEUTRAL_START_COMPRESSION;
    let new_peak = 1.0 - (d * d) / (peak + d - NEUTRAL_START_COMPRESSION);
    let scale = new_peak / peak;
    c = map3(c, |v| v * scale);
    let g = 1.0 - 1.0 / (NEUTRAL_DESATURATION * (peak - new_peak) + 1.0);
    map3(c, |v| v * (1.0 - g) + new_peak * g)
}

/// Dispatches to the operator selected by `mode`.
///
/// [`ToneMappingMode::None`] is a pass-through.
#[must_use]
pub fn apply_tone_mapping(color: [f32; 3], exposure: f32, mode: ToneMappingMode) -> [f32; 3] {
    match mode {
        ToneMappingMode::None => color,
        ToneMappingMode::Linear => linear_tone_mapping(color, exposure),
        ToneMappingMode::Reinhard => reinhard_tone_mapping(color, exposure),
        ToneMappingMode::Cineon => cineon_tone_mapping(color, exposure),
        ToneMappingMode::AcesFilmic => aces_filmic_tone_mapping(color, exposure),
        ToneMappingMode::AgX => agx_tone_mapping(color, exposure),
        ToneMappingMode::Neutral => neutral_tone_mapping(color, exposure),
    }
}

/// Linear sRGB → sRGB (upstream `sRGBTransferOETF`).
///
/// Uses `c <= 0.0031308` (inclusive) exactly like the upstream
/// `color.lessThanEqual(0.0031308)`.
#[must_use]
pub fn linear_to_srgb(color: [f32; 3]) -> [f32; 3] {
    map3(color, |c| {
        if c <= 0.003_130_8 {
            c * 12.92
        } else {
            1.055 * c.powf(0.416_66) - 0.055
        }
    })
}

/// Uniform buffer for the HDR output (tone mapping) pass.
///
/// 16 bytes, matching the WGSL `PostUniform` struct in [`POST_SHADER_WGSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PostUniform {
    /// Tone mapping exposure (`renderer.toneMappingExposure`).
    pub exposure: f32,
    /// Tone mapping operator discriminant (`ToneMappingMode::to_three_js`).
    pub mode: u32,
    /// Bit flags: bit 0 = linear → sRGB output conversion.
    pub flags: u32,
    /// Padding to a 16-byte uniform alignment.
    pub pad: u32,
}

impl PostUniform {
    /// The WGSL struct size in bytes (`16`).
    pub const SIZE: usize = 16;

    /// Creates a uniform from the renderer state.
    #[must_use]
    pub fn new(exposure: f32, mode: ToneMappingMode, srgb_output: bool) -> Self {
        Self {
            exposure,
            mode: mode.to_three_js(),
            flags: u32::from(srgb_output),
            pad: 0,
        }
    }
}

/// The WGSL shader for the HDR output pass.
///
/// A fullscreen triangle samples the floating-point scene target, applies
/// `toneMappingExposure` + the selected [`ToneMappingMode`] operator and
/// optionally converts linear sRGB → sRGB. The tone mapping functions are a
/// 1:1 transcription of Three.js r188's
/// [`tonemapping_pars_fragment.glsl.js`](https://github.com/mrdoob/three.js/blob/r188/src/renderers/shaders/ShaderChunk/tonemapping_pars_fragment.glsl.js)
/// (the GLSL `mat3(...)` column order is preserved).
const POST_SHADER_WGSL: &str = r#"
struct PostUniform {
    exposure : f32,
    mode : u32,
    flags : u32,
    pad : u32,
}

@group(0) @binding(0) var<uniform> post : PostUniform;
@group(0) @binding(1) var hdr_texture : texture_2d<f32>;
@group(0) @binding(2) var hdr_sampler : sampler;

// ---------------------------------------------------------------------------
// Tone mapping operators (upstream tonemapping_pars_fragment.glsl.js)
// ---------------------------------------------------------------------------

fn linearToneMapping( color : vec3<f32>, exposure : f32 ) -> vec3<f32> {
    return clamp( color * exposure, vec3<f32>( 0.0 ), vec3<f32>( 1.0 ) );
}

fn reinhardToneMapping( color : vec3<f32>, exposure : f32 ) -> vec3<f32> {
    let c = color * exposure;
    return clamp( c / ( vec3<f32>( 1.0 ) + c ), vec3<f32>( 0.0 ), vec3<f32>( 1.0 ) );
}

fn cineonToneMapping( color : vec3<f32>, exposure : f32 ) -> vec3<f32> {
    // filmic operator by Jim Hejl and Richard Burgess-Dawson
    let c = max( vec3<f32>( 0.0 ), color * exposure - 0.004 );
    let a = c * ( 6.2 * c + 0.5 );
    let b = c * ( 6.2 * c + 1.7 ) + 0.06;
    return pow( a / b, vec3<f32>( 2.2 ) );
}

fn rrtAndODTFit( v : vec3<f32> ) -> vec3<f32> {
    let a = v * ( v + 0.0245786 ) - 0.000090537;
    let b = v * ( 0.983729 * v + 0.4329510 ) + 0.238081;
    return a / b;
}

fn acesFilmicToneMapping( color : vec3<f32>, exposure : f32 ) -> vec3<f32> {
    // sRGB => XYZ => D65_2_D60 => AP1 => RRT_SAT
    const ACESInputMat : mat3x3<f32> = mat3x3<f32>(
        vec3<f32>( 0.59719, 0.07600, 0.02840 ),
        vec3<f32>( 0.35458, 0.90834, 0.13383 ),
        vec3<f32>( 0.04823, 0.01566, 0.83777 )
    );
    // ODT_SAT => XYZ => D60_2_D65 => sRGB
    const ACESOutputMat : mat3x3<f32> = mat3x3<f32>(
        vec3<f32>(  1.60475, -0.10208, -0.00327 ),
        vec3<f32>( -0.53108,  1.10813, -0.07276 ),
        vec3<f32>( -0.07367, -0.00605,  1.07602 )
    );
    var c = color * exposure / 0.6;
    c = ACESInputMat * c;
    c = rrtAndODTFit( c );
    c = ACESOutputMat * c;
    return clamp( c, vec3<f32>( 0.0 ), vec3<f32>( 1.0 ) );
}

fn agxDefaultContrastApprox( x : vec3<f32> ) -> vec3<f32> {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * ( x4 * x2 )
           - 40.14 * ( x4 * x )
           + ( 31.96 * x4
             - 6.868 * ( x2 * x )
             + ( 0.4298 * x2 + ( 0.1191 * x - 0.00232 ) ) );
}

fn agxToneMapping( color : vec3<f32>, exposure : f32 ) -> vec3<f32> {
    const LINEAR_SRGB_TO_LINEAR_REC2020 : mat3x3<f32> = mat3x3<f32>(
        vec3<f32>( 0.6274, 0.0691, 0.0164 ),
        vec3<f32>( 0.3293, 0.9195, 0.0880 ),
        vec3<f32>( 0.0433, 0.0113, 0.8956 )
    );
    const LINEAR_REC2020_TO_LINEAR_SRGB : mat3x3<f32> = mat3x3<f32>(
        vec3<f32>(  1.6605, -0.1246, -0.0182 ),
        vec3<f32>( -0.5876,  1.1329, -0.1006 ),
        vec3<f32>( -0.0728, -0.0083,  1.1187 )
    );
    const AgXInsetMatrix : mat3x3<f32> = mat3x3<f32>(
        vec3<f32>( 0.856627153315983, 0.137318972929847, 0.11189821299995 ),
        vec3<f32>( 0.0951212405381588, 0.761241990602591, 0.0767994186031903 ),
        vec3<f32>( 0.0482516061458583, 0.101439036467562, 0.811302368396859 )
    );
    const AgXOutsetMatrix : mat3x3<f32> = mat3x3<f32>(
        vec3<f32>(  1.1271005818144368, -0.1413297634984383,  -0.14132976349843826 ),
        vec3<f32>( -0.11060664309660323,  1.157823702216272,  -0.11060664309660294 ),
        vec3<f32>( -0.016493938717834573, -0.016493938717834257, 1.2519364065950405 )
    );
    const AgxMinEv : f32 = -12.47393;
    const AgxMaxEv : f32 = 4.026069;

    var c = color * exposure;
    c = LINEAR_SRGB_TO_LINEAR_REC2020 * c;
    c = AgXInsetMatrix * c;
    // Log2 encoding (avoid 0 or negative numbers for log2).
    c = max( c, vec3<f32>( 1e-10 ) );
    c = log2( c );
    c = ( c - AgxMinEv ) / ( AgxMaxEv - AgxMinEv );
    c = clamp( c, vec3<f32>( 0.0 ), vec3<f32>( 1.0 ) );
    // Apply sigmoid.
    c = agxDefaultContrastApprox( c );
    c = AgXOutsetMatrix * c;
    // Linearize.
    c = pow( max( vec3<f32>( 0.0 ), c ), vec3<f32>( 2.2 ) );
    c = LINEAR_REC2020_TO_LINEAR_SRGB * c;
    // Gamut mapping. Simple clamp for now.
    return clamp( c, vec3<f32>( 0.0 ), vec3<f32>( 1.0 ) );
}

fn neutralToneMapping( color : vec3<f32>, exposure : f32 ) -> vec3<f32> {
    const StartCompression : f32 = 0.8 - 0.04;
    const Desaturation : f32 = 0.15;

    var c = color * exposure;
    let x = min( c.r, min( c.g, c.b ) );
    let offset = select( 0.04, x - 6.25 * x * x, x < 0.08 );
    c = c - offset;
    let peak = max( c.r, max( c.g, c.b ) );
    if ( peak < StartCompression ) {
        return c;
    }
    let d = 1.0 - StartCompression;
    let newPeak = 1.0 - d * d / ( peak + d - StartCompression );
    c = c * ( newPeak / peak );
    let g = 1.0 - 1.0 / ( Desaturation * ( peak - newPeak ) + 1.0 );
    return mix( c, vec3<f32>( newPeak ), g );
}

fn toneMapping( mode : u32, color : vec3<f32>, exposure : f32 ) -> vec3<f32> {
    if ( mode == 0u ) { return color; }
    if ( mode == 1u ) { return linearToneMapping( color, exposure ); }
    if ( mode == 2u ) { return reinhardToneMapping( color, exposure ); }
    if ( mode == 3u ) { return cineonToneMapping( color, exposure ); }
    if ( mode == 4u ) { return acesFilmicToneMapping( color, exposure ); }
    if ( mode == 6u ) { return agxToneMapping( color, exposure ); }
    if ( mode == 7u ) { return neutralToneMapping( color, exposure ); }
    return color;
}

fn linearToSRGB( c : vec3<f32> ) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow( c, vec3<f32>( 0.41666 ) ) - 0.055;
    return select( lo, hi, c > vec3<f32>( 0.0031308 ) );
}

// ---------------------------------------------------------------------------
// Fullscreen triangle
// ---------------------------------------------------------------------------

struct VertexOutput {
    @builtin(position) clip_pos : vec4<f32>,
    @location(0) uv : vec2<f32>,
}

@vertex
fn vs_main( @builtin(vertex_index) vertex_index : u32 ) -> VertexOutput {
    // Fullscreen triangle: (-1,-1), (3,-1), (-1,3) covers the viewport.
    let x = f32( vertex_index & 1u ) * 4.0 - 1.0;
    let y = f32( ( vertex_index >> 1u ) & 1u ) * 4.0 - 1.0;
    var output : VertexOutput;
    output.clip_pos = vec4<f32>( x, y, 0.0, 1.0 );
    // WebGPU samples textures with V = 0 at the TOP row, while NDC +Y is the
    // top of the viewport. Flip V so the post pass copies the HDR target
    // upright (NDC +Y -> V = 0); the naive `y * 0.5 + 0.5` would sample the
    // target upside-down.
    output.uv = vec2<f32>( x * 0.5 + 0.5, 0.5 - y * 0.5 );
    return output;
}

@fragment
fn fs_main( input : VertexOutput ) -> @location(0) vec4<f32> {
    let hdr = textureSample( hdr_texture, hdr_sampler, input.uv );
    let mapped = toneMapping( post.mode, hdr.rgb, post.exposure );
    let srgb = select( mapped, linearToSRGB( mapped ), ( post.flags & 1u ) != 0u );
    return vec4<f32>( srgb, clamp( hdr.a, 0.0, 1.0 ) );
}
"#;

#[cfg(test)]
mod hdr_tests {
    use super::*;
    use three_core::{CameraHandle, ObjectHandle};
    use three_geometries::{Attribute, BufferGeometry};
    use three_materials::{MeshStandardMaterial, MeshStandardMaterialParameters};

    /// `1 / PI` as f32, matching the WGSL `RECIPROCAL_PI` constant.
    const RECIPROCAL_PI: f32 = 0.3183098861837907;

    /// Creates a headless renderer, or `None` when no adapter is available.
    fn headless_renderer() -> Option<WebGpuRenderer> {
        WebGpuRenderer::new_headless(64, 64).ok()
    }

    /// Builds a scene with a single triangle facing +Z.
    ///
    /// The triangle uses a diffuse-only `MeshStandardMaterial` (roughness 1,
    /// metalness 0) so the metallic-roughness BRDF is exercised. With
    /// `n = v = (0, 0, 1)` the fill term is <= 0 (clamped to 0) and the centre
    /// pixel radiance is `color * (ambient + key * NdotL) / PI` plus the GGX
    /// specular lobe. [`centre_radiance`] mirrors this exactly.
    fn hdr_scene(color: [f32; 3]) -> (Scene, CameraHandle) {
        let mut scene = Scene::new();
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
        let material = MeshStandardMaterial::new(MeshStandardMaterialParameters {
            color: Color::new_rgb(color[0], color[1], color[2]),
            roughness: 1.0,
            metalness: 0.0,
            ..Default::default()
        });
        let material_handle = scene.world.insert_material(material);
        let mesh_handle = scene.create_mesh(geometry_handle, material_handle);
        scene.add(mesh_handle);
        scene.set_position(mesh_handle, 0.0, 0.0, 0.0);
        let camera_handle = scene.create_camera();
        scene.add(camera_handle);
        {
            let camera = scene.world.camera_mut(camera_handle).expect("camera");
            camera.kind = three_core::CameraKind::Perspective { fov: 60.0, aspect: 1.0 };
            camera.near = 0.1;
            camera.far = 100.0;
            camera.update_projection_matrix();
        }
        let object_handle: ObjectHandle = camera_handle.into();
        scene.set_position(object_handle, 0.0, 0.0, 3.0);
        scene.update_matrix_world(true);
        let matrix_world = scene.world.object(object_handle).expect("object").matrix_world;
        scene
            .world
            .camera_mut(camera_handle)
            .expect("camera")
            .update_matrix_world_inverse(&matrix_world);
        (scene, camera_handle)
    }

    /// Reads the centre pixel of a tightly-packed RGBA8 frame.
    fn centre_pixel(pixels: &[u8], width: u32, height: u32) -> [u8; 4] {
        let x = width / 2;
        let y = height / 2;
        let offset = ((y * width + x) * 4) as usize;
        [
            pixels[offset],
            pixels[offset + 1],
            pixels[offset + 2],
            pixels[offset + 3],
        ]
    }

    /// The linear radiance of the centre pixel for `color`.
    ///
    /// Mirrors `MAIN_SHADER_WGSL`'s metallic-roughness path for `n = v = (0, 0, 1)`
    /// (camera at `(0, 0, 3)`, triangle at the origin), the default light rig,
    /// `roughness = 1.0` and `metalness = 0.0` — the material [`hdr_scene`]
    /// uses. The fill term is <= 0 and clamped away.
    fn centre_radiance(color: [f32; 3]) -> [f32; 3] {
        let n = [0.0f32, 0.0, 1.0];
        let v = [0.0f32, 0.0, 1.0];
        let key_dir = pbr_normalize([0.5, 1.0, 0.75]);
        let fill_dir = pbr_normalize([-0.7, 0.35, -0.6]);
        let roughness = 1.0f32;
        let metallic = 0.0f32;
        let diffuse_color = [
            color[0] * (1.0 - metallic),
            color[1] * (1.0 - metallic),
            color[2] * (1.0 - metallic),
        ];
        // mix(vec3(0.04), base, metallic) with metallic = 0.
        let f0 = [0.04f32, 0.04, 0.04];
        let ndotv = 1.0f32;
        let mut lit = [0.0f32; 3];
        for channel in 0..3 {
            // Indirect diffuse: diffuseColor * ambientColor * ambient / PI.
            lit[channel] = diffuse_color[channel] * 0.45 * RECIPROCAL_PI;
        }
        pbr_add(&mut lit, pbr_direct(n, v, key_dir, 0.75, diffuse_color, f0, roughness, ndotv));
        pbr_add(&mut lit, pbr_direct(n, v, fill_dir, 0.3, diffuse_color, f0, roughness, ndotv));
        lit
    }

    fn pbr_dot(a: [f32; 3], b: [f32; 3]) -> f32 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }

    fn pbr_normalize(v: [f32; 3]) -> [f32; 3] {
        let len = pbr_dot(v, v).sqrt();
        [v[0] / len, v[1] / len, v[2] / len]
    }

    fn pbr_add(out: &mut [f32; 3], rhs: [f32; 3]) {
        for channel in 0..3 {
            out[channel] += rhs[channel];
        }
    }

    fn pbr_distribution_ggx(n: [f32; 3], h: [f32; 3], roughness: f32) -> f32 {
        let a = roughness * roughness;
        let a2 = a * a;
        let ndh = pbr_dot(n, h).max(0.0);
        let ndh2 = ndh * ndh;
        let denom = ndh2 * (a2 - 1.0) + 1.0;
        a2 / (3.141592653589793 * denom * denom)
    }

    fn pbr_geometry_schlick_ggx(ndotx: f32, roughness: f32) -> f32 {
        let r = roughness + 1.0;
        let k = r * r / 8.0;
        ndotx / (ndotx * (1.0 - k) + k)
    }

    fn pbr_geometry_smith(n: [f32; 3], v: [f32; 3], l: [f32; 3], roughness: f32) -> f32 {
        let ndv = pbr_dot(n, v).max(0.0);
        let ndl = pbr_dot(n, l).max(0.0);
        pbr_geometry_schlick_ggx(ndv, roughness) * pbr_geometry_schlick_ggx(ndl, roughness)
    }

    fn pbr_fresnel_schlick(cos_theta: f32, f0: [f32; 3]) -> [f32; 3] {
        let factor = (1.0 - cos_theta).powf(5.0);
        [
            f0[0] + (1.0 - f0[0]) * factor,
            f0[1] + (1.0 - f0[1]) * factor,
            f0[2] + (1.0 - f0[2]) * factor,
        ]
    }

    fn pbr_direct(
        n: [f32; 3],
        v: [f32; 3],
        l: [f32; 3],
        light_color: f32,
        diffuse_color: [f32; 3],
        f0: [f32; 3],
        roughness: f32,
        ndotv: f32,
    ) -> [f32; 3] {
        let ndotl = pbr_dot(n, l).max(0.0);
        if ndotl <= 0.0 {
            return [0.0; 3];
        }
        let h = pbr_normalize([l[0] + v[0], l[1] + v[1], l[2] + v[2]]);
        let vdh = pbr_dot(v, h).max(0.0);
        let d = pbr_distribution_ggx(n, h, roughness);
        let g = pbr_geometry_smith(n, v, l, roughness);
        let f = pbr_fresnel_schlick(vdh, f0);
        let denom = 4.0 * ndotl * ndotv + 0.0001;
        let irradiance = light_color * ndotl;
        let mut out = [0.0f32; 3];
        for channel in 0..3 {
            let spec = d * g * f[channel] * ndotl / denom;
            out[channel] = diffuse_color[channel] * irradiance * RECIPROCAL_PI + spec * light_color;
        }
        out
    }

    /// The expected 8-bit channel value for `mode` + `srgb`.
    fn expected_byte(
        mode: ToneMappingMode,
        srgb: bool,
        exposure: f32,
        radiance: [f32; 3],
        channel: usize,
    ) -> u8 {
        let mapped = apply_tone_mapping(radiance, exposure, mode);
        let value = if srgb { linear_to_srgb(mapped) } else { mapped };
        (value[channel].clamp(0.0, 1.0) * 255.0).round() as u8
    }

    // --- ToneMappingMode ---------------------------------------------------

    #[test]
    fn tone_mapping_mode_round_trip() {
        for mode in [
            ToneMappingMode::None,
            ToneMappingMode::Linear,
            ToneMappingMode::Reinhard,
            ToneMappingMode::Cineon,
            ToneMappingMode::AcesFilmic,
            ToneMappingMode::AgX,
            ToneMappingMode::Neutral,
        ] {
            assert_eq!(ToneMappingMode::from_three_js(mode.to_three_js()), Some(mode));
        }
    }

    #[test]
    fn tone_mapping_mode_three_js_values() {
        assert_eq!(ToneMappingMode::None.to_three_js(), 0);
        assert_eq!(ToneMappingMode::Linear.to_three_js(), 1);
        assert_eq!(ToneMappingMode::Reinhard.to_three_js(), 2);
        assert_eq!(ToneMappingMode::Cineon.to_three_js(), 3);
        assert_eq!(ToneMappingMode::AcesFilmic.to_three_js(), 4);
        assert_eq!(ToneMappingMode::AgX.to_three_js(), 6);
        assert_eq!(ToneMappingMode::Neutral.to_three_js(), 7);
        assert_eq!(ToneMappingMode::from_three_js(5), None);
        assert_eq!(ToneMappingMode::from_three_js(99), None);
    }

    #[test]
    fn tone_mapping_mode_names() {
        assert_eq!(ToneMappingMode::None.name(), "NoToneMapping");
        assert_eq!(ToneMappingMode::AcesFilmic.name(), "ACESFilmicToneMapping");
        assert_eq!(ToneMappingMode::AgX.name(), "AgXToneMapping");
        assert_eq!(ToneMappingMode::Neutral.name(), "NeutralToneMapping");
        assert!(ToneMappingMode::None.is_none());
        assert!(!ToneMappingMode::Linear.is_none());
        assert_eq!(ToneMappingMode::default(), ToneMappingMode::None);
    }

    // --- CPU parity --------------------------------------------------------

    #[test]
    fn linear_tone_mapping_known_values() {
        assert_eq!(linear_tone_mapping([0.5, 1.0, 2.0], 1.0), [0.5, 1.0, 1.0]);
        assert_eq!(linear_tone_mapping([0.5, 1.0, 2.0], 2.0), [1.0, 1.0, 1.0]);
        assert_eq!(linear_tone_mapping([0.0, 0.0, 0.0], 1.0), [0.0, 0.0, 0.0]);
        assert_eq!(linear_tone_mapping([-1.0, 0.5, 2.0], 1.0), [0.0, 0.5, 1.0]);
    }

    #[test]
    fn reinhard_tone_mapping_known_values() {
        let out = reinhard_tone_mapping([0.5, 1.0, 2.0], 1.0);
        assert!((out[0] - 1.0 / 3.0).abs() < 1e-5);
        assert!((out[1] - 0.5).abs() < 1e-5);
        assert!((out[2] - 2.0 / 3.0).abs() < 1e-5);
        let out = reinhard_tone_mapping([0.5, 1.0, 2.0], 2.0);
        assert!((out[0] - 0.5).abs() < 1e-5);
        assert!((out[1] - 2.0 / 3.0).abs() < 1e-5);
        assert!((out[2] - 0.8).abs() < 1e-5);
        let out = reinhard_tone_mapping([100.0, 100.0, 100.0], 1.0);
        assert!(out[0] > 0.99 && out[0] <= 1.0);
    }

    #[test]
    fn cineon_tone_mapping_known_values() {
        let out = cineon_tone_mapping([0.5, 1.0, 2.0], 1.0);
        assert!((out[0] - 0.500_699_2).abs() < 1e-5);
        assert!((out[1] - 0.683_541_8).abs() < 1e-5);
        assert!((out[2] - 0.818_126_3).abs() < 1e-5);
        let out = cineon_tone_mapping([1.0, 1.0, 1.0], 1.0);
        assert!((out[0] - 0.683_541_8).abs() < 1e-5);
        assert_eq!(cineon_tone_mapping([0.0, 0.0, 0.0], 1.0), [0.0, 0.0, 0.0]);
        assert_eq!(
            cineon_tone_mapping([-1.0, -1.0, -1.0], 1.0),
            [0.0, 0.0, 0.0]
        );
    }

    #[test]
    fn aces_filmic_tone_mapping_known_values() {
        let out = aces_filmic_tone_mapping([1.0, 1.0, 1.0], 1.0);
        assert!((out[0] - 0.763_397_4).abs() < 1e-5);
        assert!((out[1] - 0.763_397_4).abs() < 1e-5);
        assert!((out[2] - 0.763_389_8).abs() < 1e-5);
        let out = aces_filmic_tone_mapping([0.18, 0.18, 0.18], 1.0);
        assert!((out[0] - 0.213_105_4).abs() < 1e-5);
        let out = aces_filmic_tone_mapping([1.0, 0.0, 0.0], 1.0);
        assert!((out[0] - 0.957_333_4).abs() < 1e-5);
        assert!((out[1] - 0.005_323_7).abs() < 1e-5);
        assert!((out[2] - 0.007_157_7).abs() < 1e-5);
        assert_eq!(
            aces_filmic_tone_mapping([0.0, 0.0, 0.0], 1.0),
            [0.0, 0.0, 0.0]
        );
    }

    #[test]
    fn agx_tone_mapping_known_values() {
        let out = agx_tone_mapping([1.0, 1.0, 1.0], 1.0);
        assert!((out[0] - 0.590_229_4).abs() < 1e-5);
        assert!((out[1] - 0.590_136_1).abs() < 1e-5);
        assert!((out[2] - 0.590_102_3).abs() < 1e-5);
        let out = agx_tone_mapping([0.18, 0.18, 0.18], 1.0);
        assert!((out[0] - 0.214_548_6).abs() < 1e-5);
        let out = agx_tone_mapping([1.0, 0.0, 0.0], 1.0);
        assert!((out[0] - 0.723_275_7).abs() < 1e-5);
        assert!((out[1] - 0.105_847_2).abs() < 1e-5);
        assert!((out[2] - 0.066_735_6).abs() < 1e-5);
        assert_eq!(agx_tone_mapping([0.0, 0.0, 0.0], 1.0), [0.0, 0.0, 0.0]);
    }

    #[test]
    fn neutral_tone_mapping_known_values() {
        let out = neutral_tone_mapping([0.18, 0.18, 0.18], 1.0);
        assert!((out[0] - 0.14).abs() < 1e-5);
        let out = neutral_tone_mapping([1.0, 1.0, 1.0], 1.0);
        assert!((out[0] - 0.869_090_9).abs() < 1e-5);
        let out = neutral_tone_mapping([1.0, 0.0, 0.0], 1.0);
        assert!((out[0] - 0.88).abs() < 1e-5);
        assert!((out[1] - 0.015_559_9).abs() < 1e-5);
        assert_eq!(
            neutral_tone_mapping([0.0, 0.0, 0.0], 1.0),
            [0.0, 0.0, 0.0]
        );
    }

    #[test]
    fn apply_tone_mapping_dispatch() {
        let color = [0.5, 1.0, 2.0];
        assert_eq!(apply_tone_mapping(color, 1.0, ToneMappingMode::None), color);
        for mode in [
            ToneMappingMode::Linear,
            ToneMappingMode::Reinhard,
            ToneMappingMode::Cineon,
            ToneMappingMode::AcesFilmic,
            ToneMappingMode::AgX,
            ToneMappingMode::Neutral,
        ] {
            let out = apply_tone_mapping(color, 1.0, mode);
            for channel in 0..3 {
                assert!(
                    out[channel] >= 0.0 && out[channel] <= 1.0,
                    "{mode:?} channel {channel} out of range: {out:?}"
                );
            }
        }
    }

    #[test]
    fn linear_to_srgb_known_values() {
        assert_eq!(linear_to_srgb([0.0, 0.0, 0.0]), [0.0, 0.0, 0.0]);
        // `1.055 * 1.0 - 0.055` is not exactly 1.0 in f32 (upstream quirk).
        let out = linear_to_srgb([1.0, 1.0, 1.0]);
        assert!((out[0] - 1.0).abs() < 1e-6);
        let out = linear_to_srgb([0.5, 0.5, 0.5]);
        assert!((out[0] - 0.735_360_6).abs() < 1e-5);
        // The linear segment is exact.
        let out = linear_to_srgb([0.003_130_8, 0.0, 0.0]);
        assert!((out[0] - 0.003_130_8 * 12.92).abs() < 1e-6);
    }

    #[test]
    fn post_uniform_layout() {
        assert_eq!(PostUniform::SIZE, 16);
        assert_eq!(size_of::<PostUniform>(), 16);
        assert_eq!(align_of::<PostUniform>(), 4);
        assert_eq!(bytemuck::bytes_of(&PostUniform::default()).len(), 16);
        let uniform = PostUniform::new(2.0, ToneMappingMode::AcesFilmic, true);
        assert_eq!(uniform.exposure, 2.0);
        assert_eq!(uniform.mode, 4);
        assert_eq!(uniform.flags, 1);
        assert_eq!(uniform.pad, 0);
        let uniform = PostUniform::new(1.0, ToneMappingMode::None, false);
        assert_eq!(uniform.mode, 0);
        assert_eq!(uniform.flags, 0);
    }

    // --- WGSL validation (CONTRACTS.md §9.4) -------------------------------

    #[test]
    fn post_shader_wgsl_validates() {
        let module = naga::front::wgsl::parse_str(POST_SHADER_WGSL).expect("post shader must parse");
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .expect("post shader must validate");
        let names: Vec<&str> = module
            .entry_points
            .iter()
            .map(|entry_point| entry_point.name.as_str())
            .collect();
        assert!(names.contains(&"vs_main"), "{names:?}");
        assert!(names.contains(&"fs_main"), "{names:?}");
    }

    #[test]
    fn post_shader_wgsl_has_all_operators() {
        for name in [
            "linearToneMapping",
            "reinhardToneMapping",
            "cineonToneMapping",
            "acesFilmicToneMapping",
            "agxToneMapping",
            "neutralToneMapping",
            "rrtAndODTFit",
            "agxDefaultContrastApprox",
            "linearToSRGB",
            "toneMapping",
        ] {
            assert!(POST_SHADER_WGSL.contains(name), "missing {name}");
        }
    }

    // --- renderer state ----------------------------------------------------

    #[test]
    fn hdr_tonemapping_defaults() {
        let renderer = WebGpuRenderer::new_headless(64, 64).expect("headless renderer");
        assert_eq!(renderer.tone_mapping(), ToneMappingMode::None);
        assert_eq!(renderer.tone_mapping_exposure(), 1.0);
        assert_eq!(renderer.output_color_space(), ColorSpace::Srgb);
        assert!(renderer.needs_output_transform());
        assert!(renderer.srgb_output());
        assert!(renderer.hdr_target().is_none());
    }

    #[test]
    fn hdr_tonemapping_setters() {
        let mut renderer = WebGpuRenderer::new_headless(64, 64).expect("headless renderer");
        renderer.set_tone_mapping(ToneMappingMode::AgX);
        renderer.set_tone_mapping_exposure(2.5);
        renderer.set_output_color_space(ColorSpace::LinearSrgb);
        assert_eq!(renderer.tone_mapping(), ToneMappingMode::AgX);
        assert_eq!(renderer.tone_mapping_exposure(), 2.5);
        assert_eq!(renderer.output_color_space(), ColorSpace::LinearSrgb);
        assert!(renderer.needs_output_transform());
        assert!(!renderer.srgb_output());
        renderer.set_tone_mapping(ToneMappingMode::None);
        assert!(!renderer.needs_output_transform());
    }

    // --- GPU acceptance ----------------------------------------------------

    /// Acceptance test: every tone mapping operator renders a non-blank frame
    /// and matches the CPU reference within 8-bit quantisation tolerance.
    #[test]
    fn hdr_tonemapping() {
        let mut renderer = WebGpuRenderer::new_headless(64, 64).expect("headless renderer");
        let (scene, camera_handle) = hdr_scene([2.0, 2.0, 2.0]);
        let camera = scene.camera(camera_handle);
        let radiance = centre_radiance([2.0, 2.0, 2.0]);

        renderer.set_tone_mapping(ToneMappingMode::None);
        renderer.render(&scene, camera).expect("render none");
        assert!(renderer.hdr_target().is_some(), "HDR target must be allocated");
        assert!(renderer.hdr_target().expect("hdr").is_hdr());
        let none = renderer.read_pixels().expect("read none");
        let none_centre = centre_pixel(&none, 64, 64);
        assert_eq!(none_centre[3], 255, "alpha must be preserved");

        for mode in [
            ToneMappingMode::Reinhard,
            ToneMappingMode::Cineon,
            ToneMappingMode::AcesFilmic,
            ToneMappingMode::AgX,
            ToneMappingMode::Neutral,
        ] {
            renderer.set_tone_mapping(mode);
            renderer.render(&scene, camera).expect("render");
            let pixels = renderer.read_pixels().expect("read");
            assert_eq!(pixels.len(), none.len());
            let centre = centre_pixel(&pixels, 64, 64);
            assert!(
                centre[0] > 0,
                "{mode:?} produced a black centre: {centre:?}"
            );
            assert_ne!(centre, none_centre, "{mode:?} must change the output");
            for channel in 0..3 {
                let expected = expected_byte(mode, true, 1.0, radiance, channel);
                let actual = centre[channel];
                assert!(
                    actual.abs_diff(expected) <= 3,
                    "{mode:?} channel {channel}: expected {expected}, got {actual} (centre {centre:?})"
                );
            }
        }
    }

    #[test]
    fn hdr_tonemapping_exposure() {
        let Some(mut renderer) = headless_renderer() else {
            return;
        };
        let (scene, camera_handle) = hdr_scene([0.5, 0.5, 0.5]);
        let camera = scene.camera(camera_handle);
        let radiance = centre_radiance([0.5, 0.5, 0.5]);

        renderer.set_tone_mapping(ToneMappingMode::AcesFilmic);
        renderer.set_tone_mapping_exposure(0.5);
        renderer.render(&scene, camera).expect("render 0.5");
        let dark = renderer.read_pixels().expect("read 0.5");
        renderer.set_tone_mapping_exposure(2.0);
        renderer.render(&scene, camera).expect("render 2.0");
        let bright = renderer.read_pixels().expect("read 2.0");
        let dark_centre = centre_pixel(&dark, 64, 64);
        let bright_centre = centre_pixel(&bright, 64, 64);
        assert!(
            bright_centre[0] > dark_centre[0],
            "exposure 2.0 must be brighter than 0.5: {dark_centre:?} vs {bright_centre:?}"
        );
        let expected = expected_byte(ToneMappingMode::AcesFilmic, true, 0.5, radiance, 0);
        assert!(
            dark_centre[0].abs_diff(expected) <= 3,
            "exposure 0.5 centre: expected {expected}, got {dark_centre:?}"
        );
    }

    #[test]
    fn hdr_tonemapping_output_color_space() {
        let Some(mut renderer) = headless_renderer() else {
            return;
        };
        let (scene, camera_handle) = hdr_scene([0.5, 0.5, 0.5]);
        let camera = scene.camera(camera_handle);
        let radiance = centre_radiance([0.5, 0.5, 0.5]);

        renderer.set_tone_mapping(ToneMappingMode::None);
        renderer.set_output_color_space(ColorSpace::Srgb);
        renderer.render(&scene, camera).expect("render srgb");
        let srgb = renderer.read_pixels().expect("read srgb");
        renderer.set_output_color_space(ColorSpace::LinearSrgb);
        renderer.render(&scene, camera).expect("render linear");
        let linear = renderer.read_pixels().expect("read linear");
        let srgb_centre = centre_pixel(&srgb, 64, 64);
        let linear_centre = centre_pixel(&linear, 64, 64);
        assert!(
            srgb_centre[0] > linear_centre[0],
            "sRGB output must be brighter than linear: {srgb_centre:?} vs {linear_centre:?}"
        );
        let expected = expected_byte(ToneMappingMode::None, false, 1.0, radiance, 0);
        assert!(
            linear_centre[0].abs_diff(expected) <= 3,
            "linear centre: expected {expected}, got {linear_centre:?}"
        );
    }

    #[test]
    fn hdr_tonemapping_resize_and_dispose() {
        let Some(mut renderer) = headless_renderer() else {
            return;
        };
        let (scene, camera_handle) = hdr_scene([1.0, 1.0, 1.0]);
        let camera = scene.camera(camera_handle);
        renderer.set_tone_mapping(ToneMappingMode::AcesFilmic);
        renderer.render(&scene, camera).expect("render");
        assert!(renderer.hdr_target().is_some());
        // Resizing drops the HDR target; the next render recreates it.
        renderer.set_size(32, 32);
        assert!(renderer.hdr_target().is_none());
        renderer.render(&scene, camera).expect("render after resize");
        let target = renderer.hdr_target().expect("hdr target");
        assert_eq!(target.width, 32);
        assert_eq!(target.height, 32);
        let frame = renderer.capture_frame().expect("capture");
        assert_eq!(frame.width, 32);
        assert_eq!(frame.height, 32);
        assert!(!frame.is_blank(0));
        renderer.dispose();
        assert!(renderer.is_disposed());
        assert!(renderer.hdr_target().is_none());
    }

    /// Acceptance test: the global `LightUniform` (group 0, binding 3) drives
    /// the rendered image. Zeroing all three intensities must black out the
    /// scene, and restoring the defaults must reproduce the original pixels
    /// byte-for-byte — proving both that the binding is live and that the
    /// default lighting is unchanged.
    #[test]
    fn hdr_light_uniform_is_live() {
        let Some(mut renderer) = headless_renderer() else {
            return;
        };
        let (scene, camera_handle) = hdr_scene([1.0, 1.0, 1.0]);
        let camera = scene.camera(camera_handle);
        renderer.render(&scene, camera).expect("render default");
        let default_pixels = renderer.read_pixels().expect("read default");
        let default_centre = centre_pixel(&default_pixels, 64, 64);
        assert!(
            default_centre[0] > 0,
            "default lighting must illuminate the triangle: {default_centre:?}"
        );

        // Zero every intensity: the fragment shader must output black.
        renderer.set_ambient(0.0);
        renderer.set_key_intensity(0.0);
        renderer.set_fill_intensity(0.0);
        renderer.render(&scene, camera).expect("render black");
        let black_pixels = renderer.read_pixels().expect("read black");
        let black_centre = centre_pixel(&black_pixels, 64, 64);
        assert_eq!(
            black_centre[0], 0,
            "zero light intensities must black out the triangle: {black_centre:?}"
        );

        // Restoring the defaults must reproduce the original image exactly.
        renderer.set_ambient(0.45);
        renderer.set_key_intensity(0.75);
        renderer.set_fill_intensity(0.3);
        renderer.render(&scene, camera).expect("render restored");
        let restored = renderer.read_pixels().expect("read restored");
        assert_eq!(
            centre_pixel(&restored, 64, 64),
            default_centre,
            "restoring the default intensities must restore the image"
        );
    }
}
