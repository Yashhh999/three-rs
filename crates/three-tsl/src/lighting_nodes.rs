//! Lighting nodes — 1:1 port of Three.js r188's `src/nodes/lighting/*.js`.
//!
//! # Upstream mapping
//!
//! | Rust item | Upstream file |
//! | --- | --- |
//! | [`LightsNode`], [`lights`] | `lighting/LightsNode.js` |
//! | [`LightNode`] (trait) | `lighting/LightingNode.js` + `lighting/AnalyticLightNode.js` |
//! | [`AnalyticLightNode`] | `lighting/AnalyticLightNode.js` |
//! | [`AmbientLightNode`] | `lighting/AmbientLightNode.js` |
//! | [`DirectionalLightNode`] | `lighting/DirectionalLightNode.js` |
//! | [`PointLightNode`], [`direct_point_light`] | `lighting/PointLightNode.js` |
//! | [`SpotLightNode`], [`spot_attenuation`] | `lighting/SpotLightNode.js` |
//! | [`HemisphereLightNode`] | `lighting/HemisphereLightNode.js` |
//! | [`RectAreaLightNode`], [`LtcSample`], [`LtcMatrices`] | `lighting/RectAreaLightNode.js` |
//! | [`LightProbeNode`] | `lighting/LightProbeNode.js` |
//! | [`light_probe_irradiance`] | `lighting/LightProbeNode.js` (`getLightProbeIrradiance`) |
//! | [`get_distance_attenuation`] | `lighting/LightUtils.js` (`getDistanceAttenuation`) |
//! | [`brdf_lambert`] | `functions/BSDF/BRDF_Lambert.js` |
//! | [`ltc_evaluate`], [`ltc_uv`], [`ltc_evaluate_volume`] | `functions/BSDF/LTC.js` |
//! | [`HEMISPHERE_WGSL`], [`HemisphereLightNode::emit_wgsl`] | `lighting/HemisphereLightNode.js` (`setup` / `radianceAt`) |
//! | [`LTC_WGSL`], [`RectAreaLightNode::emit_wgsl`] | `lighting/RectAreaLightNode.js` + `functions/BSDF/LTC.js` |
//! | [`Light`], [`LightKind`] | `lights/*.js` (data descriptors, see below) |
//! | [`LightingContext`] | `core/LightingContextNode.js` + `builder.context` |
//! | [`LightModel`] (trait) | `core/LightingModel.js` |
//! | [`LambertLightingModel`] | reference model; full PBR is `pbr_nodes.rs` |
//!
//! # Architecture
//!
//! `three-tsl` depends on `three-math` **only** (frozen dependency graph,
//! CONTRACTS.md §1). It therefore cannot depend on `three-lights` or
//! `three-core`. This module defines its own light descriptors ([`Light`],
//! [`LightKind`]) whose field names, defaults and semantics mirror
//! `three-lights` / `three_core::Light` 1:1; the renderer maps the arena
//! payloads onto them (see [`Light::from_world`]).
//!
//! The upstream TSL light nodes are *graph* nodes: `setupDirect()` returns
//! node-valued data (`{ lightDirection, lightColor }`) which the lighting model
//! consumes while emitting WGSL. This port keeps that exact split:
//!
//! * [`LightNode::setup_direct`] / [`LightNode::setup_direct_rect_area`] return
//!   value data ([`DirectLightData`] / [`DirectRectAreaLightData`]) — the
//!   CPU-side mirror of the upstream node tuples.
//! * [`LightNode::setup`] feeds that data into a [`LightModel`] trait object
//!   (upstream `builder.lightsNode.setupDirectLight(builder, this, data)` →
//!   `lightingModel.direct(data, builder)`).
//! * [`LightsNode::setup`] is the full evaluation entry point: it iterates the
//!   lights uniform array (the CPU mirror of `LightsUniform`), builds/reuses one
//!   [`LightNode`] per light (sorted by id, exactly like `sortLights`), runs the
//!   lighting model and returns the outgoing light.
//! * [`DirectionalLightNode::emit_wgsl`], [`PointLightNode::emit_wgsl`] and
//!   [`SpotLightNode::emit_wgsl`] emit a standalone WGSL module per node
//!   (v0.2.0 codegen mission). The module bakes the node's per-frame
//!   `renderGroup` uniforms as `const` values, embeds the shared
//!   [`DIRECT_LIGHTING_WGSL`] library and defines a `@fragment` smoke-test
//!   entry point. Every module is validated with naga by the matching
//!   `validate` method and by the `lighting_direct_validates` acceptance test.
//! * [`HemisphereLightNode::emit_wgsl`] and [`RectAreaLightNode::emit_wgsl`]
//!   emit the same kind of standalone module for the indirect hemisphere
//!   path (irradiance + GGX horizon prefiltering, [`HEMISPHERE_WGSL`]) and
//!   the rect-area LTC path ([`LTC_WGSL`]). They are validated with naga by
//!   the `lighting_hemi_validates` / `lighting_rect_validates` acceptance
//!   tests.
//!
//! The AST emitter (`wgsl.rs`) consumes the same data tuples when lowering
//! `Node::Lighting`. In addition, every light node carries a self-contained
//! `emit_wgsl` (v0.2.0 codegen mission) that emits a standalone,
//! naga-validated WGSL module — a 1:1 transcription of the upstream node
//! graph. The emitted function names (`get_distance_attenuation`,
//! `direct_point_light`, `direct_spot_light`, `direct_directional_light`,
//! `light_target_direction`, `brdf_lambert`, `lambert_direct`,
//! `hemisphere_irradiance`, `hemisphere_radiance_at`, `ltc_uv`,
//! `ltc_evaluate`, `ltc_matrices`, `ltc_fresnel`, ...) are the integration
//! surface for `three-wgpu`.
//!
//! # Numerical parity
//!
//! Every formula is copied operation-for-operation from the JavaScript source,
//! including its quirks:
//!
//! * Physically-correct distance attenuation
//!   `1 / max(d^decay, 0.01)` with the Frostbite cutoff window
//!   `(1 - (d/cutoff)^4)^2` clamped to `[0, 1]` ([`get_distance_attenuation`]).
//! * Spot cone attenuation is `smoothstep(coneCos, penumbraCos, angleCos)` with
//!   `coneCos = cos(angle)`, `penumbraCos = cos(angle * (1 - penumbra))`.
//! * Hemisphere irradiance is `mix(ground, sky, dotNL * 0.5 + 0.5)`; the
//!   specular radiance uses the r188 Student-t / box-filtered horizon formula.
//! * Rect area lights use the LTC edge-vector form factors
//!   ([`ltc_evaluate`]) with the Stephen-Hill Fresnel approximation.
//! * Light probes evaluate `SphericalHarmonics3::get_irradiance_at`
//!   (cosine-convolved SH, band 0..2).
//! * `LightsNode::custom_cache_key` is `cyrb53` over the upstream `_hashData`
//!   array (light id, castShadow flag, spot map/color hashes).
//!
//! # Shadow sampling
//!
//! The shadow section is a 1:1 port of the upstream shadow nodes:
//!
//! | Rust item | Upstream file |
//! | --- | --- |
//! | [`ShadowMapType`], [`ShadowSampler`], [`ShadowSamplingNode`] | `lighting/ShadowNode.js` |
//! | [`basic_shadow_filter`], [`pcf_shadow_filter`], [`vsm_shadow_filter`] | `lighting/ShadowFilterNode.js` |
//! | [`point_shadow_filter`], [`point_shadow_depth`] | `lighting/PointShadowNode.js` |
//! | [`setup_shadow_coord`], [`shadow_frustum_test`], [`shadow_depth_compare`] | `lighting/ShadowNode.js` (`setupShadowCoord` / `setupShadowFilter`) |
//! | [`view_z_to_orthographic_depth`], [`view_z_to_logarithmic_depth`], ... | `display/ViewportDepthNode.js` |
//! | [`interleaved_gradient_noise`], [`vogel_disk_sample`] | `utils/PostProcessingUtils.js` |
//! | [`CsmSplitMode`], [`CsmShadowNode`], [`uniform_split`], [`logarithmic_split`], [`practical_split`] | `examples/jsm/csm/CSMShadowNode.js` |
//!
//! Every formula is copied operation-for-operation from the JavaScript,
//! including its quirks (the `1 - shadowCoord.y` WebGPU flip, the
//! `coordZ ± bias` reversed-depth branch, the Chebyshev `p_max` remap, the
//! Vogel-disk 5-tap PCF with IGN rotation, the `0.25 * closestEdge²` CSM fade
//! margin). The CPU functions are the numerical reference; each node also
//! emits a standalone WGSL module ([`ShadowSamplingNode::emit_wgsl`],
//! [`CsmShadowNode::emit_wgsl`]) that is validated with naga in the unit
//! tests (`shadow_sampling_validates`, `cascaded_shadow_validates`).
//!
//! The emitted WGSL uses the frozen bind-group layout of CONTRACTS.md §9.4:
//! `@binding(5) @group(0) var<uniform> shadow: ShadowUniform;` and
//! `@binding(10) @group(1) var shadow_map: texture_depth_2d_array;`. The
//! comparison sampler lives at `@binding(11) @group(1)` (the frozen layout
//! stops at binding 10; the comparison sampler is the minimal extension the
//! hardware PCF path requires — documented deviation below).
//!
//! # Documented deviations (no contract amendment required)
//!
//! * **Shadows.** A light node carries an optional [`ShadowSamplingNode`]
//!   ([`AnalyticLightNode::shadow_sampling`]). [`AnalyticLightNode::evaluate_shadow`]
//!   samples the shadow map on the CPU and writes the factor into
//!   [`AnalyticLightNode::shadow_factor`] (default `1.0`), which every direct
//!   light multiplies into its color — exactly the upstream
//!   `colorNode.mul(shadowNode)` wiring. The GPU path is the emitted WGSL
//!   ([`ShadowSamplingNode::emit_wgsl`]); the shadow-map *rendering* (the depth
//!   pass) is owned by three-wgpu, which binds the same configuration to the
//!   frozen `ShadowUniform` and writes [`AnalyticLightNode::shadow_factor`].
//!   The comparison sampler at `@binding(11) @group(1)` extends the frozen
//!   §9.4 layout (which ends at binding 10) by one entry — the minimum needed
//!   for `textureSampleCompare`.
//! * **Spot projected textures.** `light.map` / `light.colorNode` projection
//!   requires the shadow matrix ([`light_projection_uv`] provides the math);
//!   the texture lookup itself is a bind-group concern of three-wgpu.
//! * **LTC LUT data.** The 64×64 `LTC_FLOAT_1/2` / `LTC_HALF_1/2` textures are
//!   binary data owned by the renderer. [`LtcSample`] carries the per-fragment
//!   LUT lookup result (`t1`, `t2`); [`LtcSample::identity`] is the exact
//!   diffuse fallback (identity `mInv`, constant Fresnel).
//! * **Light probe** ([`LightProbeNode`]). Deprecated upstream since r188 (the
//!   constructor warns and the node contributes nothing). Per the task contract
//!   this port restores the pre-r188 SH evaluation: [`LightProbeNode::setup`]
//!   adds `SH_irradiance(normal) * intensity` to the context irradiance.
//! * **Material lightings.** Upstream sorts `materialLightings + builtinLights`
//!   together by id. Here builtin lights are sorted by id and material
//!   lightings are appended afterwards (their order is caller-controlled).
//! * **`get_hash`.** Upstream returns the light *UUID*; [`Light`] uses a dense
//!   `u32` id, so hashes are `light-<id>` / `lights-<id>,<id>,...`.
//! * **Naming collision.** Upstream `core/LightingModel.js` is ported as the
//!   trait [`LightModel`] (not `LightingModel`) because `pbr_nodes.rs` already
//!   exports a `LightingModel` enum (the `Node::Lighting` model selector) and
//!   the frozen `pub use x::*;` re-exports in `lib.rs` would collide. The
//!   constant `RECIPROCAL_PI` is likewise private (the identical public
//!   constant lives in `pbr_nodes.rs`). If the orchestrator renames the
//!   `pbr_nodes` enum to `LightingModelKind`, this trait can be renamed back
//!   to `LightingModel` with a one-line sed.

#![allow(clippy::trivially_copy_pass_by_ref)] // JS-style `&self` API on Copy math types
#![allow(clippy::missing_const_for_fn)] // const-ness depends on three-math
#![allow(clippy::float_cmp)] // exact f32 comparisons are intentional (JS parity)
#![allow(clippy::imprecise_flops)] // mirror the JS source bit-for-bit
#![allow(clippy::suboptimal_flops)] // `4.0 * PI` etc. mirror the JS source
#![allow(clippy::unreadable_literal)] // cyrb53 / LTC polynomial constants
#![allow(clippy::similar_names)] // light_direction / light_target_direction
#![allow(clippy::return_self_not_must_use)] // builder methods return `&mut Self` (JS `return this`)
#![allow(clippy::unnecessary_wraps)] // `Option` mirrors upstream's nullable `setupDirect` return
#![allow(clippy::option_if_let_else)] // JS-style if/else over `Option`
#![allow(clippy::cast_possible_truncation)] // `usize -> f32` in numerical tests
#![allow(clippy::cast_precision_loss)] // `usize -> f32` in numerical tests
#![allow(clippy::excessive_precision)] // upstream JS constants are copied verbatim
#![allow(clippy::many_single_char_names)] // upstream JS math uses x/y/a/b/v names

use std::f32::consts::PI;
use std::fmt::Write as _;

use three_math::math_utils::{clamp, smoothstep as math_smoothstep};
use three_math::{Color, Matrix3, Matrix4, SphericalHarmonics3, Vector2, Vector3, Vector4};

use crate::validate::{NagaError, ValidatedShader, validate_wgsl};

/// `1 / Math.PI` as an `f32` (upstream `RECIPROCAL_PI`).
///
/// Private: `pbr_nodes.rs` exports the identical public `RECIPROCAL_PI`
/// constant; keeping this one private avoids a glob re-export collision.
const RECIPROCAL_PI: f32 = 1.0 / PI;

/// LTC LUT size (upstream `LUT_SIZE = 64.0`).
pub const LTC_LUT_SIZE: f32 = 64.0;

/// LTC LUT scale, `(LUT_SIZE - 1) / LUT_SIZE` (upstream `LUT_SCALE`).
pub const LTC_LUT_SCALE: f32 = (LTC_LUT_SIZE - 1.0) / LTC_LUT_SIZE;

/// LTC LUT bias, `0.5 / LUT_SIZE` (upstream `LUT_BIAS`).
pub const LTC_LUT_BIAS: f32 = 0.5 / LTC_LUT_SIZE;

// ─────────────────────────────────────────────────────────────────────────────
// JavaScript-parity scalar helpers
// ─────────────────────────────────────────────────────────────────────────────

/// JavaScript `Math.max(a, b)`: `NaN` propagates (unlike [`f32::max`]).
fn js_max(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a > b {
        a
    } else {
        b
    }
}

/// GLSL `saturate(x)` = `clamp(x, 0, 1)` with JavaScript `NaN` semantics.
fn saturate(x: f32) -> f32 {
    clamp(x, 0.0, 1.0)
}

/// GLSL `1.0 - x` (upstream TSL `oneMinus`).
fn one_minus(x: f32) -> f32 {
    1.0 - x
}

/// TSL `pow2(x)` = `mul(x, x)`.
fn pow2(x: f32) -> f32 {
    x * x
}

/// TSL `pow4(x)` = `mul(x, x, x, x)` — left-associative, exactly like the JS.
fn pow4(x: f32) -> f32 {
    let x2 = x * x;
    x2 * x * x
}

/// TSL `smoothstep(edge0, edge1, x)` (GLSL argument order).
///
/// Delegates to [`three_math::math_utils::smoothstep`] whose parameter order is
/// `(x, min, max)`.
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    math_smoothstep(x, edge0, edge1)
}

/// `mat4 * vec4(v, 0)` reduced to `.xyz` (no translation, no perspective divide).
///
/// Upstream: `cameraViewMatrix.mul( vec4( halfWidth, 0 ) ).xyz`.
fn transform_vector4_xyz(m: &Matrix4, v: &Vector3) -> Vector3 {
    let e = &m.elements;
    Vector3::new(
        e[0] * v.x + e[4] * v.y + e[8] * v.z,
        e[1] * v.x + e[5] * v.y + e[9] * v.z,
        e[2] * v.x + e[6] * v.y + e[10] * v.z,
    )
}

// ─────────────────────────────────────────────────────────────────────────────
// Color helpers (three-math's `Color` API is mutating; these are the owned
// functional forms used by the node math, with exact JS operator semantics)
// ─────────────────────────────────────────────────────────────────────────────

/// `a + b` component-wise (no clamping, like the TSL `add` node).
fn color_add(a: Color, b: Color) -> Color {
    let mut out = a;
    out.add(&b);
    out
}

/// `a - b` component-wise.
///
/// Unlike [`Color::sub`] this does **not** clamp at zero: TSL's `sub` node is a
/// plain subtraction, and clamping would break the LTC Fresnel math.
fn color_sub(a: Color, b: Color) -> Color {
    Color::new_rgb(a.r - b.r, a.g - b.g, a.b - b.b)
}

/// `a * b` component-wise (upstream `mul`).
fn color_mul(a: Color, b: Color) -> Color {
    let mut out = a;
    out.multiply(&b);
    out
}

/// `a * s` component-wise (upstream `multiplyScalar`).
fn color_mul_scalar(a: Color, s: f32) -> Color {
    let mut out = a;
    out.multiply_scalar(s);
    out
}

/// `a / s` component-wise (upstream `div`).
fn color_div_scalar(a: Color, s: f32) -> Color {
    Color::new_rgb(a.r / s, a.g / s, a.b / s)
}

/// `mix(a, b, alpha)` = `a + (b - a) * alpha` (upstream `mix` / `lerpColors`).
fn color_lerp(a: Color, b: Color, alpha: f32) -> Color {
    Color::new_rgb(
        a.r + (b.r - a.r) * alpha,
        a.g + (b.g - a.g) * alpha,
        a.b + (b.b - a.b) * alpha,
    )
}

/// `Color * vec3` component-wise (TSL treats colors as `vec3`).
fn color_mul_vec3(a: Color, b: Vector3) -> Color {
    Color::new_rgb(a.r * b.x, a.g * b.y, a.b * b.z)
}

// ─────────────────────────────────────────────────────────────────────────────
// Light descriptors — the CPU mirror of the `LightsUniform` array
// ─────────────────────────────────────────────────────────────────────────────

/// The kind of a light, selecting the matching [`LightNode`].
///
/// Mirrors `three_core::LightKind` (CONTRACTS.md §3.5) with the per-kind
/// parameters attached, so a single `Light` value is the CPU-side row of the
/// lights uniform array.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum LightKind {
    /// An ambient light ([`AmbientLightNode`]).
    #[default]
    Ambient,
    /// A hemisphere light ([`HemisphereLightNode`]) with a ground color.
    Hemisphere {
        /// The ground color (upstream `HemisphereLight.groundColor`, default
        /// white). The sky color is [`Light::color`].
        ground_color: Color,
    },
    /// A directional light ([`DirectionalLightNode`]).
    ///
    /// Aims from [`Light::matrix_world`] position toward
    /// [`Light::target_position`].
    Directional,
    /// A point light ([`PointLightNode`]).
    Point {
        /// Maximum range; `0` means no limit (upstream default `0`).
        distance: f32,
        /// Distance-falloff exponent (upstream default `2`).
        decay: f32,
    },
    /// A spot light ([`SpotLightNode`]).
    Spot {
        /// Maximum range; `0` means no limit (upstream default `0`).
        distance: f32,
        /// Maximum dispersion angle in radians (upstream default `PI / 3`).
        angle: f32,
        /// Penumbra fraction in `[0, 1]` (upstream default `0`).
        penumbra: f32,
        /// Distance-falloff exponent (upstream default `2`).
        decay: f32,
    },
    /// A rectangular area light ([`RectAreaLightNode`]).
    RectArea {
        /// Width of the emitting plane (upstream default `10`).
        width: f32,
        /// Height of the emitting plane (upstream default `10`).
        height: f32,
    },
    /// A spherical-harmonics light probe ([`LightProbeNode`]).
    ///
    /// **Deprecated since r188** upstream; evaluation is restored here per the
    /// task contract.
    LightProbe {
        /// The third-order spherical harmonics encoding the lighting.
        sh: SphericalHarmonics3,
    },
}

/// A light descriptor: one row of the lights uniform array.
///
/// Field names, defaults and semantics mirror `three-lights` /
/// `three_core::Light` 1:1. The renderer fills [`Light::matrix_world`] from the
/// arena `Object3D.matrix_world` and [`Light::target_position`] from the
/// directional/spot target object (a null target aims at the world origin,
/// matching the documented `ObjectHandle::NULL` convention).
///
/// ```
/// use three_math::{Color, Matrix4, Vector3};
/// use three_tsl::lighting_nodes::{Light, LightKind};
///
/// let light = Light::new(LightKind::Point { distance: 10.0, decay: 2.0 })
///     .with_id(7)
///     .with_color(Color::new_hex(0xff0000))
///     .with_intensity(2.0)
///     .with_matrix_world(Matrix4::make_translation(1.0, 2.0, 3.0));
/// assert_eq!(light.id, 7);
/// assert_eq!(light.world_position(), Vector3::new(1.0, 2.0, 3.0));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Light {
    /// Dense light id (upstream `Object3D.id`); the shader-cache sort key.
    pub id: u32,
    /// The light kind and its per-kind parameters.
    pub kind: LightKind,
    /// Base color (upstream `Light.color`, default white).
    pub color: Color,
    /// Intensity (upstream `Light.intensity`, default `1`).
    pub intensity: f32,
    /// Whether the light casts shadows (upstream `Object3D.castShadow`).
    pub cast_shadow: bool,
    /// Whether the light is visible (upstream `Object3D.visible`).
    pub visible: bool,
    /// World transform (upstream `light.matrixWorld`).
    pub matrix_world: Matrix4,
    /// World-space target position for directional/spot lights.
    ///
    /// A null target (`ObjectHandle::NULL`) aims at the world origin.
    pub target_position: Vector3,
}

impl Light {
    /// Constructs a light with the upstream defaults: id `0`, white color,
    /// intensity `1`, no shadows, visible, identity world matrix and a target
    /// at the world origin.
    #[must_use]
    pub fn new(kind: LightKind) -> Self {
        Self {
            id: 0,
            kind,
            color: Color::new(),
            intensity: 1.0,
            cast_shadow: false,
            visible: true,
            matrix_world: Matrix4::identity(),
            target_position: Vector3::ZERO,
        }
    }

    /// Builder: sets [`Light::id`] (upstream `Object3D.id`).
    #[must_use]
    pub fn with_id(mut self, id: u32) -> Self {
        self.id = id;
        self
    }

    /// Builder: sets [`Light::color`].
    #[must_use]
    pub fn with_color(mut self, color: Color) -> Self {
        self.color = color;
        self
    }

    /// Builder: sets [`Light::intensity`].
    #[must_use]
    pub fn with_intensity(mut self, intensity: f32) -> Self {
        self.intensity = intensity;
        self
    }

    /// Builder: sets [`Light::cast_shadow`].
    #[must_use]
    pub fn with_cast_shadow(mut self, cast_shadow: bool) -> Self {
        self.cast_shadow = cast_shadow;
        self
    }

    /// Builder: sets [`Light::visible`].
    #[must_use]
    pub fn with_visible(mut self, visible: bool) -> Self {
        self.visible = visible;
        self
    }

    /// Builder: sets [`Light::matrix_world`].
    #[must_use]
    pub fn with_matrix_world(mut self, matrix_world: Matrix4) -> Self {
        self.matrix_world = matrix_world;
        self
    }

    /// Builder: sets [`Light::target_position`].
    #[must_use]
    pub fn with_target_position(mut self, target_position: Vector3) -> Self {
        self.target_position = target_position;
        self
    }

    /// Returns the world-space position (upstream `setFromMatrixPosition(light.matrixWorld)`).
    #[must_use]
    pub fn world_position(&self) -> Vector3 {
        self.matrix_world.extract_position()
    }

    /// Returns `color * intensity` — the per-frame uniform value
    /// (upstream `AnalyticLightNode.update`: `color.copy(light.color).multiplyScalar(light.intensity)`).
    #[must_use]
    pub fn effective_color(&self) -> Color {
        color_mul_scalar(self.color, self.intensity)
    }

    /// Constructs a [`Light`] from the arena payload plus its world transform.
    ///
    /// This is the mapping the renderer performs when it flattens
    /// `World::lights` + `Object3D.matrix_world` into the lights uniform array.
    /// `kind_params` carries the per-kind fields of the typed `three-lights`
    /// struct (e.g. `PointLight::distance` / `decay`).
    ///
    /// The eight arguments mirror the eight payload fields one-for-one; they
    /// are kept positional (rather than grouped) so the renderer call site
    /// reads like the upstream struct literal.
    #[must_use]
    #[allow(clippy::too_many_arguments)] // mirrors the 8-field light payload
    pub fn from_world(
        id: u32,
        kind: LightKind,
        color: Color,
        intensity: f32,
        cast_shadow: bool,
        visible: bool,
        matrix_world: Matrix4,
        target_position: Vector3,
    ) -> Self {
        Self {
            id,
            kind,
            color,
            intensity,
            cast_shadow,
            visible,
            matrix_world,
            target_position,
        }
    }
}

impl Default for Light {
    /// Returns an ambient light with the upstream defaults (see [`Light::new`]).
    fn default() -> Self {
        Self::new(LightKind::Ambient)
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// LightUtils.js — distance attenuation, plus BRDF_Lambert.js
// ─────────────────────────────────────────────────────────────────────────────

/// Calculates, at a given distance from a light, the falloff of the light's
/// brightness (upstream `LightUtils.getDistanceAttenuation`).
///
/// Based upon Frostbite 3 "Moving to Physically-based Rendering", page 32,
/// equation 26: `E[window1]`.
///
/// ```text
/// distanceFalloff = 1 / max( lightDistance^decayExponent, 0.01 )
/// if cutoffDistance > 0:
///     distanceFalloff *= (1 - (lightDistance / cutoffDistance)^4)^2   [clamped to 0..1]
/// ```
///
/// ```
/// use three_tsl::lighting_nodes::get_distance_attenuation;
/// assert_eq!(get_distance_attenuation(1.0, 0.0, 2.0), 1.0);
/// assert_eq!(get_distance_attenuation(2.0, 0.0, 2.0), 0.25);
/// ```
#[must_use]
pub fn get_distance_attenuation(
    light_distance: f32,
    cutoff_distance: f32,
    decay_exponent: f32,
) -> f32 {
    // based upon Frostbite 3 Moving to Physically-based Rendering
    // page 32, equation 26: E[window1]
    let distance_falloff = js_max(light_distance.powf(decay_exponent), 0.01).recip();

    if cutoff_distance > 0.0 {
        let window = pow4(light_distance / cutoff_distance);
        let window = one_minus(window);
        let window = clamp(window, 0.0, 1.0);
        distance_falloff * pow2(window)
    } else {
        distance_falloff
    }
}

/// The punctual point-light term (upstream `PointLightNode.directPointLight`).
///
/// Returns `(lightDirection, lightColor)` where `lightDirection` is the
/// normalized direction from the shading point toward the light (view space)
/// and `lightColor = color * getDistanceAttenuation(...)`.
#[must_use]
pub fn direct_point_light(
    color: Color,
    light_vector: Vector3,
    cutoff_distance: f32,
    decay_exponent: f32,
) -> (Vector3, Color) {
    let light_direction = light_vector.normalize();
    let light_distance = light_vector.length();

    let attenuation = get_distance_attenuation(light_distance, cutoff_distance, decay_exponent);

    let light_color = color_mul_scalar(color, attenuation);

    (light_direction, light_color)
}

/// Lambertian diffuse BRDF (upstream `BRDF_Lambert`): `diffuseColor / PI`.
///
/// ```
/// use three_math::Color;
/// use three_tsl::lighting_nodes::brdf_lambert;
/// let brdf = brdf_lambert(Color::WHITE);
/// assert!((brdf.r - 0.31830987).abs() < 1e-7); // 1 / PI as f32
/// ```
#[must_use]
pub fn brdf_lambert(diffuse_color: Color) -> Color {
    color_mul_scalar(diffuse_color, RECIPROCAL_PI)
}

/// Spot cone attenuation (upstream `SpotLightNode.getSpotAttenuation`).
///
/// `smoothstep(coneCos, penumbraCos, angleCosine)` — `0` outside the cone,
/// `1` inside the inner cone, smooth across the penumbra.
#[must_use]
pub fn spot_attenuation(angle_cosine: f32, cone_cos: f32, penumbra_cos: f32) -> f32 {
    smoothstep(cone_cos, penumbra_cos, angle_cosine)
}

/// Projects a world-space position into spot-light UV space (upstream
/// `lightProjectionUV`): `shadowMatrix * position`, then `xyz / w`.
///
/// Used by the spot projected-texture branch; the texture lookup itself is a
/// bind-group concern of three-wgpu.
#[must_use]
pub fn light_projection_uv(shadow_matrix: &Matrix4, position_world: &Vector3) -> Vector3 {
    position_world.apply_matrix4_perspective(shadow_matrix)
}

// ─────────────────────────────────────────────────────────────────────────────
// BSDF/LTC.js — Linearly Transformed Cosines
// ─────────────────────────────────────────────────────────────────────────────

/// LTC UV lookup coordinates (upstream `LTC_Uv`).
///
/// Texture-parameterized by `roughness` (sqrt of GGX alpha) and
/// `sqrt(1 - cos(theta))`, remapped into the LUT's `[bias, bias + scale]`
/// range so bilinear filtering never samples the border texels.
#[must_use]
pub fn ltc_uv(n: Vector3, v: Vector3, roughness: f32) -> Vector2 {
    let dot_nv = saturate(n.dot(&v));

    // texture parameterized by sqrt( GGX alpha ) and sqrt( 1 - cos( theta ) )
    let uv = Vector2::new(roughness, one_minus(dot_nv).sqrt());

    uv.multiply_scalar(LTC_LUT_SCALE).add_scalar(LTC_LUT_BIAS)
}

/// Approximation of the form factor of a horizon-clipped rectangle
/// (upstream `LTC_ClippedSphereFormFactor`).
///
/// Real-Time Area Lighting: a Journey from Research to Production (p.102).
#[must_use]
pub fn ltc_clipped_sphere_form_factor(f: Vector3) -> f32 {
    let l = f.length();
    js_max((l * l + f.z) / (l + 1.0), 0.0)
}

/// Rational-polynomial edge vector form factor (upstream
/// `LTC_EdgeVectorFormFactor`).
///
/// Integrates `theta / sin(theta) / (2*PI)` along one polygon edge.
#[must_use]
pub fn ltc_edge_vector_form_factor(v1: Vector3, v2: Vector3) -> Vector3 {
    let x = v1.dot(&v2);
    let y = x.abs();

    // rational polynomial approximation to theta / sin( theta ) / 2PI
    let a = (y * 0.0145206 + 0.4965155) * y + 0.8543985;
    let b = (y + 4.1616724) * y + 3.4175940;
    let v = a / b;

    let theta_sintheta = if x > 0.0 {
        v
    } else {
        js_max(1.0 - x * x, 1e-7).sqrt().recip() * 0.5 - v
    };

    v1.cross(&v2).multiply_scalar(theta_sintheta)
}

/// Evaluates the LTC form factor of a rectangular light (upstream
/// `LTC_Evaluate`).
///
/// * `n` — view-space shading normal.
/// * `v` — view-space direction from the shading point toward the camera.
/// * `p` — view-space shading point.
/// * `m_inv` — the inverse LTC matrix (identity for the diffuse lobe).
/// * `corners` — the four light corners in view space, counter-clockwise
///   (see [`rect_area_corners`]).
///
/// Returns `vec3(0)` when the point is on the back side of the light plane
/// (the light's front face is assumed to wind counter-clockwise).
///
/// With `m_inv = identity` the result is the exact cosine-weighted form factor
/// of the polygon divided by `PI` — i.e. the diffuse irradiance per unit of
/// light radiance.
#[must_use]
pub fn ltc_evaluate(
    n: Vector3,
    v: Vector3,
    p: Vector3,
    m_inv: Matrix3,
    corners: [Vector3; 4],
) -> Vector3 {
    let [p0, p1, p2, p3] = corners;

    // bail if point is on back side of plane of light
    // assumes ccw winding order of light vertices
    let v1 = p1.sub(&p0);
    let v2 = p3.sub(&p0);

    let light_normal = v1.cross(&v2);
    let mut result = Vector3::ZERO;

    if light_normal.dot(&p.sub(&p0)) >= 0.0 {
        // construct orthonormal basis around N
        let t1 = v.sub(&n.multiply_scalar(v.dot(&n))).normalize();
        let t2 = n.cross(&t1).negate(); // negated from paper; possibly due to a different handedness of world coordinate system

        // compute transform
        let mut basis = Matrix3::new();
        basis.set(t1.x, t2.x, n.x, t1.y, t2.y, n.y, t1.z, t2.z, n.z);
        basis.transpose();
        let mut mat = Matrix3::new();
        mat.multiply_matrices(&m_inv, &basis);

        // transform rect & project rect onto sphere
        let coords0 = mat.apply_to_vector3(&p0.sub(&p)).normalize();
        let coords1 = mat.apply_to_vector3(&p1.sub(&p)).normalize();
        let coords2 = mat.apply_to_vector3(&p2.sub(&p)).normalize();
        let coords3 = mat.apply_to_vector3(&p3.sub(&p)).normalize();

        // calculate vector form factor
        let mut vector_form_factor = Vector3::ZERO;
        vector_form_factor = vector_form_factor.add(&ltc_edge_vector_form_factor(coords0, coords1));
        vector_form_factor = vector_form_factor.add(&ltc_edge_vector_form_factor(coords1, coords2));
        vector_form_factor = vector_form_factor.add(&ltc_edge_vector_form_factor(coords2, coords3));
        vector_form_factor = vector_form_factor.add(&ltc_edge_vector_form_factor(coords3, coords0));

        // adjust for horizon clipping
        result = Vector3::new_scalar(ltc_clipped_sphere_form_factor(vector_form_factor));
    }

    result
}

/// Volume variant of [`ltc_evaluate`] (upstream `LTC_Evaluate_Volume`).
///
/// Used by volumetric lighting: no basis transform is applied and the form
/// factor uses the absolute value of the vector form factor.
#[must_use]
pub fn ltc_evaluate_volume(p: Vector3, corners: [Vector3; 4]) -> Vector3 {
    let [p0, p1, p2, p3] = corners;

    let v1 = p1.sub(&p0);
    let v2 = p3.sub(&p0);

    let light_normal = v1.cross(&v2);
    let mut result = Vector3::ZERO;

    if light_normal.dot(&p.sub(&p0)) >= 0.0 {
        // transform rect & project rect onto sphere
        let coords0 = p0.sub(&p).normalize();
        let coords1 = p1.sub(&p).normalize();
        let coords2 = p2.sub(&p).normalize();
        let coords3 = p3.sub(&p).normalize();

        // calculate vector form factor
        let mut vector_form_factor = Vector3::ZERO;
        vector_form_factor = vector_form_factor.add(&ltc_edge_vector_form_factor(coords0, coords1));
        vector_form_factor = vector_form_factor.add(&ltc_edge_vector_form_factor(coords1, coords2));
        vector_form_factor = vector_form_factor.add(&ltc_edge_vector_form_factor(coords2, coords3));
        vector_form_factor = vector_form_factor.add(&ltc_edge_vector_form_factor(coords3, coords0));

        // adjust for horizon clipping
        result = Vector3::new_scalar(ltc_clipped_sphere_form_factor(vector_form_factor.abs()));
    }

    result
}

/// The four view-space corners of a rectangular area light
/// (upstream `PhysicalLightingModel.directRectArea`).
///
/// Counter-clockwise winding; the light shines in the local `-z` direction.
#[must_use]
pub fn rect_area_corners(
    light_position: &Vector3,
    half_width: &Vector3,
    half_height: &Vector3,
) -> [Vector3; 4] {
    [
        light_position.add(half_width).sub(half_height), // p0
        light_position.sub(half_width).sub(half_height), // p1
        light_position.sub(half_width).add(half_height), // p2
        light_position.add(half_width).add(half_height), // p3
    ]
}

/// The LTC matrices (`mInv`) built from an LTC LUT `t1` sample.
///
/// Upstream: `mat3( vec3( t1.x, 0, t1.y ), vec3( 0, 1, 0 ), vec3( t1.z, 0, t1.w ) )`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LtcMatrices {
    /// The inverse LTC matrix used by [`ltc_evaluate`].
    pub m_inv: Matrix3,
}

impl LtcMatrices {
    /// The identity LTC matrix (exact for the diffuse lobe).
    #[must_use]
    pub fn identity() -> Self {
        Self {
            m_inv: Matrix3::IDENTITY,
        }
    }

    /// Builds the LTC matrices from a `t1` LUT sample (a `vec4`).
    #[must_use]
    pub fn from_t1(t1: &Vector4) -> Self {
        let mut m_inv = Matrix3::new();
        m_inv.set(t1.x, 0.0, t1.z, 0.0, 1.0, 0.0, t1.y, 0.0, t1.w);
        Self { m_inv }
    }
}

/// A per-fragment LTC LUT lookup result (upstream `ltc_1.sample(uv)` /
/// `ltc_2.sample(uv)`).
///
/// The 64×64 LUT textures themselves are owned by the renderer (bind group 1);
/// this value is the sampled `vec4` pair. [`LtcSample::identity`] is the exact
/// fallback when no LUT is bound: identity `mInv` (diffuse is exact) and a
/// constant Fresnel equal to the specular color.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LtcSample {
    /// `ltc_1` sample: the LTC matrix coefficients.
    pub t1: Vector4,
    /// `ltc_2` sample: the LTC Fresnel coefficients (`x`, `y`).
    pub t2: Vector4,
}

impl LtcSample {
    /// The identity sample: `t1 = (1, 0, 0, 1)`, `t2 = (1, 0, 0, 0)`.
    #[must_use]
    pub fn identity() -> Self {
        Self {
            t1: Vector4::new(1.0, 0.0, 0.0, 1.0),
            t2: Vector4::new(1.0, 0.0, 0.0, 0.0),
        }
    }

    /// Builds a sample from the two raw `vec4` LUT lookups.
    #[must_use]
    pub fn from_t1_t2(t1: Vector4, t2: Vector4) -> Self {
        Self { t1, t2 }
    }

    /// The LTC matrices of this sample (see [`LtcMatrices::from_t1`]).
    #[must_use]
    pub fn matrices(&self) -> LtcMatrices {
        LtcMatrices::from_t1(&self.t1)
    }

    /// LTC Fresnel approximation by Stephen Hill
    /// (<http://blog.selfshadow.com/publications/s2016-advances/s2016_ltc_fresnel.pdf>).
    ///
    /// `fresnel = specularColor * t2.x + (specularF90 - specularColor) * t2.y`
    #[must_use]
    pub fn fresnel(&self, specular_color: Color, specular_f90: Color) -> Color {
        let f0 = color_mul_scalar(specular_color, self.t2.x);
        let rest = color_mul_scalar(color_sub(specular_f90, specular_color), self.t2.y);
        color_add(f0, rest)
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// LightProbe — SphericalHarmonics3 evaluation
// ─────────────────────────────────────────────────────────────────────────────

/// Cosine-convolved spherical-harmonics irradiance (upstream
/// `getLightProbeIrradiance` / `SphericalHarmonics3.getIrradianceAt`).
///
/// `normal` is assumed to be unit length. The result is scaled by
/// `intensity` (upstream `LightProbe.intensity`).
#[must_use]
pub fn light_probe_irradiance(sh: &SphericalHarmonics3, normal: &Vector3, intensity: f32) -> Color {
    let mut irradiance = Vector3::ZERO;
    sh.get_irradiance_at(normal, &mut irradiance);
    color_mul_scalar(
        Color::new_rgb(irradiance.x, irradiance.y, irradiance.z),
        intensity,
    )
}

/// Spherical-harmonics radiance (upstream `SphericalHarmonics3.getAt`).
///
/// `normal` is assumed to be unit length. The result is scaled by `intensity`.
#[must_use]
pub fn light_probe_radiance(sh: &SphericalHarmonics3, normal: &Vector3, intensity: f32) -> Color {
    let mut radiance = Vector3::ZERO;
    sh.get_at(normal, &mut radiance);
    color_mul_scalar(
        Color::new_rgb(radiance.x, radiance.y, radiance.z),
        intensity,
    )
}

// ─────────────────────────────────────────────────────────────────────────────
// LightingContext — the value mirror of `builder.context`
// ─────────────────────────────────────────────────────────────────────────────

/// The runtime lighting context (upstream `LightingContextNode.getContext()` +
/// `builder.context`).
///
/// Holds the shading-point data (view *and* world space, because hemisphere
/// lights and light probes evaluate in world space while punctual lights
/// evaluate in view space), the camera transforms, the material lobes the
/// lighting model needs, and the accumulated lighting terms.
#[derive(Clone, Debug)]
pub struct LightingContext {
    // --- shading point (mirrors builder.context) ---
    /// Shading point in view space (upstream `positionView`).
    pub position_view: Vector3,
    /// Shading normal in view space (upstream `normalView`).
    pub normal_view: Vector3,
    /// Direction from the shading point toward the camera, view space
    /// (upstream `positionViewDirection`).
    pub view_direction: Vector3,
    /// Shading point in world space (upstream `positionWorld`).
    pub position_world: Vector3,
    /// Shading normal in world space (upstream `normalWorld`).
    pub normal_world: Vector3,
    /// Material roughness (upstream `roughness`).
    pub roughness: f32,
    /// `camera.matrixWorldInverse` (upstream `cameraViewMatrix`).
    pub camera_view_matrix: Matrix4,
    /// `camera.matrixWorld` (upstream `cameraWorldMatrix`).
    pub camera_world_matrix: Matrix4,

    // --- material lobes (filled by the PBR layer; defaults are dielectric) ---
    /// Diffuse albedo contribution (upstream `diffuseContribution`).
    pub diffuse_contribution: Color,
    /// Specular F0 (upstream `specularColorBlended`).
    pub specular_color: Color,
    /// Specular F90 (upstream `specularF90`).
    pub specular_f90: Color,

    // --- accumulators (mirrors builder.context.reflectedLight) ---
    /// Accumulated indirect irradiance (upstream `irradiance`).
    pub irradiance: Color,
    /// Accumulated indirect radiance (upstream `radiance`).
    pub radiance: Color,
    /// Ambient occlusion factor, `1` = unoccluded (upstream `ambientOcclusion`).
    pub ambient_occlusion: f32,
    /// Direct diffuse (upstream `reflectedLight.directDiffuse`).
    pub direct_diffuse: Color,
    /// Direct specular (upstream `reflectedLight.directSpecular`).
    pub direct_specular: Color,
    /// Indirect diffuse (upstream `reflectedLight.indirectDiffuse`).
    pub indirect_diffuse: Color,
    /// Indirect specular (upstream `reflectedLight.indirectSpecular`).
    pub indirect_specular: Color,
    /// Clearcoat direct specular (upstream `clearcoatSpecularDirect`).
    pub clearcoat_specular_direct: Color,
    /// Clearcoat indirect radiance (upstream `clearcoatRadiance`).
    pub clearcoat_radiance: Color,
    /// Sheen indirect specular (upstream `sheenSpecularIndirect`).
    pub sheen_specular_indirect: Color,

    // --- r188 LightProbeGrid / backdrop extensions ---
    /// Pre-computed light-probe-grid irradiance (upstream
    /// `context.lightProbeIrradiance`), added once after all light nodes.
    pub light_probe_irradiance: Option<Color>,
    /// Transmission backdrop color (upstream `context.backdrop`).
    pub backdrop: Option<Color>,
    /// Transmission backdrop alpha (upstream `context.backdropAlpha`).
    pub backdrop_alpha: Option<f32>,
}

impl LightingContext {
    /// Constructs an empty context: zero shading point, identity cameras,
    /// white diffuse albedo, dielectric specular (`F0 = 0.04`, `F90 = 1`),
    /// zeroed accumulators and `ambient_occlusion = 1`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            position_view: Vector3::ZERO,
            normal_view: Vector3::ZERO,
            view_direction: Vector3::ZERO,
            position_world: Vector3::ZERO,
            normal_world: Vector3::ZERO,
            roughness: 0.0,
            camera_view_matrix: Matrix4::identity(),
            camera_world_matrix: Matrix4::identity(),
            diffuse_contribution: Color::WHITE,
            specular_color: Color::new_rgb(0.04, 0.04, 0.04),
            specular_f90: Color::WHITE,
            irradiance: Color::BLACK,
            radiance: Color::BLACK,
            ambient_occlusion: 1.0,
            direct_diffuse: Color::BLACK,
            direct_specular: Color::BLACK,
            indirect_diffuse: Color::BLACK,
            indirect_specular: Color::BLACK,
            clearcoat_specular_direct: Color::BLACK,
            clearcoat_radiance: Color::BLACK,
            sheen_specular_indirect: Color::BLACK,
            light_probe_irradiance: None,
            backdrop: None,
            backdrop_alpha: None,
        }
    }

    /// Adds `color` to [`LightingContext::irradiance`]
    /// (upstream `irradiance.addAssign`).
    pub fn add_irradiance(&mut self, color: Color) {
        self.irradiance = color_add(self.irradiance, color);
    }

    /// Adds `color` to [`LightingContext::radiance`]
    /// (upstream `radiance.addAssign`).
    pub fn add_radiance(&mut self, color: Color) {
        self.radiance = color_add(self.radiance, color);
    }

    /// Adds `color` to [`LightingContext::direct_diffuse`].
    pub fn add_direct_diffuse(&mut self, color: Color) {
        self.direct_diffuse = color_add(self.direct_diffuse, color);
    }

    /// Adds `color` to [`LightingContext::direct_specular`].
    pub fn add_direct_specular(&mut self, color: Color) {
        self.direct_specular = color_add(self.direct_specular, color);
    }

    /// Adds `color` to [`LightingContext::indirect_diffuse`].
    pub fn add_indirect_diffuse(&mut self, color: Color) {
        self.indirect_diffuse = color_add(self.indirect_diffuse, color);
    }

    /// Adds `color` to [`LightingContext::indirect_specular`].
    pub fn add_indirect_specular(&mut self, color: Color) {
        self.indirect_specular = color_add(self.indirect_specular, color);
    }

    /// Adds `color` to [`LightingContext::clearcoat_specular_direct`].
    pub fn add_clearcoat_specular_direct(&mut self, color: Color) {
        self.clearcoat_specular_direct = color_add(self.clearcoat_specular_direct, color);
    }

    /// Adds `color` to [`LightingContext::clearcoat_radiance`].
    pub fn add_clearcoat_radiance(&mut self, color: Color) {
        self.clearcoat_radiance = color_add(self.clearcoat_radiance, color);
    }

    /// Adds `color` to [`LightingContext::sheen_specular_indirect`].
    pub fn add_sheen_specular_indirect(&mut self, color: Color) {
        self.sheen_specular_indirect = color_add(self.sheen_specular_indirect, color);
    }

    /// The indirect-radiance term (upstream `PhysicalLightingModel.indirectRadiance`).
    ///
    /// Evaluates `radiance_at` along the reflection direction mixed toward the
    /// normal by `roughness^4`, transformed into world space, and adds the
    /// result to [`LightingContext::radiance`].
    pub fn indirect_radiance<F>(&mut self, radiance_at: F)
    where
        F: Fn(Vector3, f32) -> Color,
    {
        // Same lookups as EnvironmentNode, mixed with the normal for rough objects
        let radiance_normal = self.normal_view;
        let lookup_vec = self.view_direction.negate().reflect(&radiance_normal);
        let direction = lookup_vec
            .lerp(&radiance_normal, pow4(self.roughness))
            .normalize()
            .transform_direction(&self.camera_world_matrix);

        let radiance = radiance_at(direction, self.roughness);
        self.radiance = color_add(self.radiance, radiance);
    }

    /// `directDiffuse + indirectDiffuse`, with the transmission backdrop mix
    /// (upstream `LightsNode.setup`).
    #[must_use]
    pub fn total_diffuse(&self) -> Color {
        let mut total_diffuse = color_add(self.direct_diffuse, self.indirect_diffuse);

        if let Some(backdrop) = self.backdrop {
            total_diffuse = match self.backdrop_alpha {
                Some(backdrop_alpha) => color_lerp(total_diffuse, backdrop, backdrop_alpha),
                None => backdrop,
            };
        }

        total_diffuse
    }

    /// `directSpecular + indirectSpecular` (upstream `LightsNode.setup`).
    #[must_use]
    pub fn total_specular(&self) -> Color {
        color_add(self.direct_specular, self.indirect_specular)
    }

    /// `totalDiffuse + totalSpecular` (upstream `outgoingLightNode`).
    #[must_use]
    pub fn outgoing_light(&self) -> Color {
        color_add(self.total_diffuse(), self.total_specular())
    }
}

impl Default for LightingContext {
    /// Returns [`LightingContext::new`].
    fn default() -> Self {
        Self::new()
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// LightModel — the value mirror of `core/LightingModel.js`
// ─────────────────────────────────────────────────────────────────────────────

/// The direct-light data produced by a punctual [`LightNode`]
/// (upstream `setupDirect()` return value).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DirectLightData {
    /// Normalized direction from the shading point toward the light, in view
    /// space (upstream `lightDirection`).
    pub light_direction: Vector3,
    /// Light color including intensity, attenuation and shadow factor
    /// (upstream `lightColor`).
    pub light_color: Color,
}

/// The direct-light data produced by a [`RectAreaLightNode`]
/// (upstream `setupDirectRectArea()` return value).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DirectRectAreaLightData {
    /// Light color including intensity (upstream `lightColor`).
    pub light_color: Color,
    /// Light center in view space (upstream `lightPosition`).
    pub light_position: Vector3,
    /// Half-width edge in view space (upstream `halfWidth`).
    pub half_width: Vector3,
    /// Half-height edge in view space (upstream `halfHeight`).
    pub half_height: Vector3,
    /// The LTC LUT sample (upstream `ltc_1` / `ltc_2`).
    pub ltc: LtcSample,
}

/// Abstract lighting model (upstream `core/LightingModel.js`).
///
/// The methods are executed at different points during the light evaluation
/// process. [`LambertLightingModel`] is the diffuse-only reference model; the
/// full GGX/Smith/Schlick physical model is owned by `pbr_nodes.rs`.
pub trait LightModel: Send + Sync {
    /// Whether the lighting model is required for the given lights
    /// (upstream `isRequired`). Defaults to `lights_node.has_lights()`.
    fn is_required(&self, lights_node: &LightsNode) -> bool {
        lights_node.has_lights()
    }

    /// Sets up lighting model and context data (upstream `start`): builds all
    /// light nodes, then runs the indirect term.
    ///
    /// Implementations delegate to [`start_lighting_model`]:
    ///
    /// ```ignore
    /// fn start(&self, lights_node: &LightsNode, context: &mut LightingContext) {
    ///     start_lighting_model(self, lights_node, context);
    /// }
    /// ```
    ///
    /// (A default body cannot forward `&Self` to `&dyn LightModel` — the
    /// unsizing coercion requires `Self: Sized`, which trait objects lack.)
    fn start(&self, lights_node: &LightsNode, context: &mut LightingContext);

    /// Final tasks like final updates to the outgoing light (upstream `finish`).
    fn finish(&self, _context: &mut LightingContext) {}

    /// The direct light term for directional/point/spot lights
    /// (upstream `direct`).
    fn direct(&self, _data: DirectLightData, _context: &mut LightingContext) {}

    /// The direct light term for rect area lights (upstream `directRectArea`).
    fn direct_rect_area(&self, _data: DirectRectAreaLightData, _context: &mut LightingContext) {}

    /// The indirect light term (upstream `indirect`).
    fn indirect(&self, _context: &mut LightingContext) {}

    /// Reflects ambient and hemisphere lights as a distant environment
    /// (upstream `indirectRadiance`). `radiance_at` returns the prefiltered
    /// radiance for a world-space direction and roughness.
    fn indirect_radiance(
        &self,
        radiance_at: &dyn Fn(Vector3, f32) -> Color,
        context: &mut LightingContext,
    ) {
        context.indirect_radiance(radiance_at);
    }

    /// The ambient occlusion term (upstream `ambientOcclusion`); must be
    /// called manually by the lighting model's indirect term.
    fn ambient_occlusion(&self, _context: &mut LightingContext) {}
}

/// Runs the upstream `LightModel.start` sequence: builds all light nodes
/// (the direct term), then runs the indirect term.
///
/// This is the orchestration entry point used by [`LightsNode::setup`] and by
/// every [`LightModel::start`] implementation.
pub fn start_lighting_model(
    model: &dyn LightModel,
    lights_node: &LightsNode,
    context: &mut LightingContext,
) {
    // lights (direct)
    lights_node.setup_lights(context, model);

    // indirect
    model.indirect(context);
}

/// Diffuse-only reference lighting model.
///
/// Implements the punctual direct term (`irradiance = lightColor * saturate(N·L)`,
/// `directDiffuse += irradiance * BRDF_Lambert(diffuseContribution)`), the
/// full LTC rect-area term (diffuse with identity `mInv`, specular with the
/// Stephen-Hill Fresnel approximation), and the indirect term
/// (`indirectDiffuse = irradiance * BRDF_Lambert * AO`,
/// `indirectSpecular = radiance`). The GGX specular lobe and the IBL/PMREM
/// environment path are intentionally absent — they are owned by
/// `pbr_nodes.rs` (`PhysicalLightingModel`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LambertLightingModel;

impl LightModel for LambertLightingModel {
    fn start(&self, lights_node: &LightsNode, context: &mut LightingContext) {
        start_lighting_model(self, lights_node, context);
    }

    fn direct(&self, data: DirectLightData, context: &mut LightingContext) {
        let dot_nl = clamp(context.normal_view.dot(&data.light_direction), 0.0, 1.0);
        let irradiance = color_mul_scalar(data.light_color, dot_nl);

        let diffuse_brdf = brdf_lambert(context.diffuse_contribution);
        let diffuse = color_mul(irradiance, diffuse_brdf);
        context.add_direct_diffuse(diffuse);
    }

    fn indirect(&self, context: &mut LightingContext) {
        // Energy reflected by the specular lobe is not available to the
        // diffuse layer; the reference model approximates the multi-bounce
        // occlusion with the plain ambient-occlusion factor.
        let diffuse_irradiance = color_mul_scalar(context.irradiance, context.ambient_occlusion);
        let diffuse = color_mul(
            diffuse_irradiance,
            brdf_lambert(context.diffuse_contribution),
        );
        context.add_indirect_diffuse(diffuse);

        // Uniform-environment approximation: the radiance accumulated by the
        // ambient / hemisphere / probe nodes is the indirect specular term.
        context.add_indirect_specular(context.radiance);
    }

    fn direct_rect_area(&self, data: DirectRectAreaLightData, context: &mut LightingContext) {
        let corners = rect_area_corners(&data.light_position, &data.half_width, &data.half_height);
        let m_inv = data.ltc.matrices().m_inv;

        // diffuse lobe: identity LTC matrix (exact)
        let diffuse_ltc = ltc_evaluate(
            context.normal_view,
            context.view_direction,
            context.position_view,
            Matrix3::IDENTITY,
            corners,
        );
        let diffuse = color_mul_vec3(
            color_mul(data.light_color, context.diffuse_contribution),
            diffuse_ltc,
        );
        context.add_direct_diffuse(diffuse);

        // specular lobe: LTC Fresnel approximation by Stephen Hill
        let fresnel = data
            .ltc
            .fresnel(context.specular_color, context.specular_f90);
        let specular_ltc = ltc_evaluate(
            context.normal_view,
            context.view_direction,
            context.position_view,
            m_inv,
            corners,
        );
        let specular = color_mul_vec3(color_mul(data.light_color, fresnel), specular_ltc);
        context.add_direct_specular(specular);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// LightNode — the value mirror of LightingNode.js + AnalyticLightNode.js
// ─────────────────────────────────────────────────────────────────────────────

/// Base trait for lighting nodes (upstream `LightingNode` / `AnalyticLightNode`).
///
/// A light node owns one [`Light`] snapshot plus its derived per-frame uniforms
/// (upstream `update(frame)`), and contributes to a [`LightingContext`] during
/// `setup` (upstream `build(builder)`).
pub trait LightNode: Send + Sync {
    /// Returns this node as a type-erased `&dyn Any`, enabling downcasting to
    /// the concrete node type (mirrors `three_lights::Light::as_any`).
    fn as_any(&self) -> &dyn std::any::Any;

    /// The id of the light this node was built for (upstream `light.id`).
    fn light_id(&self) -> u32;

    /// Type-testing flag (upstream `isAnalyticLightNode`, always `true` here).
    fn is_analytic_light_node(&self) -> bool {
        true
    }

    /// Stable shader-cache key (upstream `getHash()`).
    fn get_hash(&self) -> String;

    /// Refreshes the derived uniforms from the light (upstream `update(frame)`).
    fn update(&mut self, light: &Light);

    /// Produces the punctual direct-light data (upstream `setupDirect`).
    ///
    /// Returns `None` for indirect-only nodes (ambient, hemisphere, probe).
    fn setup_direct(&self, _context: &mut LightingContext) -> Option<DirectLightData> {
        None
    }

    /// Produces the rect-area direct-light data (upstream `setupDirectRectArea`).
    ///
    /// Returns `None` for every node except [`RectAreaLightNode`].
    fn setup_direct_rect_area(
        &self,
        _context: &mut LightingContext,
    ) -> Option<DirectRectAreaLightData> {
        None
    }

    /// The full setup entry point (upstream `AnalyticLightNode.setup`).
    ///
    /// Feeds the direct data into the lighting model, exactly like
    /// `builder.lightsNode.setupDirectLight(builder, this, data)`.
    fn setup(&self, context: &mut LightingContext, model: &dyn LightModel) {
        if let Some(data) = self.setup_direct(context) {
            model.direct(data, context);
        }

        if let Some(data) = self.setup_direct_rect_area(context) {
            model.direct_rect_area(data, context);
        }
    }
}

/// Common state of every analytic light node
/// (upstream `AnalyticLightNode`).
///
/// Embedded by composition in the concrete nodes ([`AmbientLightNode`],
/// [`DirectionalLightNode`], ...), mirroring the upstream class hierarchy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnalyticLightNode {
    /// The light snapshot this node was built from (upstream `this.light`).
    pub light: Light,
    /// `light.color * light.intensity` (upstream `colorNode` uniform value).
    pub color: Color,
    /// The pre-shadow color, retained so shadows can be disposed
    /// (upstream `baseColorNode`).
    pub base_color: Option<Color>,
    /// The shadowed color (upstream `shadowColorNode`).
    pub shadow_color: Option<Color>,
    /// The evaluated shadow factor multiplied into the light color
    /// (upstream `colorNode.mul(shadowNode)`). `1.0` = unshadowed.
    ///
    /// The renderer writes this after evaluating the shadow map; see
    /// [`AnalyticLightNode::setup_shadow`] and
    /// [`AnalyticLightNode::evaluate_shadow`].
    pub shadow_factor: f32,
    /// The optional shadow sampling configuration (upstream `shadowNode`).
    ///
    /// When set, [`AnalyticLightNode::evaluate_shadow`] samples the shadow map
    /// on the CPU and the emitted WGSL binds the same configuration to the
    /// frozen `ShadowUniform`. `None` = no shadow (the renderer may still write
    /// [`AnalyticLightNode::shadow_factor`] directly).
    pub shadow_sampling: Option<ShadowSamplingNode>,
}

impl AnalyticLightNode {
    /// Constructs the common state and initializes `color` from the light.
    #[must_use]
    pub fn new(light: Light) -> Self {
        let mut node = Self {
            light,
            color: Color::BLACK,
            base_color: None,
            shadow_color: None,
            shadow_factor: 1.0,
            shadow_sampling: None,
        };
        node.update_color();
        node
    }

    /// Builder: attaches a [`ShadowSamplingNode`] configuration
    /// (upstream `AnalyticLightNode.shadowNode`).
    #[must_use]
    pub fn with_shadow_sampling(mut self, sampling: ShadowSamplingNode) -> Self {
        self.shadow_sampling = Some(sampling);
        self
    }

    /// The CPU shadow coordinate reference for the configured sampling node
    /// (upstream `ShadowNode.setupShadowCoord`).
    ///
    /// Returns `None` when no [`ShadowSamplingNode`] is configured. Point
    /// lights use the light→fragment vector instead of the mat4 projection;
    /// see [`ShadowSamplingNode::sample_point`].
    #[must_use]
    pub fn shadow_coord(&self, context: &LightingContext) -> Option<Vector3> {
        let sampling = self.shadow_sampling?;
        let shadow_position =
            sampling.shadow_position(context.position_world, context.normal_world);
        Some(sampling.setup_shadow_coord(shadow_position))
    }

    /// Evaluates the configured shadow into [`AnalyticLightNode::shadow_factor`]
    /// and returns it (upstream `AnalyticLightNode.setupShadow`).
    ///
    /// Uses [`ShadowSamplingNode::sample`] with `depth_at` (the CPU mirror of
    /// the shadow depth texture lookup) and `screen_coordinate` (the PCF IGN
    /// rotation seed). Returns `1.0` (unshadowed) when no
    /// [`ShadowSamplingNode`] is configured. Point lights use
    /// [`ShadowSamplingNode::sample_point`] directly.
    pub fn evaluate_shadow<F>(
        &mut self,
        context: &LightingContext,
        screen_coordinate: Vector2,
        depth_at: F,
    ) -> f32
    where
        F: Fn(Vector2) -> f32,
    {
        let Some(sampling) = self.shadow_sampling else {
            return 1.0;
        };
        let shadow_position =
            sampling.shadow_position(context.position_world, context.normal_world);
        let shadow_coord = sampling.setup_shadow_coord(shadow_position);
        let factor = sampling.sample(shadow_coord, screen_coordinate, depth_at);
        self.shadow_factor = factor;
        factor
    }

    /// Refreshes the light snapshot and `color` (upstream `update`).
    pub fn update(&mut self, light: &Light) {
        self.light = *light;
        self.update_color();
    }

    /// Recomputes [`AnalyticLightNode::color`] = `light.color * light.intensity`.
    pub fn update_color(&mut self) {
        self.color = self.light.effective_color();
    }

    /// Stable shader-cache key (upstream `getHash()` returns `light.uuid`;
    /// here the dense light id).
    #[must_use]
    pub fn get_hash(&self) -> String {
        format!("light-{}", self.light.id)
    }

    /// Shadow-setup hook (upstream `setupShadow`).
    ///
    /// The GPU shadow-map *rendering* (the depth pass) and the per-fragment
    /// WGSL evaluation are owned by three-wgpu; this hook is a no-op. The
    /// renderer writes the evaluated factor into
    /// [`AnalyticLightNode::shadow_factor`], or calls
    /// [`AnalyticLightNode::evaluate_shadow`] for a CPU reference evaluation.
    /// The [`AnalyticLightNode::shadow_sampling`] configuration is retained so
    /// the renderer can bind it to the emitted `ShadowUniform`.
    pub fn setup_shadow(&mut self, _context: &mut LightingContext) {}

    /// Frees the shadow state (upstream `disposeShadow`).
    ///
    /// Resets [`AnalyticLightNode::shadow_factor`] to `1.0` and clears the
    /// shadow colors. The [`AnalyticLightNode::shadow_sampling`] configuration
    /// is retained (it is light configuration, not per-frame state).
    pub fn dispose_shadow(&mut self) {
        self.shadow_color = None;
        self.base_color = None;
        self.shadow_factor = 1.0;
    }

    /// The direction from the light's target toward the light, in view space
    /// (upstream `lightTargetDirection`).
    #[must_use]
    pub fn light_target_direction(&self, view_matrix: &Matrix4) -> Vector3 {
        let world_position = self.light.world_position();
        world_position
            .sub(&self.light.target_position)
            .transform_direction(view_matrix)
    }

    /// The light's world position transformed into view space
    /// (upstream `lightViewPosition`).
    #[must_use]
    pub fn light_view_position(&self, view_matrix: &Matrix4) -> Vector3 {
        self.light.world_position().apply_matrix4(view_matrix)
    }

    /// The light vector: from the shading point to the light, view space
    /// (upstream `getLightVector`).
    #[must_use]
    pub fn light_vector(&self, context: &LightingContext) -> Vector3 {
        self.light_view_position(&context.camera_view_matrix)
            .sub(&context.position_view)
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// WGSL emission — direct lighting (directional / point / spot)
// ─────────────────────────────────────────────────────────────────────────────
//
// The v0.2.0 codegen mission ("Full TSL PBR shading & lighting WGSL codegen,
// 100% naga-validated") closes the v0.1.0 gap documented in JOURNAL.md
// ("TSL Lighting/Pbr/... emitters are first-pass polyfills"). Each direct light
// node emits a standalone WGSL module that is a 1:1 transcription of the
// upstream r188 node graph:
//
//   DirectionalLightNode.setupDirect   -> direct_directional_light
//   PointLightNode.directPointLight    -> direct_point_light
//   SpotLightNode.setupDirect          -> direct_spot_light
//   LightUtils.getDistanceAttenuation  -> get_distance_attenuation
//   Lights.lightTargetDirection        -> light_target_direction
//   AnalyticLightNode.getLightVector   -> get_light_vector
//   BRDF_Lambert                       -> brdf_lambert
//   LambertLightingModel.direct        -> lambert_direct
//
// Following the `skinning_nodes.rs` precedent, the module bakes the node's
// per-frame `renderGroup` uniforms as `const` values and defines a `@fragment`
// smoke-test entry point. The renderer (three-wgpu) replaces the consts with
// the frozen CONTRACTS.md §9.4 `LightsUniform` binding at integration time;
// the emitted function signatures are the integration surface.

/// Formats an `f32` as a WGSL float literal.
///
/// `Debug` formatting of finite `f32` values always produces a valid WGSL
/// literal (`1.0`, `0.1`, `1e-10`, `-0.0`). WGSL has no `inf`/`NaN` literals,
/// so those clamp to `±f32::MAX` / `0.0` to keep the emitted module valid.
#[inline]
fn wgsl_float(value: f32) -> String {
    if value.is_nan() {
        return "0.0".to_owned();
    }
    if value.is_infinite() {
        return if value > 0.0 {
            "3.4028235e38".to_owned()
        } else {
            "-3.4028235e38".to_owned()
        };
    }
    format!("{value:?}")
}

/// Formats a `vec3<f32>` constructor expression from a [`Vector3`].
#[inline]
fn wgsl_vec3_expr(v: &Vector3) -> String {
    let x = wgsl_float(v.x);
    let y = wgsl_float(v.y);
    let z = wgsl_float(v.z);
    format!("vec3<f32>({x}, {y}, {z})")
}

/// Formats a `vec3<f32>` constructor expression from a [`Color`] (TSL treats
/// colors as `vec3`).
#[inline]
fn wgsl_color_expr(color: Color) -> String {
    let r = wgsl_float(color.r);
    let g = wgsl_float(color.g);
    let b = wgsl_float(color.b);
    format!("vec3<f32>({r}, {g}, {b})")
}

/// Formats a `mat4x4<f32>` constructor expression from column-major elements
/// (Three.js `elements[0..4]` is column 0, matching WGSL `m[0]`).
#[inline]
fn wgsl_mat4_expr(m: &Matrix4) -> String {
    let elements = m
        .elements
        .iter()
        .map(|element| wgsl_float(*element))
        .collect::<Vec<_>>()
        .join(", ");
    format!("mat4x4<f32>({elements})")
}

/// The shared direct-lighting WGSL library emitted by every direct light node.
///
/// 1:1 transcription of the upstream r188 node graph (see the section docs).
/// The `DirectLightData` struct mirrors the CPU [`DirectLightData`]; every
/// function takes its runtime inputs as parameters so the renderer can bind
/// real uniforms instead of the smoke-test `const` defaults.
const DIRECT_LIGHTING_WGSL: &str = r#"// DirectLightData — WGSL mirror of the CPU DirectLightData struct
// (upstream AnalyticLightNode.setupDirect() return value).
struct DirectLightData {
	light_direction : vec3<f32>,
	light_color : vec3<f32>,
};

// LightUtils.getDistanceAttenuation — Frostbite 3 "Moving to Physically-based
// Rendering", page 32, equation 26: E[window1].
// NOTE: the CPU mirror (get_distance_attenuation) reproduces JS Math.max NaN
// propagation; WGSL max returns the non-NaN operand instead.
fn get_distance_attenuation( light_distance : f32, cutoff_distance : f32, decay_exponent : f32 ) -> f32 {
	let distance_falloff = 1.0 / max( pow( light_distance, decay_exponent ), 0.01 );
	let ratio = light_distance / cutoff_distance;
	let ratio4 = ratio * ratio * ratio * ratio; // .pow4()
	let window = clamp( 1.0 - ratio4, 0.0, 1.0 ); // .oneMinus().clamp()
	let window2 = window * window; // .pow2()
	let attenuated = distance_falloff * window2;
	return select( distance_falloff, attenuated, cutoff_distance > 0.0 );
}

// Vector3.transformDirection — upper-left 3x3 sub-matrix, then normalize.
fn transform_direction( m : mat4x4<f32>, v : vec3<f32> ) -> vec3<f32> {
	return normalize( vec3<f32>(
		m[0].x * v.x + m[1].x * v.y + m[2].x * v.z,
		m[0].y * v.x + m[1].y * v.y + m[2].y * v.z,
		m[0].z * v.x + m[1].z * v.y + m[2].z * v.z
	) );
}

// Lights.lightTargetDirection — cameraViewMatrix.transformDirection( lightPosition - lightTargetPosition ).
fn light_target_direction( light_position : vec3<f32>, light_target_position : vec3<f32>, camera_view_matrix : mat4x4<f32> ) -> vec3<f32> {
	return transform_direction( camera_view_matrix, light_position - light_target_position );
}

// Lights.lightViewPosition — ( cameraViewMatrix * vec4( lightPosition, 1 ) ).xyz
fn light_view_position( light_position : vec3<f32>, camera_view_matrix : mat4x4<f32> ) -> vec3<f32> {
	return ( camera_view_matrix * vec4<f32>( light_position, 1.0 ) ).xyz;
}

// AnalyticLightNode.getLightVector — lightViewPosition( light ) - positionView
fn get_light_vector( light_position : vec3<f32>, camera_view_matrix : mat4x4<f32>, position_view : vec3<f32> ) -> vec3<f32> {
	return light_view_position( light_position, camera_view_matrix ) - position_view;
}

// PointLightNode.directPointLight
fn direct_point_light( color : vec3<f32>, light_vector : vec3<f32>, cutoff_distance : f32, decay_exponent : f32 ) -> DirectLightData {
	let light_direction = normalize( light_vector );
	let light_distance = length( light_vector );
	let attenuation = get_distance_attenuation( light_distance, cutoff_distance, decay_exponent );
	let light_color = color * attenuation;
	return DirectLightData( light_direction, light_color );
}

// SpotLightNode.getSpotAttenuation — smoothstep( coneCos, penumbraCos, angleCosine )
fn get_spot_attenuation( angle_cosine : f32, cone_cos : f32, penumbra_cos : f32 ) -> f32 {
	return smoothstep( cone_cos, penumbra_cos, angle_cosine );
}

// SpotLightNode.setupDirect — the projected-texture branch (light.map /
// light.colorNode) is omitted: it is a bind-group concern of three-wgpu
// (see light_projection_uv).
fn direct_spot_light( color : vec3<f32>, light_vector : vec3<f32>, target_direction : vec3<f32>, cone_cos : f32, penumbra_cos : f32, cutoff_distance : f32, decay_exponent : f32 ) -> DirectLightData {
	let light_direction = normalize( light_vector );
	let angle_cos = dot( light_direction, target_direction );
	let spot_attenuation = get_spot_attenuation( angle_cos, cone_cos, penumbra_cos );
	let light_distance = length( light_vector );
	let light_attenuation = get_distance_attenuation( light_distance, cutoff_distance, decay_exponent );
	let light_color = color * spot_attenuation * light_attenuation;
	return DirectLightData( light_direction, light_color );
}

// DirectionalLightNode.setupDirect
fn direct_directional_light( color : vec3<f32>, light_direction : vec3<f32> ) -> DirectLightData {
	return DirectLightData( light_direction, color );
}

// BRDF_Lambert — diffuseColor * ( 1 / PI ), RECIPROCAL_PI as f32.
fn brdf_lambert( diffuse_color : vec3<f32> ) -> vec3<f32> {
	return diffuse_color * 0.31830987;
}

// LambertLightingModel.direct — irradiance * BRDF_Lambert( diffuseContribution ).
fn lambert_direct( data : DirectLightData, normal_view : vec3<f32>, diffuse_contribution : vec3<f32> ) -> vec3<f32> {
	let dot_nl = clamp( dot( normal_view, data.light_direction ), 0.0, 1.0 );
	let irradiance = data.light_color * dot_nl;
	let brdf = brdf_lambert( diffuse_contribution );
	return irradiance * brdf;
}
"#;

/// Appends the `const` declarations shared by every direct-lighting WGSL
/// module: the effective light color (upstream `colorNode`, including the
/// shadow factor), the world-space light position / target position, and the
/// smoke-test camera / shading-point defaults.
///
/// The camera view matrix, shading point, normal and diffuse color are baked
/// as identity / origin / white defaults; the renderer supplies the real
/// per-frame values when it binds the module's functions to uniforms.
fn push_common_light_consts(wgsl: &mut String, analytic: &AnalyticLightNode) {
    let light_color = wgsl_color_expr(color_mul_scalar(analytic.color, analytic.shadow_factor));
    let light_position = wgsl_vec3_expr(&analytic.light.world_position());
    let target_position = wgsl_vec3_expr(&analytic.light.target_position);
    let camera_view_matrix = wgsl_mat4_expr(&Matrix4::IDENTITY);

    wgsl.push_str(&format!("const LIGHT_COLOR: vec3<f32> = {light_color};\n"));
    wgsl.push_str(&format!("const LIGHT_POSITION: vec3<f32> = {light_position};\n"));
    wgsl.push_str(&format!("const LIGHT_TARGET_POSITION: vec3<f32> = {target_position};\n"));
    wgsl.push_str(&format!("const CAMERA_VIEW_MATRIX: mat4x4<f32> = {camera_view_matrix};\n"));
    wgsl.push_str("const POSITION_VIEW: vec3<f32> = vec3<f32>(0.0, 0.0, 0.0);\n");
    wgsl.push_str("const NORMAL_VIEW: vec3<f32> = vec3<f32>(0.0, 0.0, 1.0);\n");
    wgsl.push_str("const DIFFUSE_COLOR: vec3<f32> = vec3<f32>(1.0, 1.0, 1.0);\n");
}

/// Formats a `vec4<f32>` constructor expression from a [`Vector4`].
#[inline]
fn wgsl_vec4_expr(v: &Vector4) -> String {
    let x = wgsl_float(v.x);
    let y = wgsl_float(v.y);
    let z = wgsl_float(v.z);
    let w = wgsl_float(v.w);
    format!("vec4<f32>({x}, {y}, {z}, {w})")
}

// ─────────────────────────────────────────────────────────────────────────────
// Hemisphere / RectArea WGSL — standalone naga-validated modules
// ─────────────────────────────────────────────────────────────────────────────
//
// [`HemisphereLightNode::emit_wgsl`] and [`RectAreaLightNode::emit_wgsl`]
// emit a self-contained WGSL module per node (v0.2.0 codegen mission), the
// same pattern as the direct light nodes above. The modules bake the node's
// per-frame `renderGroup` uniforms as `const` values, embed the 1:1
// transcriptions of the upstream node graph ([`HEMISPHERE_WGSL`],
// [`LTC_WGSL`]) and define a `@fragment` smoke-test entry point. Every
// module is validated with naga by the matching `validate` method and by the
// `lighting_hemi_validates` / `lighting_rect_validates` acceptance tests.
//
// The emitted function names (`hemisphere_irradiance`,
// `hemisphere_radiance_at`, `ltc_uv`, `ltc_evaluate`, `ltc_matrices`,
// `ltc_fresnel`, ...) are the integration surface for `three-wgpu`.

/// The hemisphere-lighting WGSL library emitted by
/// [`HemisphereLightNode::emit_wgsl`].
///
/// 1:1 transcription of the upstream r188 `HemisphereLightNode.setup` /
/// `radianceAt` node graph. Every function takes its runtime inputs as
/// parameters so the renderer can bind real uniforms instead of the
/// smoke-test `const` defaults.
const HEMISPHERE_WGSL: &str = r#"// HemisphereLightNode.setup — dotNL = normalWorld.dot( lightDirectionNode )
// hemiDiffuseWeight = dotNL.mul( 0.5 ).add( 0.5 )
// irradiance = mix( groundColorNode, colorNode, hemiDiffuseWeight )
fn hemisphere_irradiance( normal_world : vec3<f32>, light_direction : vec3<f32>, color : vec3<f32>, ground_color : vec3<f32> ) -> vec3<f32> {
	let dot_nl = dot( normal_world, light_direction );
	let hemi_diffuse_weight = dot_nl * 0.5 + 0.5;
	return mix( ground_color, color, hemi_diffuse_weight );
}

// HemisphereLightNode.radianceAt — GGX prefiltering of a sharp sky/ground
// horizon: Student-t marginal at low roughness, cosine irradiance at
// roughness = 1. Box filtered over the pixel footprint, so the horizon
// doesn't alias on smooth surfaces.
fn hemisphere_radiance_at( direction : vec3<f32>, roughness : f32, pixel_half_width : f32, light_direction : vec3<f32>, color : vec3<f32>, ground_color : vec3<f32> ) -> vec3<f32> {
	let alpha = roughness * roughness; // roughness.pow2()
	let t = alpha * 2.0 / ( alpha + 1.0 ); // alpha.mul( 2 ).div( alpha.add( 1 ) )
	let dot_rl = dot( direction, light_direction );

	// Box filtered over the pixel footprint, so the horizon doesn't alias on smooth surfaces
	let lobe_width2 = t * t * ( 1.0 - dot_rl * dot_rl ); // t.pow2() * dotRL.pow2().oneMinus()
	let upper = sqrt( ( dot_rl + pixel_half_width ) * ( dot_rl + pixel_half_width ) + lobe_width2 );
	let lower = sqrt( ( dot_rl - pixel_half_width ) * ( dot_rl - pixel_half_width ) + lobe_width2 );
	let hemi_specular_weight = clamp( dot_rl / max( upper + lower, 2e-4 ) + 0.5, 0.0, 1.0 ); // .saturate()

	return mix( ground_color, color, hemi_specular_weight ) / PI;
}
"#;

/// The `@fragment` smoke-test entry point of [`HemisphereLightNode::emit_wgsl`].
///
/// Evaluates the diffuse irradiance (`setup`) and the prefiltered specular
/// radiance (`LightingContext.indirect_radiance` + `radianceAt`). The
/// reflection direction is mixed toward the normal by `roughness^4`;
/// `cameraWorldMatrix` is the identity in this standalone module (the
/// renderer transforms the lookup direction instead). The box-filter
/// footprint uses the WGSL 2.0 derivative builtins `dpdx` / `dpdy`
/// (upstream `dFdx` / `dFdy`).
const HEMISPHERE_ENTRY_WGSL: &str = r"
@fragment
fn main() -> @location(0) vec4<f32> {
	let irradiance = hemisphere_irradiance( NORMAL_WORLD, HEMI_LIGHT_DIRECTION, HEMI_COLOR, HEMI_GROUND_COLOR );
	// LambertLightingModel.indirect: indirectDiffuse = irradiance * BRDF_Lambert( diffuseContribution )
	let indirect_diffuse = irradiance * ( DIFFUSE_COLOR / PI );

	// LightingContext.indirect_radiance: reflection direction mixed toward
	// the normal by roughness^4 (pow4 left-associative, like the JS).
	let lookup_vec = reflect( -VIEW_DIRECTION, NORMAL_WORLD );
	let r2 = ROUGHNESS * ROUGHNESS;
	let direction = normalize( mix( lookup_vec, NORMAL_WORLD, r2 * ROUGHNESS * ROUGHNESS ) );

	// Box filter footprint: vec2( dFdx( dotRL ), dFdy( dotRL ) ).length() * 0.5
	let dot_rl = dot( direction, HEMI_LIGHT_DIRECTION );
	let pixel_half_width = length( vec2<f32>( dpdx( dot_rl ), dpdy( dot_rl ) ) ) * 0.5;
	let radiance = hemisphere_radiance_at( direction, ROUGHNESS, pixel_half_width, HEMI_LIGHT_DIRECTION, HEMI_COLOR, HEMI_GROUND_COLOR );

	return vec4<f32>( indirect_diffuse + radiance, 1.0 );
}
";

/// Appends the `const` declarations for [`HemisphereLightNode::emit_wgsl`]:
/// the sky color (upstream `colorNode`), the ground color times intensity
/// (upstream `groundColorNode`) and the normalized world-space light
/// direction (upstream `lightDirectionNode`), plus the smoke-test shading
/// point / camera defaults.
fn push_hemisphere_consts(wgsl: &mut String, node: &HemisphereLightNode) {
    let color = wgsl_color_expr(node.analytic.color);
    let ground_color = wgsl_color_expr(node.ground_color);
    let light_direction = wgsl_vec3_expr(&node.light_direction);

    wgsl.push_str("const PI: f32 = 3.141592653589793;\n");
    wgsl.push_str(&format!("const HEMI_COLOR: vec3<f32> = {color};\n"));
    wgsl.push_str(&format!("const HEMI_GROUND_COLOR: vec3<f32> = {ground_color};\n"));
    wgsl.push_str(&format!(
        "const HEMI_LIGHT_DIRECTION: vec3<f32> = {light_direction};\n"
    ));
    wgsl.push_str("const NORMAL_WORLD: vec3<f32> = vec3<f32>(0.0, 0.0, 1.0);\n");
    wgsl.push_str("const VIEW_DIRECTION: vec3<f32> = vec3<f32>(0.0, 0.0, 1.0);\n");
    wgsl.push_str("const ROUGHNESS: f32 = 1.0;\n");
    wgsl.push_str("const DIFFUSE_COLOR: vec3<f32> = vec3<f32>(1.0, 1.0, 1.0);\n");
}

/// The LTC (Linearly Transformed Cosines) WGSL library emitted by
/// [`RectAreaLightNode::emit_wgsl`].
///
/// 1:1 transcription of the upstream r188 `src/nodes/functions/BSDF/LTC.js`
/// (`LTC_Uv`, `LTC_ClippedSphereFormFactor`, `LTC_EdgeVectorFormFactor`,
/// `LTC_Evaluate`, `LTC_Evaluate_Volume`) plus the
/// `PhysicalLightingModel.directRectArea` matrix / Fresnel helpers.
const LTC_WGSL: &str = r#"// LTC_Uv — texture parameterized by sqrt( GGX alpha ) and
// sqrt( 1 - cos( theta ) ), remapped into the LUT's [bias, bias + scale]
// range so bilinear filtering never samples the border texels.
fn ltc_uv( n : vec3<f32>, v : vec3<f32>, roughness : f32 ) -> vec2<f32> {
	let dot_nv = clamp( dot( n, v ), 0.0, 1.0 ); // N.dot( V ).saturate()
	let uv = vec2<f32>( roughness, sqrt( 1.0 - dot_nv ) );
	return uv * LUT_SCALE + LUT_BIAS;
}

// LTC_ClippedSphereFormFactor — approximation of the form factor of a
// horizon-clipped rectangle. Real-Time Area Lighting: a Journey from
// Research to Production (p.102).
fn ltc_clipped_sphere_form_factor( f : vec3<f32> ) -> f32 {
	let l = length( f );
	return max( ( l * l + f.z ) / ( l + 1.0 ), 0.0 );
}

// LTC_EdgeVectorFormFactor — rational polynomial approximation to
// theta / sin( theta ) / 2PI along one polygon edge.
fn ltc_edge_vector_form_factor( v1 : vec3<f32>, v2 : vec3<f32> ) -> vec3<f32> {
	let x = dot( v1, v2 );
	let y = abs( x );
	// rational polynomial approximation to theta / sin( theta ) / 2PI
	let a = ( y * 0.0145206 + 0.4965155 ) * y + 0.8543985;
	let b = ( y + 4.1616724 ) * y + 3.4175940;
	let v = a / b;
	// NOTE: WGSL has no inverse-sqrt builtin (that is GLSL); upstream
	// .inverseSqrt().mul( 0.5 ) is emitted as 0.5 / sqrt( ... ).
	let theta_sintheta = select( 0.5 / sqrt( max( 1.0 - x * x, 1e-7 ) ) - v, v, x > 0.0 );
	return cross( v1, v2 ) * theta_sintheta;
}

// LTC_Evaluate — the form factor of a rectangular light. Returns vec3( 0 )
// when the point is on the back side of the light plane (the light's front
// face is assumed to wind counter-clockwise).
fn ltc_evaluate( n : vec3<f32>, v : vec3<f32>, p : vec3<f32>, m_inv : mat3x3<f32>, p0 : vec3<f32>, p1 : vec3<f32>, p2 : vec3<f32>, p3 : vec3<f32> ) -> vec3<f32> {
	let v1 = p1 - p0;
	let v2 = p3 - p0;
	let light_normal = cross( v1, v2 );
	var result = vec3<f32>( 0.0 );
	if ( dot( light_normal, p - p0 ) >= 0.0 ) {
		// construct orthonormal basis around N
		let t1 = normalize( v - n * dot( v, n ) );
		let t2 = -cross( n, t1 ); // negated from paper; possibly due to a different handedness of world coordinate system
		// compute transform: mInv * mat3( T1, T2, N ).transpose()
		let mat = m_inv * transpose( mat3x3<f32>( t1, t2, n ) );
		// transform rect & project rect onto sphere
		let coords0 = normalize( mat * ( p0 - p ) );
		let coords1 = normalize( mat * ( p1 - p ) );
		let coords2 = normalize( mat * ( p2 - p ) );
		let coords3 = normalize( mat * ( p3 - p ) );
		// calculate vector form factor
		var vector_form_factor = vec3<f32>( 0.0 );
		vector_form_factor += ltc_edge_vector_form_factor( coords0, coords1 );
		vector_form_factor += ltc_edge_vector_form_factor( coords1, coords2 );
		vector_form_factor += ltc_edge_vector_form_factor( coords2, coords3 );
		vector_form_factor += ltc_edge_vector_form_factor( coords3, coords0 );
		// adjust for horizon clipping
		result = vec3<f32>( ltc_clipped_sphere_form_factor( vector_form_factor ) );
	}
	return result;
}

// LTC_Evaluate_Volume — volumetric variant: no basis transform, absolute form factor.
fn ltc_evaluate_volume( p : vec3<f32>, p0 : vec3<f32>, p1 : vec3<f32>, p2 : vec3<f32>, p3 : vec3<f32> ) -> vec3<f32> {
	let v1 = p1 - p0;
	let v2 = p3 - p0;
	let light_normal = cross( v1, v2 );
	var result = vec3<f32>( 0.0 );
	if ( dot( light_normal, p - p0 ) >= 0.0 ) {
		// transform rect & project rect onto sphere
		let coords0 = normalize( p0 - p );
		let coords1 = normalize( p1 - p );
		let coords2 = normalize( p2 - p );
		let coords3 = normalize( p3 - p );
		// calculate vector form factor
		var vector_form_factor = vec3<f32>( 0.0 );
		vector_form_factor += ltc_edge_vector_form_factor( coords0, coords1 );
		vector_form_factor += ltc_edge_vector_form_factor( coords1, coords2 );
		vector_form_factor += ltc_edge_vector_form_factor( coords2, coords3 );
		vector_form_factor += ltc_edge_vector_form_factor( coords3, coords0 );
		// adjust for horizon clipping
		result = vec3<f32>( ltc_clipped_sphere_form_factor( abs( vector_form_factor ) ) );
	}
	return result;
}

// PhysicalLightingModel.directRectArea —
// mat3( vec3( t1.x, 0, t1.y ), vec3( 0, 1, 0 ), vec3( t1.z, 0, t1.w ) ).
fn ltc_matrices( t1 : vec4<f32> ) -> mat3x3<f32> {
	return mat3x3<f32>( vec3<f32>( t1.x, 0.0, t1.y ), vec3<f32>( 0.0, 1.0, 0.0 ), vec3<f32>( t1.z, 0.0, t1.w ) );
}

// LTC Fresnel Approximation by Stephen Hill
// (http://blog.selfshadow.com/publications/s2016-advances/s2016_ltc_fresnel.pdf)
// fresnel = specularColor * t2.x + ( specularF90 - specularColor ) * t2.y
fn ltc_fresnel( specular_color : vec3<f32>, specular_f90 : vec3<f32>, t2 : vec4<f32> ) -> vec3<f32> {
	return specular_color * t2.x + ( specular_f90 - specular_color ) * t2.y;
}
"#;

/// The `@fragment` smoke-test entry point of [`RectAreaLightNode::emit_wgsl`].
///
/// Evaluates `PhysicalLightingModel.directRectArea`: the four counter-clockwise
/// corners, the LTC matrix form factor for the specular lobe, the identity
/// matrix form factor for the diffuse lobe, and the Stephen-Hill Fresnel
/// approximation. The renderer binds the 64x64 LUT textures and samples them
/// at `ltc_uv( N, V, roughness )`; this standalone module embeds the sampled
/// `t1` / `t2` pair as `const` values (the CPU mirror is [`LtcSample`]).
const RECT_AREA_ENTRY_WGSL: &str = r"
struct RectAreaInput {
	@location(0) normal_view : vec3<f32>,
	@location(1) view_direction : vec3<f32>,
	@location(2) position_view : vec3<f32>,
	@location(3) diffuse : vec3<f32>,
	@location(4) specular_color : vec3<f32>,
	@location(5) specular_f90 : vec3<f32>,
	@location(6) roughness : f32,
};

@fragment
fn main( input : RectAreaInput ) -> @location(0) vec4<f32> {
	// RectAreaLightNode.setupDirectRectArea: the half-edges are rotated by the
	// light's world matrix on the CPU and transformed here by
	// cameraViewMatrix.mul( vec4( halfEdge, 0 ) ).xyz. The light position is
	// the CPU-updated lightViewPosition uniform (world position transformed
	// by camera.matrixWorldInverse).
	let light_position = LIGHT_POSITION_VIEW;
	let half_width = ( CAMERA_VIEW_MATRIX * vec4<f32>( HALF_WIDTH, 0.0 ) ).xyz;
	let half_height = ( CAMERA_VIEW_MATRIX * vec4<f32>( HALF_HEIGHT, 0.0 ) ).xyz;

	// counterclockwise; light shines in local neg z direction
	let p0 = light_position + half_width - half_height;
	let p1 = light_position - half_width - half_height;
	let p2 = light_position - half_width + half_height;
	let p3 = light_position + half_width + half_height;

	let n = input.normal_view;
	let v = input.view_direction;
	let p = input.position_view;

	// The renderer binds the 64x64 LTC LUT textures (upstream ltc_1 / ltc_2)
	// and samples them at ltc_uv( N, V, roughness ); this standalone module
	// embeds the sampled pair as consts (the CPU mirror is LtcSample).
	let t1 = LTC_T1;
	let t2 = LTC_T2;

	let m_inv = ltc_matrices( t1 );
	let fresnel = ltc_fresnel( input.specular_color, input.specular_f90, t2 );

	let specular_ltc = ltc_evaluate( n, v, p, m_inv, p0, p1, p2, p3 );
	let direct_specular = RECT_COLOR * fresnel * specular_ltc;

	let identity = mat3x3<f32>( vec3<f32>( 1.0, 0.0, 0.0 ), vec3<f32>( 0.0, 1.0, 0.0 ), vec3<f32>( 0.0, 0.0, 1.0 ) );
	let diffuse_ltc = ltc_evaluate( n, v, p, identity, p0, p1, p2, p3 );
	let direct_diffuse = RECT_COLOR * input.diffuse * diffuse_ltc;

	return vec4<f32>( direct_diffuse + direct_specular, 1.0 );
}
";

/// Appends the `const` declarations for [`RectAreaLightNode::emit_wgsl`]:
/// the effective light color (upstream `colorNode`, including the shadow
/// factor), the CPU-updated view-space light position (upstream
/// `lightViewPosition`), the world-space half-edges (upstream `halfWidth` /
/// `halfHeight`), the camera view matrix and the LTC LUT sample pair.
fn push_rect_area_consts(wgsl: &mut String, node: &RectAreaLightNode, camera_view_matrix: &Matrix4) {
    let color = wgsl_color_expr(color_mul_scalar(
        node.analytic.color,
        node.analytic.shadow_factor,
    ));
    let light_position_view = wgsl_vec3_expr(&node.analytic.light_view_position(camera_view_matrix));
    let half_width = wgsl_vec3_expr(&node.half_width);
    let half_height = wgsl_vec3_expr(&node.half_height);
    let view_matrix = wgsl_mat4_expr(camera_view_matrix);
    let t1 = wgsl_vec4_expr(&node.ltc.t1);
    let t2 = wgsl_vec4_expr(&node.ltc.t2);

    wgsl.push_str("const LUT_SIZE: f32 = 64.0;\n");
    wgsl.push_str("const LUT_SCALE: f32 = ( LUT_SIZE - 1.0 ) / LUT_SIZE;\n");
    wgsl.push_str("const LUT_BIAS: f32 = 0.5 / LUT_SIZE;\n");
    wgsl.push_str(&format!("const RECT_COLOR: vec3<f32> = {color};\n"));
    wgsl.push_str(&format!(
        "const LIGHT_POSITION_VIEW: vec3<f32> = {light_position_view};\n"
    ));
    wgsl.push_str(&format!("const HALF_WIDTH: vec3<f32> = {half_width};\n"));
    wgsl.push_str(&format!("const HALF_HEIGHT: vec3<f32> = {half_height};\n"));
    wgsl.push_str(&format!(
        "const CAMERA_VIEW_MATRIX: mat4x4<f32> = {view_matrix};\n"
    ));
    wgsl.push_str(&format!("const LTC_T1: vec4<f32> = {t1};\n"));
    wgsl.push_str(&format!("const LTC_T2: vec4<f32> = {t2};\n"));
}

// ─────────────────────────────────────────────────────────────────────────────
// Concrete light nodes
// ─────────────────────────────────────────────────────────────────────────────

/// Ambient light node (upstream `AmbientLightNode`).
///
/// Adds `color` to the irradiance and `color / PI` to the radiance (a uniform
/// environment reflects its irradiance / PI at any roughness).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AmbientLightNode {
    /// The common analytic state.
    pub analytic: AnalyticLightNode,
}

impl AmbientLightNode {
    /// Constructs an ambient light node for `light`.
    #[must_use]
    pub fn new(light: Light) -> Self {
        Self {
            analytic: AnalyticLightNode::new(light),
        }
    }
}

impl LightNode for AmbientLightNode {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn light_id(&self) -> u32 {
        self.analytic.light.id
    }

    fn get_hash(&self) -> String {
        self.analytic.get_hash()
    }

    fn update(&mut self, light: &Light) {
        self.analytic.update(light);
    }

    fn setup(&self, context: &mut LightingContext, model: &dyn LightModel) {
        let color_node = self.analytic.color;

        context.add_irradiance(color_node);

        // A uniform environment reflects its irradiance / PI at any roughness
        let radiance = color_div_scalar(color_node, PI);

        // Upstream: builder.context.lightingModel.indirectRadiance( () => radiance, builder ).
        model.indirect_radiance(&|_, _| radiance, context);
    }
}

/// Directional light node (upstream `DirectionalLightNode`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DirectionalLightNode {
    /// The common analytic state.
    pub analytic: AnalyticLightNode,
}

impl DirectionalLightNode {
    /// Constructs a directional light node for `light`.
    #[must_use]
    pub fn new(light: Light) -> Self {
        Self {
            analytic: AnalyticLightNode::new(light),
        }
    }

    /// Emits a standalone, naga-validatable WGSL module implementing the
    /// directional direct-lighting path
    /// (upstream `DirectionalLightNode.setupDirect`).
    ///
    /// The module bakes the node's per-frame uniforms as `const` values
    /// (upstream `renderGroup`), embeds the shared direct-lighting library
    /// ([`DIRECT_LIGHTING_WGSL`]) and defines a `@fragment` smoke-test entry
    /// point evaluating `setup_direct` + [`LambertLightingModel::direct`].
    ///
    /// ```text
    /// let light_direction = light_target_direction( LIGHT_POSITION, LIGHT_TARGET_POSITION, CAMERA_VIEW_MATRIX );
    /// let data = direct_directional_light( LIGHT_COLOR, light_direction );
    /// let outgoing = lambert_direct( data, NORMAL_VIEW, DIFFUSE_COLOR );
    /// ```
    #[must_use]
    pub fn emit_wgsl(&self) -> String {
        let mut wgsl = String::new();
        wgsl.push_str("// three-tsl DirectionalLightNode — 1:1 port of Three.js r188 `src/nodes/lighting/DirectionalLightNode.js`\n");
        wgsl.push_str("// Direct lighting: Lights.lightTargetDirection + DirectionalLightNode.setupDirect + LambertLightingModel.direct\n\n");
        push_common_light_consts(&mut wgsl, &self.analytic);
        wgsl.push('\n');
        wgsl.push_str(DIRECT_LIGHTING_WGSL);
        wgsl.push_str(
            r"
@fragment
fn main() -> @location(0) vec4<f32> {
	let light_direction = light_target_direction( LIGHT_POSITION, LIGHT_TARGET_POSITION, CAMERA_VIEW_MATRIX );
	let data = direct_directional_light( LIGHT_COLOR, light_direction );
	let outgoing = lambert_direct( data, NORMAL_VIEW, DIFFUSE_COLOR );
	return vec4<f32>( outgoing, 1.0 );
}
",
        );
        wgsl
    }

    /// Emits the WGSL and validates it with naga.
    ///
    /// # Errors
    ///
    /// Returns [`NagaError`] when the emitted module fails to parse or validate.
    pub fn validate(&self) -> Result<ValidatedShader, NagaError> {
        validate_wgsl(&self.emit_wgsl())
    }
}

impl LightNode for DirectionalLightNode {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn light_id(&self) -> u32 {
        self.analytic.light.id
    }

    fn get_hash(&self) -> String {
        self.analytic.get_hash()
    }

    fn update(&mut self, light: &Light) {
        self.analytic.update(light);
    }

    fn setup_direct(&self, context: &mut LightingContext) -> Option<DirectLightData> {
        let light_direction = self
            .analytic
            .light_target_direction(&context.camera_view_matrix);
        let light_color = color_mul_scalar(self.analytic.color, self.analytic.shadow_factor);

        Some(DirectLightData {
            light_direction,
            light_color,
        })
    }
}

/// Point light node (upstream `PointLightNode`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointLightNode {
    /// The common analytic state.
    pub analytic: AnalyticLightNode,
    /// Cutoff distance uniform (upstream `cutoffDistanceNode`, default `0`).
    pub cutoff_distance: f32,
    /// Decay exponent uniform (upstream `decayExponentNode`, default `2`).
    pub decay_exponent: f32,
}

impl PointLightNode {
    /// Constructs a point light node for `light` and initializes the uniforms.
    #[must_use]
    pub fn new(light: Light) -> Self {
        let mut node = Self {
            analytic: AnalyticLightNode::new(light),
            cutoff_distance: 0.0,
            decay_exponent: 2.0,
        };
        node.refresh(&light);
        node
    }

    /// Refreshes the point-light-specific uniforms (upstream `update`).
    pub fn refresh(&mut self, light: &Light) {
        self.analytic.update(light);

        if let LightKind::Point { distance, decay } = light.kind {
            self.cutoff_distance = distance;
            self.decay_exponent = decay;
        }
    }

    /// Emits a standalone, naga-validatable WGSL module implementing the
    /// point direct-lighting path (upstream `PointLightNode.directPointLight`).
    ///
    /// The module bakes the node's per-frame uniforms as `const` values
    /// (upstream `renderGroup`), embeds the shared direct-lighting library
    /// ([`DIRECT_LIGHTING_WGSL`]) and defines a `@fragment` smoke-test entry
    /// point evaluating `setup_direct` + [`LambertLightingModel::direct`].
    ///
    /// ```text
    /// let light_vector = get_light_vector( LIGHT_POSITION, CAMERA_VIEW_MATRIX, POSITION_VIEW );
    /// let data = direct_point_light( LIGHT_COLOR, light_vector, CUTOFF_DISTANCE, DECAY_EXPONENT );
    /// let outgoing = lambert_direct( data, NORMAL_VIEW, DIFFUSE_COLOR );
    /// ```
    #[must_use]
    pub fn emit_wgsl(&self) -> String {
        let mut wgsl = String::new();
        wgsl.push_str("// three-tsl PointLightNode — 1:1 port of Three.js r188 `src/nodes/lighting/PointLightNode.js`\n");
        wgsl.push_str("// Direct lighting: LightUtils.getDistanceAttenuation + PointLightNode.directPointLight + LambertLightingModel.direct\n\n");
        push_common_light_consts(&mut wgsl, &self.analytic);
        let cutoff_distance = wgsl_float(self.cutoff_distance);
        let decay_exponent = wgsl_float(self.decay_exponent);
        wgsl.push_str(&format!("const CUTOFF_DISTANCE: f32 = {cutoff_distance};\n"));
        wgsl.push_str(&format!("const DECAY_EXPONENT: f32 = {decay_exponent};\n"));
        wgsl.push('\n');
        wgsl.push_str(DIRECT_LIGHTING_WGSL);
        wgsl.push_str(
            r"
@fragment
fn main() -> @location(0) vec4<f32> {
	let light_vector = get_light_vector( LIGHT_POSITION, CAMERA_VIEW_MATRIX, POSITION_VIEW );
	let data = direct_point_light( LIGHT_COLOR, light_vector, CUTOFF_DISTANCE, DECAY_EXPONENT );
	let outgoing = lambert_direct( data, NORMAL_VIEW, DIFFUSE_COLOR );
	return vec4<f32>( outgoing, 1.0 );
}
",
        );
        wgsl
    }

    /// Emits the WGSL and validates it with naga.
    ///
    /// # Errors
    ///
    /// Returns [`NagaError`] when the emitted module fails to parse or validate.
    pub fn validate(&self) -> Result<ValidatedShader, NagaError> {
        validate_wgsl(&self.emit_wgsl())
    }
}

impl LightNode for PointLightNode {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn light_id(&self) -> u32 {
        self.analytic.light.id
    }

    fn get_hash(&self) -> String {
        self.analytic.get_hash()
    }

    fn update(&mut self, light: &Light) {
        self.refresh(light);
    }

    fn setup_direct(&self, context: &mut LightingContext) -> Option<DirectLightData> {
        let light_vector = self.analytic.light_vector(context);
        let color = color_mul_scalar(self.analytic.color, self.analytic.shadow_factor);
        let (light_direction, light_color) = direct_point_light(
            color,
            light_vector,
            self.cutoff_distance,
            self.decay_exponent,
        );

        Some(DirectLightData {
            light_direction,
            light_color,
        })
    }
}

/// Spot light node (upstream `SpotLightNode`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpotLightNode {
    /// The common analytic state.
    pub analytic: AnalyticLightNode,
    /// Cone cosine uniform (upstream `coneCosNode`, default `0`).
    pub cone_cos: f32,
    /// Penumbra cosine uniform (upstream `penumbraCosNode`, default `0`).
    pub penumbra_cos: f32,
    /// Cutoff distance uniform (upstream `cutoffDistanceNode`, default `0`).
    pub cutoff_distance: f32,
    /// Decay exponent uniform (upstream `decayExponentNode`, default `0`).
    pub decay_exponent: f32,
}

impl SpotLightNode {
    /// Constructs a spot light node for `light` and initializes the uniforms.
    #[must_use]
    pub fn new(light: Light) -> Self {
        let mut node = Self {
            analytic: AnalyticLightNode::new(light),
            cone_cos: 0.0,
            penumbra_cos: 0.0,
            cutoff_distance: 0.0,
            decay_exponent: 0.0,
        };
        node.refresh(&light);
        node
    }

    /// Refreshes the spot-light-specific uniforms (upstream `update`).
    pub fn refresh(&mut self, light: &Light) {
        self.analytic.update(light);

        if let LightKind::Spot {
            distance,
            angle,
            penumbra,
            decay,
        } = light.kind
        {
            self.cone_cos = angle.cos();
            self.penumbra_cos = (angle * (1.0 - penumbra)).cos();
            self.cutoff_distance = distance;
            self.decay_exponent = decay;
        }
    }

    /// Computes the spot attenuation for the given angle cosine
    /// (upstream `getSpotAttenuation`).
    #[must_use]
    pub fn get_spot_attenuation(&self, angle_cosine: f32) -> f32 {
        spot_attenuation(angle_cosine, self.cone_cos, self.penumbra_cos)
    }

    /// Emits a standalone, naga-validatable WGSL module implementing the
    /// spot direct-lighting path (upstream `SpotLightNode.setupDirect`).
    ///
    /// The module bakes the node's per-frame uniforms as `const` values
    /// (upstream `renderGroup`), embeds the shared direct-lighting library
    /// ([`DIRECT_LIGHTING_WGSL`]) and defines a `@fragment` smoke-test entry
    /// point evaluating `setup_direct` + [`LambertLightingModel::direct`].
    /// The projected-texture branch (`light.map` / `light.colorNode`) is a
    /// bind-group concern of three-wgpu and is omitted (see
    /// [`light_projection_uv`]).
    ///
    /// ```text
    /// let light_vector = get_light_vector( LIGHT_POSITION, CAMERA_VIEW_MATRIX, POSITION_VIEW );
    /// let target_direction = light_target_direction( LIGHT_POSITION, LIGHT_TARGET_POSITION, CAMERA_VIEW_MATRIX );
    /// let data = direct_spot_light( LIGHT_COLOR, light_vector, target_direction, CONE_COS, PENUMBRA_COS, CUTOFF_DISTANCE, DECAY_EXPONENT );
    /// let outgoing = lambert_direct( data, NORMAL_VIEW, DIFFUSE_COLOR );
    /// ```
    #[must_use]
    pub fn emit_wgsl(&self) -> String {
        let mut wgsl = String::new();
        wgsl.push_str("// three-tsl SpotLightNode — 1:1 port of Three.js r188 `src/nodes/lighting/SpotLightNode.js`\n");
        wgsl.push_str("// Direct lighting: LightUtils.getDistanceAttenuation + SpotLightNode.getSpotAttenuation + LambertLightingModel.direct\n\n");
        push_common_light_consts(&mut wgsl, &self.analytic);
        let cutoff_distance = wgsl_float(self.cutoff_distance);
        let decay_exponent = wgsl_float(self.decay_exponent);
        let cone_cos = wgsl_float(self.cone_cos);
        let penumbra_cos = wgsl_float(self.penumbra_cos);
        wgsl.push_str(&format!("const CUTOFF_DISTANCE: f32 = {cutoff_distance};\n"));
        wgsl.push_str(&format!("const DECAY_EXPONENT: f32 = {decay_exponent};\n"));
        wgsl.push_str(&format!("const CONE_COS: f32 = {cone_cos};\n"));
        wgsl.push_str(&format!("const PENUMBRA_COS: f32 = {penumbra_cos};\n"));
        wgsl.push('\n');
        wgsl.push_str(DIRECT_LIGHTING_WGSL);
        wgsl.push_str(
            r"
@fragment
fn main() -> @location(0) vec4<f32> {
	let light_vector = get_light_vector( LIGHT_POSITION, CAMERA_VIEW_MATRIX, POSITION_VIEW );
	let target_direction = light_target_direction( LIGHT_POSITION, LIGHT_TARGET_POSITION, CAMERA_VIEW_MATRIX );
	let data = direct_spot_light( LIGHT_COLOR, light_vector, target_direction, CONE_COS, PENUMBRA_COS, CUTOFF_DISTANCE, DECAY_EXPONENT );
	let outgoing = lambert_direct( data, NORMAL_VIEW, DIFFUSE_COLOR );
	return vec4<f32>( outgoing, 1.0 );
}
",
        );
        wgsl
    }

    /// Emits the WGSL and validates it with naga.
    ///
    /// # Errors
    ///
    /// Returns [`NagaError`] when the emitted module fails to parse or validate.
    pub fn validate(&self) -> Result<ValidatedShader, NagaError> {
        validate_wgsl(&self.emit_wgsl())
    }
}

impl LightNode for SpotLightNode {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn light_id(&self) -> u32 {
        self.analytic.light.id
    }

    fn get_hash(&self) -> String {
        self.analytic.get_hash()
    }

    fn update(&mut self, light: &Light) {
        self.refresh(light);
    }

    fn setup_direct(&self, context: &mut LightingContext) -> Option<DirectLightData> {
        let light_vector = self.analytic.light_vector(context);

        let light_direction = light_vector.normalize();
        let light_target_direction = self
            .analytic
            .light_target_direction(&context.camera_view_matrix);
        let angle_cos = light_direction.dot(&light_target_direction);

        let spot_attenuation = self.get_spot_attenuation(angle_cos);

        let light_distance = light_vector.length();

        let light_attenuation =
            get_distance_attenuation(light_distance, self.cutoff_distance, self.decay_exponent);

        let mut light_color = color_mul_scalar(self.analytic.color, self.analytic.shadow_factor);
        light_color.multiply_scalar(spot_attenuation);
        light_color.multiply_scalar(light_attenuation);

        // NOTE: the projected-texture branch (light.colorNode / light.map) is
        // a bind-group concern of three-wgpu; see light_projection_uv.

        Some(DirectLightData {
            light_direction,
            light_color,
        })
    }
}

/// Hemisphere light node (upstream `HemisphereLightNode`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HemisphereLightNode {
    /// The common analytic state.
    pub analytic: AnalyticLightNode,
    /// World-space light position (upstream `lightPositionNode`).
    pub light_position: Vector3,
    /// Normalized world-space light direction (upstream `lightDirectionNode`).
    pub light_direction: Vector3,
    /// Ground color times intensity (upstream `groundColorNode`).
    pub ground_color: Color,
}

impl HemisphereLightNode {
    /// Constructs a hemisphere light node for `light` and initializes the
    /// uniforms.
    #[must_use]
    pub fn new(light: Light) -> Self {
        let mut node = Self {
            analytic: AnalyticLightNode::new(light),
            light_position: Vector3::ZERO,
            light_direction: Vector3::ZERO,
            ground_color: Color::BLACK,
        };
        node.refresh(&light);
        node
    }

    /// Refreshes the hemisphere-light-specific uniforms (upstream `update`).
    pub fn refresh(&mut self, light: &Light) {
        self.analytic.update(light);

        self.light_position = light.world_position();
        self.light_direction = self.light_position.normalize();

        if let LightKind::Hemisphere { ground_color } = light.kind {
            self.ground_color = color_mul_scalar(ground_color, light.intensity);
        }
    }

    /// The diffuse irradiance weight for a given `dot(normal, lightDirection)`
    /// (upstream `hemiDiffuseWeight`).
    #[must_use]
    pub fn diffuse_weight(dot_nl: f32) -> f32 {
        dot_nl * 0.5 + 0.5
    }

    /// The irradiance for a given world-space normal (upstream `setup`).
    #[must_use]
    pub fn irradiance(&self, normal_world: Vector3) -> Color {
        let dot_nl = normal_world.dot(&self.light_direction);
        let hemi_diffuse_weight = Self::diffuse_weight(dot_nl);
        color_lerp(self.ground_color, self.analytic.color, hemi_diffuse_weight)
    }

    /// GGX prefiltering of a sharp sky/ground horizon (upstream `radianceAt`).
    ///
    /// Student-t marginal at low roughness, cosine irradiance at
    /// `roughness = 1`. `pixel_half_width` is the box-filter footprint
    /// (`vec2(dFdx(dotRL), dFdy(dotRL)).length() * 0.5` in WGSL); CPU
    /// evaluation passes `0.0` (point sample).
    #[must_use]
    pub fn radiance_at(&self, direction: Vector3, roughness: f32, pixel_half_width: f32) -> Color {
        let alpha = pow2(roughness);
        let t = alpha * 2.0 / (alpha + 1.0);
        let dot_rl = direction.dot(&self.light_direction);

        // Box filtered over the pixel footprint, so the horizon doesn't alias on smooth surfaces
        let lobe_width2 = pow2(t) * one_minus(pow2(dot_rl));
        let upper = pow2(dot_rl + pixel_half_width) + lobe_width2;
        let lower = pow2(dot_rl - pixel_half_width) + lobe_width2;
        let upper = upper.sqrt();
        let lower = lower.sqrt();
        let hemi_specular_weight = saturate(dot_rl / js_max(upper + lower, 2e-4) + 0.5);

        color_div_scalar(
            color_lerp(self.ground_color, self.analytic.color, hemi_specular_weight),
            PI,
        )
    }

    /// Emits a standalone, naga-validatable WGSL module implementing the
    /// hemisphere lighting path (upstream `HemisphereLightNode.setup` +
    /// `radianceAt` + `LambertLightingModel.indirect`).
    ///
    /// The module bakes the node's per-frame uniforms as `const` values
    /// (upstream `renderGroup`), embeds the hemisphere library
    /// ([`HEMISPHERE_WGSL`]) and defines a `@fragment` smoke-test entry
    /// point evaluating the diffuse irradiance and the prefiltered specular
    /// radiance.
    ///
    /// ```text
    /// let irradiance = hemisphere_irradiance( NORMAL_WORLD, HEMI_LIGHT_DIRECTION, HEMI_COLOR, HEMI_GROUND_COLOR );
    /// let indirect_diffuse = irradiance * ( DIFFUSE_COLOR / PI );
    /// let radiance = hemisphere_radiance_at( direction, ROUGHNESS, pixel_half_width, ... );
    /// ```
    #[must_use]
    pub fn emit_wgsl(&self) -> String {
        let mut wgsl = String::new();
        wgsl.push_str("// three-tsl HemisphereLightNode — 1:1 port of Three.js r188 `src/nodes/lighting/HemisphereLightNode.js`\n");
        wgsl.push_str("// Hemisphere lighting: setup() irradiance + radianceAt() GGX horizon prefiltering\n\n");
        push_hemisphere_consts(&mut wgsl, self);
        wgsl.push('\n');
        wgsl.push_str(HEMISPHERE_WGSL);
        wgsl.push_str(HEMISPHERE_ENTRY_WGSL);
        wgsl
    }

    /// Emits the WGSL and validates it with naga.
    ///
    /// # Errors
    ///
    /// Returns [`NagaError`] when the emitted module fails to parse or validate.
    pub fn validate(&self) -> Result<ValidatedShader, NagaError> {
        validate_wgsl(&self.emit_wgsl())
    }
}

impl LightNode for HemisphereLightNode {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn light_id(&self) -> u32 {
        self.analytic.light.id
    }

    fn get_hash(&self) -> String {
        self.analytic.get_hash()
    }

    fn update(&mut self, light: &Light) {
        self.refresh(light);
    }

    fn setup(&self, context: &mut LightingContext, model: &dyn LightModel) {
        let irradiance = self.irradiance(context.normal_world);
        context.add_irradiance(irradiance);

        // Upstream: builder.context.lightingModel.indirectRadiance( radianceAt, builder ).
        // Dispatching through the model (rather than the context directly)
        // lets a custom `LightModel` override the radiance accumulation.
        model.indirect_radiance(
            &|direction: Vector3, roughness: f32| self.radiance_at(direction, roughness, 0.0),
            context,
        );
    }
}

/// Rectangular area light node (upstream `RectAreaLightNode`).
///
/// Uses LTC (Linearly Transformed Cosines) matrices for the BRDF approximation;
/// see [`LtcSample`], [`LtcMatrices`] and [`ltc_evaluate`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RectAreaLightNode {
    /// The common analytic state.
    pub analytic: AnalyticLightNode,
    /// Half-width edge in world space (upstream `halfWidth`, default zero).
    pub half_width: Vector3,
    /// Half-height edge in world space (upstream `halfHeight`, default zero).
    pub half_height: Vector3,
    /// The LTC LUT sample (upstream `ltc_1` / `ltc_2` textures).
    pub ltc: LtcSample,
}

impl RectAreaLightNode {
    /// Constructs a rect area light node for `light` and initializes the
    /// uniforms.
    ///
    /// Upstream sets `updateType = NodeUpdateType.RENDER` because the light's
    /// world matrix may vary per render call; the renderer calls
    /// [`LightNode::update`] every frame.
    #[must_use]
    pub fn new(light: Light) -> Self {
        let mut node = Self {
            analytic: AnalyticLightNode::new(light),
            half_width: Vector3::ZERO,
            half_height: Vector3::ZERO,
            ltc: LtcSample::identity(),
        };
        node.refresh(&light);
        node
    }

    /// Refreshes the rect-area-specific uniforms (upstream `update`).
    ///
    /// Extracts the rotation from `light.matrixWorld` and rotates the
    /// `(width/2, 0, 0)` / `(0, height/2, 0)` half-edges into world space.
    pub fn refresh(&mut self, light: &Light) {
        self.analytic.update(light);

        if let LightKind::RectArea { width, height } = light.kind {
            let rotation = light.matrix_world.extract_rotation_matrix();

            self.half_width = Vector3::new(width * 0.5, 0.0, 0.0).apply_matrix4(&rotation);
            self.half_height = Vector3::new(0.0, height * 0.5, 0.0).apply_matrix4(&rotation);
        }
    }

    /// Configures the LTC LUT sample (upstream `RectAreaLightNode.setLTC`).
    ///
    /// Upstream stores the LUT textures in a module-global; here the sample is
    /// per-node because Rust has no static mutable state (CONTRACTS.md §0.1)
    /// and the LUT textures live in bind group 1.
    pub fn set_ltc(&mut self, ltc: LtcSample) {
        self.ltc = ltc;
    }

    /// Emits a standalone, naga-validatable WGSL module implementing the
    /// rect-area lighting path (upstream `RectAreaLightNode.setupDirectRectArea`
    /// + `PhysicalLightingModel.directRectArea` + the LTC library).
    ///
    /// The module bakes the node's per-frame uniforms as `const` values
    /// (upstream `renderGroup`), embeds the LTC library ([`LTC_WGSL`]) and
    /// defines a `@fragment` smoke-test entry point. The camera view matrix
    /// defaults to the identity (world space == view space); use
    /// [`RectAreaLightNode::emit_wgsl_with`] for a per-frame camera.
    ///
    /// ```text
    /// let p0..p3 = counter-clockwise corners of the light quad;
    /// let m_inv = ltc_matrices( LTC_T1 );
    /// let fresnel = ltc_fresnel( specular_color, specular_f90, LTC_T2 );
    /// let direct_specular = RECT_COLOR * fresnel * ltc_evaluate( ..., m_inv, ... );
    /// let direct_diffuse  = RECT_COLOR * diffuse * ltc_evaluate( ..., identity, ... );
    /// ```
    #[must_use]
    pub fn emit_wgsl(&self) -> String {
        self.emit_wgsl_with(&Matrix4::IDENTITY)
    }

    /// Like [`RectAreaLightNode::emit_wgsl`], but transforms the light data
    /// with `camera_view_matrix` (upstream `cameraViewMatrix`).
    ///
    /// The half-edges are rotated by the light's world matrix on the CPU
    /// ([`RectAreaLightNode::refresh`]) and transformed by
    /// `cameraViewMatrix * vec4( halfEdge, 0 )` in the shader, exactly like
    /// the upstream node graph; the light position is the CPU-updated
    /// `lightViewPosition` uniform.
    #[must_use]
    pub fn emit_wgsl_with(&self, camera_view_matrix: &Matrix4) -> String {
        let mut wgsl = String::new();
        wgsl.push_str("// three-tsl RectAreaLightNode — 1:1 port of Three.js r188 `src/nodes/lighting/RectAreaLightNode.js`\n");
        wgsl.push_str("// Rect-area lighting: LTC (Linearly Transformed Cosines) form factors + Stephen-Hill Fresnel\n\n");
        push_rect_area_consts(&mut wgsl, self, camera_view_matrix);
        wgsl.push('\n');
        wgsl.push_str(LTC_WGSL);
        wgsl.push_str(RECT_AREA_ENTRY_WGSL);
        wgsl
    }

    /// Emits the WGSL and validates it with naga.
    ///
    /// # Errors
    ///
    /// Returns [`NagaError`] when the emitted module fails to parse or validate.
    pub fn validate(&self) -> Result<ValidatedShader, NagaError> {
        validate_wgsl(&self.emit_wgsl())
    }

    /// Like [`RectAreaLightNode::validate`], with an explicit camera view
    /// matrix (see [`RectAreaLightNode::emit_wgsl_with`]).
    ///
    /// # Errors
    ///
    /// Returns [`NagaError`] when the emitted module fails to parse or validate.
    pub fn validate_with(
        &self,
        camera_view_matrix: &Matrix4,
    ) -> Result<ValidatedShader, NagaError> {
        validate_wgsl(&self.emit_wgsl_with(camera_view_matrix))
    }
}

impl LightNode for RectAreaLightNode {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn light_id(&self) -> u32 {
        self.analytic.light.id
    }

    fn get_hash(&self) -> String {
        self.analytic.get_hash()
    }

    fn update(&mut self, light: &Light) {
        self.refresh(light);
    }

    fn setup_direct_rect_area(
        &self,
        context: &mut LightingContext,
    ) -> Option<DirectRectAreaLightData> {
        let light_position = self
            .analytic
            .light_view_position(&context.camera_view_matrix);

        let half_width = transform_vector4_xyz(&context.camera_view_matrix, &self.half_width);
        let half_height = transform_vector4_xyz(&context.camera_view_matrix, &self.half_height);

        Some(DirectRectAreaLightData {
            light_color: color_mul_scalar(self.analytic.color, self.analytic.shadow_factor),
            light_position,
            half_width,
            half_height,
            ltc: self.ltc,
        })
    }
}

/// Light probe node (upstream `LightProbeNode`).
///
/// **Deprecated since r188** upstream (the constructor emits a `warnOnce` and
/// the node contributes nothing). Per the task contract this port restores the
/// pre-r188 spherical-harmonics evaluation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightProbeNode {
    /// The common analytic state.
    pub analytic: AnalyticLightNode,
}

impl LightProbeNode {
    /// Constructs a light probe node for `light`.
    #[must_use]
    pub fn new(light: Light) -> Self {
        Self {
            analytic: AnalyticLightNode::new(light),
        }
    }
}

impl LightNode for LightProbeNode {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn light_id(&self) -> u32 {
        self.analytic.light.id
    }

    fn get_hash(&self) -> String {
        self.analytic.get_hash()
    }

    fn update(&mut self, light: &Light) {
        self.analytic.update(light);
    }

    fn setup(&self, context: &mut LightingContext, _model: &dyn LightModel) {
        if let LightKind::LightProbe { sh } = self.analytic.light.kind {
            let irradiance =
                light_probe_irradiance(&sh, &context.normal_world, self.analytic.light.intensity);
            context.add_irradiance(irradiance);
        }
    }
}

/// Creates the matching [`LightNode`] for a light (upstream `light._lightNode`).
#[must_use]
pub fn light_node_for(light: &Light) -> Box<dyn LightNode> {
    match light.kind {
        LightKind::Ambient => Box::new(AmbientLightNode::new(*light)),
        LightKind::Hemisphere { .. } => Box::new(HemisphereLightNode::new(*light)),
        LightKind::Directional => Box::new(DirectionalLightNode::new(*light)),
        LightKind::Point { .. } => Box::new(PointLightNode::new(*light)),
        LightKind::Spot { .. } => Box::new(SpotLightNode::new(*light)),
        LightKind::RectArea { .. } => Box::new(RectAreaLightNode::new(*light)),
        LightKind::LightProbe { .. } => Box::new(LightProbeNode::new(*light)),
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// LightsNode — the scene lighting manager
// ─────────────────────────────────────────────────────────────────────────────

/// The scene's lighting node (upstream `LightsNode`).
///
/// Owns the lights uniform array (the private `lights` field is the CPU mirror
/// of `LightsUniform`, exposed through [`LightsNode::get_lights`]), builds one
/// [`LightNode`] per light (sorted by id, exactly like `sortLights`), and
/// evaluates the total outgoing light through a [`LightModel`].
///
/// ```
/// use three_math::Color;
/// use three_tsl::lighting_nodes::{
///     lambert_lighting_model, lights, Light, LightKind, LightingContext,
/// };
///
/// let mut lights_node = lights(vec![
///     Light::new(LightKind::Ambient).with_color(Color::new_hex(0x404040)),
/// ]);
/// let mut context = LightingContext::new();
/// let outgoing = lights_node.setup(&mut context, &lambert_lighting_model());
/// assert!(outgoing.r > 0.0);
/// ```
pub struct LightsNode {
    /// The lights uniform array (upstream `_lights` / `getBuiltinLights()`).
    lights: Vec<Light>,
    /// Whether this is the global lights node (upstream `global`, default `true`).
    pub global: bool,
    /// One node per builtin light, sorted by light id (upstream `lightNodes`).
    light_nodes: Vec<Box<dyn LightNode>>,
    /// Material-provided light nodes (upstream `builder.context.materialLightings`).
    material_lightings: Vec<Box<dyn LightNode>>,
    /// Total diffuse light (upstream `totalDiffuseNode`).
    pub total_diffuse: Color,
    /// Total specular light (upstream `totalSpecularNode`).
    pub total_specular: Color,
    /// Outgoing light (upstream `outgoingLightNode`).
    pub outgoing_light: Color,
}

impl LightsNode {
    /// Constructs an empty lights node with `global = true`
    /// (upstream `new LightsNode()`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            lights: Vec::new(),
            global: true,
            light_nodes: Vec::new(),
            material_lightings: Vec::new(),
            total_diffuse: Color::BLACK,
            total_specular: Color::BLACK,
            outgoing_light: Color::BLACK,
        }
    }

    /// Configures this node with an array of lights (upstream `setLights`).
    #[must_use]
    pub fn set_lights(&mut self, lights: Vec<Light>) -> &mut Self {
        self.lights = lights;
        self
    }

    /// Returns the scene's lights (upstream `getLights()`).
    #[must_use]
    pub fn get_lights(&self) -> &[Light] {
        &self.lights
    }

    /// Returns the builtin lights (upstream `getBuiltinLights()`).
    ///
    /// The light variations are shader-dependent; if this array changes, the
    /// shader needs to be recreated.
    #[must_use]
    pub fn get_builtin_lights(&self) -> &[Light] {
        &self.lights
    }

    /// Whether the scene has lights or not (upstream `hasLights`).
    #[must_use]
    pub fn has_lights(&self) -> bool {
        !self.lights.is_empty()
    }

    /// Adds a material-provided light node (upstream `materialLightings`).
    ///
    /// Material lightings are appended after the builtin lights during setup.
    pub fn add_material_lighting(&mut self, node: Box<dyn LightNode>) {
        self.material_lightings.push(node);
    }

    /// Builds (or reuses) the per-light nodes (upstream `setupLightsNode`).
    ///
    /// The builtin lights are sorted by id ascending (`sortLights`) and each
    /// light reuses its previous node when the id matches
    /// (`getLightNodeById`), so uniform state survives rebuilds.
    pub fn setup_lights_node(&mut self) -> &[Box<dyn LightNode>] {
        let mut lights = self.lights.clone();
        lights.sort_by_key(|light| light.id);

        let mut previous = std::mem::take(&mut self.light_nodes);
        let mut nodes = Vec::with_capacity(lights.len());

        for light in &lights {
            let reused = previous
                .iter()
                .position(|node| node.light_id() == light.id && node.is_analytic_light_node());

            let node = match reused {
                Some(index) => {
                    let mut node = previous.remove(index);
                    node.update(light);
                    node
                }
                None => light_node_for(light),
            };

            nodes.push(node);
        }

        self.light_nodes = nodes;
        &self.light_nodes
    }

    /// Returns the per-light nodes, building them if necessary
    /// (upstream `getLightNodes`).
    #[must_use]
    pub fn get_light_nodes(&mut self) -> &[Box<dyn LightNode>] {
        self.setup_lights_node()
    }

    /// Evaluates the built light nodes into the context (upstream `setupLights`).
    ///
    /// The nodes must already exist: call [`LightsNode::setup_lights_node`]
    /// first, or use [`LightsNode::setup`] which does it for you.
    ///
    /// After the light nodes, the r188 light-probe-grid irradiance
    /// (`context.lightProbeIrradiance`) is added once.
    pub fn setup_lights(&self, context: &mut LightingContext, model: &dyn LightModel) {
        for light_node in &self.light_nodes {
            light_node.setup(context, model);
        }

        for light_node in &self.material_lightings {
            light_node.setup(context, model);
        }

        if let Some(light_probe_irradiance) = context.light_probe_irradiance {
            context.add_irradiance(light_probe_irradiance);
        }
    }

    /// Re-snapshots the lights uniform array and refreshes the nodes
    /// (per-frame equivalent of [`LightsNode::set_lights`]).
    #[must_use]
    pub fn update_lights(&mut self, lights: &[Light]) -> &mut Self {
        self.lights.clear();
        self.lights.extend_from_slice(lights);
        self.setup_lights_node();
        self
    }

    /// Evaluates the total outgoing light (upstream `LightsNode.setup`).
    ///
    /// Runs `lightingModel.start` (which builds the light nodes and the
    /// indirect term), then computes
    /// `outgoingLight = totalDiffuse + totalSpecular` with the transmission
    /// backdrop mix, and finally `lightingModel.finish`.
    pub fn setup(&mut self, context: &mut LightingContext, model: &dyn LightModel) -> Color {
        self.setup_lights_node();

        model.start(self, context);

        let total_diffuse = context.total_diffuse();
        let total_specular = context.total_specular();

        self.total_diffuse = total_diffuse;
        self.total_specular = total_specular;
        self.outgoing_light = color_add(total_diffuse, total_specular);

        model.finish(context);

        self.outgoing_light
    }

    /// Overwrites the default cache key by including light data
    /// (upstream `customCacheKey`).
    ///
    /// Hashes the light ids, the `castShadow` flags, the shadow-node versions
    /// (always `0` here — shadow nodes are owned by three-wgpu) and the spot
    /// map/color-node ids (always `-1` here — projected textures are a
    /// bind-group concern).
    #[must_use]
    pub fn custom_cache_key(&self) -> u64 {
        let mut hash_data: Vec<u32> = Vec::with_capacity(self.lights.len() * 2);

        for light in &self.lights {
            hash_data.push(light.id);
            hash_data.push(u32::from(light.cast_shadow));

            if light.cast_shadow {
                // force rebuild on version change to avoid the usage of removed shadow nodes
                hash_data.push(0); // lightNode.version (no shadow nodes in this crate)
                hash_data.push(0); // shadowNode.version
                hash_data.push(u32::MAX); // filterNode.id === -1
            }

            if matches!(light.kind, LightKind::Spot { .. }) {
                hash_data.push(u32::MAX); // light.map?.id === -1
                hash_data.push(u32::MAX); // light.colorNode?.getCacheKey() === -1
            }
        }

        cyrb53(&hash_data)
    }

    /// Computes a hash value identifying the current light-node setup
    /// (upstream `getHash`): `lights-<hash>,<hash>,...`.
    ///
    /// Requires [`LightsNode::setup_lights_node`] to have been called.
    #[must_use]
    pub fn get_hash(&self) -> String {
        let hashes: Vec<String> = self
            .light_nodes
            .iter()
            .map(|light_node| light_node.get_hash())
            .collect();

        format!("lights-{}", hashes.join(","))
    }
}

impl Default for LightsNode {
    /// Returns [`LightsNode::new`].
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for LightsNode {
    /// Formats the lights node for debugging (the light nodes are trait
    /// objects, so only their count is shown).
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LightsNode")
            .field("lights", &self.lights)
            .field("global", &self.global)
            .field("light_nodes", &self.light_nodes.len())
            .field("material_lightings", &self.material_lightings.len())
            .field("total_diffuse", &self.total_diffuse)
            .field("total_specular", &self.total_specular)
            .field("outgoing_light", &self.outgoing_light)
            .finish()
    }
}

/// TSL function for creating a [`LightsNode`] configured with the given
/// lights (upstream `lights(lights = [])`).
#[must_use]
pub fn lights(lights: Vec<Light>) -> LightsNode {
    let mut node = LightsNode::new();
    node.lights = lights;
    node
}

/// Returns the shared [`LambertLightingModel`] reference instance.
///
/// Convenience for `LightsNode::setup` call sites.
#[must_use]
pub fn lambert_lighting_model() -> LambertLightingModel {
    LambertLightingModel
}

/// cyrb53 (c) 2018 bryc (github.com/bryc). Public domain.
///
/// Array branch of the upstream `hashArray` (a 53-bit string/array hash
/// largely inspired by MurmurHash2/3). `Math.imul` is a 32-bit wrapping
/// multiply, so `u32::wrapping_mul` reproduces it bit-for-bit.
fn cyrb53(values: &[u32]) -> u64 {
    let mut h1: u32 = 0xdeadbeef;
    let mut h2: u32 = 0x41c6ce57;

    for &val in values {
        h1 = (h1 ^ val).wrapping_mul(2654435761);
        h2 = (h2 ^ val).wrapping_mul(1597334677);
    }

    h1 = (h1 ^ (h1 >> 16)).wrapping_mul(2246822507);
    h1 ^= (h2 ^ (h2 >> 13)).wrapping_mul(3266489909);
    h2 = (h2 ^ (h2 >> 16)).wrapping_mul(2246822507);
    h2 ^= (h1 ^ (h1 >> 13)).wrapping_mul(3266489909);

    4294967296u64 * u64::from(h2 & 2097151) + u64::from(h1)
}

// ─────────────────────────────────────────────────────────────────────────────
// Shadow sampling — 1:1 port of Three.js r188
//   src/nodes/lighting/ShadowNode.js
//   src/nodes/lighting/ShadowFilterNode.js
//   src/nodes/lighting/PointShadowNode.js
//   src/nodes/lighting/ShadowBaseNode.js
//   src/nodes/display/ViewportDepthNode.js
//   src/nodes/utils/PostProcessingUtils.js
// ─────────────────────────────────────────────────────────────────────────────

/// `EPSILON` from `src/nodes/math/MathNode.js` (`float(1e-6)`).
const EPSILON: f32 = 1e-6;

/// Bind group 0, binding 5: the shadow uniform (CONTRACTS.md §9.4).
pub const SHADOW_UNIFORM_BINDING: u32 = 5;

/// Bind group 1, binding 10: the shadow depth texture (CONTRACTS.md §9.4).
pub const SHADOW_MAP_BINDING: u32 = 10;

/// Bind group 1, binding 11: the shadow comparison sampler.
///
/// Extends the frozen CONTRACTS.md §9.4 layout (which stops at binding 10) by
/// one entry — the minimum needed for `textureSampleCompare` hardware PCF.
pub const SHADOW_SAMPLER_BINDING: u32 = 11;

/// The shadow map filter type (upstream `BasicShadowMap` / `PCFShadowMap` / `VSMShadowMap`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ShadowMapType {
    /// `BasicShadowMap` (0): unfiltered, binary `[0, 1]` result.
    Basic,
    /// `PCFShadowMap` (1): 5-tap Vogel-disk PCF with IGN rotation (default).
    #[default]
    Pcf,
    /// `VSMShadowMap` (3): variance shadow maps with Chebyshev's inequality.
    Vsm,
}

impl ShadowMapType {
    /// The upstream numeric constant (`BasicShadowMap = 0`, `PCFShadowMap = 1`, `VSMShadowMap = 3`).
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        match self {
            Self::Basic => 0,
            Self::Pcf => 1,
            Self::Vsm => 3,
        }
    }

    /// Parses the upstream numeric constant.
    ///
    /// Returns `None` for `2` (the removed `PCFSoftShadowMap`) and any other
    /// unknown value, mirroring the upstream `_shadowFilterLib` table whose
    /// index 2 is `null`.
    #[must_use]
    pub const fn from_u32(value: u32) -> Option<Self> {
        match value {
            0 => Some(Self::Basic),
            1 => Some(Self::Pcf),
            3 => Some(Self::Vsm),
            _ => None,
        }
    }
}

/// The per-light shadow configuration (upstream `LightShadow` + renderer flags).
///
/// CPU mirror of the uniforms the shadow filters read: `mapSize`, `bias`,
/// `normalBias`, `radius`, `blurSamples`, `intensity`, the shadow camera
/// `near`/`far`, the depth-array layer, and the renderer flags that select the
/// depth-conversion path. Defaults mirror `DirectionalLightShadow`
/// (`OrthographicCamera(-5, 5, 5, -5, 0.5, 500)`, `mapSize 512×512`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadowSampler {
    /// `shadow.mapSize` (upstream `Vector2`, default `512×512`).
    pub map_size: Vector2,
    /// `shadow.bias` (default `0`).
    pub bias: f32,
    /// `shadow.normalBias` (default `0`).
    pub normal_bias: f32,
    /// `shadow.radius` — PCF/VSM sampling radius in texels (default `1`).
    pub radius: f32,
    /// `shadow.blurSamples` — VSM blur-pass sample count (default `8`).
    pub blur_samples: u32,
    /// `shadow.intensity` in `[0, 1]` (default `1`).
    pub intensity: f32,
    /// `shadow.camera.near` (default `0.5`).
    pub camera_near: f32,
    /// `shadow.camera.far` (default `500`).
    pub camera_far: f32,
    /// The depth-array layer index (upstream `ShadowNode.depthLayer`, default `0`).
    pub depth_layer: u32,
    /// The filter type (selects the emitted WGSL filter function).
    pub shadow_map_type: ShadowMapType,
    /// Whether this is a point light (cube shadow map, upstream `isPointLightShadow`).
    pub is_point: bool,
    /// Whether the shadow camera is orthographic (directional light).
    pub is_orthographic: bool,
    /// `renderer.reversedDepthBuffer`.
    pub reversed_depth_buffer: bool,
    /// `renderer.logarithmicDepthBuffer`.
    pub logarithmic_depth_buffer: bool,
    /// `renderer.highPrecision` (selects the highp shadow-model-matrix path).
    pub high_precision: bool,
    /// `renderer.shadowMap.transmitted` (the transmitted-shadow-color path).
    pub transmitted: bool,
}

impl Default for ShadowSampler {
    /// Returns the `DirectionalLightShadow` defaults (see [`ShadowSampler`]).
    fn default() -> Self {
        Self {
            map_size: Vector2::new(512.0, 512.0),
            bias: 0.0,
            normal_bias: 0.0,
            radius: 1.0,
            blur_samples: 8,
            intensity: 1.0,
            camera_near: 0.5,
            camera_far: 500.0,
            depth_layer: 0,
            shadow_map_type: ShadowMapType::Pcf,
            is_point: false,
            is_orthographic: true,
            reversed_depth_buffer: false,
            logarithmic_depth_buffer: false,
            high_precision: false,
            transmitted: false,
        }
    }
}

impl ShadowSampler {
    /// Constructs the [`ShadowSampler::default`] configuration.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Builder: sets [`ShadowSampler::map_size`].
    #[must_use]
    pub fn with_map_size(mut self, map_size: Vector2) -> Self {
        self.map_size = map_size;
        self
    }

    /// Builder: sets [`ShadowSampler::bias`].
    #[must_use]
    pub fn with_bias(mut self, bias: f32) -> Self {
        self.bias = bias;
        self
    }

    /// Builder: sets [`ShadowSampler::normal_bias`].
    #[must_use]
    pub fn with_normal_bias(mut self, normal_bias: f32) -> Self {
        self.normal_bias = normal_bias;
        self
    }

    /// Builder: sets [`ShadowSampler::radius`].
    #[must_use]
    pub fn with_radius(mut self, radius: f32) -> Self {
        self.radius = radius;
        self
    }

    /// Builder: sets [`ShadowSampler::blur_samples`].
    #[must_use]
    pub fn with_blur_samples(mut self, blur_samples: u32) -> Self {
        self.blur_samples = blur_samples;
        self
    }

    /// Builder: sets [`ShadowSampler::intensity`].
    #[must_use]
    pub fn with_intensity(mut self, intensity: f32) -> Self {
        self.intensity = intensity;
        self
    }

    /// Builder: sets the shadow camera near/far.
    #[must_use]
    pub fn with_camera_range(mut self, camera_near: f32, camera_far: f32) -> Self {
        self.camera_near = camera_near;
        self.camera_far = camera_far;
        self
    }

    /// Builder: sets [`ShadowSampler::depth_layer`].
    #[must_use]
    pub fn with_depth_layer(mut self, depth_layer: u32) -> Self {
        self.depth_layer = depth_layer;
        self
    }

    /// Builder: sets [`ShadowSampler::shadow_map_type`].
    #[must_use]
    pub fn with_shadow_map_type(mut self, shadow_map_type: ShadowMapType) -> Self {
        self.shadow_map_type = shadow_map_type;
        self
    }

    /// Builder: sets [`ShadowSampler::is_point`].
    #[must_use]
    pub fn with_is_point(mut self, is_point: bool) -> Self {
        self.is_point = is_point;
        self
    }

    /// Builder: sets [`ShadowSampler::is_orthographic`].
    #[must_use]
    pub fn with_is_orthographic(mut self, is_orthographic: bool) -> Self {
        self.is_orthographic = is_orthographic;
        self
    }

    /// Builder: sets [`ShadowSampler::reversed_depth_buffer`].
    #[must_use]
    pub fn with_reversed_depth_buffer(mut self, reversed_depth_buffer: bool) -> Self {
        self.reversed_depth_buffer = reversed_depth_buffer;
        self
    }

    /// Builder: sets [`ShadowSampler::logarithmic_depth_buffer`].
    #[must_use]
    pub fn with_logarithmic_depth_buffer(mut self, logarithmic_depth_buffer: bool) -> Self {
        self.logarithmic_depth_buffer = logarithmic_depth_buffer;
        self
    }

    /// Builder: sets [`ShadowSampler::high_precision`].
    #[must_use]
    pub fn with_high_precision(mut self, high_precision: bool) -> Self {
        self.high_precision = high_precision;
        self
    }

    /// Builder: sets [`ShadowSampler::transmitted`].
    #[must_use]
    pub fn with_transmitted(mut self, transmitted: bool) -> Self {
        self.transmitted = transmitted;
        self
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// ViewportDepthNode.js — depth conversions
// ─────────────────────────────────────────────────────────────────────────────

/// Converts a viewZ value to an orthographic depth value
/// (upstream `viewZToOrthographicDepth`): `(viewZ + near) / (near - far)`.
///
/// `viewZ` is the camera-space z coordinate, **negative** in front of the
/// camera. The result is in `[0, 1]` (near → 0, far → 1).
#[must_use]
pub fn view_z_to_orthographic_depth(view_z: f32, near: f32, far: f32) -> f32 {
    (view_z + near) / (near - far)
}

/// Converts a viewZ value to a *reversed* orthographic depth value
/// (upstream `viewZToReversedOrthographicDepth`): `(viewZ + far) / (far - near)`.
#[must_use]
pub fn view_z_to_reversed_orthographic_depth(view_z: f32, near: f32, far: f32) -> f32 {
    (view_z + far) / (far - near)
}

/// Converts an orthographic depth value to a viewZ value
/// (upstream `orthographicDepthToViewZ`).
///
/// `reversed` mirrors `builder.renderer.reversedDepthBuffer`.
#[must_use]
pub fn orthographic_depth_to_view_z(depth: f32, near: f32, far: f32, reversed: bool) -> f32 {
    if reversed {
        (far - near) * depth - far
    } else {
        (near - far) * depth - near
    }
}

/// Converts a viewZ value to a perspective depth value
/// (upstream `viewZToPerspectiveDepth`): `(near + viewZ) * far / ((far - near) * viewZ)`.
#[must_use]
pub fn view_z_to_perspective_depth(view_z: f32, near: f32, far: f32) -> f32 {
    (near + view_z) * far / ((far - near) * view_z)
}

/// Converts a viewZ value to a *reversed* perspective depth value
/// (upstream `viewZToReversedPerspectiveDepth`): `near * (viewZ + far) / (viewZ * (near - far))`.
#[must_use]
pub fn view_z_to_reversed_perspective_depth(view_z: f32, near: f32, far: f32) -> f32 {
    near * (view_z + far) / (view_z * (near - far))
}

/// Converts a perspective depth value to a viewZ value
/// (upstream `perspectiveDepthToViewZ`).
///
/// `reversed` mirrors `builder.renderer.reversedDepthBuffer`.
#[must_use]
pub fn perspective_depth_to_view_z(depth: f32, near: f32, far: f32, reversed: bool) -> f32 {
    if reversed {
        near * far / ((near - far) * depth - near)
    } else {
        near * far / ((far - near) * depth - far)
    }
}

/// Converts a viewZ value to a logarithmic depth value
/// (upstream `viewZToLogarithmicDepth`).
///
/// `viewZ` must be negative. The near plane is clamped to [`EPSILON`] to avoid
/// a division by zero; `log2` is used (shaders implement `log` via `log2`).
#[must_use]
pub fn view_z_to_logarithmic_depth(view_z: f32, near: f32, far: f32) -> f32 {
    let near = near.max(EPSILON);
    let numerator = (-view_z / near).log2();
    let denominator = (far / near).log2();
    numerator / denominator
}

/// Converts a logarithmic depth value to a viewZ value
/// (upstream `logarithmicDepthToViewZ`).
///
/// The result is negated (like the other `*ToViewZ` functions, viewZ is
/// negative in front of the camera).
#[must_use]
pub fn logarithmic_depth_to_view_z(depth: f32, near: f32, far: f32) -> f32 {
    let exponent = depth * (far / near).ln();
    -(exponent.exp() * near)
}

/// Converts a depth-buffer value to a viewZ value (upstream `depthToViewZ`).
///
/// Dispatches on the camera type (`is_orthographic`) and the renderer flags
/// (`logarithmic`, `reversed`).
#[must_use]
pub fn depth_to_view_z(
    depth: f32,
    near: f32,
    far: f32,
    is_orthographic: bool,
    logarithmic: bool,
    reversed: bool,
) -> f32 {
    if is_orthographic {
        orthographic_depth_to_view_z(depth, near, far, reversed)
    } else if logarithmic {
        logarithmic_depth_to_view_z(depth, near, far)
    } else {
        perspective_depth_to_view_z(depth, near, far, reversed)
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// PostProcessingUtils.js — IGN + Vogel disk
// ─────────────────────────────────────────────────────────────────────────────

/// GLSL `fract(x)` = `x - floor(x)` (the TSL `fract` node → WGSL `fract`).
fn fract(x: f32) -> f32 {
    x - x.floor()
}

/// GLSL `step(edge, x)` = `x >= edge ? 1 : 0` (the TSL `step` node → WGSL `step`).
fn step(edge: f32, x: f32) -> f32 {
    if x >= edge {
        1.0
    } else {
        0.0
    }
}

/// Interleaved Gradient Noise (IGN) from Jimenez 2014
/// (upstream `interleavedGradientNoise`).
///
/// `fract(52.9829189 * fract(dot(position, vec2(0.06711056, 0.00583715))))`.
/// A low-discrepancy sequence in `[0, 1)` used to rotate the PCF sample
/// pattern per pixel.
#[must_use]
pub fn interleaved_gradient_noise(position: Vector2) -> f32 {
    fract(52.9829189
        * fract(position.dot(&Vector2::new(0.06711056, 0.00583715))))
}

/// Vogel disk sampling for a uniform circular distribution
/// (upstream `vogelDiskSample`).
///
/// `r = sqrt((sampleIndex + 0.5) / samplesCount)`,
/// `theta = sampleIndex * goldenAngle + phi`,
/// returns `vec2(cos(theta), sin(theta)) * r` on the unit disk. `phi` is the
/// per-pixel rotation (typically `IGN * 2π`).
#[must_use]
pub fn vogel_disk_sample(sample_index: i32, samples_count: i32, phi: f32) -> Vector2 {
    let golden_angle = 2.399963229728653; // 2π * (2 - φ), φ = golden ratio
    let r = ((sample_index as f32 + 0.5) / samples_count as f32).sqrt();
    let theta = sample_index as f32 * golden_angle + phi;
    Vector2::new(theta.cos(), theta.sin()).multiply_scalar(r)
}

// ─────────────────────────────────────────────────────────────────────────────
// ShadowNode.js — shadow coordinate setup + frustum test
// ─────────────────────────────────────────────────────────────────────────────

/// Sets up the shadow coordinates (upstream `ShadowNode.setupShadowCoord`).
///
/// * Orthographic camera **or** non-logarithmic depth: `shadowCoord =
///   shadowPosition.xyz / shadowPosition.w`, `coordZ = shadowCoord.z`.
/// * Otherwise (perspective + logarithmic): only X/Y are divided by `w`;
///   `coordZ = viewZToLogarithmicDepth(-w, near, far)`.
///
/// The Y component is flipped (`1 - y`, the WebGPU convention) and the bias is
/// added (`coordZ + bias`) or subtracted (`coordZ - bias`) for reversed depth.
#[must_use]
pub fn setup_shadow_coord(
    shadow_position: Vector4,
    sampler: &ShadowSampler,
    is_orthographic_camera: bool,
) -> Vector3 {
    let (x, y, coord_z);
    if is_orthographic_camera || !sampler.logarithmic_depth_buffer {
        let w = shadow_position.w;
        x = shadow_position.x / w;
        y = shadow_position.y / w;
        coord_z = shadow_position.z / w;
    } else {
        let w = shadow_position.w;
        x = shadow_position.x / w;
        y = shadow_position.y / w;
        coord_z = view_z_to_logarithmic_depth(-w, sampler.camera_near, sampler.camera_far);
    }
    let z = if sampler.reversed_depth_buffer {
        coord_z - sampler.bias
    } else {
        coord_z + sampler.bias
    };
    Vector3::new(x, 1.0 - y, z)
}

/// The shadow frustum test (upstream `ShadowNode.setupShadowFilter`).
///
/// `x ∈ [0, 1] && y ∈ [0, 1] && z <= 1`. When it fails the shadow filter
/// result is replaced by `1.0` (fully lit).
#[must_use]
pub fn shadow_frustum_test(shadow_coord: Vector3) -> bool {
    shadow_coord.x >= 0.0
        && shadow_coord.x <= 1.0
        && shadow_coord.y >= 0.0
        && shadow_coord.y <= 1.0
        && shadow_coord.z <= 1.0
}

/// Hardware depth comparison (upstream `texture.compare`).
///
/// Mirrors `textureSampleCompare` with `LessEqualCompare` (normal) or
/// `GreaterEqualCompare` (reversed depth): returns `1.0` when the reference
/// depth passes the comparison against the stored depth, else `0.0`.
#[must_use]
pub fn shadow_depth_compare(stored_depth: f32, reference_depth: f32, reversed: bool) -> f32 {
    if reversed {
        if reference_depth >= stored_depth {
            1.0
        } else {
            0.0
        }
    } else if reference_depth <= stored_depth {
        1.0
    } else {
        0.0
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// ShadowFilterNode.js — basic / PCF / VSM filters
// ─────────────────────────────────────────────────────────────────────────────

/// Basic (unfiltered) shadow filter (upstream `BasicShadowFilter`).
///
/// Samples the depth at `shadowCoord.xy` and compares it against
/// `shadowCoord.z`, returning a binary `[0, 1]` result. `depth_at` performs
/// the (array-layer-aware) depth lookup.
#[must_use]
pub fn basic_shadow_filter<F>(depth_at: F, shadow_coord: Vector3, reversed: bool) -> f32
where
    F: Fn(Vector2) -> f32,
{
    let depth = depth_at(Vector2::new(shadow_coord.x, shadow_coord.y));
    shadow_depth_compare(depth, shadow_coord.z, reversed)
}

/// Percentage-closer filtering with 5 Vogel-disk samples and IGN rotation
/// (upstream `PCFShadowFilter`).
///
/// Each of the 5 samples offsets `shadowCoord.xy` by
/// `vogelDiskSample(i, 5, phi) * radius * texelSize` and compares the stored
/// depth against `shadowCoord.z`; the results are averaged (`* 1/5`).
/// `phi = interleavedGradientNoise(screenCoordinate) * 2π` rotates the
/// pattern per pixel to break up banding.
#[must_use]
pub fn pcf_shadow_filter<F>(
    depth_at: F,
    shadow_coord: Vector3,
    map_size: Vector2,
    radius: f32,
    screen_coordinate: Vector2,
    reversed: bool,
) -> f32
where
    F: Fn(Vector2) -> f32,
{
    let texel_size = Vector2::new(1.0, 1.0).divide(&map_size);
    let radius_scaled = texel_size.multiply_scalar(radius);
    let phi = interleaved_gradient_noise(screen_coordinate) * 6.28318530718;

    let mut result = 0.0;
    for i in 0..5 {
        let offset = vogel_disk_sample(i, 5, phi).multiply(&radius_scaled);
        let uv = Vector2::new(shadow_coord.x, shadow_coord.y).add(&offset);
        result += shadow_depth_compare(depth_at(uv), shadow_coord.z, reversed);
    }
    result * (1.0 / 5.0)
}

/// Variance shadow map filter (upstream `VSMShadowFilter`).
///
/// Reads the `(mean, squaredMean)` distribution at `shadowCoord.xy` and
/// applies Chebyshev's inequality. `distribution_at` returns the raw `rg`
/// sample. The hard shadow is `step`-selected by the reversed-depth flag; when
/// it is `0`, `p_max = variance / (variance + d²)` is remapped from
/// `[0.3, 1]` to `[0, 1]` to reduce light bleeding and combined with
/// `max(hardShadow, p_max)`.
#[must_use]
pub fn vsm_shadow_filter<F>(
    distribution_at: F,
    shadow_coord: Vector3,
    reversed: bool,
) -> f32
where
    F: Fn(Vector2) -> Vector2,
{
    let distribution = distribution_at(Vector2::new(shadow_coord.x, shadow_coord.y));
    let mean = distribution.x;
    let variance = (distribution.y * distribution.y).max(1e-7);

    let hard_shadow = if reversed {
        step(mean, shadow_coord.z)
    } else {
        step(shadow_coord.z, mean)
    };

    let mut output = 1.0; // default, fully lit
    if hard_shadow != 1.0 {
        let d = shadow_coord.z - mean;
        let mut p_max = variance / (variance + d * d);
        // Reduce light bleeding by remapping [0.3, 1] to [0, 1].
        p_max = ((p_max - 0.3) / 0.65).clamp(0.0, 1.0);
        output = hard_shadow.max(p_max);
    }
    output
}

// ─────────────────────────────────────────────────────────────────────────────
// PointShadowNode.js — point light shadow filter
// ─────────────────────────────────────────────────────────────────────────────

/// The depth a point shadow cube map stores for a point at `direction * distance`
/// (upstream `getPointShadowDepthFn`).
///
/// `max_abs` is the largest absolute component of the (normalized) direction.
/// Each cube face stores the depth along its own axis, and perspective depth
/// is `depthA + depthB / max(|x|, |y|, |z|)`, so everything but the division
/// is computed once. Logarithmic depth uses a separate formula.
#[must_use]
pub fn point_shadow_depth(
    distance: f32,
    near: f32,
    far: f32,
    bias: f32,
    max_abs: f32,
    reversed: bool,
    logarithmic: bool,
) -> f32 {
    if logarithmic {
        return view_z_to_logarithmic_depth(-max_abs * distance, near, far) + bias;
    }

    let depth_range = far - near;
    let near_far = near * far / (depth_range * distance);

    let (depth_a, depth_b) = if reversed {
        (-(near / depth_range + bias), near_far)
    } else {
        (far / depth_range + bias, -near_far)
    };

    depth_a + depth_b / max_abs
}

/// Point-light shadow filtering with 5 Vogel-disk samples in tangent space
/// (upstream `PointShadowFilter`).
///
/// `shadow_position` is the vector from the light to the world-space fragment
/// (the re-purposed `vShadowCoord`). The result is `1.0` when the fragment is
/// outside the shadow camera's `[near, far]` range. Otherwise a tangent-space
/// basis is built around the light→fragment direction, rotated per pixel by
/// IGN, and 5 Vogel-disk samples are compared against the cube map.
/// `depth_compare_at(direction, compare_value)` performs the cube
/// `textureSampleCompare`.
#[must_use]
pub fn point_shadow_filter<F>(
    depth_compare_at: F,
    shadow_position: Vector3,
    sampler: &ShadowSampler,
    screen_coordinate: Vector2,
) -> f32
where
    F: Fn(Vector3, f32) -> f32,
{
    let shadow_position_abs = shadow_position.abs();
    let view_z = shadow_position_abs
        .x
        .max(shadow_position_abs.y)
        .max(shadow_position_abs.z);

    let mut result = 1.0;

    if view_z - sampler.camera_far <= 0.0 && view_z - sampler.camera_near >= 0.0 {
        // bd3D = base direction 3D (direction from light to fragment).
        let bd3d = shadow_position.normalize();
        let distance = shadow_position.length();

        let texel_size = sampler.radius / sampler.map_size.x;

        // Tangent-space basis for applying the disk offsets.
        let abs_dir = bd3d.abs();
        let tangent = if abs_dir.x > abs_dir.z {
            bd3d.cross(&Vector3::new(0.0, 1.0, 0.0))
        } else {
            bd3d.cross(&Vector3::new(1.0, 0.0, 0.0))
        }
        .normalize();
        let bitangent = bd3d.cross(&tangent);

        let phi = interleaved_gradient_noise(screen_coordinate) * 6.28318530718;

        let mut sum = 0.0;
        for i in 0..5 {
            let sample = vogel_disk_sample(i, 5, phi);
            let direction = bd3d.add(
                &tangent
                    .multiply_scalar(sample.x)
                    .add(&bitangent.multiply_scalar(sample.y))
                    .multiply_scalar(texel_size),
            );
            let abs_direction = direction.abs();
            let max_abs = abs_direction.x.max(abs_direction.y).max(abs_direction.z);
            let dp = point_shadow_depth(
                distance,
                sampler.camera_near,
                sampler.camera_far,
                sampler.bias,
                max_abs,
                sampler.reversed_depth_buffer,
                sampler.logarithmic_depth_buffer,
            );
            sum += depth_compare_at(direction, dp);
        }
        result = sum * (1.0 / 5.0);
    }

    result
}

// ─────────────────────────────────────────────────────────────────────────────
// ShadowSamplingNode — the directional/spot + point shadow node
// ─────────────────────────────────────────────────────────────────────────────

/// Directional/spot/point shadow sampling node (upstream `ShadowNode`).
///
/// Wraps a [`ShadowSampler`] configuration plus the light's shadow matrix
/// (`light.shadow.matrix`). The CPU reference math ([`ShadowSamplingNode::shadow_position`],
/// [`ShadowSamplingNode::setup_shadow_coord`], [`ShadowSamplingNode::sample`],
/// [`ShadowSamplingNode::sample_point`]) mirrors the upstream node graph;
/// [`ShadowSamplingNode::emit_wgsl`] emits a standalone, naga-validated WGSL
/// module that the renderer can drop into a pipeline.
///
/// ```rust
/// use three_math::{Matrix4, Vector2, Vector3, Vector4};
/// use three_tsl::lighting_nodes::{ShadowSampler, ShadowSamplingNode};
///
/// let node = ShadowSamplingNode::new()
///     .with_shadow_matrix(Matrix4::make_orthographic(-5.0, 5.0, 5.0, -5.0, 0.5, 500.0));
/// let position = node.shadow_position(Vector3::ZERO, Vector3::UNIT_Y);
/// let coord = node.setup_shadow_coord(position);
/// assert!(coord.x.is_finite() && coord.y.is_finite());
/// let _ = Vector2::new(1.0, 1.0);
/// let _ = Vector4::new(0.0, 0.0, 0.0, 1.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadowSamplingNode {
    /// The per-light shadow configuration.
    pub sampler: ShadowSampler,
    /// `light.shadow.matrix` — the world→light projection matrix.
    pub shadow_matrix: Matrix4,
}

impl Default for ShadowSamplingNode {
    /// Returns a node with the [`ShadowSampler::default`] configuration and an
    /// identity shadow matrix.
    fn default() -> Self {
        Self {
            sampler: ShadowSampler::default(),
            shadow_matrix: Matrix4::IDENTITY,
        }
    }
}

impl ShadowSamplingNode {
    /// Constructs a node with the [`ShadowSampler::default`] configuration and
    /// an identity shadow matrix.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Builder: sets [`ShadowSamplingNode::sampler`].
    #[must_use]
    pub fn with_sampler(mut self, sampler: ShadowSampler) -> Self {
        self.sampler = sampler;
        self
    }

    /// Builder: sets [`ShadowSamplingNode::shadow_matrix`].
    #[must_use]
    pub fn with_shadow_matrix(mut self, shadow_matrix: Matrix4) -> Self {
        self.shadow_matrix = shadow_matrix;
        self
    }

    /// Computes the shadow position (upstream `ShadowNode.setupShadow`).
    ///
    /// `shadowPosition = shadowMatrix * vec4(positionWorld + normalWorld * normalBias, 1)`
    /// — the world-space branch upstream takes when `!renderer.highPrecision`,
    /// when `material.receivedShadowPositionNode` is set, or when
    /// `context.shadowPositionWorld` is set. The default high-precision branch
    /// (`highpShadowModelMatrix = shadowMatrix * matrixWorld` precomputed on the
    /// CPU, then applied to `positionLocal` plus `shadowMatrix * vec4(normalBias, 0)`)
    /// is mathematically identical (`positionWorld = matrixWorld * positionLocal`);
    /// the renderer owns that precomputation.
    #[must_use]
    pub fn shadow_position(&self, position_world: Vector3, normal_world: Vector3) -> Vector4 {
        let shadow_normal_bias = normal_world.multiply_scalar(self.sampler.normal_bias);
        let position = position_world.add(&shadow_normal_bias);
        mat4_mul_vec4(
            &self.shadow_matrix,
            &Vector4::new(position.x, position.y, position.z, 1.0),
        )
    }

    /// Sets up the shadow coordinates (see [`setup_shadow_coord`]).
    #[must_use]
    pub fn setup_shadow_coord(&self, shadow_position: Vector4) -> Vector3 {
        setup_shadow_coord(
            shadow_position,
            &self.sampler,
            self.sampler.is_orthographic,
        )
    }

    /// Samples a directional/spot shadow (upstream `ShadowNode.setupShadow` +
    /// the selected filter).
    ///
    /// `depth_at` performs the (array-layer-aware) depth lookup at a UV. The
    /// result is the filter output mixed with [`ShadowSampler::intensity`]
    /// (`mix(1, shadow, intensity)`) and gated by the frustum test.
    #[must_use]
    pub fn sample<F>(&self, shadow_coord: Vector3, screen_coordinate: Vector2, depth_at: F) -> f32
    where
        F: Fn(Vector2) -> f32,
    {
        let value = match self.sampler.shadow_map_type {
            ShadowMapType::Basic => {
                basic_shadow_filter(depth_at, shadow_coord, self.sampler.reversed_depth_buffer)
            }
            ShadowMapType::Pcf => pcf_shadow_filter(
                depth_at,
                shadow_coord,
                self.sampler.map_size,
                self.sampler.radius,
                screen_coordinate,
                self.sampler.reversed_depth_buffer,
            ),
            ShadowMapType::Vsm => {
                // VSM reads an RG distribution rather than a raw depth; the
                // caller wraps the depth lookup to return (mean, squaredMean).
                vsm_shadow_filter(
                    |uv| {
                        let depth = depth_at(uv);
                        Vector2::new(depth, depth * depth)
                    },
                    shadow_coord,
                    self.sampler.reversed_depth_buffer,
                )
            }
        };
        let selected = if shadow_frustum_test(shadow_coord) {
            value
        } else {
            1.0
        };
        1.0 + (selected - 1.0) * self.sampler.intensity
    }

    /// Samples a point-light shadow (upstream `PointShadowNode.setupShadowFilter`).
    ///
    /// `shadow_position` is the vector from the light to the world-space
    /// fragment. `depth_compare_at(direction, compare_value)` performs the cube
    /// `textureSampleCompare`. The result is mixed with
    /// [`ShadowSampler::intensity`].
    #[must_use]
    pub fn sample_point<F>(
        &self,
        shadow_position: Vector3,
        screen_coordinate: Vector2,
        depth_compare_at: F,
    ) -> f32
    where
        F: Fn(Vector3, f32) -> f32,
    {
        let value = point_shadow_filter(depth_compare_at, shadow_position, &self.sampler, screen_coordinate);
        1.0 + (value - 1.0) * self.sampler.intensity
    }

    /// Emits a standalone, naga-validatable WGSL module implementing the node.
    ///
    /// The module declares the frozen `@binding(5) @group(0)` shadow uniform
    /// and the `@binding(10) @group(1)` depth texture (plus the `@binding(11)`
    /// comparison sampler), embeds the selected filter, and defines a
    /// `@fragment` smoke-test entry point. Point lights emit a cube depth
    /// texture and the point filter; VSM emits an RG color texture.
    #[must_use]
    pub fn emit_wgsl(&self) -> String {
        let mut wgsl = String::new();
        wgsl.push_str(
            "// three-tsl ShadowSamplingNode — 1:1 port of Three.js r188\n",
        );
        wgsl.push_str("//   src/nodes/lighting/ShadowNode.js\n");
        wgsl.push_str("//   src/nodes/lighting/ShadowFilterNode.js\n");
        wgsl.push_str("//   src/nodes/lighting/PointShadowNode.js\n");
        wgsl.push_str("//   src/nodes/display/ViewportDepthNode.js\n");
        wgsl.push_str("//   src/nodes/utils/PostProcessingUtils.js\n");
        wgsl.push_str("// BindGroup 0: shadow uniform (CONTRACTS.md §9.4 binding 5)\n");
        wgsl.push_str(SHADOW_UNIFORM_WGSL);
        wgsl.push('\n');

        if self.sampler.is_point {
            wgsl.push_str("// BindGroup 1: point shadow cube depth texture\n");
            wgsl.push_str(
                "@binding(10) @group(1) var shadow_map: texture_depth_cube;\n",
            );
            wgsl.push_str(
                "@binding(11) @group(1) var shadow_sampler: sampler_comparison;\n\n",
            );
            wgsl.push_str(SHADOW_COMMON_WGSL);
            wgsl.push_str(POINT_SHADOW_DEPTH_WGSL);
            wgsl.push_str(POINT_SHADOW_FILTER_WGSL);
            wgsl.push_str(POINT_SHADOW_SAMPLE_WGSL);
            wgsl.push_str(POINT_SHADOW_MAIN_WGSL);
        } else {
            match self.sampler.shadow_map_type {
                ShadowMapType::Vsm => {
                    wgsl.push_str("// BindGroup 1: VSM distribution texture (RG)\n");
                    wgsl.push_str("@binding(10) @group(1) var vsm_map: texture_2d<f32>;\n");
                    wgsl.push_str("@binding(11) @group(1) var vsm_sampler: sampler;\n\n");
                    wgsl.push_str(SHADOW_COMMON_WGSL);
                    wgsl.push_str(VSM_SHADOW_FILTER_WGSL);
                    wgsl.push_str(VSM_SHADOW_SAMPLE_WGSL);
                    wgsl.push_str(DIRECTIONAL_SHADOW_MAIN_WGSL);
                }
                ShadowMapType::Basic | ShadowMapType::Pcf => {
                    wgsl.push_str("// BindGroup 1: shadow depth texture (CONTRACTS.md §9.4 binding 10)\n");
                    wgsl.push_str(
                        "@binding(10) @group(1) var shadow_map: texture_depth_2d_array;\n",
                    );
                    wgsl.push_str(
                        "@binding(11) @group(1) var shadow_sampler: sampler_comparison;\n\n",
                    );
                    wgsl.push_str(SHADOW_COMMON_WGSL);
                    if self.sampler.shadow_map_type == ShadowMapType::Basic {
                        wgsl.push_str(BASIC_SHADOW_FILTER_WGSL);
                        wgsl.push_str(BASIC_SHADOW_SAMPLE_WGSL);
                    } else {
                        wgsl.push_str(PCF_SHADOW_FILTER_WGSL);
                        wgsl.push_str(PCF_SHADOW_SAMPLE_WGSL);
                    }
                    wgsl.push_str(DIRECTIONAL_SHADOW_MAIN_WGSL);
                }
            }
        }

        wgsl
    }

    /// Emits the WGSL and validates it with naga.
    ///
    /// # Errors
    ///
    /// Returns [`NagaError`] when the emitted module fails to parse or validate.
    pub fn validate(&self) -> Result<ValidatedShader, NagaError> {
        validate_wgsl(&self.emit_wgsl())
    }
}

/// Column-major `mat4x4<f32> * vec4<f32>` — no perspective divide.
fn mat4_mul_vec4(m: &Matrix4, v: &Vector4) -> Vector4 {
    let e = &m.elements;
    Vector4::new(
        e[0] * v.x + e[4] * v.y + e[8] * v.z + e[12] * v.w,
        e[1] * v.x + e[5] * v.y + e[9] * v.z + e[13] * v.w,
        e[2] * v.x + e[6] * v.y + e[10] * v.z + e[14] * v.w,
        e[3] * v.x + e[7] * v.y + e[11] * v.z + e[15] * v.w,
    )
}

// ─────────────────────────────────────────────────────────────────────────────
// Emitted WGSL building blocks (validated by the unit tests below)
// ─────────────────────────────────────────────────────────────────────────────

/// The shadow uniform struct + binding (shared by every shadow module).
const SHADOW_UNIFORM_WGSL: &str = r"struct ShadowUniform {
    shadow_matrix: mat4x4<f32>,
    bias: f32,
    normal_bias: f32,
    radius: f32,
    intensity: f32,
    map_size: vec2<f32>,
    camera_near: f32,
    camera_far: f32,
    depth_layer: u32,
    reversed_depth: u32,
    logarithmic_depth: u32,
    is_orthographic: u32,
};
@binding(5) @group(0) var<uniform> shadow: ShadowUniform;
";

/// Depth conversions, IGN, Vogel disk, shadow-coord setup and the frustum test.
const SHADOW_COMMON_WGSL: &str = r"fn view_z_to_orthographic_depth(view_z: f32, near: f32, far: f32) -> f32 {
    return (view_z + near) / (near - far);
}
fn view_z_to_logarithmic_depth(view_z: f32, near: f32, far: f32) -> f32 {
    let n = max(near, 1e-6);
    return log2(-view_z / n) / log2(far / n);
}
fn interleaved_gradient_noise(position: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(position, vec2<f32>(0.06711056, 0.00583715))));
}
fn vogel_disk_sample(sample_index: i32, samples_count: i32, phi: f32) -> vec2<f32> {
    let golden_angle = 2.399963229728653;
    let r = sqrt((f32(sample_index) + 0.5) / f32(samples_count));
    let theta = f32(sample_index) * golden_angle + phi;
    return vec2<f32>(cos(theta), sin(theta)) * r;
}
fn setup_shadow_coord(shadow_position: vec4<f32>) -> vec3<f32> {
    var x: f32;
    var y: f32;
    var coord_z: f32;
    if (shadow.is_orthographic != 0u || shadow.logarithmic_depth == 0u) {
        let w = shadow_position.w;
        x = shadow_position.x / w;
        y = shadow_position.y / w;
        coord_z = shadow_position.z / w;
    } else {
        let w = shadow_position.w;
        x = shadow_position.x / w;
        y = shadow_position.y / w;
        coord_z = view_z_to_logarithmic_depth(-w, shadow.camera_near, shadow.camera_far);
    }
    let z = select(coord_z + shadow.bias, coord_z - shadow.bias, shadow.reversed_depth != 0u);
    return vec3<f32>(x, 1.0 - y, z);
}
fn shadow_frustum_test(shadow_coord: vec3<f32>) -> bool {
    return shadow_coord.x >= 0.0 && shadow_coord.x <= 1.0 && shadow_coord.y >= 0.0 && shadow_coord.y <= 1.0 && shadow_coord.z <= 1.0;
}
";

/// Basic (unfiltered) shadow filter + sample.
const BASIC_SHADOW_FILTER_WGSL: &str = r"fn basic_shadow_filter(shadow_coord: vec3<f32>) -> f32 {
    return textureSampleCompare(shadow_map, shadow_sampler, shadow_coord.xy, shadow.depth_layer, shadow_coord.z);
}
";
const BASIC_SHADOW_SAMPLE_WGSL: &str = r"fn shadow_sample(shadow_coord: vec3<f32>, screen_coordinate: vec2<f32>) -> f32 {
    let value = basic_shadow_filter(shadow_coord);
    let selected = select(1.0, value, shadow_frustum_test(shadow_coord));
    return mix(1.0, selected, shadow.intensity);
}
";

/// PCF shadow filter (5 Vogel-disk taps) + sample.
const PCF_SHADOW_FILTER_WGSL: &str = r"fn pcf_shadow_filter(shadow_coord: vec3<f32>, screen_coordinate: vec2<f32>) -> f32 {
    let texel_size = vec2<f32>(1.0) / shadow.map_size;
    let radius_scaled = shadow.radius * texel_size;
    let phi = interleaved_gradient_noise(screen_coordinate) * 6.28318530718;
    var result = 0.0;
    for (var i = 0; i < 5; i++) {
        let offset = vogel_disk_sample(i, 5, phi) * radius_scaled;
        let uv = shadow_coord.xy + offset;
        result = result + textureSampleCompare(shadow_map, shadow_sampler, uv, shadow.depth_layer, shadow_coord.z);
    }
    return result * (1.0 / 5.0);
}
";
const PCF_SHADOW_SAMPLE_WGSL: &str = r"fn shadow_sample(shadow_coord: vec3<f32>, screen_coordinate: vec2<f32>) -> f32 {
    let value = pcf_shadow_filter(shadow_coord, screen_coordinate);
    let selected = select(1.0, value, shadow_frustum_test(shadow_coord));
    return mix(1.0, selected, shadow.intensity);
}
";

/// VSM shadow filter (Chebyshev) + sample.
const VSM_SHADOW_FILTER_WGSL: &str = r"fn vsm_shadow_filter(shadow_coord: vec3<f32>) -> f32 {
    let distribution = textureSampleLevel(vsm_map, vsm_sampler, shadow_coord.xy, 0.0).rg;
    let mean = distribution.x;
    let variance = max(1e-7, distribution.y * distribution.y);
    let hard_shadow = select(step(shadow_coord.z, mean), step(mean, shadow_coord.z), shadow.reversed_depth != 0u);
    var output = 1.0;
    if (hard_shadow != 1.0) {
        let d = shadow_coord.z - mean;
        var p_max = variance / (variance + d * d);
        p_max = clamp((p_max - 0.3) / 0.65, 0.0, 1.0);
        output = max(hard_shadow, p_max);
    }
    return output;
}
";
const VSM_SHADOW_SAMPLE_WGSL: &str = r"fn shadow_sample(shadow_coord: vec3<f32>, screen_coordinate: vec2<f32>) -> f32 {
    let value = vsm_shadow_filter(shadow_coord);
    let selected = select(1.0, value, shadow_frustum_test(shadow_coord));
    return mix(1.0, selected, shadow.intensity);
}
";

/// Point shadow depth function + filter + sample.
const POINT_SHADOW_DEPTH_WGSL: &str = r"fn point_shadow_depth(distance: f32, near: f32, far: f32, bias: f32, max_abs: f32) -> f32 {
    if (shadow.logarithmic_depth != 0u) {
        return view_z_to_logarithmic_depth(-max_abs * distance, near, far) + bias;
    }
    let depth_range = far - near;
    let near_far = near * far / (depth_range * distance);
    var depth_a: f32;
    var depth_b: f32;
    if (shadow.reversed_depth != 0u) {
        depth_a = -(near / depth_range + bias);
        depth_b = near_far;
    } else {
        depth_a = far / depth_range + bias;
        depth_b = -near_far;
    }
    return depth_a + depth_b / max_abs;
}
";
const POINT_SHADOW_FILTER_WGSL: &str = r"fn point_shadow_filter(shadow_position: vec3<f32>, screen_coordinate: vec2<f32>) -> f32 {
    let shadow_position_abs = abs(shadow_position);
    let view_z = max(shadow_position_abs.x, max(shadow_position_abs.y, shadow_position_abs.z));
    var result = 1.0;
    if (view_z - shadow.camera_far <= 0.0 && view_z - shadow.camera_near >= 0.0) {
        let bd3d = normalize(shadow_position);
        let distance = length(shadow_position);
        let abs_dir = abs(bd3d);
        let tangent = normalize(cross(bd3d, select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs_dir.x > abs_dir.z)));
        let bitangent = cross(bd3d, tangent);
        let phi = interleaved_gradient_noise(screen_coordinate) * 6.28318530718;
        let texel_size = shadow.radius / shadow.map_size.x;
        var sum = 0.0;
        for (var i = 0; i < 5; i++) {
            let sample = vogel_disk_sample(i, 5, phi);
            let direction = bd3d + (tangent * sample.x + bitangent * sample.y) * texel_size;
            let abs_direction = abs(direction);
            let max_abs = max(abs_direction.x, max(abs_direction.y, abs_direction.z));
            let dp = point_shadow_depth(distance, shadow.camera_near, shadow.camera_far, shadow.bias, max_abs);
            sum = sum + textureSampleCompare(shadow_map, shadow_sampler, direction, dp);
        }
        result = sum * (1.0 / 5.0);
    }
    return result;
}
";
const POINT_SHADOW_SAMPLE_WGSL: &str = r"fn point_shadow_sample(shadow_position: vec3<f32>, screen_coordinate: vec2<f32>) -> f32 {
    let value = point_shadow_filter(shadow_position, screen_coordinate);
    return mix(1.0, value, shadow.intensity);
}
";

/// Directional/spot smoke-test entry point.
const DIRECTIONAL_SHADOW_MAIN_WGSL: &str = r"@fragment
fn main(@location(0) shadow_position: vec4<f32>, @location(1) screen_coordinate: vec2<f32>) -> @location(0) vec4<f32> {
    let coord = setup_shadow_coord(shadow_position);
    let value = shadow_sample(coord, screen_coordinate);
    return vec4<f32>(value);
}
";

/// Point smoke-test entry point.
const POINT_SHADOW_MAIN_WGSL: &str = r"@fragment
fn main(@location(0) shadow_position: vec3<f32>, @location(1) screen_coordinate: vec2<f32>) -> @location(0) vec4<f32> {
    let value = point_shadow_sample(shadow_position, screen_coordinate);
    return vec4<f32>(value);
}
";

// ─────────────────────────────────────────────────────────────────────────────
// CSMShadowNode.js — cascaded shadow maps (examples/jsm/csm)
// ─────────────────────────────────────────────────────────────────────────────

/// The CSM frustum split mode (upstream `CSMShadowNode.mode`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CsmSplitMode {
    /// Uniform splits: `(near + (far - near) * i / cascades) / far`.
    Uniform,
    /// Logarithmic splits: `(near * (far / near)^(i / cascades)) / far`.
    Logarithmic,
    /// Practical splits: `lerp(uniform, logarithmic, 0.5)` (default).
    #[default]
    Practical,
    /// Custom splits via [`CsmShadowNode::custom_splits`].
    Custom,
}

/// Uniform split scheme (upstream `uniformSplit`).
///
/// Pushes `(near + (far - near) * i / cascades) / far` for `i` in `1..cascades`,
/// then `1.0`. The result has `cascades` entries in `(0, 1]`.
pub fn uniform_split(cascades: u32, near: f32, far: f32, target: &mut Vec<f32>) {
    let cascades_f = cascades as f32;
    for i in 1..cascades {
        target.push((near + (far - near) * i as f32 / cascades_f) / far);
    }
    target.push(1.0);
}

/// Logarithmic split scheme (upstream `logarithmicSplit`).
///
/// Pushes `(near * (far / near)^(i / cascades)) / far` for `i` in `1..cascades`,
/// then `1.0`.
pub fn logarithmic_split(cascades: u32, near: f32, far: f32, target: &mut Vec<f32>) {
    for i in 1..cascades {
        let ratio = i as f32 / cascades as f32;
        target.push((near * (far / near).powf(ratio)) / far);
    }
    target.push(1.0);
}

/// Practical split scheme (upstream `practicalSplit`, `lambda = 0.5`).
///
/// The component-wise `lerp(uniform, logarithmic, 0.5)` of the two schemes,
/// then `1.0`.
pub fn practical_split(cascades: u32, near: f32, far: f32, target: &mut Vec<f32>) {
    let mut log_array = Vec::new();
    let mut uniform_array = Vec::new();
    logarithmic_split(cascades, near, far, &mut log_array);
    uniform_split(cascades, near, far, &mut uniform_array);
    let split_count = usize::try_from(cascades.saturating_sub(1)).unwrap_or(0);
    for (uniform, log) in uniform_array
        .iter()
        .zip(log_array.iter())
        .take(split_count)
    {
        target.push(uniform + (log - uniform) * 0.5);
    }
    target.push(1.0);
}

/// Cascaded shadow map node (upstream `examples/jsm/csm/CSMShadowNode.js`).
///
/// Computes the cascade split points ([`CsmShadowNode::get_breaks`]), the
/// per-cascade `(near, far)` bounds ([`CsmShadowNode::set_light_breaks`]) and
/// selects the active cascade for a linear depth
/// ([`CsmShadowNode::sample_standard`] / [`CsmShadowNode::sample_fade`]).
/// [`CsmShadowNode::emit_wgsl`] emits a standalone, naga-validated WGSL module
/// implementing the cascade selection + PCF shadow sampling.
///
/// The full frustum splitting (`CSMFrustum.split`) and the light-space bbox
/// texel snapping (`_updateShadowBounds` / `updateBefore`) are renderer-side:
/// they need the camera frustum and the scene bounding boxes, which live in
/// three-core / three-wgpu. This node owns the *sampling* contract: given the
/// cascade bounds and the raw per-cascade shadow factors, it returns the
/// blended shadow value exactly like the upstream `_setupStandard` /
/// `_setupFade` (including the per-cascade `intensity` mix).
///
/// [`PartialEq`] is implemented manually: the `custom_splits` function pointer
/// is compared with [`std::ptr::fn_addr_eq`] (function-pointer `==` is
/// unspecified and linted by `unpredictable_function_pointer_comparisons`).
#[derive(Clone, Debug)]
pub struct CsmShadowNode {
    /// Number of cascades (upstream `cascades`, default `3`).
    pub cascades: u32,
    /// Maximum far value (upstream `maxFar`, default `100000`).
    pub max_far: f32,
    /// Frustum split mode (upstream `mode`, default [`CsmSplitMode::Practical`]).
    pub mode: CsmSplitMode,
    /// Light margin (upstream `lightMargin`, default `200`).
    pub light_margin: f32,
    /// Whether to fade between cascades (upstream `fade`, default `false`).
    pub fade: bool,
    /// Shadow intensity in `[0, 1]` applied per cascade (default `1`).
    pub intensity: f32,
    /// The split points in `(0, 1]` (upstream `breaks`), length `cascades`.
    pub breaks: Vec<f32>,
    /// Per-cascade `(near, far)` bounds (upstream `_cascades`), length `cascades`.
    pub cascade_bounds: Vec<Vector2>,
    /// `camera.near` (default `0.1`).
    pub camera_near: f32,
    /// `camera.far` (default `2000`).
    pub camera_far: f32,
    /// Custom split callback for [`CsmSplitMode::Custom`]
    /// (upstream `customSplitsCallback`).
    pub custom_splits: Option<fn(cascades: u32, near: f32, far: f32, breaks: &mut Vec<f32>)>,
}

impl PartialEq for CsmShadowNode {
    /// Compares every field; `custom_splits` uses [`std::ptr::fn_addr_eq`].
    fn eq(&self, other: &Self) -> bool {
        self.cascades == other.cascades
            && self.max_far == other.max_far
            && self.mode == other.mode
            && self.light_margin == other.light_margin
            && self.fade == other.fade
            && self.intensity == other.intensity
            && self.breaks == other.breaks
            && self.cascade_bounds == other.cascade_bounds
            && self.camera_near == other.camera_near
            && self.camera_far == other.camera_far
            && match (self.custom_splits, other.custom_splits) {
                (Some(a), Some(b)) => std::ptr::fn_addr_eq(a, b),
                (None, None) => true,
                _ => false,
            }
    }
}

impl Default for CsmShadowNode {
    /// Returns the upstream defaults: 3 cascades, `maxFar 100000`, practical
    /// split, `lightMargin 200`, no fade, intensity `1`, `camera.near 0.1`,
    /// `camera.far 2000`.
    fn default() -> Self {
        Self {
            cascades: 3,
            max_far: 100000.0,
            mode: CsmSplitMode::Practical,
            light_margin: 200.0,
            fade: false,
            intensity: 1.0,
            breaks: Vec::new(),
            cascade_bounds: Vec::new(),
            camera_near: 0.1,
            camera_far: 2000.0,
            custom_splits: None,
        }
    }
}

impl CsmShadowNode {
    /// Constructs a node with the upstream defaults (see [`CsmShadowNode`]).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Builder: sets [`CsmShadowNode::cascades`].
    #[must_use]
    pub fn with_cascades(mut self, cascades: u32) -> Self {
        self.cascades = cascades;
        self
    }

    /// Builder: sets [`CsmShadowNode::max_far`].
    #[must_use]
    pub fn with_max_far(mut self, max_far: f32) -> Self {
        self.max_far = max_far;
        self
    }

    /// Builder: sets [`CsmShadowNode::mode`].
    #[must_use]
    pub fn with_mode(mut self, mode: CsmSplitMode) -> Self {
        self.mode = mode;
        self
    }

    /// Builder: sets [`CsmShadowNode::light_margin`].
    #[must_use]
    pub fn with_light_margin(mut self, light_margin: f32) -> Self {
        self.light_margin = light_margin;
        self
    }

    /// Builder: sets [`CsmShadowNode::fade`].
    #[must_use]
    pub fn with_fade(mut self, fade: bool) -> Self {
        self.fade = fade;
        self
    }

    /// Builder: sets [`CsmShadowNode::intensity`].
    #[must_use]
    pub fn with_intensity(mut self, intensity: f32) -> Self {
        self.intensity = intensity;
        self
    }

    /// Builder: sets the camera near/far.
    #[must_use]
    pub fn with_camera_range(mut self, camera_near: f32, camera_far: f32) -> Self {
        self.camera_near = camera_near;
        self.camera_far = camera_far;
        self
    }

    /// Builder: sets [`CsmShadowNode::custom_splits`].
    #[must_use]
    pub fn with_custom_splits(
        mut self,
        custom_splits: fn(cascades: u32, near: f32, far: f32, breaks: &mut Vec<f32>),
    ) -> Self {
        self.custom_splits = Some(custom_splits);
        self.mode = CsmSplitMode::Custom;
        self
    }

    /// Computes the split points (upstream `_getBreaks`), storing them in
    /// [`CsmShadowNode::breaks`].
    ///
    /// The far value is `min(camera.far, maxFar)`. With [`CsmSplitMode::Custom`]
    /// and no callback configured, the practical scheme is used as a fallback so
    /// the node still produces a usable cascade set.
    pub fn get_breaks(&mut self) {
        let far = self.camera_far.min(self.max_far);
        self.breaks.clear();
        match self.mode {
            CsmSplitMode::Uniform => {
                uniform_split(self.cascades, self.camera_near, far, &mut self.breaks);
            }
            CsmSplitMode::Logarithmic => {
                logarithmic_split(self.cascades, self.camera_near, far, &mut self.breaks);
            }
            CsmSplitMode::Practical => {
                practical_split(self.cascades, self.camera_near, far, &mut self.breaks);
            }
            CsmSplitMode::Custom => {
                if let Some(callback) = self.custom_splits {
                    callback(self.cascades, self.camera_near, far, &mut self.breaks);
                } else {
                    practical_split(self.cascades, self.camera_near, far, &mut self.breaks);
                }
            }
        }
    }

    /// Sets the per-cascade bounds (upstream `_setLightBreaks`).
    ///
    /// `cascade_bounds[i] = (breaks[i - 1] || 0, breaks[i])`.
    pub fn set_light_breaks(&mut self) {
        self.cascade_bounds.clear();
        for i in 0..self.cascades {
            let amount = self.breaks.get(i as usize).copied().unwrap_or(1.0);
            let prev = if i == 0 {
                0.0
            } else {
                self.breaks.get((i - 1) as usize).copied().unwrap_or(0.0)
            };
            self.cascade_bounds.push(Vector2::new(prev, amount));
        }
    }

    /// Recomputes the breaks and the per-cascade bounds (the sampling part of
    /// upstream `updateFrustums`).
    pub fn update_frustums(&mut self) {
        self.get_breaks();
        self.set_light_breaks();
    }

    /// The linear (orthographic) depth used for cascade selection
    /// (upstream `viewZToOrthographicDepth(positionView.z, cameraNear, shadowFar)`).
    #[must_use]
    pub fn linear_depth(&self, view_z: f32, shadow_far: f32) -> f32 {
        view_z_to_orthographic_depth(view_z, self.camera_near, shadow_far)
    }

    /// The active cascade index for a linear depth (upstream `_setupStandard`).
    ///
    /// Returns `None` when the depth falls outside every cascade (e.g. an empty
    /// cascade set).
    #[must_use]
    pub fn cascade_index(&self, linear_depth: f32) -> Option<u32> {
        for (i, cascade) in self.cascade_bounds.iter().enumerate() {
            if linear_depth >= cascade.x && linear_depth <= cascade.y {
                return Some(i as u32);
            }
        }
        None
    }

    /// The standard (no-fade) cascade selection (upstream `_setupStandard`).
    ///
    /// `shadow_values` holds the **raw** per-cascade shadow factors; the
    /// per-cascade `intensity` mix (`mix(1, value, intensity)`) is applied
    /// here, matching the emitted WGSL. Cascades are non-overlapping, so the
    /// last matching cascade wins (upstream assigns `ret` for every match).
    #[must_use]
    pub fn sample_standard(&self, shadow_values: &[f32], linear_depth: f32) -> f32 {
        let mut result = 1.0;
        for (i, cascade) in self.cascade_bounds.iter().enumerate() {
            if linear_depth >= cascade.x && linear_depth <= cascade.y {
                let value = shadow_values.get(i).copied().unwrap_or(1.0);
                result = 1.0 + (value - 1.0) * self.intensity;
            }
        }
        result
    }

    /// The fade cascade selection (upstream `_setupFade`).
    ///
    /// Each cascade is expanded by a `0.25 * closestEdge²` margin and the
    /// shadow factors are blended across the overlap with
    /// `ratio = clamp(dist / margin, 0, 1)`. The first cascade does not fade at
    /// its nearest edge. `shadow_values` holds the raw per-cascade factors; the
    /// `intensity` mix is applied per cascade.
    #[must_use]
    pub fn sample_fade(&self, shadow_values: &[f32], linear_depth: f32) -> f32 {
        let last_cascade = self.cascades.saturating_sub(1);
        let mut result = 1.0;
        for (i, cascade) in self.cascade_bounds.iter().enumerate() {
            let cascade_center = (cascade.x + cascade.y) / 2.0;
            let closest_edge = if linear_depth < cascade_center {
                cascade.x
            } else {
                cascade.y
            };
            let margin = 0.25 * closest_edge * closest_edge;
            let csm_x = cascade.x - margin / 2.0;
            let csm_y = if i as u32 == last_cascade {
                cascade.y
            } else {
                cascade.y + margin / 2.0
            };
            if linear_depth >= csm_x && linear_depth <= csm_y {
                let dist = (linear_depth - csm_x).min(csm_y - linear_depth);
                let mut ratio = (dist / margin).clamp(0.0, 1.0);
                if i == 0 {
                    // don't fade at nearest edge
                    ratio = if linear_depth > cascade_center {
                        ratio
                    } else {
                        1.0
                    };
                }
                let value = shadow_values.get(i).copied().unwrap_or(1.0);
                let shadow_value = 1.0 + (value - 1.0) * self.intensity;
                result -= (1.0 - shadow_value) * ratio;
            }
        }
        result
    }

    /// Emits a standalone, naga-validatable WGSL module implementing the node.
    ///
    /// The module declares the shadow uniform (with the `cascades` array), the
    /// `@binding(10) @group(1)` depth texture and the `@binding(11)` comparison
    /// sampler, reuses the shared depth/PCF helpers, and defines a `csm_sample`
    /// function plus a `@fragment` smoke-test entry point. Both the standard and
    /// the fade selection paths are emitted (selected at runtime by the `fade`
    /// uniform flag).
    #[must_use]
    pub fn emit_wgsl(&self) -> String {
        let cascade_count = self.cascades.max(1);
        let mut wgsl = String::new();
        wgsl.push_str(
            "// three-tsl CsmShadowNode — 1:1 port of Three.js r188 examples/jsm/csm/CSMShadowNode.js\n",
        );
        wgsl.push_str("// BindGroup 0: shadow + cascade uniform (CONTRACTS.md §9.4 binding 5)\n");
        write!(
            wgsl,
            "struct ShadowUniform {{\n    cascades: array<vec4<f32>, {cascade_count}>,\n    cascade_count: u32,\n    fade: u32,\n    shadow_matrix: mat4x4<f32>,\n    bias: f32,\n    normal_bias: f32,\n    radius: f32,\n    intensity: f32,\n    map_size: vec2<f32>,\n    camera_near: f32,\n    camera_far: f32,\n    shadow_far: f32,\n    depth_layer: u32,\n    reversed_depth: u32,\n    logarithmic_depth: u32,\n    is_orthographic: u32,\n}};\n@binding({SHADOW_UNIFORM_BINDING}) @group(0) var<uniform> shadow: ShadowUniform;\n\n",
        )
        .expect("writing to a String is infallible");
        wgsl.push_str("// BindGroup 1: shadow depth texture (CONTRACTS.md §9.4 binding 10)\n");
        wgsl.push_str("@binding(10) @group(1) var shadow_map: texture_depth_2d_array;\n");
        wgsl.push_str("@binding(11) @group(1) var shadow_sampler: sampler_comparison;\n\n");
        wgsl.push_str(SHADOW_COMMON_WGSL);
        wgsl.push_str(PCF_SHADOW_FILTER_WGSL);
        wgsl.push_str(CSM_SELECTION_WGSL);
        wgsl
    }

    /// Emits the WGSL and validates it with naga.
    ///
    /// # Errors
    ///
    /// Returns [`NagaError`] when the emitted module fails to parse or validate.
    pub fn validate(&self) -> Result<ValidatedShader, NagaError> {
        validate_wgsl(&self.emit_wgsl())
    }
}

/// The cascade selection (standard + fade) and smoke-test entry point.
const CSM_SELECTION_WGSL: &str = r"fn csm_linear_depth(view_z: f32) -> f32 {
    return (view_z + shadow.camera_near) / (shadow.camera_near - shadow.shadow_far);
}
fn csm_sample(view_z: f32, shadow_coord: vec3<f32>, screen_coordinate: vec2<f32>) -> f32 {
    let linear_depth = csm_linear_depth(view_z);
    var result = 1.0;
    for (var i = 0u; i < shadow.cascade_count; i++) {
        let cascade = shadow.cascades[i];
        if (shadow.fade == 0u) {
            if (linear_depth >= cascade.x && linear_depth <= cascade.y) {
                result = mix(1.0, pcf_shadow_filter(shadow_coord, screen_coordinate), shadow.intensity);
            }
        } else {
            let cascade_center = (cascade.x + cascade.y) / 2.0;
            let closest_edge = select(cascade.y, cascade.x, linear_depth < cascade_center);
            let margin = 0.25 * closest_edge * closest_edge;
            let csm_x = cascade.x - margin / 2.0;
            let csm_y = select(cascade.y + margin / 2.0, cascade.y, i == shadow.cascade_count - 1u);
            if (linear_depth >= csm_x && linear_depth <= csm_y) {
                let dist = min(linear_depth - csm_x, csm_y - linear_depth);
                var ratio = clamp(dist / margin, 0.0, 1.0);
                if (i == 0u) { ratio = select(1.0, ratio, linear_depth > cascade_center); }
                let shadow_value = mix(1.0, pcf_shadow_filter(shadow_coord, screen_coordinate), shadow.intensity);
                result = result - (1.0 - shadow_value) * ratio;
            }
        }
    }
    return result;
}
@fragment
fn main(@location(0) view_z: f32, @location(1) shadow_coord: vec3<f32>, @location(2) screen_coordinate: vec2<f32>) -> @location(0) vec4<f32> {
    let value = csm_sample(view_z, shadow_coord, screen_coordinate);
    return vec4<f32>(value);
}
";

// ─────────────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;
    use std::mem::size_of;
    use three_math::{Matrix4, SphericalHarmonics3, Vector2, Vector3, Vector4};

    // ── helpers ──────────────────────────────────────────────────────────────

    fn ambient(id: u32, color: Color, intensity: f32) -> Light {
        Light::new(LightKind::Ambient)
            .with_id(id)
            .with_color(color)
            .with_intensity(intensity)
    }

    fn directional(id: u32, color: Color, intensity: f32, position: Vector3) -> Light {
        Light::new(LightKind::Directional)
            .with_id(id)
            .with_color(color)
            .with_intensity(intensity)
            .with_matrix_world(Matrix4::make_translation(
                position.x, position.y, position.z,
            ))
    }

    fn point(
        id: u32,
        color: Color,
        intensity: f32,
        position: Vector3,
        distance: f32,
        decay: f32,
    ) -> Light {
        Light::new(LightKind::Point { distance, decay })
            .with_id(id)
            .with_color(color)
            .with_intensity(intensity)
            .with_matrix_world(Matrix4::make_translation(
                position.x, position.y, position.z,
            ))
    }

    #[allow(clippy::too_many_arguments)] // mirrors the SpotLight constructor
    fn spot(
        id: u32,
        color: Color,
        intensity: f32,
        position: Vector3,
        distance: f32,
        angle: f32,
        penumbra: f32,
        decay: f32,
    ) -> Light {
        Light::new(LightKind::Spot {
            distance,
            angle,
            penumbra,
            decay,
        })
        .with_id(id)
        .with_color(color)
        .with_intensity(intensity)
        .with_matrix_world(Matrix4::make_translation(
            position.x, position.y, position.z,
        ))
    }

    fn rect_area(id: u32, color: Color, intensity: f32, width: f32, height: f32) -> Light {
        Light::new(LightKind::RectArea { width, height })
            .with_id(id)
            .with_color(color)
            .with_intensity(intensity)
    }

    fn probe(id: u32, sh: SphericalHarmonics3, intensity: f32) -> Light {
        Light::new(LightKind::LightProbe { sh })
            .with_id(id)
            .with_intensity(intensity)
    }

    fn context_with(normal_view: Vector3, normal_world: Vector3) -> LightingContext {
        let mut context = LightingContext::new();
        context.normal_view = normal_view;
        context.normal_world = normal_world;
        context.view_direction = Vector3::UNIT_Z;
        context
    }

    fn assert_color_approx(actual: Color, expected: Color, epsilon: f32) {
        assert!(
            (actual.r - expected.r).abs() <= epsilon
                && (actual.g - expected.g).abs() <= epsilon
                && (actual.b - expected.b).abs() <= epsilon,
            "color mismatch: actual {actual:?}, expected {expected:?}, epsilon {epsilon}"
        );
    }

    // ── acceptance: lighting_ambient ─────────────────────────────────────────

    #[test]
    fn lighting_ambient() {
        let node = AmbientLightNode::new(ambient(1, Color::new_rgb(1.0, 0.5, 0.25), 2.0));
        assert_eq!(node.analytic.color, Color::new_rgb(2.0, 1.0, 0.5));

        let mut context = LightingContext::new();
        node.setup(&mut context, &LambertLightingModel);

        // irradiance += color
        assert_color_approx(context.irradiance, Color::new_rgb(2.0, 1.0, 0.5), 1e-6);
        // radiance += color / PI
        let expected_radiance = Color::new_rgb(2.0 / PI, 1.0 / PI, 0.5 / PI);
        assert_color_approx(context.radiance, expected_radiance, 1e-6);
    }

    #[test]
    fn lighting_ambient_accumulates() {
        let mut context = LightingContext::new();
        let model = LambertLightingModel;
        AmbientLightNode::new(ambient(1, Color::new_rgb(1.0, 0.0, 0.0), 1.0))
            .setup(&mut context, &model);
        AmbientLightNode::new(ambient(2, Color::new_rgb(0.0, 0.0, 1.0), 1.0))
            .setup(&mut context, &model);
        assert_color_approx(context.irradiance, Color::new_rgb(1.0, 0.0, 1.0), 1e-6);
    }

    // ── acceptance: lighting_directional ─────────────────────────────────────

    #[test]
    fn lighting_directional() {
        let node = DirectionalLightNode::new(directional(
            1,
            Color::WHITE,
            1.0,
            Vector3::new(0.0, 10.0, 0.0),
        ));
        let mut context = context_with(Vector3::UNIT_Y, Vector3::UNIT_Y);

        let data = node
            .setup_direct(&mut context)
            .expect("directional direct data");
        assert!((data.light_direction - Vector3::UNIT_Y).length() < 1e-6);
        assert_eq!(data.light_color, Color::WHITE);

        node.setup(&mut context, &LambertLightingModel);
        // directDiffuse = lightColor * saturate(N·L) * BRDF_Lambert(white)
        assert_color_approx(
            context.direct_diffuse,
            Color::new_rgb(RECIPROCAL_PI, RECIPROCAL_PI, RECIPROCAL_PI),
            1e-6,
        );
    }

    #[test]
    fn lighting_directional_backfaces_are_dark() {
        let node = DirectionalLightNode::new(directional(
            1,
            Color::WHITE,
            1.0,
            Vector3::new(0.0, 10.0, 0.0),
        ));
        let mut context = context_with(Vector3::NEG_UNIT_Y, Vector3::NEG_UNIT_Y);
        node.setup(&mut context, &LambertLightingModel);
        assert_eq!(context.direct_diffuse, Color::BLACK);
    }

    #[test]
    fn lighting_directional_target_direction() {
        let mut light = directional(1, Color::WHITE, 1.0, Vector3::new(0.0, 0.0, 10.0));
        light.target_position = Vector3::ZERO;
        let node = DirectionalLightNode::new(light);
        let direction = node.analytic.light_target_direction(&Matrix4::identity());
        assert!((direction - Vector3::UNIT_Z).length() < 1e-6);
    }

    // ── acceptance: lighting_point ───────────────────────────────────────────

    #[test]
    fn lighting_point() {
        let node = PointLightNode::new(point(
            1,
            Color::WHITE,
            1.0,
            Vector3::new(0.0, 0.0, 5.0),
            0.0,
            2.0,
        ));
        let mut context = LightingContext::new();

        let data = node.setup_direct(&mut context).expect("point direct data");
        assert!((data.light_direction - Vector3::UNIT_Z).length() < 1e-6);
        // attenuation = 1 / 5^2 = 0.04
        assert!((data.light_color.r - 0.04).abs() < 1e-6);
        assert!((data.light_color.g - 0.04).abs() < 1e-6);
        assert!((data.light_color.b - 0.04).abs() < 1e-6);
    }

    #[test]
    fn lighting_point_cutoff_window() {
        let node = PointLightNode::new(point(
            1,
            Color::WHITE,
            1.0,
            Vector3::new(0.0, 0.0, 5.0),
            10.0,
            2.0,
        ));
        let mut context = LightingContext::new();
        let data = node.setup_direct(&mut context).expect("point direct data");
        // falloff = 1/25; window = (1 - (5/10)^4)^2 = (1 - 0.0625)^2
        let expected = (1.0 / 25.0) * (1.0 - 0.0625) * (1.0 - 0.0625);
        assert!((data.light_color.r - expected).abs() < 1e-6);
    }

    #[test]
    fn lighting_point_at_light_position_is_bright() {
        let node = PointLightNode::new(point(1, Color::WHITE, 1.0, Vector3::ZERO, 0.0, 2.0));
        let mut context = LightingContext::new();
        let data = node.setup_direct(&mut context).expect("point direct data");
        // 0^2 = 0 -> max(0, 0.01) -> 1/0.01 = 100
        assert!((data.light_color.r - 100.0).abs() < 1e-4);
    }

    // ── acceptance: lighting_spot ────────────────────────────────────────────

    #[test]
    fn lighting_spot() {
        let node = SpotLightNode::new(spot(
            1,
            Color::WHITE,
            1.0,
            Vector3::new(0.0, 0.0, 5.0),
            0.0,
            PI / 3.0,
            0.0,
            2.0,
        ));
        let mut context = LightingContext::new();

        let data = node.setup_direct(&mut context).expect("spot direct data");
        assert!((data.light_direction - Vector3::UNIT_Z).length() < 1e-6);
        // on-axis: spot attenuation = 1, distance attenuation = 1/25
        assert!((data.light_color.r - 0.04).abs() < 1e-6);
    }

    #[test]
    fn lighting_spot_off_axis_is_dark() {
        let node = SpotLightNode::new(spot(
            1,
            Color::WHITE,
            1.0,
            Vector3::new(0.0, 0.0, 5.0),
            0.0,
            PI / 3.0,
            0.0,
            2.0,
        ));
        let mut context = LightingContext::new();
        context.position_view = Vector3::new(10.0, 0.0, 0.0);

        let data = node.setup_direct(&mut context).expect("spot direct data");
        // angle cosine ~0.447 < coneCos 0.5 -> zero
        assert_eq!(data.light_color, Color::BLACK);
    }

    #[test]
    fn lighting_spot_penumbra_softens_the_cone() {
        let node = SpotLightNode::new(spot(
            1,
            Color::WHITE,
            1.0,
            Vector3::new(0.0, 0.0, 5.0),
            0.0,
            PI / 3.0,
            0.5,
            2.0,
        ));
        // coneCos = cos(PI/3) = 0.5, penumbraCos = cos(PI/6) ~ 0.866
        assert!((node.cone_cos - 0.5).abs() < 1e-6);
        assert!((node.penumbra_cos - (PI / 6.0).cos()).abs() < 1e-6);

        let mut context = LightingContext::new();
        context.position_view = Vector3::new(2.5, 0.0, 0.0);
        let data = node.setup_direct(&mut context).expect("spot direct data");
        // angle cosine = 5 / sqrt(2.5^2 + 5^2) ~ 0.894 > penumbraCos -> full
        assert!(data.light_color.r > 0.0);
    }

    // ── acceptance: lighting_hemisphere ──────────────────────────────────────

    #[test]
    fn lighting_hemisphere() {
        let light = Light::new(LightKind::Hemisphere {
            ground_color: Color::BLACK,
        })
        .with_id(1)
        .with_color(Color::WHITE)
        .with_intensity(1.0)
        .with_matrix_world(Matrix4::make_translation(0.0, 1.0, 0.0));
        let node = HemisphereLightNode::new(light);

        let up = context_with(Vector3::UNIT_Y, Vector3::UNIT_Y);
        let mut context = up.clone();
        node.setup(&mut context, &LambertLightingModel);
        assert_color_approx(context.irradiance, Color::WHITE, 1e-6);

        let down = context_with(Vector3::NEG_UNIT_Y, Vector3::NEG_UNIT_Y);
        let mut context = down;
        node.setup(&mut context, &LambertLightingModel);
        assert_color_approx(context.irradiance, Color::BLACK, 1e-6);

        let side = context_with(Vector3::UNIT_X, Vector3::UNIT_X);
        let mut context = side;
        node.setup(&mut context, &LambertLightingModel);
        assert_color_approx(context.irradiance, Color::new_rgb(0.5, 0.5, 0.5), 1e-6);
    }

    #[test]
    fn lighting_hemisphere_ground_color_scaled_by_intensity() {
        let light = Light::new(LightKind::Hemisphere {
            ground_color: Color::new_rgb(0.0, 0.0, 1.0),
        })
        .with_id(1)
        .with_color(Color::WHITE)
        .with_intensity(2.0)
        .with_matrix_world(Matrix4::make_translation(0.0, 1.0, 0.0));
        let node = HemisphereLightNode::new(light);
        assert_eq!(node.ground_color, Color::new_rgb(0.0, 0.0, 2.0));
    }

    #[test]
    fn lighting_hemisphere_radiance_at_roughness_one_is_cosine_irradiance() {
        let light = Light::new(LightKind::Hemisphere {
            ground_color: Color::BLACK,
        })
        .with_id(1)
        .with_color(Color::WHITE)
        .with_matrix_world(Matrix4::make_translation(0.0, 1.0, 0.0));
        let node = HemisphereLightNode::new(light);

        // roughness = 1 -> weight = saturate(dotRL / 2 + 0.5)
        let up = Vector3::UNIT_Y;
        let radiance = node.radiance_at(up, 1.0, 0.0);
        assert_color_approx(radiance, Color::new_rgb(1.0 / PI, 1.0 / PI, 1.0 / PI), 1e-6);

        let down = Vector3::NEG_UNIT_Y;
        let radiance = node.radiance_at(down, 1.0, 0.0);
        assert_color_approx(radiance, Color::BLACK, 1e-6);
    }

    // ── acceptance: lighting_rect_area ───────────────────────────────────────

    #[test]
    fn lighting_rect_area() {
        let node = RectAreaLightNode::new(rect_area(1, Color::WHITE, 1.0, 2.0, 2.0));
        assert_eq!(node.half_width, Vector3::new(1.0, 0.0, 0.0));
        assert_eq!(node.half_height, Vector3::new(0.0, 1.0, 0.0));

        let mut context = context_with(Vector3::UNIT_Z, Vector3::UNIT_Z);
        context.position_view = Vector3::new(0.0, 0.0, -2.0);
        // V must not be parallel to N (the LTC basis T1 degenerates otherwise)
        context.view_direction = Vector3::UNIT_X;

        let data = node
            .setup_direct_rect_area(&mut context)
            .expect("rect area direct data");
        assert_eq!(data.light_position, Vector3::ZERO);
        assert_eq!(data.half_width, Vector3::new(1.0, 0.0, 0.0));
        assert_eq!(data.half_height, Vector3::new(0.0, 1.0, 0.0));

        node.setup(&mut context, &LambertLightingModel);
        // A 2x2 rect at distance 2 facing the point: form factor ~ 4 / (PI * 4)
        assert!(context.direct_diffuse.r > 0.0);
        assert!(context.direct_diffuse.r < 1.0);
        // specular uses the identity LTC sample (constant Fresnel = F0)
        assert!(context.direct_specular.r > 0.0);
    }

    #[test]
    fn lighting_rect_area_rotates_with_the_light() {
        let rotation = Matrix4::make_rotation_y(PI / 2.0);
        let light = rect_area(1, Color::WHITE, 1.0, 2.0, 2.0).with_matrix_world(rotation);
        let node = RectAreaLightNode::new(light);
        // local +x maps to world -z under a +90 degree Y rotation
        assert!((node.half_width - Vector3::new(0.0, 0.0, -1.0)).length() < 1e-6);
        assert!((node.half_height - Vector3::UNIT_Y).length() < 1e-6);
    }

    #[test]
    fn lighting_rect_area_backside_is_zero() {
        // Shading point behind the emitting plane -> LTC form factor is zero.
        let corners = rect_area_corners(
            &Vector3::new(0.0, 0.0, 1.0),
            &Vector3::new(1.0, 0.0, 0.0),
            &Vector3::new(0.0, 1.0, 0.0),
        );
        let behind = Vector3::new(0.0, 0.0, 2.0);
        let result = ltc_evaluate(
            Vector3::UNIT_Z,
            Vector3::UNIT_Z,
            behind,
            Matrix3::IDENTITY,
            corners,
        );
        assert_eq!(result, Vector3::ZERO);
    }

    // ── acceptance: lighting_light_probe ─────────────────────────────────────

    #[test]
    fn lighting_light_probe() {
        let mut sh = SphericalHarmonics3::new();
        sh.coefficients[0] = Vector3::new(1.0, 2.0, 3.0);
        let node = LightProbeNode::new(probe(1, sh, 2.0));

        let mut context = context_with(Vector3::UNIT_Z, Vector3::UNIT_Z);
        node.setup(&mut context, &LambertLightingModel);

        // band 0 only: irradiance = c0 * 0.886227 * intensity
        let expected = Color::new_rgb(0.886227 * 2.0, 0.886227 * 4.0, 0.886227 * 6.0);
        assert_color_approx(context.irradiance, expected, 1e-5);
    }

    #[test]
    fn lighting_light_probe_band_one() {
        let mut sh = SphericalHarmonics3::new();
        sh.coefficients[1] = Vector3::new(1.0, 0.0, 0.0); // Y basis
        let node = LightProbeNode::new(probe(1, sh, 1.0));

        let mut context = context_with(Vector3::UNIT_Y, Vector3::UNIT_Y);
        node.setup(&mut context, &LambertLightingModel);
        // band 1: c1 * 2 * 0.511664 * y = 1.023328
        assert!((context.irradiance.r - 1.023328).abs() < 1e-5);
    }

    // ── acceptance: lights_node_iterate ──────────────────────────────────────

    #[test]
    fn lights_node_iterate() {
        let mut lights_node = lights(vec![
            ambient(2, Color::new_rgb(0.0, 0.0, 1.0), 2.0),
            directional(3, Color::WHITE, 1.0, Vector3::new(0.0, 10.0, 0.0)),
            ambient(1, Color::new_rgb(1.0, 0.0, 0.0), 1.0),
        ]);

        assert!(lights_node.has_lights());
        assert_eq!(lights_node.get_lights().len(), 3);
        assert_eq!(lights_node.get_builtin_lights().len(), 3);
        assert!(lights_node.global);

        let mut context = context_with(Vector3::UNIT_Y, Vector3::UNIT_Y);
        let outgoing = lights_node.setup(&mut context, &LambertLightingModel);

        // irradiance = red + 2*blue (directional lights do not add irradiance)
        assert_color_approx(context.irradiance, Color::new_rgb(1.0, 0.0, 2.0), 1e-6);
        // nodes are sorted by id
        assert_eq!(lights_node.light_nodes[0].light_id(), 1);
        assert_eq!(lights_node.light_nodes[1].light_id(), 2);
        assert_eq!(lights_node.light_nodes[2].light_id(), 3);
        // outgoing = totalDiffuse + totalSpecular
        assert_eq!(outgoing, lights_node.outgoing_light);
        assert!(outgoing.r > 0.0);
    }

    #[test]
    fn lights_node_iterate_empty() {
        let mut lights_node = LightsNode::new();
        assert!(!lights_node.has_lights());
        let mut context = LightingContext::new();
        let outgoing = lights_node.setup(&mut context, &LambertLightingModel);
        assert_eq!(outgoing, Color::BLACK);
        assert_eq!(lights_node.get_hash(), "lights-");
    }

    #[test]
    fn lights_node_iterate_reuses_nodes_by_id() {
        let mut lights_node = lights(vec![ambient(1, Color::WHITE, 1.0)]);
        lights_node.setup_lights_node();
        let first_hash = lights_node.light_nodes[0].get_hash();
        let first_ptr = std::ptr::from_ref::<dyn LightNode>(lights_node.light_nodes[0].as_ref());

        // Rebuild with the same id: the node must be reused (pointer identity).
        let _ = lights_node.update_lights(&[ambient(1, Color::new_rgb(0.5, 0.5, 0.5), 1.0)]);
        let second_ptr = std::ptr::from_ref::<dyn LightNode>(lights_node.light_nodes[0].as_ref());
        assert_eq!(first_ptr, second_ptr);
        assert_eq!(lights_node.light_nodes[0].get_hash(), first_hash);
        // ...and the uniform snapshot must be refreshed.
        let color = lights_node.light_nodes[0]
            .as_any()
            .downcast_ref::<AmbientLightNode>()
            .expect("ambient node")
            .analytic
            .color;
        assert_color_approx(color, Color::new_rgb(0.5, 0.5, 0.5), 1e-6);
    }

    #[test]
    fn lights_node_iterate_material_lightings() {
        struct TestLightNode;
        impl LightNode for TestLightNode {
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }

            fn light_id(&self) -> u32 {
                100
            }
            fn get_hash(&self) -> String {
                "test".to_string()
            }
            fn update(&mut self, _light: &Light) {}
            fn setup(&self, context: &mut LightingContext, _model: &dyn LightModel) {
                context.add_irradiance(Color::new_rgb(0.0, 1.0, 0.0));
            }
        }

        let mut lights_node = lights(vec![ambient(1, Color::new_rgb(1.0, 0.0, 0.0), 1.0)]);
        lights_node.add_material_lighting(Box::new(TestLightNode));
        let mut context = LightingContext::new();
        lights_node.setup(&mut context, &LambertLightingModel);
        assert_color_approx(context.irradiance, Color::new_rgb(1.0, 1.0, 0.0), 1e-6);
    }

    #[test]
    fn lights_node_light_probe_irradiance_is_added_once() {
        let mut lights_node = lights(vec![ambient(1, Color::new_rgb(1.0, 0.0, 0.0), 1.0)]);
        let mut context = LightingContext::new();
        context.light_probe_irradiance = Some(Color::new_rgb(0.0, 0.0, 1.0));
        lights_node.setup(&mut context, &LambertLightingModel);
        assert_color_approx(context.irradiance, Color::new_rgb(1.0, 0.0, 1.0), 1e-6);
    }

    // ── acceptance: lighting_attenuation ─────────────────────────────────────

    #[test]
    fn lighting_attenuation() {
        // inverse-square law
        assert!((get_distance_attenuation(1.0, 0.0, 2.0) - 1.0).abs() < 1e-6);
        assert!((get_distance_attenuation(2.0, 0.0, 2.0) - 0.25).abs() < 1e-6);
        assert!((get_distance_attenuation(4.0, 0.0, 2.0) - 0.0625).abs() < 1e-6);
        // zero distance is clamped by max(d^decay, 0.01)
        assert!((get_distance_attenuation(0.0, 0.0, 2.0) - 100.0).abs() < 1e-4);
        // decay = 0 -> no falloff
        assert!((get_distance_attenuation(5.0, 0.0, 0.0) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn lighting_attenuation_cutoff_window() {
        // inside the cutoff: (1 - (d/cutoff)^4)^2
        let a = get_distance_attenuation(1.0, 2.0, 2.0);
        let expected = 1.0 * (1.0 - 0.5f32.powi(4)).powi(2);
        assert!((a - expected).abs() < 1e-6);
        // at the cutoff: zero
        assert!((get_distance_attenuation(2.0, 2.0, 2.0)).abs() < 1e-6);
        // beyond the cutoff: clamped window -> zero
        assert!((get_distance_attenuation(3.0, 2.0, 2.0)).abs() < 1e-6);
        // cutoff = 0 disables the window entirely
        assert!((get_distance_attenuation(3.0, 0.0, 2.0) - (1.0 / 9.0)).abs() < 1e-6);
    }

    #[test]
    fn lighting_attenuation_nan_propagates() {
        // JS Math.pow(NaN, x) = NaN, Math.max(NaN, 0.01) = NaN
        assert!(get_distance_attenuation(f32::NAN, 0.0, 2.0).is_nan());
    }

    // ── acceptance: lighting_brdf_lambert ────────────────────────────────────

    #[test]
    fn lighting_brdf_lambert() {
        let brdf = brdf_lambert(Color::WHITE);
        assert!((brdf.r - RECIPROCAL_PI).abs() < 1e-7);
        assert!((brdf.g - RECIPROCAL_PI).abs() < 1e-7);
        assert!((brdf.b - RECIPROCAL_PI).abs() < 1e-7);

        let brdf = brdf_lambert(Color::new_rgb(0.5, 0.25, 0.0));
        assert!((brdf.r - 0.5 * RECIPROCAL_PI).abs() < 1e-7);
        assert!((brdf.g - 0.25 * RECIPROCAL_PI).abs() < 1e-7);
        assert_eq!(brdf.b, 0.0);

        // energy: a white surface under a white light of irradiance PI
        // reflects PI * (1/PI) = 1
        let reflected = color_mul(Color::WHITE, brdf_lambert(Color::WHITE));
        let _ = reflected; // sanity: brdf is a pure per-channel scale
    }

    // ── LTC tests ────────────────────────────────────────────────────────────

    #[test]
    fn ltc_uv_parity() {
        let uv = ltc_uv(Vector3::UNIT_Z, Vector3::UNIT_Z, 0.5);
        // dotNV = 1 -> uv = (0.5, 0) * 63/64 + 0.5/64
        assert!((uv.x - 0.5).abs() < 1e-6);
        assert!((uv.y - 0.5 / 64.0).abs() < 1e-6);

        let uv = ltc_uv(Vector3::UNIT_Z, Vector3::NEG_UNIT_Z, 0.0);
        // dotNV = -1 -> saturate -> 0 -> uv = (0, 1) * 63/64 + 0.5/64
        assert!((uv.x - 0.5 / 64.0).abs() < 1e-6);
        assert!((uv.y - (LTC_LUT_SCALE + LTC_LUT_BIAS)).abs() < 1e-6);
    }

    #[test]
    fn ltc_clipped_sphere_form_factor_parity() {
        assert!((ltc_clipped_sphere_form_factor(Vector3::new(0.0, 0.0, 1.0)) - 1.0).abs() < 1e-6);
        assert!((ltc_clipped_sphere_form_factor(Vector3::ZERO)).abs() < 1e-6);
        // negative z is clamped to zero
        assert!((ltc_clipped_sphere_form_factor(Vector3::new(0.0, 0.0, -1.0))).abs() < 1e-6);
    }

    #[test]
    fn ltc_edge_vector_form_factor_parity() {
        // orthogonal unit vectors: x = 0 -> theta_sintheta = 0.5 - 0.25 = 0.25
        let f = ltc_edge_vector_form_factor(Vector3::UNIT_X, Vector3::UNIT_Y);
        assert!((f.x).abs() < 1e-6);
        assert!((f.y).abs() < 1e-6);
        assert!((f.z - 0.25).abs() < 1e-6);

        // parallel vectors: cross is zero
        let f = ltc_edge_vector_form_factor(Vector3::UNIT_X, Vector3::UNIT_X);
        assert_eq!(f, Vector3::ZERO);
    }

    #[test]
    fn ltc_evaluate_matches_numerical_integration() {
        // 2x2 rect in the z = 1 plane, viewed from the origin.
        let corners = rect_area_corners(
            &Vector3::new(0.0, 0.0, 1.0),
            &Vector3::new(1.0, 0.0, 0.0),
            &Vector3::new(0.0, 1.0, 0.0),
        );
        let p = Vector3::ZERO;
        let n = Vector3::UNIT_Z;
        let v = Vector3::new(1.0, 0.0, 0.0); // not parallel to n

        let actual = ltc_evaluate(n, v, p, Matrix3::IDENTITY, corners);

        // Independent check: numerically integrate the cosine-weighted form
        // factor (1/PI) * integral cos(theta_p) cos(theta_light) / d^2 dA.
        let samples = 64usize;
        let e1 = corners[1].sub(&corners[0]);
        let e2 = corners[3].sub(&corners[0]);
        let area = e1.cross(&e2).length();
        let da = area / ((samples * samples) as f32);
        let light_normal = e1.cross(&e2).normalize();

        let mut sum = 0.0f32;
        for i in 0..samples {
            for j in 0..samples {
                let u = (i as f32 + 0.5) / (samples as f32);
                let w = (j as f32 + 0.5) / (samples as f32);
                let point = corners[0]
                    .add(&e1.multiply_scalar(u))
                    .add(&e2.multiply_scalar(w));
                let dir = point.sub(&p);
                let dist = dir.length();
                let cos_p = n.dot(&dir) / dist;
                let cos_light = light_normal.dot(&dir.negate()) / dist;
                if cos_p > 0.0 && cos_light > 0.0 {
                    sum += cos_p * cos_light * da / (PI * dist * dist);
                }
            }
        }

        assert!(
            (actual.x - sum).abs() < 5e-3,
            "ltc_evaluate {actual:?} vs numerical integration {sum}"
        );
        assert!((actual.y - sum).abs() < 5e-3);
        assert!((actual.z - sum).abs() < 5e-3);
    }

    #[test]
    fn ltc_evaluate_inverse_square_scaling() {
        let near = rect_area_corners(
            &Vector3::new(0.0, 0.0, 1.0),
            &Vector3::new(0.1, 0.0, 0.0),
            &Vector3::new(0.0, 0.1, 0.0),
        );
        let far = rect_area_corners(
            &Vector3::new(0.0, 0.0, 2.0),
            &Vector3::new(0.1, 0.0, 0.0),
            &Vector3::new(0.0, 0.1, 0.0),
        );
        let p = Vector3::ZERO;
        let n = Vector3::UNIT_Z;
        let v = Vector3::new(1.0, 0.0, 0.0);
        let f_near = ltc_evaluate(n, v, p, Matrix3::IDENTITY, near).z;
        let f_far = ltc_evaluate(n, v, p, Matrix3::IDENTITY, far).z;
        assert!(f_near > 0.0 && f_far > 0.0);
        // small-rect approximation: F ~ A / (PI d^2) -> 4x when halving d
        let ratio = f_near / f_far;
        assert!(
            (ratio - 4.0).abs() < 0.15,
            "inverse-square ratio {ratio} (near {f_near}, far {f_far})"
        );
    }

    #[test]
    fn ltc_evaluate_volume_parity() {
        let corners = rect_area_corners(
            &Vector3::new(0.0, 0.0, 1.0),
            &Vector3::new(1.0, 0.0, 0.0),
            &Vector3::new(0.0, 1.0, 0.0),
        );
        let p = Vector3::ZERO;
        let volume = ltc_evaluate_volume(p, corners);
        assert!(volume.z > 0.0);
        // behind the plane -> zero
        let behind = ltc_evaluate_volume(Vector3::new(0.0, 0.0, 2.0), corners);
        assert_eq!(behind, Vector3::ZERO);
    }

    #[test]
    fn ltc_matrices_from_t1_identity() {
        let matrices = LtcMatrices::from_t1(&Vector4::new(1.0, 0.0, 0.0, 1.0));
        assert_eq!(matrices.m_inv, Matrix3::IDENTITY);

        // t1 = (a, b, c, d) -> mat3( vec3(a, 0, b), vec3(0, 1, 0), vec3(c, 0, d) )
        let matrices = LtcMatrices::from_t1(&Vector4::new(2.0, 3.0, 4.0, 5.0));
        let mut expected = Matrix3::new();
        expected.set(2.0, 0.0, 4.0, 0.0, 1.0, 0.0, 3.0, 0.0, 5.0);
        assert_eq!(matrices.m_inv, expected);
    }

    #[test]
    fn ltc_sample_fresnel() {
        let sample = LtcSample::identity();
        let f0 = Color::new_rgb(0.04, 0.04, 0.04);
        let f90 = Color::WHITE;
        // identity t2 = (1, 0, 0, 0) -> fresnel = f0
        assert_color_approx(sample.fresnel(f0, f90), f0, 1e-6);

        // t2 = (0, 1, 0, 0) -> fresnel = (f90 - f0) * 1
        let sample = LtcSample::from_t1_t2(
            Vector4::new(1.0, 0.0, 0.0, 1.0),
            Vector4::new(0.0, 1.0, 0.0, 0.0),
        );
        assert_color_approx(sample.fresnel(f0, f90), color_sub(f90, f0), 1e-6);

        // t2 = (0.5, 0.5, 0, 0) -> fresnel = 0.5 * f0 + 0.5 * (f90 - f0) = 0.5 * f90
        let sample = LtcSample::from_t1_t2(
            Vector4::new(1.0, 0.0, 0.0, 1.0),
            Vector4::new(0.5, 0.5, 0.0, 0.0),
        );
        assert_color_approx(sample.fresnel(f0, f90), color_mul_scalar(f90, 0.5), 1e-6);

        // t2 = (1, 1, 0, 0) -> fresnel = f0 + (f90 - f0) = f90
        let sample = LtcSample::from_t1_t2(
            Vector4::new(1.0, 0.0, 0.0, 1.0),
            Vector4::new(1.0, 1.0, 0.0, 0.0),
        );
        assert_color_approx(sample.fresnel(f0, f90), f90, 1e-6);
    }

    #[test]
    fn rect_area_corners_winding() {
        let corners = rect_area_corners(
            &Vector3::new(0.0, 0.0, 1.0),
            &Vector3::new(1.0, 0.0, 0.0),
            &Vector3::new(0.0, 1.0, 0.0),
        );
        assert_eq!(corners[0], Vector3::new(1.0, -1.0, 1.0));
        assert_eq!(corners[1], Vector3::new(-1.0, -1.0, 1.0));
        assert_eq!(corners[2], Vector3::new(-1.0, 1.0, 1.0));
        assert_eq!(corners[3], Vector3::new(1.0, 1.0, 1.0));
        // counter-clockwise winding -> light normal faces -z (the emitting side)
        let normal = corners[1]
            .sub(&corners[0])
            .cross(&corners[3].sub(&corners[0]));
        assert!(normal.z < 0.0);
    }

    // ── hemisphere / spot attenuation helpers ────────────────────────────────

    #[test]
    fn hemisphere_diffuse_weight_edges() {
        assert!((HemisphereLightNode::diffuse_weight(1.0) - 1.0).abs() < 1e-6);
        assert!((HemisphereLightNode::diffuse_weight(-1.0)).abs() < 1e-6);
        assert!((HemisphereLightNode::diffuse_weight(0.0) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn spot_attenuation_edges() {
        // penumbra = 0 -> hard cone
        assert_eq!(spot_attenuation(0.4, 0.5, 0.5), 0.0);
        assert_eq!(spot_attenuation(0.6, 0.5, 0.5), 1.0);
        // penumbra > 0 -> smooth transition
        let mid = spot_attenuation(0.683, 0.5, 0.866);
        assert!((mid - 0.5).abs() < 0.01);
        assert_eq!(spot_attenuation(0.5, 0.5, 0.866), 0.0);
        assert_eq!(spot_attenuation(0.866, 0.5, 0.866), 1.0);
    }

    #[test]
    fn smoothstep_edges() {
        assert_eq!(smoothstep(0.0, 1.0, 0.0), 0.0);
        assert_eq!(smoothstep(0.0, 1.0, 1.0), 1.0);
        assert_eq!(smoothstep(0.0, 1.0, 0.5), 0.5);
        assert_eq!(smoothstep(0.0, 1.0, -1.0), 0.0);
        assert_eq!(smoothstep(0.0, 1.0, 2.0), 1.0);
    }

    // ── LightsNode cache key / hash ──────────────────────────────────────────

    #[test]
    fn lights_node_cache_key_stability() {
        let a = lights(vec![ambient(1, Color::WHITE, 1.0)]);
        let b = lights(vec![ambient(1, Color::WHITE, 1.0)]);
        assert_eq!(a.custom_cache_key(), b.custom_cache_key());

        let c = lights(vec![ambient(2, Color::WHITE, 1.0)]);
        assert_ne!(a.custom_cache_key(), c.custom_cache_key());

        let d = lights(vec![ambient(1, Color::WHITE, 1.0).with_cast_shadow(true)]);
        assert_ne!(a.custom_cache_key(), d.custom_cache_key());
    }

    #[test]
    fn lights_node_cache_key_is_cyrb53() {
        // cyrb53 of the array [1, 0] (id = 1, castShadow = false)
        let key = lights(vec![ambient(1, Color::WHITE, 1.0)]).custom_cache_key();
        let mut h1: u32 = 0xdeadbeef;
        let mut h2: u32 = 0x41c6ce57;
        for val in [1u32, 0u32] {
            h1 = (h1 ^ val).wrapping_mul(2654435761);
            h2 = (h2 ^ val).wrapping_mul(1597334677);
        }
        h1 = (h1 ^ (h1 >> 16)).wrapping_mul(2246822507);
        h1 ^= (h2 ^ (h2 >> 13)).wrapping_mul(3266489909);
        h2 = (h2 ^ (h2 >> 16)).wrapping_mul(2246822507);
        h2 ^= (h1 ^ (h1 >> 13)).wrapping_mul(3266489909);
        let expected = 4294967296u64 * u64::from(h2 & 2097151) + u64::from(h1);
        assert_eq!(key, expected);
    }

    #[test]
    fn lights_node_debug_format() {
        let mut lights_node = lights(vec![ambient(1, Color::WHITE, 1.0)]);
        lights_node.setup_lights_node();
        let debug = format!("{lights_node:?}");
        assert!(debug.contains("LightsNode"));
        assert!(debug.contains("light_nodes: 1"));
        assert!(debug.contains("global: true"));
    }

    #[test]
    fn lights_node_get_hash_format() {
        let mut lights_node = lights(vec![
            ambient(2, Color::WHITE, 1.0),
            ambient(1, Color::WHITE, 1.0),
        ]);
        lights_node.setup_lights_node();
        assert_eq!(lights_node.get_hash(), "lights-light-1,light-2");
    }

    // ── LightingContext ──────────────────────────────────────────────────────

    #[test]
    fn lighting_context_outgoing_light() {
        let mut context = LightingContext::new();
        context.direct_diffuse = Color::new_rgb(1.0, 0.0, 0.0);
        context.indirect_diffuse = Color::new_rgb(0.0, 1.0, 0.0);
        context.direct_specular = Color::new_rgb(0.0, 0.0, 1.0);

        assert_color_approx(context.total_diffuse(), Color::new_rgb(1.0, 1.0, 0.0), 1e-6);
        assert_color_approx(
            context.total_specular(),
            Color::new_rgb(0.0, 0.0, 1.0),
            1e-6,
        );
        assert_color_approx(
            context.outgoing_light(),
            Color::new_rgb(1.0, 1.0, 1.0),
            1e-6,
        );
    }

    #[test]
    fn lighting_context_backdrop_mix() {
        let mut context = LightingContext::new();
        context.direct_diffuse = Color::new_rgb(1.0, 1.0, 0.0);
        context.backdrop = Some(Color::BLACK);
        context.backdrop_alpha = Some(0.5);
        assert_color_approx(context.total_diffuse(), Color::new_rgb(0.5, 0.5, 0.0), 1e-6);

        context.backdrop_alpha = None;
        assert_eq!(context.total_diffuse(), Color::BLACK);
    }

    #[test]
    fn lighting_context_indirect_radiance() {
        let mut context = LightingContext::new();
        context.normal_view = Vector3::UNIT_Z;
        context.view_direction = Vector3::UNIT_Z;
        context.roughness = 1.0;
        context.camera_world_matrix = Matrix4::identity();

        // constant radiance: the direction is irrelevant
        context.indirect_radiance(|_, _| Color::new_rgb(1.0, 2.0, 3.0));
        assert_color_approx(context.radiance, Color::new_rgb(1.0, 2.0, 3.0), 1e-6);

        // roughness = 1 mixes the reflection direction fully toward the normal
        context.indirect_radiance(|direction, roughness| {
            assert_eq!(roughness, 1.0);
            assert!((direction - Vector3::UNIT_Z).length() < 1e-5);
            Color::BLACK
        });
    }

    #[test]
    fn lighting_context_defaults() {
        let context = LightingContext::new();
        assert_eq!(context.ambient_occlusion, 1.0);
        assert_eq!(context.diffuse_contribution, Color::WHITE);
        assert_eq!(context.specular_color, Color::new_rgb(0.04, 0.04, 0.04));
        assert_eq!(context.specular_f90, Color::WHITE);
        assert_eq!(context.irradiance, Color::BLACK);
        assert_eq!(context.camera_view_matrix, Matrix4::identity());
        assert!(context.light_probe_irradiance.is_none());
        assert!(context.backdrop.is_none());
    }

    // ── Light descriptor ─────────────────────────────────────────────────────

    #[test]
    fn light_defaults() {
        let light = Light::default();
        assert_eq!(light.id, 0);
        assert_eq!(light.kind, LightKind::Ambient);
        assert_eq!(light.color, Color::WHITE);
        assert_eq!(light.intensity, 1.0);
        assert!(!light.cast_shadow);
        assert!(light.visible);
        assert_eq!(light.matrix_world, Matrix4::identity());
        assert_eq!(light.target_position, Vector3::ZERO);
        assert_eq!(light.world_position(), Vector3::ZERO);
        assert_eq!(light.effective_color(), Color::WHITE);
    }

    #[test]
    fn light_effective_color_scales_intensity() {
        let light = ambient(1, Color::new_rgb(1.0, 0.5, 0.25), 2.0);
        assert_eq!(light.effective_color(), Color::new_rgb(2.0, 1.0, 0.5));
    }

    #[test]
    fn light_kind_defaults() {
        assert_eq!(LightKind::default(), LightKind::Ambient);
        assert_eq!(
            LightKind::Point {
                distance: 0.0,
                decay: 2.0
            },
            LightKind::Point {
                distance: 0.0,
                decay: 2.0
            }
        );
        assert!(matches!(
            LightKind::Spot {
                distance: 0.0,
                angle: PI / 3.0,
                penumbra: 0.0,
                decay: 2.0
            },
            LightKind::Spot { .. }
        ));
    }

    #[test]
    fn light_from_world_maps_the_arena_payload() {
        let light = Light::from_world(
            5,
            LightKind::Directional,
            Color::WHITE,
            1.0,
            false,
            true,
            Matrix4::make_translation(1.0, 2.0, 3.0),
            Vector3::ZERO,
        );
        assert_eq!(light.id, 5);
        assert_eq!(light.world_position(), Vector3::new(1.0, 2.0, 3.0));
    }

    #[test]
    fn light_is_copy() {
        let light = ambient(1, Color::WHITE, 1.0);
        let copy = light;
        assert_eq!(light, copy);
        // Copy means the original is still usable
        assert_eq!(light.id, 1);
    }

    // ── AnalyticLightNode ────────────────────────────────────────────────────

    #[test]
    fn analytic_light_node_shadow_factor() {
        let mut node = PointLightNode::new(point(
            1,
            Color::WHITE,
            1.0,
            Vector3::new(0.0, 0.0, 5.0),
            0.0,
            2.0,
        ));
        let mut context = LightingContext::new();
        let unshadowed = node.setup_direct(&mut context).expect("data").light_color;

        node.analytic.shadow_factor = 0.5;
        let shadowed = node.setup_direct(&mut context).expect("data").light_color;
        assert!((shadowed.r - unshadowed.r * 0.5).abs() < 1e-6);

        node.analytic.dispose_shadow();
        assert_eq!(node.analytic.shadow_factor, 1.0);
        assert!(node.analytic.shadow_color.is_none());
        assert!(node.analytic.base_color.is_none());
    }

    #[test]
    fn analytic_light_node_light_vector() {
        let node = PointLightNode::new(point(
            1,
            Color::WHITE,
            1.0,
            Vector3::new(0.0, 0.0, 5.0),
            0.0,
            2.0,
        ));
        let context = LightingContext::new();
        let vector = node.analytic.light_vector(&context);
        assert!((vector - Vector3::new(0.0, 0.0, 5.0)).length() < 1e-6);
    }

    #[test]
    fn analytic_light_node_get_hash() {
        let node = AmbientLightNode::new(ambient(7, Color::WHITE, 1.0));
        assert_eq!(node.get_hash(), "light-7");
        assert_eq!(node.light_id(), 7);
        assert!(node.is_analytic_light_node());
    }

    // ── light_node_for factory ───────────────────────────────────────────────

    #[test]
    fn light_node_for_matches_kind() {
        let ambient_node = light_node_for(&ambient(1, Color::WHITE, 1.0));
        assert!(ambient_node.as_any().is::<AmbientLightNode>());
        assert_eq!(ambient_node.light_id(), 1);

        let hemisphere = Light::new(LightKind::Hemisphere {
            ground_color: Color::BLACK,
        });
        assert!(
            light_node_for(&hemisphere)
                .as_any()
                .is::<HemisphereLightNode>()
        );

        let point = point(1, Color::WHITE, 1.0, Vector3::ZERO, 0.0, 2.0);
        assert!(light_node_for(&point).as_any().is::<PointLightNode>());

        let spot = spot(1, Color::WHITE, 1.0, Vector3::ZERO, 0.0, PI / 3.0, 0.0, 2.0);
        assert!(light_node_for(&spot).as_any().is::<SpotLightNode>());

        let rect = rect_area(1, Color::WHITE, 1.0, 1.0, 1.0);
        assert!(light_node_for(&rect).as_any().is::<RectAreaLightNode>());

        let probe = probe(1, SphericalHarmonics3::new(), 1.0);
        assert!(light_node_for(&probe).as_any().is::<LightProbeNode>());

        let dir = directional(1, Color::WHITE, 1.0, Vector3::ZERO);
        assert!(light_node_for(&dir).as_any().is::<DirectionalLightNode>());
    }

    // ── LightModel ────────────────────────────────────────────────────────

    #[test]
    fn lighting_model_is_required() {
        let model = LambertLightingModel;
        let empty = LightsNode::new();
        assert!(!model.is_required(&empty));
        let with_lights = lights(vec![ambient(1, Color::WHITE, 1.0)]);
        assert!(model.is_required(&with_lights));
    }

    #[test]
    fn lambert_lighting_model_direct() {
        let model = LambertLightingModel;
        let mut context = context_with(Vector3::UNIT_Y, Vector3::UNIT_Y);
        let data = DirectLightData {
            light_direction: Vector3::UNIT_Y,
            light_color: Color::WHITE,
        };
        model.direct(data, &mut context);
        assert_color_approx(
            context.direct_diffuse,
            Color::new_rgb(RECIPROCAL_PI, RECIPROCAL_PI, RECIPROCAL_PI),
            1e-6,
        );
    }

    #[test]
    fn lambert_lighting_model_indirect_radiance_default() {
        let model = LambertLightingModel;
        let mut context = LightingContext::new();
        context.normal_view = Vector3::UNIT_Z;
        context.view_direction = Vector3::UNIT_Z;
        model.indirect_radiance(&|_, _| Color::new_rgb(1.0, 1.0, 1.0), &mut context);
        assert_color_approx(context.radiance, Color::WHITE, 1e-6);
    }

    #[test]
    fn lambert_lighting_model_indirect() {
        let model = LambertLightingModel;
        let mut context = LightingContext::new();
        context.irradiance = Color::new_rgb(1.0, 0.0, 0.0);
        context.radiance = Color::new_rgb(0.0, 1.0, 0.0);
        context.ambient_occlusion = 0.5;

        model.indirect(&mut context);

        // indirectDiffuse = irradiance * AO * BRDF_Lambert(white)
        assert_color_approx(
            context.indirect_diffuse,
            Color::new_rgb(0.5 * RECIPROCAL_PI, 0.0, 0.0),
            1e-6,
        );
        // indirectSpecular = radiance (uniform-environment approximation)
        assert_color_approx(
            context.indirect_specular,
            Color::new_rgb(0.0, 1.0, 0.0),
            1e-6,
        );
    }

    #[test]
    fn lambert_lighting_model_ambient_reaches_outgoing_light() {
        // End-to-end: an ambient light must contribute to the outgoing light
        // through the indirect term (doc-example regression test).
        let mut lights_node = lights(vec![
            Light::new(LightKind::Ambient).with_color(Color::new_hex(0x404040)),
        ]);
        let mut context = LightingContext::new();
        let outgoing = lights_node.setup(&mut context, &lambert_lighting_model());
        assert!(outgoing.r > 0.0);
        assert_eq!(outgoing, context.outgoing_light());
    }

    // ── direct_point_light ───────────────────────────────────────────────────

    #[test]
    fn direct_point_light_normalizes() {
        let (direction, color) =
            direct_point_light(Color::WHITE, Vector3::new(0.0, 0.0, 5.0), 0.0, 2.0);
        assert!((direction - Vector3::UNIT_Z).length() < 1e-6);
        assert!((color.r - 0.04).abs() < 1e-6);
    }

    #[test]
    fn direct_point_light_zero_vector_is_safe() {
        let (direction, color) = direct_point_light(Color::WHITE, Vector3::ZERO, 0.0, 2.0);
        assert_eq!(direction, Vector3::ZERO);
        assert!((color.r - 100.0).abs() < 1e-4);
    }

    // ── light_projection_uv ──────────────────────────────────────────────────

    #[test]
    fn light_projection_uv_divides_by_w() {
        let shadow_matrix = Matrix4::make_translation(0.0, 0.0, -5.0);
        let uv = light_projection_uv(&shadow_matrix, &Vector3::new(0.0, 0.0, 5.0));
        // translation only: w stays 1, z becomes 0
        assert!((uv.z).abs() < 1e-6);
    }

    // ── size / layout sanity ─────────────────────────────────────────────────

    #[test]
    fn light_kind_size_is_reasonable() {
        // SphericalHarmonics3 is 9 * vec3 = 108 bytes; the enum must stay
        // copyable and inline (no boxing) for the uniform-array mirror.
        assert!(size_of::<LightKind>() <= 128);
        assert!(size_of::<Light>() <= 256);
    }

    #[test]
    fn light_probe_sh_is_pod_108_bytes() {
        // CONTRACTS.md §14.1 GPU uploads: the SH coefficient array is uploaded
        // to the GPU as a uniform; bytemuck byte length must match size_of.
        let sh = SphericalHarmonics3::new();
        assert_eq!(
            bytemuck::bytes_of(&sh).len(),
            size_of::<SphericalHarmonics3>()
        );
        assert_eq!(size_of::<SphericalHarmonics3>(), 108);
        assert_eq!(bytemuck::bytes_of(&sh).len(), 108);
    }

    // ── end-to-end ───────────────────────────────────────────────────────────

    #[test]
    fn lights_node_all_seven_kinds() {
        // Exercises the factory, the id sort and every concrete node in one
        // evaluation. Expected irradiance: ambient + hemisphere + probe.
        let mut sh = SphericalHarmonics3::new();
        sh.coefficients[0] = Vector3::new(1.0, 1.0, 1.0);

        let mut lights_node = lights(vec![
            ambient(1, Color::new_rgb(1.0, 0.0, 0.0), 1.0),
            Light::new(LightKind::Hemisphere {
                ground_color: Color::BLACK,
            })
            .with_id(2)
            .with_color(Color::WHITE)
            .with_matrix_world(Matrix4::make_translation(0.0, 1.0, 0.0)),
            directional(3, Color::WHITE, 1.0, Vector3::new(0.0, 10.0, 0.0)),
            point(4, Color::WHITE, 1.0, Vector3::new(0.0, 0.0, 5.0), 0.0, 2.0),
            spot(
                5,
                Color::WHITE,
                1.0,
                Vector3::new(0.0, 0.0, 5.0),
                0.0,
                PI / 3.0,
                0.0,
                2.0,
            ),
            rect_area(6, Color::WHITE, 1.0, 2.0, 2.0),
            probe(7, sh, 1.0),
        ]);

        let mut context = context_with(Vector3::UNIT_Y, Vector3::UNIT_Y);
        context.position_view = Vector3::new(0.0, 0.0, -2.0);
        context.view_direction = Vector3::UNIT_X;
        let outgoing = lights_node.setup(&mut context, &LambertLightingModel);

        // 7 nodes built, sorted by id
        assert_eq!(lights_node.light_nodes.len(), 7);
        for (i, node) in lights_node.light_nodes.iter().enumerate() {
            assert_eq!(node.light_id(), (i as u32) + 1);
        }

        // irradiance = ambient(1,0,0) + hemisphere(sky white) + probe(0.886227)
        assert_color_approx(
            context.irradiance,
            Color::new_rgb(1.0 + 1.0 + 0.886227, 1.0 + 0.886227, 1.0 + 0.886227),
            1e-4,
        );
        // direct + indirect all contribute to the outgoing light
        assert!(outgoing.r > 0.0 && outgoing.g > 0.0 && outgoing.b > 0.0);
        assert_eq!(outgoing, lights_node.outgoing_light);
    }

    // ── acceptance: lighting_direct_validates ────────────────────────────────

    #[test]
    fn lighting_direct_validates() {
        // Directional — upstream DirectionalLightNode.setupDirect
        let node = DirectionalLightNode::new(directional(
            1,
            Color::WHITE,
            1.0,
            Vector3::new(0.0, 10.0, 0.0),
        ));
        let source = node.emit_wgsl();
        assert!(
            source.contains("fn direct_directional_light("),
            "{source}"
        );
        assert!(source.contains("fn light_target_direction("), "{source}");
        assert!(source.contains("fn get_distance_attenuation("), "{source}");
        assert!(source.contains("fn lambert_direct("), "{source}");
        assert!(source.contains("@fragment"), "{source}");
        let shader = node.validate().expect("directional WGSL must validate");
        assert!(shader.has_entry_point("main", naga::ShaderStage::Fragment));
        assert_eq!(shader.entry_point_count(), 1);

        // Point — upstream PointLightNode.directPointLight
        let node = PointLightNode::new(point(
            2,
            Color::new_rgb(1.0, 0.5, 0.25),
            2.0,
            Vector3::new(0.0, 0.0, 5.0),
            10.0,
            2.0,
        ));
        let source = node.emit_wgsl();
        assert!(source.contains("fn direct_point_light("), "{source}");
        assert!(
            source.contains("const CUTOFF_DISTANCE: f32 = 10.0;"),
            "{source}"
        );
        assert!(
            source.contains("const DECAY_EXPONENT: f32 = 2.0;"),
            "{source}"
        );
        let shader = node.validate().expect("point WGSL must validate");
        assert!(shader.has_entry_point("main", naga::ShaderStage::Fragment));

        // Spot — upstream SpotLightNode.setupDirect
        let node = SpotLightNode::new(spot(
            3,
            Color::WHITE,
            1.0,
            Vector3::new(0.0, 0.0, 5.0),
            0.0,
            PI / 3.0,
            0.5,
            2.0,
        ));
        let source = node.emit_wgsl();
        assert!(source.contains("fn direct_spot_light("), "{source}");
        assert!(source.contains("fn get_spot_attenuation("), "{source}");
        assert!(source.contains("const CONE_COS"), "{source}");
        assert!(source.contains("const PENUMBRA_COS"), "{source}");
        let shader = node.validate().expect("spot WGSL must validate");
        assert!(shader.has_entry_point("main", naga::ShaderStage::Fragment));
    }

    #[test]
    fn lighting_direct_wgsl_constants_match_cpu() {
        // The baked consts must equal the CPU snapshot values.
        let node = PointLightNode::new(point(
            1,
            Color::new_rgb(1.0, 0.5, 0.25),
            2.0,
            Vector3::new(1.0, 2.0, 3.0),
            10.0,
            2.0,
        ));
        let source = node.emit_wgsl();
        let expected_color = wgsl_color_expr(node.analytic.color);
        assert!(
            source.contains(&format!("const LIGHT_COLOR: vec3<f32> = {expected_color};")),
            "{source}"
        );
        assert!(
            source.contains("const LIGHT_POSITION: vec3<f32> = vec3<f32>(1.0, 2.0, 3.0);"),
            "{source}"
        );
        assert!(
            source.contains("const LIGHT_TARGET_POSITION: vec3<f32> = vec3<f32>(0.0, 0.0, 0.0);"),
            "{source}"
        );
        assert!(
            source.contains("const CUTOFF_DISTANCE: f32 = 10.0;"),
            "{source}"
        );
        assert!(
            source.contains("const DECAY_EXPONENT: f32 = 2.0;"),
            "{source}"
        );
    }

    #[test]
    fn lighting_direct_wgsl_shadow_factor() {
        // The shadow factor multiplies into the baked LIGHT_COLOR const
        // (upstream colorNode.mul(shadowNode)).
        let mut node = PointLightNode::new(point(
            1,
            Color::WHITE,
            1.0,
            Vector3::ZERO,
            0.0,
            2.0,
        ));
        node.analytic.shadow_factor = 0.5;
        let source = node.emit_wgsl();
        assert!(
            source.contains("const LIGHT_COLOR: vec3<f32> = vec3<f32>(0.5, 0.5, 0.5);"),
            "{source}"
        );
    }

    #[test]
    fn lighting_direct_wgsl_spot_cones() {
        let node = SpotLightNode::new(spot(
            1,
            Color::WHITE,
            1.0,
            Vector3::ZERO,
            0.0,
            PI / 3.0,
            0.5,
            2.0,
        ));
        let source = node.emit_wgsl();
        // The baked cone consts must equal the CPU snapshot values
        // (coneCos = cos(angle), penumbraCos = cos(angle * (1 - penumbra))).
        assert!(
            source.contains(&format!(
                "const CONE_COS: f32 = {};",
                wgsl_float(node.cone_cos)
            )),
            "{source}"
        );
        assert!(
            source.contains(&format!(
                "const PENUMBRA_COS: f32 = {};",
                wgsl_float(node.penumbra_cos)
            )),
            "{source}"
        );
        // Numerical sanity: coneCos = cos(PI/3) ~ 0.5, penumbraCos = cos(PI/6) ~ 0.866
        assert!((node.cone_cos - 0.5).abs() < 1e-6);
        assert!((node.penumbra_cos - 0.8660254).abs() < 1e-6);
    }

    #[test]
    fn lighting_direct_wgsl_deterministic() {
        let directional_node =
            DirectionalLightNode::new(directional(1, Color::WHITE, 1.0, Vector3::ZERO));
        assert_eq!(
            directional_node.emit_wgsl(),
            directional_node.emit_wgsl()
        );
        let point_node = PointLightNode::new(point(1, Color::WHITE, 1.0, Vector3::ZERO, 0.0, 2.0));
        assert_eq!(point_node.emit_wgsl(), point_node.emit_wgsl());
        let spot_node = SpotLightNode::new(spot(
            1,
            Color::WHITE,
            1.0,
            Vector3::ZERO,
            0.0,
            PI / 3.0,
            0.0,
            2.0,
        ));
        assert_eq!(spot_node.emit_wgsl(), spot_node.emit_wgsl());
    }

    #[test]
    fn lighting_direct_wgsl_reciprocal_pi_literal() {
        // The emitted brdf_lambert literal must be the exact f32 round-trip of
        // 1 / PI (RECIPROCAL_PI), matching the CPU brdf_lambert bit-for-bit.
        assert_eq!(format!("{RECIPROCAL_PI:?}"), "0.31830987");
        assert!(DIRECT_LIGHTING_WGSL.contains("diffuse_color * 0.31830987"));
    }

    #[test]
    fn lighting_direct_wgsl_library_is_embedded() {
        // Every per-node module embeds the full shared library verbatim.
        let sources = [
            DirectionalLightNode::new(directional(1, Color::WHITE, 1.0, Vector3::ZERO))
                .emit_wgsl(),
            PointLightNode::new(point(1, Color::WHITE, 1.0, Vector3::ZERO, 0.0, 2.0))
                .emit_wgsl(),
            SpotLightNode::new(spot(
                1,
                Color::WHITE,
                1.0,
                Vector3::ZERO,
                0.0,
                PI / 3.0,
                0.0,
                2.0,
            ))
            .emit_wgsl(),
        ];
        for source in sources {
            for function in [
                "struct DirectLightData",
                "fn get_distance_attenuation(",
                "fn transform_direction(",
                "fn light_target_direction(",
                "fn light_view_position(",
                "fn get_light_vector(",
                "fn direct_point_light(",
                "fn get_spot_attenuation(",
                "fn direct_spot_light(",
                "fn direct_directional_light(",
                "fn brdf_lambert(",
                "fn lambert_direct(",
            ] {
                assert!(source.contains(function), "missing {function} in {source}");
            }
        }
    }

    #[test]
    fn lighting_direct_wgsl_validate_all_kinds() {
        // Every direct light node validates, including edge-case uniforms
        // (zero cutoff, zero decay, zero angle).
        let directional_node = DirectionalLightNode::new(directional(
            1,
            Color::WHITE,
            1.0,
            Vector3::ZERO,
        ));
        assert!(directional_node.validate().is_ok());
        let point_node = PointLightNode::new(point(
            1,
            Color::WHITE,
            1.0,
            Vector3::ZERO,
            0.0,
            0.0,
        ));
        assert!(point_node.validate().is_ok());
        let spot_node = SpotLightNode::new(spot(
            1,
            Color::WHITE,
            1.0,
            Vector3::ZERO,
            0.0,
            0.0,
            0.0,
            0.0,
        ));
        assert!(spot_node.validate().is_ok());
    }

    // ── acceptance: lighting_hemi_validates ──────────────────────────────────

    #[test]
    fn lighting_hemi_validates() {
        // Upstream HemisphereLightNode: sky = light.color * intensity,
        // ground = light.groundColor * intensity, direction = normalize(position).
        let light = Light::new(LightKind::Hemisphere {
            ground_color: Color::new_rgb(0.0, 0.0, 1.0),
        })
        .with_id(1)
        .with_color(Color::WHITE)
        .with_intensity(2.0)
        .with_matrix_world(Matrix4::make_translation(0.0, 1.0, 0.0));
        let node = HemisphereLightNode::new(light);

        let source = node.emit_wgsl();
        assert!(
            source.contains("// three-tsl HemisphereLightNode"),
            "{source}"
        );
        assert!(source.contains("const PI: f32"), "{source}");
        assert!(
            source.contains("const HEMI_COLOR: vec3<f32> = vec3<f32>(2.0, 2.0, 2.0);"),
            "{source}"
        );
        assert!(
            source.contains("const HEMI_GROUND_COLOR: vec3<f32> = vec3<f32>(0.0, 0.0, 2.0);"),
            "{source}"
        );
        assert!(
            source.contains(
                "const HEMI_LIGHT_DIRECTION: vec3<f32> = vec3<f32>(0.0, 1.0, 0.0);"
            ),
            "{source}"
        );
        for function in [
            "fn hemisphere_irradiance(",
            "fn hemisphere_radiance_at(",
        ] {
            assert!(source.contains(function), "missing {function}:\n{source}");
        }
        assert!(source.contains("@fragment"), "{source}");

        let shader = node.validate().expect("hemisphere WGSL must validate");
        assert!(shader.has_entry_point("main", naga::ShaderStage::Fragment));
        assert_eq!(shader.entry_point_count(), 1);

        // The function names survive naga parsing (integration surface).
        let names: Vec<&str> = shader
            .module
            .functions
            .iter()
            .filter_map(|(_, function)| function.name.as_deref())
            .collect();
        for function in ["hemisphere_irradiance", "hemisphere_radiance_at"] {
            assert!(
                names.contains(&function),
                "naga module missing {function}: {names:?}"
            );
        }

        // Determinism.
        assert_eq!(node.emit_wgsl(), node.emit_wgsl());

        // CPU reference parity: the emitted formulas match the CPU evaluation.
        let irradiance = node.irradiance(Vector3::UNIT_Y);
        assert_color_approx(irradiance, Color::new_rgb(2.0, 2.0, 2.0), 1e-6);
        let radiance = node.radiance_at(Vector3::UNIT_Y, 1.0, 0.0);
        assert_color_approx(
            radiance,
            Color::new_rgb(2.0 / PI, 2.0 / PI, 2.0 / PI),
            1e-6,
        );
    }

    // ── acceptance: lighting_rect_validates ──────────────────────────────────

    #[test]
    fn lighting_rect_validates() {
        let mut node = RectAreaLightNode::new(rect_area(1, Color::WHITE, 1.0, 2.0, 2.0));
        node.set_ltc(LtcSample::from_t1_t2(
            Vector4::new(0.9, 0.1, 0.2, 0.8),
            Vector4::new(0.5, 0.5, 0.0, 0.0),
        ));

        let source = node.emit_wgsl();
        assert!(source.contains("// three-tsl RectAreaLightNode"), "{source}");
        for function in [
            "fn ltc_uv(",
            "fn ltc_clipped_sphere_form_factor(",
            "fn ltc_edge_vector_form_factor(",
            "fn ltc_evaluate(",
            "fn ltc_evaluate_volume(",
            "fn ltc_matrices(",
            "fn ltc_fresnel(",
        ] {
            assert!(source.contains(function), "missing {function}:\n{source}");
        }
        assert!(source.contains("const LUT_SIZE: f32 = 64.0;"), "{source}");
        assert!(source.contains("const LUT_SCALE"), "{source}");
        assert!(source.contains("const LUT_BIAS"), "{source}");
        assert!(source.contains("const LTC_T1: vec4<f32>"), "{source}");
        assert!(source.contains("const LTC_T2: vec4<f32>"), "{source}");
        assert!(source.contains("struct RectAreaInput"), "{source}");
        assert!(source.contains("@fragment"), "{source}");

        let shader = node.validate().expect("rect area WGSL must validate");
        assert!(shader.has_entry_point("main", naga::ShaderStage::Fragment));
        assert_eq!(shader.entry_point_count(), 1);

        // The function names survive naga parsing (integration surface).
        let names: Vec<&str> = shader
            .module
            .functions
            .iter()
            .filter_map(|(_, function)| function.name.as_deref())
            .collect();
        for function in [
            "ltc_uv",
            "ltc_clipped_sphere_form_factor",
            "ltc_edge_vector_form_factor",
            "ltc_evaluate",
            "ltc_evaluate_volume",
            "ltc_matrices",
            "ltc_fresnel",
        ] {
            assert!(
                names.contains(&function),
                "naga module missing {function}: {names:?}"
            );
        }

        // Determinism.
        assert_eq!(node.emit_wgsl(), node.emit_wgsl());

        // The baked LUT consts round-trip the node's sample.
        assert!(
            source.contains("vec4<f32>(0.9, 0.1, 0.2, 0.8)"),
            "{source}"
        );
        assert!(
            source.contains("vec4<f32>(0.5, 0.5, 0.0, 0.0)"),
            "{source}"
        );

        // A non-identity camera view matrix validates and transforms the data.
        let view = Matrix4::make_translation(0.0, 0.0, -5.0);
        let source = node.emit_wgsl_with(&view);
        assert!(
            source.contains("const CAMERA_VIEW_MATRIX: mat4x4<f32>"),
            "{source}"
        );
        // The view-space light position is baked CPU-side (upstream lightViewPosition).
        assert!(
            source.contains(
                "const LIGHT_POSITION_VIEW: vec3<f32> = vec3<f32>(0.0, 0.0, -5.0);"
            ),
            "{source}"
        );
        node.validate_with(&view)
            .expect("rect area WGSL with camera must validate");
    }

    // ── hemisphere / rect-area supporting tests ──────────────────────────────

    #[test]
    fn lighting_hemisphere_radiance_at_edges() {
        let light = Light::new(LightKind::Hemisphere {
            ground_color: Color::BLACK,
        })
        .with_id(1)
        .with_color(Color::WHITE)
        .with_matrix_world(Matrix4::make_translation(0.0, 1.0, 0.0));
        let node = HemisphereLightNode::new(light);

        // roughness = 0: the Student-t marginal collapses to a hard horizon
        let up = node.radiance_at(Vector3::UNIT_Y, 0.0, 0.0);
        assert_color_approx(up, Color::new_rgb(1.0 / PI, 1.0 / PI, 1.0 / PI), 1e-6);
        let down = node.radiance_at(Vector3::NEG_UNIT_Y, 0.0, 0.0);
        assert_eq!(down, Color::BLACK);
        // dotRL = 0: weight = saturate(0 / max(0, 2e-4) + 0.5) = 0.5
        let side = node.radiance_at(Vector3::UNIT_X, 0.0, 0.0);
        assert_color_approx(
            side,
            Color::new_rgb(0.5 / PI, 0.5 / PI, 0.5 / PI),
            1e-6,
        );

        // a non-zero pixel footprint widens the lobe but keeps the horizon
        let up_filtered = node.radiance_at(Vector3::UNIT_Y, 0.0, 0.1);
        assert!(up_filtered.r > 0.0);
        let side_filtered = node.radiance_at(Vector3::UNIT_X, 0.0, 0.5);
        assert!(side_filtered.r > 0.0);
    }

    #[test]
    fn lighting_rect_area_ltc_sample_roundtrip() {
        // The identity LUT sample is the exact diffuse fallback.
        let node = RectAreaLightNode::new(rect_area(1, Color::WHITE, 1.0, 2.0, 2.0));
        assert_eq!(node.ltc, LtcSample::identity());
        let source = node.emit_wgsl();
        assert!(
            source.contains("vec4<f32>(1.0, 0.0, 0.0, 1.0)"),
            "{source}"
        );
        assert!(
            source.contains("vec4<f32>(1.0, 0.0, 0.0, 0.0)"),
            "{source}"
        );
        node.validate()
            .expect("identity LTC WGSL must validate");
    }

    #[test]
    fn hemisphere_indirect_radiance_dispatches_through_the_model() {
        // Upstream: builder.context.lightingModel.indirectRadiance( radianceAt, builder ).
        // A model that overrides indirect_radiance must receive the hemisphere
        // radiance callback; the default Lambert model accumulates it directly.
        struct OverrideModel;
        impl LightModel for OverrideModel {
            fn start(&self, _lights_node: &LightsNode, _context: &mut LightingContext) {}

            fn indirect_radiance(
                &self,
                radiance_at: &dyn Fn(Vector3, f32) -> Color,
                context: &mut LightingContext,
            ) {
                // Record the radiance the hemisphere node contributes.
                let radiance = radiance_at(Vector3::UNIT_Y, 1.0);
                context.add_radiance(radiance);
            }
        }

        let light = Light::new(LightKind::Hemisphere {
            ground_color: Color::BLACK,
        })
        .with_id(1)
        .with_color(Color::WHITE)
        .with_matrix_world(Matrix4::make_translation(0.0, 1.0, 0.0));
        let node = HemisphereLightNode::new(light);

        let mut context = LightingContext::new();
        context.normal_world = Vector3::UNIT_Y;
        node.setup(&mut context, &OverrideModel);
        // irradiance += sky white; radiance = the model's recording
        assert_color_approx(context.irradiance, Color::WHITE, 1e-6);
        assert_color_approx(
            context.radiance,
            Color::new_rgb(1.0 / PI, 1.0 / PI, 1.0 / PI),
            1e-6,
        );

        // The default Lambert model accumulates the same radiance through
        // LightModel::indirect_radiance's default body: the context must carry
        // normal_view = UNIT_Y and roughness = 1 so the reflection direction
        // collapses to UNIT_Y (the sky direction) at roughness 1.
        let mut context = LightingContext::new();
        context.normal_world = Vector3::UNIT_Y;
        context.normal_view = Vector3::UNIT_Y;
        context.roughness = 1.0;
        node.setup(&mut context, &LambertLightingModel);
        assert_color_approx(
            context.radiance,
            Color::new_rgb(1.0 / PI, 1.0 / PI, 1.0 / PI),
            1e-6,
        );
    }

    // ── acceptance: shadow_sampling ──────────────────────────────────────────

    #[test]
    fn shadow_sampling_validates() {
        // PCF (the default filter).
        let node = ShadowSamplingNode::new();
        let source = node.emit_wgsl();
        assert!(source.contains("fn pcf_shadow_filter("), "{source}");
        assert!(source.contains("fn setup_shadow_coord("), "{source}");
        assert!(source.contains("fn shadow_frustum_test("), "{source}");
        assert!(source.contains("fn interleaved_gradient_noise("), "{source}");
        assert!(source.contains("fn vogel_disk_sample("), "{source}");
        assert!(
            source.contains("@binding(10) @group(1) var shadow_map: texture_depth_2d_array;"),
            "{source}"
        );
        assert!(
            source.contains("@binding(11) @group(1) var shadow_sampler: sampler_comparison;"),
            "{source}"
        );
        assert!(
            source.contains("textureSampleCompare(shadow_map, shadow_sampler"),
            "{source}"
        );
        let shader = node.validate().expect("PCF shadow WGSL must validate");
        assert!(shader.has_entry_point("main", naga::ShaderStage::Fragment));

        // Basic filter.
        let node = ShadowSamplingNode::new().with_sampler(
            ShadowSampler::default().with_shadow_map_type(ShadowMapType::Basic),
        );
        let source = node.emit_wgsl();
        assert!(source.contains("fn basic_shadow_filter("), "{source}");
        assert!(!source.contains("fn pcf_shadow_filter("), "{source}");
        node.validate().expect("basic shadow WGSL must validate");

        // VSM filter (RG distribution texture).
        let node = ShadowSamplingNode::new().with_sampler(
            ShadowSampler::default().with_shadow_map_type(ShadowMapType::Vsm),
        );
        let source = node.emit_wgsl();
        assert!(source.contains("fn vsm_shadow_filter("), "{source}");
        assert!(source.contains("var vsm_map: texture_2d<f32>;"), "{source}");
        assert!(source.contains("textureSampleLevel(vsm_map"), "{source}");
        node.validate().expect("VSM shadow WGSL must validate");

        // Point filter (cube depth texture).
        let node = ShadowSamplingNode::new()
            .with_sampler(ShadowSampler::default().with_is_point(true));
        let source = node.emit_wgsl();
        assert!(source.contains("fn point_shadow_filter("), "{source}");
        assert!(source.contains("fn point_shadow_depth("), "{source}");
        assert!(
            source.contains("var shadow_map: texture_depth_cube;"),
            "{source}"
        );
        node.validate().expect("point shadow WGSL must validate");
    }

    #[test]
    fn shadow_sampling_wgsl_deterministic() {
        let node = ShadowSamplingNode::new();
        for _ in 0..3 {
            assert_eq!(node.emit_wgsl(), node.emit_wgsl());
        }
        let node = ShadowSamplingNode::new()
            .with_sampler(ShadowSampler::default().with_is_point(true));
        for _ in 0..3 {
            assert_eq!(node.emit_wgsl(), node.emit_wgsl());
        }
    }

    #[test]
    fn shadow_map_type_parity() {
        // Upstream constants: BasicShadowMap = 0, PCFShadowMap = 1, VSMShadowMap = 3.
        assert_eq!(ShadowMapType::Basic.as_u32(), 0);
        assert_eq!(ShadowMapType::Pcf.as_u32(), 1);
        assert_eq!(ShadowMapType::Vsm.as_u32(), 3);
        assert_eq!(ShadowMapType::from_u32(0), Some(ShadowMapType::Basic));
        assert_eq!(ShadowMapType::from_u32(1), Some(ShadowMapType::Pcf));
        assert_eq!(ShadowMapType::from_u32(3), Some(ShadowMapType::Vsm));
        // 2 = the removed PCFSoftShadowMap -> None (the _shadowFilterLib null slot).
        assert_eq!(ShadowMapType::from_u32(2), None);
        assert_eq!(ShadowMapType::from_u32(4), None);
        assert_eq!(ShadowMapType::default(), ShadowMapType::Pcf);
    }

    #[test]
    fn shadow_sampler_defaults() {
        let sampler = ShadowSampler::default();
        assert_eq!(sampler.map_size, Vector2::new(512.0, 512.0));
        assert_eq!(sampler.bias, 0.0);
        assert_eq!(sampler.normal_bias, 0.0);
        assert_eq!(sampler.radius, 1.0);
        assert_eq!(sampler.blur_samples, 8);
        assert_eq!(sampler.intensity, 1.0);
        assert_eq!(sampler.camera_near, 0.5);
        assert_eq!(sampler.camera_far, 500.0);
        assert_eq!(sampler.depth_layer, 0);
        assert_eq!(sampler.shadow_map_type, ShadowMapType::Pcf);
        assert!(!sampler.is_point);
        assert!(sampler.is_orthographic);
        assert!(!sampler.reversed_depth_buffer);
        assert!(!sampler.logarithmic_depth_buffer);
        assert!(!sampler.high_precision);
        assert!(!sampler.transmitted);
        assert_eq!(ShadowSampler::new(), ShadowSampler::default());
    }

    // ── ViewportDepthNode.js parity ──────────────────────────────────────────

    #[test]
    fn view_z_orthographic_depth_parity() {
        // near plane -> 0, far plane -> 1, midpoint -> 0.5 (near = 0.5, far = 500).
        assert!((view_z_to_orthographic_depth(-0.5, 0.5, 500.0) - 0.0).abs() < 1e-6);
        assert!((view_z_to_orthographic_depth(-500.0, 0.5, 500.0) - 1.0).abs() < 1e-6);
        assert!((view_z_to_orthographic_depth(-250.25, 0.5, 500.0) - 0.5).abs() < 1e-6);
        // reversed: (viewZ + far) / (far - near).
        assert!((view_z_to_reversed_orthographic_depth(-0.5, 0.5, 500.0) - 1.0).abs() < 1e-6);
        assert!((view_z_to_reversed_orthographic_depth(-500.0, 0.5, 500.0) - 0.0).abs() < 1e-6);
    }

    #[test]
    fn view_z_depth_round_trips() {
        let (near, far) = (0.5f32, 500.0f32);
        for view_z in [-0.5f32, -1.0, -10.0, -250.25, -499.0] {
            // Normal depth <-> normal inverse.
            let depth = view_z_to_orthographic_depth(view_z, near, far);
            let back = orthographic_depth_to_view_z(depth, near, far, false);
            assert!((back - view_z).abs() < 1e-3, "ortho {view_z} -> {depth} -> {back}");
            // Reversed depth <-> reversed inverse (a normal depth does NOT
            // invert through the reversed formula).
            let depth_rev = view_z_to_reversed_orthographic_depth(view_z, near, far);
            let back_rev = orthographic_depth_to_view_z(depth_rev, near, far, true);
            assert!((back_rev - view_z).abs() < 1e-3, "ortho rev {view_z} -> {depth_rev} -> {back_rev}");
        }
        for view_z in [-1.0f32, -10.0, -100.0] {
            let depth = view_z_to_perspective_depth(view_z, near, far);
            let back = perspective_depth_to_view_z(depth, near, far, false);
            assert!((back - view_z).abs() < 1e-3, "persp {view_z} -> {depth} -> {back}");
            let depth_rev = view_z_to_reversed_perspective_depth(view_z, near, far);
            let back_rev = perspective_depth_to_view_z(depth_rev, near, far, true);
            assert!((back_rev - view_z).abs() < 1e-3, "persp rev {view_z} -> {depth_rev} -> {back_rev}");
        }
        for view_z in [-0.5f32, -1.0, -10.0, -100.0] {
            let depth = view_z_to_logarithmic_depth(view_z, near, far);
            let back = logarithmic_depth_to_view_z(depth, near, far);
            assert!((back - view_z).abs() < 1e-3, "log {view_z} -> {depth} -> {back}");
        }
    }

    #[test]
    fn view_z_logarithmic_depth_parity() {
        // log2(1 / 0.1) / log2(1000 / 0.1) = log2(10) / log2(10^4) = 1/4.
        let depth = view_z_to_logarithmic_depth(-1.0, 0.1, 1000.0);
        assert!((depth - 0.25).abs() < 1e-6, "{depth}");
        // near is clamped to EPSILON (1e-6): a zero near plane must not divide by zero.
        let depth = view_z_to_logarithmic_depth(-1.0, 0.0, 1000.0);
        assert!(depth.is_finite(), "{depth}");
    }

    #[test]
    fn depth_to_view_z_dispatch() {
        let (near, far) = (0.5f32, 500.0f32);
        let depth = 0.5;
        assert_eq!(
            depth_to_view_z(depth, near, far, true, false, false),
            orthographic_depth_to_view_z(depth, near, far, false)
        );
        assert_eq!(
            depth_to_view_z(depth, near, far, false, false, false),
            perspective_depth_to_view_z(depth, near, far, false)
        );
        assert_eq!(
            depth_to_view_z(depth, near, far, false, true, false),
            logarithmic_depth_to_view_z(depth, near, far)
        );
    }

    // ── PostProcessingUtils.js parity ────────────────────────────────────────

    #[test]
    fn interleaved_gradient_noise_parity() {
        // IGN(0, 0) = fract(52.9829189 * fract(0)) = 0.
        assert_eq!(interleaved_gradient_noise(Vector2::ZERO), 0.0);
        // Every value is in [0, 1).
        for x in 0..8 {
            for y in 0..8 {
                let n = interleaved_gradient_noise(Vector2::new(x as f32, y as f32));
                assert!((0.0..1.0).contains(&n), "IGN({x},{y}) = {n}");
            }
        }
        // Different pixels give different noise (the per-pixel rotation seed).
        let a = interleaved_gradient_noise(Vector2::new(1.0, 0.0));
        let b = interleaved_gradient_noise(Vector2::new(2.0, 0.0));
        assert!((a - b).abs() > 1e-3, "{a} vs {b}");
    }

    #[test]
    fn vogel_disk_sample_parity() {
        // i = 0, count = 5, phi = 0: r = sqrt(0.5/5), theta = 0 -> (r, 0).
        let sample = vogel_disk_sample(0, 5, 0.0);
        assert!((sample.x - (0.1f32).sqrt()).abs() < 1e-6, "{sample:?}");
        assert!((sample.y - 0.0).abs() < 1e-6, "{sample:?}");
        // Every sample lies on the Vogel disk: |p| = sqrt((i + 0.5) / count).
        for i in 0..5 {
            let sample = vogel_disk_sample(i, 5, 0.0);
            let expected_r = ((i as f32 + 0.5) / 5.0).sqrt();
            assert!((sample.length() - expected_r).abs() < 1e-6, "{i}: {sample:?}");
        }
        // phi rotates the pattern (i = 0, phi = PI/2 -> (0, r)).
        let sample = vogel_disk_sample(0, 5, PI / 2.0);
        assert!((sample.x - 0.0).abs() < 1e-6, "{sample:?}");
        assert!((sample.y - (0.1f32).sqrt()).abs() < 1e-6, "{sample:?}");
    }

    // ── ShadowNode.js parity ─────────────────────────────────────────────────

    #[test]
    fn setup_shadow_coord_parity() {
        let sampler = ShadowSampler::default();
        // Orthographic: xyz / w, y flipped, bias added.
        let coord = setup_shadow_coord(
            Vector4::new(0.5, 0.5, 0.5, 1.0),
            &sampler,
            true,
        );
        assert!((coord.x - 0.5).abs() < 1e-6);
        assert!((coord.y - 0.5).abs() < 1e-6); // 1 - 0.5
        assert!((coord.z - 0.5).abs() < 1e-6);
        // bias is added (normal depth).
        let sampler = sampler.with_bias(0.1);
        let coord = setup_shadow_coord(Vector4::new(0.5, 0.5, 0.5, 1.0), &sampler, true);
        assert!((coord.z - 0.6).abs() < 1e-6);
        // bias is subtracted (reversed depth).
        let sampler = sampler.with_reversed_depth_buffer(true);
        let coord = setup_shadow_coord(Vector4::new(0.5, 0.5, 0.5, 1.0), &sampler, true);
        assert!((coord.z - 0.4).abs() < 1e-6);
    }

    #[test]
    fn setup_shadow_coord_logarithmic_branch() {
        let sampler = ShadowSampler::default()
            .with_logarithmic_depth_buffer(true)
            .with_camera_range(0.1, 1000.0);
        // Perspective + logarithmic: only xy divided by w; z from viewZToLogarithmicDepth(-w).
        let coord = setup_shadow_coord(
            Vector4::new(0.5, 0.5, 0.5, 2.0),
            &sampler,
            false,
        );
        assert!((coord.x - 0.25).abs() < 1e-6);
        assert!((coord.y - 0.75).abs() < 1e-6); // 1 - 0.25
        // coord_z = log2(2/0.1)/log2(1000/0.1) = log2(20)/log2(10000).
        let expected_z = (20.0f32).log2() / (10000.0f32).log2();
        assert!((coord.z - expected_z).abs() < 1e-6, "{} vs {expected_z}", coord.z);
        // The orthographic flag short-circuits the logarithmic branch.
        let coord = setup_shadow_coord(Vector4::new(0.5, 0.5, 0.5, 2.0), &sampler, true);
        assert!((coord.z - 0.25).abs() < 1e-6); // 0.5 / 2
    }

    #[test]
    fn shadow_frustum_test_edges() {
        assert!(shadow_frustum_test(Vector3::new(0.5, 0.5, 0.5)));
        assert!(shadow_frustum_test(Vector3::ZERO));
        assert!(shadow_frustum_test(Vector3::new(1.0, 1.0, 1.0)));
        assert!(!shadow_frustum_test(Vector3::new(-0.1, 0.5, 0.5)));
        assert!(!shadow_frustum_test(Vector3::new(1.1, 0.5, 0.5)));
        assert!(!shadow_frustum_test(Vector3::new(0.5, -0.1, 0.5)));
        assert!(!shadow_frustum_test(Vector3::new(0.5, 1.1, 0.5)));
        assert!(!shadow_frustum_test(Vector3::new(0.5, 0.5, 1.1)));
    }

    #[test]
    fn shadow_depth_compare_parity() {
        // LessEqualCompare (normal): reference <= stored.
        assert_eq!(shadow_depth_compare(0.5, 0.4, false), 1.0);
        assert_eq!(shadow_depth_compare(0.5, 0.5, false), 1.0);
        assert_eq!(shadow_depth_compare(0.5, 0.6, false), 0.0);
        // GreaterEqualCompare (reversed): reference >= stored.
        assert_eq!(shadow_depth_compare(0.5, 0.6, true), 1.0);
        assert_eq!(shadow_depth_compare(0.5, 0.5, true), 1.0);
        assert_eq!(shadow_depth_compare(0.5, 0.4, true), 0.0);
    }

    // ── ShadowFilterNode.js parity ───────────────────────────────────────────

    #[test]
    fn basic_shadow_filter_parity() {
        let coord = Vector3::new(0.5, 0.5, 0.4);
        let depth_at = |_uv: Vector2| 0.5;
        assert_eq!(basic_shadow_filter(depth_at, coord, false), 1.0);
        let depth_at = |_uv: Vector2| 0.3;
        assert_eq!(basic_shadow_filter(depth_at, coord, false), 0.0);
    }

    #[test]
    fn pcf_shadow_filter_zero_radius_is_basic() {
        // radius = 0 -> every Vogel offset is zero -> all 5 taps hit the same
        // texel -> the average equals the single basic comparison.
        let coord = Vector3::new(0.5, 0.5, 0.4);
        let map_size = Vector2::new(512.0, 512.0);
        let screen = Vector2::new(3.0, 7.0);
        let depth_at = |_uv: Vector2| 0.5;
        let pcf = pcf_shadow_filter(depth_at, coord, map_size, 0.0, screen, false);
        let basic = basic_shadow_filter(depth_at, coord, false);
        assert!((pcf - basic).abs() < 1e-6, "{pcf} vs {basic}");
        // A radius large enough to straddle the depth edge averages the taps.
        let depth_at = |uv: Vector2| if uv.x > 0.5 { 0.5 } else { 0.3 };
        let pcf = pcf_shadow_filter(depth_at, coord, map_size, 1.0, screen, false);
        assert!((0.0..=1.0).contains(&pcf), "{pcf}");
    }

    #[test]
    fn vsm_shadow_filter_parity() {
        // Hard shadow = 1 (mean >= z) -> fully lit, no Chebyshev term.
        let distribution_at = |_uv: Vector2| Vector2::new(0.5, 0.1);
        let coord = Vector3::new(0.5, 0.5, 0.4);
        assert_eq!(vsm_shadow_filter(distribution_at, coord, false), 1.0);
        // Hard shadow = 0 -> Chebyshev p_max remapped from [0.3, 1] to [0, 1].
        // mean = 0.4, z = 0.5, variance = 0.1^2 = 0.01, d = 0.1:
        //   p_max = 0.01 / (0.01 + 0.01) = 0.5 -> (0.5 - 0.3)/0.65 = 0.307692...
        let distribution_at = |_uv: Vector2| Vector2::new(0.4, 0.1);
        let coord = Vector3::new(0.5, 0.5, 0.5);
        let output = vsm_shadow_filter(distribution_at, coord, false);
        assert!((output - 0.3076923).abs() < 1e-5, "{output}");
        // Reversed depth flips the hard-shadow step: step(mean, z) = z >= mean.
        // mean = 0.4, z = 0.5 -> hard = 1 (fully lit).
        let distribution_at = |_uv: Vector2| Vector2::new(0.4, 0.1);
        let coord = Vector3::new(0.5, 0.5, 0.5);
        assert_eq!(vsm_shadow_filter(distribution_at, coord, true), 1.0);
        // mean = 0.5, z = 0.4 -> hard = 0 -> Chebyshev (the mirror of the
        // normal mean = 0.4 / z = 0.5 case above).
        let distribution_at = |_uv: Vector2| Vector2::new(0.5, 0.1);
        let coord = Vector3::new(0.5, 0.5, 0.4);
        let output = vsm_shadow_filter(distribution_at, coord, true);
        assert!((output - 0.3076923).abs() < 1e-5, "{output}");
        // Variance is clamped to 1e-7 (no division by zero).
        let distribution_at = |_uv: Vector2| Vector2::new(0.0, 0.0);
        let coord = Vector3::new(0.5, 0.5, 0.5);
        let output = vsm_shadow_filter(distribution_at, coord, false);
        assert!(output.is_finite(), "{output}");
    }

    // ── PointShadowNode.js parity ────────────────────────────────────────────

    #[test]
    fn point_shadow_depth_parity() {
        // Normal depth: depthA = far/(far-near) + bias, depthB = -near*far/((far-near)*distance).
        // near = 1, far = 100, distance = 10, max_abs = 1, bias = 0:
        //   depth_range = 99, near_far = 100/990, depthA = 100/99, depthB = -100/990.
        let depth = point_shadow_depth(10.0, 1.0, 100.0, 0.0, 1.0, false, false);
        let expected = 100.0 / 99.0 - (100.0 / 990.0);
        assert!((depth - expected).abs() < 1e-6, "{depth} vs {expected}");
        // Reversed depth: depthA = -(near/(far-near) + bias), depthB = near_far.
        let depth = point_shadow_depth(10.0, 1.0, 100.0, 0.0, 1.0, true, false);
        let expected = -(1.0 / 99.0) + (100.0 / 990.0);
        assert!((depth - expected).abs() < 1e-6, "{depth} vs {expected}");
        // Logarithmic depth: viewZToLogarithmicDepth(-max_abs*distance) + bias.
        let depth = point_shadow_depth(10.0, 1.0, 100.0, 0.0, 1.0, false, true);
        assert!((depth - 0.5).abs() < 1e-6, "{depth}"); // log2(10)/log2(100)
        // bias is added on every path.
        let depth = point_shadow_depth(10.0, 1.0, 100.0, 0.05, 1.0, false, true);
        assert!((depth - 0.55).abs() < 1e-6, "{depth}");
    }

    #[test]
    fn point_shadow_filter_parity() {
        let sampler = ShadowSampler::default().with_is_point(true);
        // Outside the [near, far] range -> fully lit (1.0).
        let far_position = Vector3::new(1000.0, 0.0, 0.0);
        let compare = |_dir: Vector3, _dp: f32| 0.0;
        assert_eq!(
            point_shadow_filter(compare, far_position, &sampler, Vector2::ZERO),
            1.0
        );
        // Inside the range: 5 samples, all compare 1 -> 1; all compare 0 -> 0.
        let position = Vector3::new(0.0, 0.0, 10.0);
        let compare = |_dir: Vector3, _dp: f32| 1.0;
        assert_eq!(
            point_shadow_filter(compare, position, &sampler, Vector2::ZERO),
            1.0
        );
        let compare = |_dir: Vector3, _dp: f32| 0.0;
        assert_eq!(
            point_shadow_filter(compare, position, &sampler, Vector2::ZERO),
            0.0
        );
        // The compare callback receives the perspective depth for the sample.
        let seen_dp = std::cell::RefCell::new(None);
        let compare = |_dir: Vector3, dp: f32| {
            *seen_dp.borrow_mut() = Some(dp);
            1.0
        };
        let _ = point_shadow_filter(compare, position, &sampler, Vector2::ZERO);
        assert!(seen_dp.borrow().is_some());
    }

    // ── ShadowSamplingNode ───────────────────────────────────────────────────

    #[test]
    fn shadow_sampling_node_defaults() {
        let node = ShadowSamplingNode::new();
        assert_eq!(node.sampler, ShadowSampler::default());
        assert_eq!(node.shadow_matrix, Matrix4::IDENTITY);
        assert_eq!(ShadowSamplingNode::default(), node);
    }

    #[test]
    fn shadow_sampling_node_shadow_position() {
        // Identity matrix: shadowPosition = vec4(positionWorld + normalWorld*normalBias, 1).
        let node = ShadowSamplingNode::new().with_sampler(
            ShadowSampler::default().with_normal_bias(0.5),
        );
        let position = node.shadow_position(
            Vector3::new(1.0, 2.0, 3.0),
            Vector3::new(0.0, 1.0, 0.0),
        );
        assert!((position.x - 1.0).abs() < 1e-6);
        assert!((position.y - 2.5).abs() < 1e-6); // 2 + 1*0.5
        assert!((position.z - 3.0).abs() < 1e-6);
        assert!((position.w - 1.0).abs() < 1e-6);
        // A translation shadow matrix shifts the position.
        let node = node.with_shadow_matrix(Matrix4::make_translation(10.0, 20.0, 30.0));
        let position = node.shadow_position(Vector3::ZERO, Vector3::ZERO);
        assert!((position.x - 10.0).abs() < 1e-6);
        assert!((position.y - 20.0).abs() < 1e-6);
        assert!((position.z - 30.0).abs() < 1e-6);
    }

    #[test]
    fn shadow_sampling_node_sample_intensity() {
        // Identity matrix, orthographic: coord = (0, 1, 0) for the origin.
        let node = ShadowSamplingNode::new();
        let coord = node.setup_shadow_coord(node.shadow_position(Vector3::ZERO, Vector3::ZERO));
        assert!((coord.x - 0.0).abs() < 1e-6);
        assert!((coord.y - 1.0).abs() < 1e-6);
        assert!((coord.z - 0.0).abs() < 1e-6);
        // depth_at returns the reference depth -> always lit -> 1.0.
        let depth_at = |_uv: Vector2| 1.0;
        assert_eq!(node.sample(coord, Vector2::ZERO, depth_at), 1.0);
        // intensity scales the shadow term: mix(1, value, intensity).
        let node = ShadowSamplingNode::new().with_sampler(
            ShadowSampler::default().with_intensity(0.5),
        );
        let coord = node.setup_shadow_coord(node.shadow_position(Vector3::ZERO, Vector3::ZERO));
        let depth_at = |_uv: Vector2| 1.0;
        assert_eq!(node.sample(coord, Vector2::ZERO, depth_at), 1.0);
        // Outside the frustum -> 1.0 regardless of the depth lookup.
        let coord = Vector3::new(2.0, 0.5, 0.5);
        let depth_at = |_uv: Vector2| 0.0;
        assert_eq!(node.sample(coord, Vector2::ZERO, depth_at), 1.0);
    }

    #[test]
    fn shadow_sampling_node_sample_point() {
        let node = ShadowSamplingNode::new()
            .with_sampler(ShadowSampler::default().with_is_point(true));
        // Inside the range, all compares 1 -> 1.0.
        let compare = |_dir: Vector3, _dp: f32| 1.0;
        assert_eq!(
            node.sample_point(Vector3::new(0.0, 0.0, 10.0), Vector2::ZERO, compare),
            1.0
        );
        // Outside the range -> 1.0.
        assert_eq!(
            node.sample_point(Vector3::new(1000.0, 0.0, 0.0), Vector2::ZERO, compare),
            1.0
        );
    }

    // ── CSMShadowNode.js parity ──────────────────────────────────────────────

    #[test]
    fn csm_split_modes_parity() {
        let mut uniform = Vec::new();
        uniform_split(4, 0.0, 100.0, &mut uniform);
        assert_eq!(uniform, vec![0.25, 0.5, 0.75, 1.0]);

        let mut logarithmic = Vec::new();
        logarithmic_split(4, 1.0, 100.0, &mut logarithmic);
        let expected_log = [
            (100.0f32).powf(0.25) / 100.0,
            10.0 / 100.0,
            (100.0f32).powf(0.75) / 100.0,
            1.0,
        ];
        for (actual, expected) in logarithmic.iter().zip(expected_log.iter()) {
            assert!((actual - expected).abs() < 1e-6, "{logarithmic:?}");
        }

        // practical = lerp(uniform, logarithmic, 0.5) component-wise.
        let mut practical = Vec::new();
        practical_split(4, 1.0, 100.0, &mut practical);
        let mut uniform_near = Vec::new();
        uniform_split(4, 1.0, 100.0, &mut uniform_near);
        for i in 0..3 {
            let expected = uniform_near[i] + (expected_log[i] - uniform_near[i]) * 0.5;
            assert!((practical[i] - expected).abs() < 1e-6, "{practical:?}");
        }
        assert_eq!(practical[3], 1.0);

        // Zero cascades -> just the trailing 1.0 (no split loop).
        let mut empty = Vec::new();
        uniform_split(0, 0.0, 100.0, &mut empty);
        assert_eq!(empty, vec![1.0]);
        let mut empty = Vec::new();
        practical_split(0, 0.0, 100.0, &mut empty);
        assert_eq!(empty, vec![1.0]);
    }

    #[test]
    fn csm_defaults() {
        let node = CsmShadowNode::default();
        assert_eq!(node.cascades, 3);
        assert_eq!(node.max_far, 100000.0);
        assert_eq!(node.mode, CsmSplitMode::Practical);
        assert_eq!(node.light_margin, 200.0);
        assert!(!node.fade);
        assert_eq!(node.intensity, 1.0);
        assert!(node.breaks.is_empty());
        assert!(node.cascade_bounds.is_empty());
        assert_eq!(node.camera_near, 0.1);
        assert_eq!(node.camera_far, 2000.0);
        assert!(node.custom_splits.is_none());
        assert_eq!(CsmShadowNode::new(), node);
    }

    #[test]
    fn csm_get_breaks_set_light_breaks() {
        let mut node = CsmShadowNode::new()
            .with_cascades(4)
            .with_camera_range(0.0, 100.0)
            .with_mode(CsmSplitMode::Uniform);
        node.update_frustums();
        assert_eq!(node.breaks, vec![0.25, 0.5, 0.75, 1.0]);
        assert_eq!(node.cascade_bounds.len(), 4);
        assert_eq!(node.cascade_bounds[0], Vector2::new(0.0, 0.25));
        assert_eq!(node.cascade_bounds[1], Vector2::new(0.25, 0.5));
        assert_eq!(node.cascade_bounds[2], Vector2::new(0.5, 0.75));
        assert_eq!(node.cascade_bounds[3], Vector2::new(0.75, 1.0));
        // maxFar clamps the far value.
        let mut node = CsmShadowNode::new()
            .with_cascades(2)
            .with_camera_range(0.0, 100.0)
            .with_max_far(50.0)
            .with_mode(CsmSplitMode::Uniform);
        node.update_frustums();
        assert_eq!(node.breaks, vec![0.5, 1.0]);
    }

    #[test]
    fn csm_custom_splits() {
        fn custom(cascades: u32, _near: f32, _far: f32, breaks: &mut Vec<f32>) {
            breaks.clear();
            for i in 1..cascades {
                breaks.push(i as f32 / cascades as f32);
            }
            breaks.push(1.0);
        }
        let mut node = CsmShadowNode::new().with_cascades(2).with_custom_splits(custom);
        assert_eq!(node.mode, CsmSplitMode::Custom);
        node.get_breaks();
        assert_eq!(node.breaks, vec![0.5, 1.0]);
        // Custom without a callback falls back to the practical scheme.
        let mut node = CsmShadowNode::new()
            .with_cascades(2)
            .with_mode(CsmSplitMode::Custom);
        node.get_breaks();
        assert_eq!(node.breaks.len(), 2);
        assert_eq!(node.breaks[1], 1.0);
    }

    #[test]
    fn csm_linear_depth_cascade_index() {
        let mut node = CsmShadowNode::new()
            .with_cascades(4)
            .with_camera_range(0.0, 100.0)
            .with_mode(CsmSplitMode::Uniform);
        node.update_frustums();
        // linearDepth = (viewZ + near) / (near - shadowFar).
        assert!((node.linear_depth(-25.0, 100.0) - 0.25).abs() < 1e-6);
        assert!((node.linear_depth(-50.0, 100.0) - 0.5).abs() < 1e-6);
        assert_eq!(node.cascade_index(0.1), Some(0));
        assert_eq!(node.cascade_index(0.6), Some(2));
        assert_eq!(node.cascade_index(0.9), Some(3));
        assert_eq!(node.cascade_index(1.5), None);
        // Empty cascade set -> None.
        let node = CsmShadowNode::new();
        assert_eq!(node.cascade_index(0.5), None);
    }

    #[test]
    fn csm_sample_standard() {
        let mut node = CsmShadowNode::new()
            .with_cascades(2)
            .with_camera_range(0.0, 100.0)
            .with_mode(CsmSplitMode::Uniform);
        node.update_frustums();
        // bounds [(0, 0.5), (0.5, 1.0)].
        assert!((node.sample_standard(&[0.2, 0.8], 0.25) - 0.2).abs() < 1e-6);
        assert!((node.sample_standard(&[0.2, 0.8], 0.75) - 0.8).abs() < 1e-6);
        assert_eq!(node.sample_standard(&[0.2, 0.8], 1.5), 1.0);
        // intensity scales the selected cascade: mix(1, value, intensity).
        let node = node.with_intensity(0.5);
        assert!((node.sample_standard(&[0.2, 0.8], 0.25) - 0.6).abs() < 1e-6);
        // Missing shadow values default to 1.0 (unshadowed).
        assert_eq!(node.sample_standard(&[], 0.25), 1.0);
    }

    #[test]
    fn csm_sample_fade() {
        let mut node = CsmShadowNode::new()
            .with_cascades(2)
            .with_camera_range(0.0, 100.0)
            .with_mode(CsmSplitMode::Uniform)
            .with_fade(true);
        node.update_frustums();
        // Both cascades fully shadowed: deep inside either -> 0.
        assert!((node.sample_fade(&[0.0, 0.0], 0.25) - 0.0).abs() < 1e-6);
        assert!((node.sample_fade(&[0.0, 0.0], 0.75) - 0.0).abs() < 1e-6);
        // At the shared boundary both cascades blend with ratio 0.5: cascade 0
        // shadowed (0) and cascade 1 lit (1) -> 1 - 0.5*(1-0) - 0.5*(1-1) = 0.5.
        assert!((node.sample_fade(&[0.0, 1.0], 0.5) - 0.5).abs() < 1e-6);
        // Both shadowed at the boundary -> 0 (1 - 0.5 - 0.5).
        assert!((node.sample_fade(&[0.0, 0.0], 0.5) - 0.0).abs() < 1e-6);
        // Both cascades fully lit -> 1.0 everywhere.
        assert!((node.sample_fade(&[1.0, 1.0], 0.25) - 1.0).abs() < 1e-6);
        assert!((node.sample_fade(&[1.0, 1.0], 0.75) - 1.0).abs() < 1e-6);
        // intensity scales each cascade's contribution.
        let node = node.with_intensity(0.5);
        assert!((node.sample_fade(&[0.0, 0.0], 0.25) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn csm_partial_eq_ignores_fn_address_semantics() {
        fn scheme_a(cascades: u32, _near: f32, _far: f32, breaks: &mut Vec<f32>) {
            breaks.clear();
            for i in 1..cascades {
                breaks.push(i as f32 / cascades as f32);
            }
            breaks.push(1.0);
        }
        fn scheme_b(_cascades: u32, _near: f32, _far: f32, breaks: &mut Vec<f32>) {
            breaks.clear();
            breaks.push(0.5);
            breaks.push(1.0);
        }
        let a = CsmShadowNode::new().with_cascades(2).with_custom_splits(scheme_a);
        let b = CsmShadowNode::new().with_cascades(2).with_custom_splits(scheme_a);
        let c = CsmShadowNode::new().with_cascades(2).with_custom_splits(scheme_b);
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_ne!(a, CsmShadowNode::new());
    }

    // ── acceptance: cascaded_shadow ──────────────────────────────────────────

    #[test]
    fn cascaded_shadow_validates() {
        let mut node = CsmShadowNode::new().with_cascades(3);
        node.update_frustums();
        let source = node.emit_wgsl();
        assert!(source.contains("fn csm_sample("), "{source}");
        assert!(source.contains("fn csm_linear_depth("), "{source}");
        assert!(source.contains("cascades: array<vec4<f32>, 3>"), "{source}");
        assert!(source.contains("fn pcf_shadow_filter("), "{source}");
        assert!(source.contains("shadow.fade"), "{source}");
        assert!(
            source.contains("@binding(10) @group(1) var shadow_map: texture_depth_2d_array;"),
            "{source}"
        );
        let shader = node.validate().expect("CSM WGSL must validate");
        assert!(shader.has_entry_point("main", naga::ShaderStage::Fragment));

        // The fade path is exercised at runtime via the uniform flag; both
        // branches must be present in the emitted module.
        assert!(source.contains("shadow.fade == 0u"), "{source}");
        assert!(source.contains("cascade_center"), "{source}");
        assert!(source.contains("closest_edge"), "{source}");

        // 0, 1 and 5 cascades all emit valid modules (array size clamps to >= 1).
        for cascades in [0u32, 1, 5] {
            let mut node = CsmShadowNode::new().with_cascades(cascades);
            node.update_frustums();
            node.validate()
                .expect("CSM WGSL must validate for any cascade count");
        }
    }

    #[test]
    fn cascaded_shadow_wgsl_deterministic() {
        let mut node = CsmShadowNode::new().with_cascades(4).with_fade(true);
        node.update_frustums();
        for _ in 0..3 {
            assert_eq!(node.emit_wgsl(), node.emit_wgsl());
        }
    }

    // ── AnalyticLightNode integration ────────────────────────────────────────

    #[test]
    fn analytic_light_node_shadow_sampling() {
        // No sampling configured -> evaluate_shadow returns 1.0, shadow_coord None.
        let mut node = DirectionalLightNode::new(directional(
            1,
            Color::WHITE,
            1.0,
            Vector3::new(0.0, 10.0, 0.0),
        ));
        let context = LightingContext::new();
        assert_eq!(
            node.analytic.evaluate_shadow(&context, Vector2::ZERO, |_uv| 1.0),
            1.0
        );
        assert!(node.analytic.shadow_coord(&context).is_none());
        assert!(node.analytic.shadow_sampling.is_none());

        // Attach a sampling node: identity matrix -> coord (0, 1, 0) at the origin.
        let sampling = ShadowSamplingNode::new();
        node.analytic = node.analytic.with_shadow_sampling(sampling);
        assert!(node.analytic.shadow_sampling.is_some());
        let coord = node.analytic.shadow_coord(&context).expect("shadow coord");
        assert!((coord.x - 0.0).abs() < 1e-6);
        assert!((coord.y - 1.0).abs() < 1e-6);
        assert!((coord.z - 0.0).abs() < 1e-6);
        // The factor is written back into shadow_factor.
        let factor = node.analytic.evaluate_shadow(&context, Vector2::ZERO, |_uv| 1.0);
        assert_eq!(factor, 1.0);
        assert_eq!(node.analytic.shadow_factor, 1.0);
        // dispose_shadow resets the factor but retains the configuration.
        node.analytic.dispose_shadow();
        assert_eq!(node.analytic.shadow_factor, 1.0);
        assert!(node.analytic.shadow_sampling.is_some());
    }

    #[test]
    fn analytic_light_node_setup_shadow_is_a_noop_hook() {
        // The GPU evaluation hook stays a no-op (the renderer owns the depth pass).
        let mut node = DirectionalLightNode::new(directional(
            1,
            Color::WHITE,
            1.0,
            Vector3::new(0.0, 10.0, 0.0),
        ));
        let mut context = LightingContext::new();
        node.analytic.setup_shadow(&mut context);
        assert_eq!(node.analytic.shadow_factor, 1.0);
    }

    // ── cross-cutting ────────────────────────────────────────────────────────

    #[test]
    fn shadow_nodes_are_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<ShadowMapType>();
        assert_send_sync::<ShadowSampler>();
        assert_send_sync::<ShadowSamplingNode>();
        assert_send_sync::<CsmSplitMode>();
        assert_send_sync::<CsmShadowNode>();
    }

    #[test]
    fn shadow_bind_group_constants_match_contract() {
        assert_eq!(SHADOW_UNIFORM_BINDING, 5);
        assert_eq!(SHADOW_MAP_BINDING, 10);
        assert_eq!(SHADOW_SAMPLER_BINDING, 11);
        assert_eq!(EPSILON, 1e-6);
    }

    #[test]
    fn shadow_sampling_wgsl_library_is_embedded() {
        // The shared helpers are emitted verbatim (1:1 with the CPU reference).
        let source = ShadowSamplingNode::new().emit_wgsl();
        assert!(source.contains("fn view_z_to_orthographic_depth("), "{source}");
        assert!(source.contains("fn view_z_to_logarithmic_depth("), "{source}");
        assert!(
            source.contains("fract(52.9829189 * fract(dot(position, vec2<f32>(0.06711056, 0.00583715))))"),
            "{source}"
        );
        assert!(source.contains("let golden_angle = 2.399963229728653;"), "{source}");
        assert!(source.contains("1.0 - y"), "{source}"); // the WebGPU y flip
    }
}
