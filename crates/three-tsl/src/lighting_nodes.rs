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
//! | [`LightProbeNode`], [`light_probe_irradiance`] | `lighting/LightProbeNode.js` |
//! | [`get_distance_attenuation`] | `lighting/LightUtils.js` (`getDistanceAttenuation`) |
//! | [`brdf_lambert`] | `functions/BSDF/BRDF_Lambert.js` |
//! | [`ltc_evaluate`], [`ltc_uv`], [`ltc_evaluate_volume`] | `functions/BSDF/LTC.js` |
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
//!
//! The WGSL emitter (`wgsl.rs`, agent 30) consumes the same data tuples when
//! lowering `Node::Lighting`; nothing in this module emits strings.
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
//! # Documented deviations (no contract amendment required)
//!
//! * **Shadows.** `ShadowNode.js` is not part of this task. The
//!   [`AnalyticLightNode::setup_shadow`] hook is a no-op; the renderer
//!   (three-wgpu) evaluates shadow maps and writes the resulting factor into
//!   [`AnalyticLightNode::shadow_factor`] (default `1.0`), which every direct
//!   light multiplies into its color — exactly the upstream
//!   `colorNode.mul(shadowNode)` wiring.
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

use three_math::math_utils::{clamp, smoothstep as math_smoothstep};
use three_math::{Color, Matrix3, Matrix4, SphericalHarmonics3, Vector2, Vector3, Vector4};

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

    let attenuation = get_distance_attenuation(
        light_distance,
        cutoff_distance,
        decay_exponent,
    );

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
        basis.set(
            t1.x, t2.x, n.x,
            t1.y, t2.y, n.y,
            t1.z, t2.z, n.z,
        );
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
        vector_form_factor = vector_form_factor
            .add(&ltc_edge_vector_form_factor(coords0, coords1));
        vector_form_factor = vector_form_factor
            .add(&ltc_edge_vector_form_factor(coords1, coords2));
        vector_form_factor = vector_form_factor
            .add(&ltc_edge_vector_form_factor(coords2, coords3));
        vector_form_factor = vector_form_factor
            .add(&ltc_edge_vector_form_factor(coords3, coords0));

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
        vector_form_factor = vector_form_factor
            .add(&ltc_edge_vector_form_factor(coords0, coords1));
        vector_form_factor = vector_form_factor
            .add(&ltc_edge_vector_form_factor(coords1, coords2));
        vector_form_factor = vector_form_factor
            .add(&ltc_edge_vector_form_factor(coords2, coords3));
        vector_form_factor = vector_form_factor
            .add(&ltc_edge_vector_form_factor(coords3, coords0));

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
        m_inv.set(
            t1.x, 0.0, t1.z,
            0.0, 1.0, 0.0,
            t1.y, 0.0, t1.w,
        );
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
pub fn light_probe_irradiance(
    sh: &SphericalHarmonics3,
    normal: &Vector3,
    intensity: f32,
) -> Color {
    let mut irradiance = Vector3::ZERO;
    sh.get_irradiance_at(normal, &mut irradiance);
    color_mul_scalar(Color::new_rgb(irradiance.x, irradiance.y, irradiance.z), intensity)
}

/// Spherical-harmonics radiance (upstream `SphericalHarmonics3.getAt`).
///
/// `normal` is assumed to be unit length. The result is scaled by `intensity`.
#[must_use]
pub fn light_probe_radiance(
    sh: &SphericalHarmonics3,
    normal: &Vector3,
    intensity: f32,
) -> Color {
    let mut radiance = Vector3::ZERO;
    sh.get_at(normal, &mut radiance);
    color_mul_scalar(Color::new_rgb(radiance.x, radiance.y, radiance.z), intensity)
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
        let diffuse = color_mul(diffuse_irradiance, brdf_lambert(context.diffuse_contribution));
        context.add_indirect_diffuse(diffuse);

        // Uniform-environment approximation: the radiance accumulated by the
        // ambient / hemisphere / probe nodes is the indirect specular term.
        context.add_indirect_specular(context.radiance);
    }

    fn direct_rect_area(&self, data: DirectRectAreaLightData, context: &mut LightingContext) {
        let corners = rect_area_corners(
            &data.light_position,
            &data.half_width,
            &data.half_height,
        );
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
        let fresnel = data.ltc.fresnel(context.specular_color, context.specular_f90);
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
    fn setup_direct_rect_area(&self, _context: &mut LightingContext) -> Option<DirectRectAreaLightData> {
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
    /// [`AnalyticLightNode::setup_shadow`].
    pub shadow_factor: f32,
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
        };
        node.update_color();
        node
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
    /// Shadow-node construction and shadow-map evaluation are owned by
    /// three-wgpu; this hook is a no-op until then. The renderer writes the
    /// evaluated factor into [`AnalyticLightNode::shadow_factor`].
    pub fn setup_shadow(&mut self, _context: &mut LightingContext) {}

    /// Frees the shadow state (upstream `disposeShadow`).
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
        self.light
            .world_position()
            .apply_matrix4(view_matrix)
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

    fn setup(&self, context: &mut LightingContext, _model: &dyn LightModel) {
        let color_node = self.analytic.color;

        context.add_irradiance(color_node);

        // A uniform environment reflects its irradiance / PI at any roughness
        let radiance = color_div_scalar(color_node, PI);

        context.indirect_radiance(|_, _| radiance);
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
        let light_direction = self.analytic.light_target_direction(&context.camera_view_matrix);
        let light_color = color_mul_scalar(
            self.analytic.color,
            self.analytic.shadow_factor,
        );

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
        let color = color_mul_scalar(
            self.analytic.color,
            self.analytic.shadow_factor,
        );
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
        let light_target_direction =
            self.analytic
                .light_target_direction(&context.camera_view_matrix);
        let angle_cos = light_direction.dot(&light_target_direction);

        let spot_attenuation = self.get_spot_attenuation(angle_cos);

        let light_distance = light_vector.length();

        let light_attenuation = get_distance_attenuation(
            light_distance,
            self.cutoff_distance,
            self.decay_exponent,
        );

        let mut light_color = color_mul_scalar(
            self.analytic.color,
            self.analytic.shadow_factor,
        );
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
        color_lerp(
            self.ground_color,
            self.analytic.color,
            hemi_diffuse_weight,
        )
    }

    /// GGX prefiltering of a sharp sky/ground horizon (upstream `radianceAt`).
    ///
    /// Student-t marginal at low roughness, cosine irradiance at
    /// `roughness = 1`. `pixel_half_width` is the box-filter footprint
    /// (`vec2(dFdx(dotRL), dFdy(dotRL)).length() * 0.5` in WGSL); CPU
    /// evaluation passes `0.0` (point sample).
    #[must_use]
    pub fn radiance_at(
        &self,
        direction: Vector3,
        roughness: f32,
        pixel_half_width: f32,
    ) -> Color {
        let alpha = pow2(roughness);
        let t = alpha * 2.0 / (alpha + 1.0);
        let dot_rl = direction.dot(&self.light_direction);

        // Box filtered over the pixel footprint, so the horizon doesn't alias on smooth surfaces
        let lobe_width2 = pow2(t) * one_minus(pow2(dot_rl));
        let upper = pow2(dot_rl + pixel_half_width) + lobe_width2;
        let lower = pow2(dot_rl - pixel_half_width) + lobe_width2;
        let upper = upper.sqrt();
        let lower = lower.sqrt();
        let hemi_specular_weight =
            saturate(dot_rl / js_max(upper + lower, 2e-4) + 0.5);

        color_div_scalar(
            color_lerp(
                self.ground_color,
                self.analytic.color,
                hemi_specular_weight,
            ),
            PI,
        )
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

    fn setup(&self, context: &mut LightingContext, _model: &dyn LightModel) {
        let irradiance = self.irradiance(context.normal_world);
        context.add_irradiance(irradiance);

        context.indirect_radiance(|direction: Vector3, roughness: f32| {
            self.radiance_at(direction, roughness, 0.0)
        });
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

            self.half_width =
                Vector3::new(width * 0.5, 0.0, 0.0).apply_matrix4(&rotation);
            self.half_height =
                Vector3::new(0.0, height * 0.5, 0.0).apply_matrix4(&rotation);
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
        let light_position =
            self.analytic
                .light_view_position(&context.camera_view_matrix);

        let half_width = transform_vector4_xyz(
            &context.camera_view_matrix,
            &self.half_width,
        );
        let half_height = transform_vector4_xyz(
            &context.camera_view_matrix,
            &self.half_height,
        );

        Some(DirectRectAreaLightData {
            light_color: color_mul_scalar(
                self.analytic.color,
                self.analytic.shadow_factor,
            ),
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
            let irradiance = light_probe_irradiance(
                &sh,
                &context.normal_world,
                self.analytic.light.intensity,
            );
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
                .position(|node| {
                    node.light_id() == light.id && node.is_analytic_light_node()
                });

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
    pub fn setup(
        &mut self,
        context: &mut LightingContext,
        model: &dyn LightModel,
    ) -> Color {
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
// Tests
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;
    use std::mem::size_of;
    use three_math::{Matrix4, SphericalHarmonics3, Vector3};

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

    fn point(id: u32, color: Color, intensity: f32, position: Vector3, distance: f32, decay: f32) -> Light {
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

    fn rect_area(
        id: u32,
        color: Color,
        intensity: f32,
        width: f32,
        height: f32,
    ) -> Light {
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

        let data = node.setup_direct(&mut context).expect("directional direct data");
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
        let mut light = directional(
            1,
            Color::WHITE,
            1.0,
            Vector3::new(0.0, 0.0, 10.0),
        );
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
        let node = PointLightNode::new(point(
            1,
            Color::WHITE,
            1.0,
            Vector3::ZERO,
            0.0,
            2.0,
        ));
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
        let expected = Color::new_rgb(
            0.886227 * 2.0,
            0.886227 * 4.0,
            0.886227 * 6.0,
        );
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
            directional(
                3,
                Color::WHITE,
                1.0,
                Vector3::new(0.0, 10.0, 0.0),
            ),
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
        assert_color_approx(
            context.irradiance,
            Color::new_rgb(1.0, 1.0, 0.0),
            1e-6,
        );
    }

    #[test]
    fn lights_node_light_probe_irradiance_is_added_once() {
        let mut lights_node = lights(vec![ambient(1, Color::new_rgb(1.0, 0.0, 0.0), 1.0)]);
        let mut context = LightingContext::new();
        context.light_probe_irradiance = Some(Color::new_rgb(0.0, 0.0, 1.0));
        lights_node.setup(&mut context, &LambertLightingModel);
        assert_color_approx(
            context.irradiance,
            Color::new_rgb(1.0, 0.0, 1.0),
            1e-6,
        );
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
        assert_color_approx(context.total_specular(), Color::new_rgb(0.0, 0.0, 1.0), 1e-6);
        assert_color_approx(context.outgoing_light(), Color::new_rgb(1.0, 1.0, 1.0), 1e-6);
    }

    #[test]
    fn lighting_context_backdrop_mix() {
        let mut context = LightingContext::new();
        context.direct_diffuse = Color::new_rgb(1.0, 1.0, 0.0);
        context.backdrop = Some(Color::BLACK);
        context.backdrop_alpha = Some(0.5);
        assert_color_approx(
            context.total_diffuse(),
            Color::new_rgb(0.5, 0.5, 0.0),
            1e-6,
        );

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
            LightKind::Point { distance: 0.0, decay: 2.0 },
            LightKind::Point { distance: 0.0, decay: 2.0 }
        );
        assert!(matches!(LightKind::Spot { distance: 0.0, angle: PI / 3.0, penumbra: 0.0, decay: 2.0 }, LightKind::Spot { .. }));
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

        let hemisphere = Light::new(LightKind::Hemisphere { ground_color: Color::BLACK });
        assert!(light_node_for(&hemisphere).as_any().is::<HemisphereLightNode>());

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
        let (direction, color) = direct_point_light(Color::WHITE, Vector3::new(0.0, 0.0, 5.0), 0.0, 2.0);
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
        assert_eq!(bytemuck::bytes_of(&sh).len(), size_of::<SphericalHarmonics3>());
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
            directional(
                3,
                Color::WHITE,
                1.0,
                Vector3::new(0.0, 10.0, 0.0),
            ),
            point(
                4,
                Color::WHITE,
                1.0,
                Vector3::new(0.0, 0.0, 5.0),
                0.0,
                2.0,
            ),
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
}
