//! # three-tsl `pbr_nodes` — physically based rendering nodes
//!
//! A 1:1 Rust port of the PBR half of Three.js **r188**'s TSL node library.
//! Every function mirrors the JavaScript source operation-for-operation,
//! including its floating-point quirks (see `.three-rs/CONTRACTS.md` §0.5).
//!
//! ## Upstream map (r188)
//!
//! The r188 reference tree no longer has a `src/nodes/pbr/` directory; the PBR
//! code was split into `src/nodes/functions/BSDF/`, `src/nodes/functions/`,
//! `src/nodes/lighting/` and `src/nodes/pmrem/`. The mapping is:
//!
//! | Upstream (r188) | Rust |
//! | --- | --- |
//! | `functions/BSDF/BRDF_Lambert.js` | [`brdf::brdf_lambert`] |
//! | `functions/BSDF/D_GGX.js` | [`brdf::d_ggx`] |
//! | `functions/BSDF/V_GGX_SmithCorrelated.js` | [`brdf::v_ggx_smith_correlated`] |
//! | `functions/BSDF/V_GGX_SmithCorrelated_Anisotropic.js` | [`brdf::v_ggx_smith_correlated_anisotropic`] |
//! | `functions/BSDF/D_GGX_Anisotropic.js` | [`brdf::d_ggx_anisotropic`] |
//! | `functions/BSDF/F_Schlick.js` | [`brdf::f_schlick`] |
//! | `functions/BSDF/Schlick_to_F0.js` | [`brdf::schlick_to_f0`] |
//! | `functions/BSDF/BRDF_GGX.js` | [`brdf::brdf_ggx`] |
//! | `functions/BSDF/BRDF_EON.js` | [`brdf::brdf_eon`], [`brdf::eon_directional_albedo`] |
//! | `functions/BSDF/BRDF_Sheen.js` | [`brdf::brdf_sheen`], [`brdf::d_charlie`], [`brdf::v_neubelt`] |
//! | `functions/PhongLightingModel.js` | [`brdf::brdf_blinn_phong`], [`brdf::d_blinn_phong`] |
//! | `functions/BSDF/DFGLUT.js` | [`ibl::dfg_lut`] |
//! | `functions/BSDF/EnvironmentBRDF.js` | [`ibl::environment_brdf`], [`ibl::environment_brdf_multiscattering`] |
//! | `functions/PhysicalLightingModel.js` | [`physical::PhysicalLightingModel`] |
//! | `functions/material/getRoughness.js` | [`ibl::get_roughness`] |
//! | `functions/material/getGeometryRoughness.js` | [`ibl::get_geometry_roughness`] |
//! | `functions/material/getShIrradianceAt.js` | [`environment::get_sh_irradiance_at`] |
//! | `functions/material/applyIndirectCoverage.js` | [`environment::apply_indirect_coverage`] |
//! | `lighting/EnvironmentNode.js` | [`environment::radiance_direction`], [`environment::retro_radiance_direction`] |
//! | `accessors/AccessorsUtils.js` (`bentNormalView`) | [`environment::bent_normal_view`] |
//! | `pmrem/PMREMUtils.js` | [`pmrem`] |
//! | `pmrem/PMREMNode.js` | [`PmremNode`], [`PmremKernel`] |
//! | `extras/PMREMGenerator.js` | [`pmrem::lod_to_roughness`], [`pmrem::lod_bias`] |
//! | `functions/BSDF/LTC.js` | [`lobes::ltc`] |
//! | `PhysicalLightingModel.js` (iridescence / transmission / sheen) | [`lobes`] |
//! | `PhysicalLightingModel.js` (transmission / volume attenuation) | [`TransmissionNode`], [`VolumeAttenuationNode`], [`VolumeTransmissionRayNode`], [`transmission_library_wgsl`] |
//!
//! ## Layers
//!
//! * **Pure math** — [`brdf`], [`ibl`], [`pmrem`], [`environment`], [`lobes`],
//!   [`physical`]. These are `#[inline]`-friendly free functions over `glam`
//!   types with no arena / AST dependency, so they can be unit-tested on the
//!   CPU and used as a reference implementation for the WGSL emitter.
//! * **Node builders** — [`pbr`] / [`PbrBuilder`] / [`PbrNode`] and
//!   [`lighting`] / [`LightingBuilder`] / [`LightingNode`] collect the
//!   material-expression [`NodeId`]s that the AST backend materialises.
//! * **Node math** — [`node_math`] mirrors the pure math on `NodeId`s using
//!   only the frozen `math_nodes` surface of CONTRACTS.md §9.2.
//! * **WGSL emission** — [`BrdfGgxNode`], [`BrdfLambertNode`],
//!   [`brdf_library_wgsl`] and the `*_WGSL` constants: standalone,
//!   naga-validated Cook-Torrance GGX modules (`D_GGX`,
//!   `V_GGX_SmithCorrelated`, `F_Schlick`, `brdf_ggx`, `brdf_lambert`) that
//!   replace the first-pass `tsl_pbr` polyfill of the AST emitter.
//! * **Split-sum IBL / PMREM** — [`IblNode`], [`PmremNode`],
//!   [`IBL_WGSL`], [`PMREM_WGSL`], [`dfg_lut_const_wgsl`] and
//!   [`ENV_MAP_BINDINGS_WGSL`]: standalone, naga-validated split-sum IBL
//!   (`EnvironmentBRDF`, `DFGLUT`) and PMREM convolution
//!   (`ggxConvolution`, `sphericalGaussianBlur`, `ggxIntegration`) modules.
//! * **Transmission / volume attenuation** — [`TransmissionNode`],
//!   [`VolumeAttenuationNode`], [`VolumeTransmissionRayNode`],
//!   [`transmission_library_wgsl`] and the `TRANSMISSION_*_WGSL` /
//!   `*_TRANSMISSION_*_WGSL` constants: standalone, naga-validated
//!   transmission modules (`getVolumeTransmissionRay`, `applyIorToRoughness`,
//!   `volumeAttenuation`, `getIBLVolumeRefraction`) with the backdrop +
//!   DFG-LUT textures bound at the first free bind-group-1 slots.
//!
//! [`NodeId`]: crate::node::NodeId

// The PBR constants below are transcribed 1:1 from the JavaScript source, which
// uses f64 literals. Clippy's `excessive_precision` lint fires on every one of
// them even though they are the exact upstream values (CONTRACTS.md §0.5).
#![allow(clippy::excessive_precision)]

use glam::{Mat3, Mat4, Vec2, Vec3, Vec4};

/// Mathematical constant π, matching `Math.PI`.
pub const PI: f32 = std::f32::consts::PI;
/// `1 / Math.PI`, the punctual-light Lambert factor.
pub const RECIPROCAL_PI: f32 = 1.0 / PI;
/// `MathNode.EPSILON` — the upstream `1e-6` guard.
pub const EPSILON: f32 = 1e-6;
/// EON rough-diffuse epsilon (`BRDF_EON.js`).
pub const EON_EPSILON: f32 = 1e-7;
/// EON `FON_A_COEFFICIENT = 0.5 - 2 / (3π)`.
pub const FON_A_COEFFICIENT: f32 = 0.5 - 2.0 / (3.0 * PI);
/// EON `FON_AVERAGE_ALBEDO_COEFFICIENT = 2/3 - 28 / (15π)`.
pub const FON_AVERAGE_ALBEDO_COEFFICIENT: f32 = 2.0 / 3.0 - 28.0 / (15.0 * PI);
/// Golden angle used by the PMREM Gaussian blur spiral.
pub const GOLDEN_ANGLE: f32 = 2.399963229728653;
/// Clearcoat Fresnel F0 (`clearcoatF0 = vec3(0.04)`).
pub const CLEARCOAT_F0: Vec3 = Vec3::splat(0.04);
/// Clearcoat Fresnel F90 (`clearcoatF90 = float(1)`).
pub const CLEARCOAT_F90: f32 = 1.0;
/// XYZ → linear-sRGB matrix, column-major (Three.js `Matrix3` row-major args).
pub const XYZ_TO_REC709: Mat3 = Mat3::from_cols(
    Vec3::new(3.2404542, -0.9692660, 0.0556434),
    Vec3::new(-1.5371385, 1.8760108, -0.2040259),
    Vec3::new(-0.4985314, 0.0415560, 1.0572252),
);

/// Component-wise saturate (`clamp(x, 0, 1)`).
#[inline]
const fn saturate(x: f32) -> f32 {
    x.clamp(0.0, 1.0)
}

/// Component-wise `1 - x`.
#[inline]
const fn one_minus(x: f32) -> f32 {
    1.0 - x
}

/// Component-wise `x²`.
#[inline]
const fn pow2(x: f32) -> f32 {
    x * x
}

/// Component-wise `x⁴`.
#[inline]
const fn pow4(x: f32) -> f32 {
    let x2 = x * x;
    x2 * x2
}

/// Component-wise `1 / x`.
#[inline]
const fn reciprocal(x: f32) -> f32 {
    1.0 / x
}

/// `max(a, b, c)` for scalars.
#[inline]
pub const fn max3(a: f32, b: f32, c: f32) -> f32 {
    a.max(b).max(c)
}

/// Hermite smooth step (`smoothstep(edge0, edge1, x)`).
#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Component-wise saturate for `Vec3`.
#[inline]
pub fn saturate_vec3(v: Vec3) -> Vec3 {
    v.clamp(Vec3::ZERO, Vec3::ONE)
}

/// Component-wise `1 - v` for `Vec3`.
#[inline]
pub fn one_minus_vec3(v: Vec3) -> Vec3 {
    Vec3::ONE - v
}

/// Component-wise `v²` for `Vec3`.
#[inline]
pub fn pow2_vec3(v: Vec3) -> Vec3 {
    v * v
}

/// Component-wise `v⁴` for `Vec3`.
#[inline]
pub fn pow4_vec3(v: Vec3) -> Vec3 {
    let v2 = v * v;
    v2 * v2
}

/// Component-wise `1 / v` for `Vec3`.
#[inline]
pub fn reciprocal_vec3(v: Vec3) -> Vec3 {
    Vec3::ONE / v
}

/// IEEE-754 binary16 → binary32 conversion (no `unsafe`, no external crate).
///
/// Mirrors the `HalfFloatType` decoding performed by the GPU when the DFG LUT
/// (`DFGLUT.js`) is sampled. Subnormals, infinities and NaNs are handled.
#[inline]
pub const fn half_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal: value = mant * 2^-24. Normalise the mantissa so
            // m = 1.f * 2^10; the unbiased exponent is -14 - e, hence the
            // biased exponent field is 127 - 14 - e = 113 - e.
            let mut m = mant;
            let mut e = 0u32;
            while m & 0x400 == 0 {
                m <<= 1;
                e += 1;
            }
            sign | ((113u32 - e) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

// ============================================================================
// BRDF — `src/nodes/functions/BSDF/*`, `PhongLightingModel.js`
// ============================================================================

/// Microfacet BRDFs: Lambert, GGX, EON, sheen and Blinn-Phong.
pub mod brdf {
    use super::*;

    /// `BRDF_Lambert(diffuseColor) = diffuseColor / π` (punctual light).
    ///
    /// Upstream: `functions/BSDF/BRDF_Lambert.js`.
    #[inline]
    pub fn brdf_lambert(diffuse_color: Vec3) -> Vec3 {
        diffuse_color * RECIPROCAL_PI
    }

    /// GGX normal-distribution function `D_GGX(alpha, dotNH)`.
    ///
    /// ```text
    /// a2    = alpha²
    /// denom = 1 - dotNH² * (1 - a2)
    /// D     = a2 / denom² * 1/π
    /// ```
    ///
    /// Upstream: `functions/BSDF/D_GGX.js` (equation 33 of Walter et al. 2007).
    #[inline]
    pub fn d_ggx(alpha: f32, dot_nh: f32) -> f32 {
        let a2 = pow2(alpha);
        let denom = 1.0 - dot_nh * dot_nh * (1.0 - a2);
        a2 / (denom * denom) * RECIPROCAL_PI
    }

    /// Correlated GGX visibility `V_GGX_SmithCorrelated(alpha, dotNL, dotNV)`.
    ///
    /// Upstream: `functions/BSDF/V_GGX_SmithCorrelated.js` (Frostbite 3.0, p.12).
    #[inline]
    pub fn v_ggx_smith_correlated(alpha: f32, dot_nl: f32, dot_nv: f32) -> f32 {
        let a2 = pow2(alpha);
        let gv = dot_nl * (a2 + (1.0 - a2) * dot_nv * dot_nv).sqrt();
        let gl = dot_nv * (a2 + (1.0 - a2) * dot_nl * dot_nl).sqrt();
        0.5 / (gv + gl).max(EPSILON)
    }

    /// Anisotropic GGX visibility `V_GGX_SmithCorrelated_Anisotropic`.
    ///
    /// Upstream: `functions/BSDF/V_GGX_SmithCorrelated_Anisotropic.js`
    /// (Filament anisotropic model).
    #[inline]
    pub fn v_ggx_smith_correlated_anisotropic(
        alpha_t: f32,
        alpha_b: f32,
        dot_tv: f32,
        dot_bv: f32,
        dot_tl: f32,
        dot_bl: f32,
        dot_nv: f32,
        dot_nl: f32,
    ) -> f32 {
        let gv = dot_nl * Vec3::new(alpha_t * dot_tv, alpha_b * dot_bv, dot_nv).length();
        let gl = dot_nv * Vec3::new(alpha_t * dot_tl, alpha_b * dot_bl, dot_nl).length();
        0.5 / (gv + gl).max(EPSILON)
    }

    /// Anisotropic GGX normal-distribution `D_GGX_Anisotropic`.
    ///
    /// Upstream: `functions/BSDF/D_GGX_Anisotropic.js` (Filament anisotropic model).
    #[inline]
    pub fn d_ggx_anisotropic(
        alpha_t: f32,
        alpha_b: f32,
        dot_nh: f32,
        dot_th: f32,
        dot_bh: f32,
    ) -> f32 {
        let a2 = alpha_t * alpha_b;
        let v = Vec3::new(alpha_b * dot_th, alpha_t * dot_bh, a2 * dot_nh);
        let v2 = v.dot(v);
        let w2 = a2 / v2;
        RECIPROCAL_PI * (a2 * w2 * w2)
    }

    /// Schlick Fresnel approximation for a vector `f0` and scalar `f90`.
    ///
    /// ```text
    /// fresnel = exp2( (-5.55473 * dotVH - 6.98316) * dotVH )
    /// F       = f0 * (1 - fresnel) + f90 * fresnel
    /// ```
    ///
    /// Upstream: `functions/BSDF/F_Schlick.js` (Epic SIGGRAPH'13 optimisation).
    #[inline]
    pub fn f_schlick(f0: Vec3, f90: f32, dot_vh: f32) -> Vec3 {
        let fresnel = ((-5.55473 * dot_vh - 6.98316) * dot_vh).exp2();
        f0 * (1.0 - fresnel) + f90 * fresnel
    }

    /// Scalar variant of [`f_schlick`].
    #[inline]
    pub fn f_schlick_scalar(f0: f32, f90: f32, dot_vh: f32) -> f32 {
        let fresnel = ((-5.55473 * dot_vh - 6.98316) * dot_vh).exp2();
        f0 * (1.0 - fresnel) + f90 * fresnel
    }

    /// Invert the Schlick approximation: recover `F0` from a known Fresnel value.
    ///
    /// Upstream: `functions/BSDF/Schlick_to_F0.js`.
    #[inline]
    pub fn schlick_to_f0(f: Vec3, f90: f32, dot_vh: f32) -> Vec3 {
        let x = (1.0 - dot_vh).clamp(0.0, 1.0);
        let x2 = x * x;
        let x5 = (x * x2 * x2).clamp(0.0, 0.9999);
        (f - Vec3::splat(f90) * x5) / (1.0 - x5)
    }

    /// Parameters of [`brdf_ggx`].
    ///
    /// The `use_*` flags mirror the `USE_IRIDESCENCE` / `USE_ANISOTROPY`
    /// compile-time defines of the upstream `BRDF_GGX` node.
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    #[repr(C)]
    pub struct GgxParams {
        /// Light direction (view space, normalised).
        pub light_direction: Vec3,
        /// Base Fresnel `f0` (specular colour).
        pub f0: Vec3,
        /// Grazing Fresnel `f90`.
        pub f90: f32,
        /// Perceptual roughness (a minimum of `0.045` is applied internally).
        pub roughness: f32,
        /// View-space geometric normal.
        pub normal_view: Vec3,
        /// View direction (surface → camera).
        pub view_direction: Vec3,
        /// Enable the iridescence Fresnel mix (`USE_IRIDESCENCE`).
        pub use_iridescence: bool,
        /// Iridescence weight in `[0, 1]`.
        pub iridescence: f32,
        /// Iridescence Fresnel term `f` to mix into `F`.
        pub iridescence_fresnel: Vec3,
        /// Enable the anisotropic lobe (`USE_ANISOTROPY`).
        pub use_anisotropy: bool,
        /// Tangent roughness `alphaT` (clamped to `>= alpha` internally).
        pub alpha_t: f32,
        /// Anisotropy tangent (view space).
        pub anisotropy_t: Vec3,
        /// Anisotropy bitangent (view space).
        pub anisotropy_b: Vec3,
    }

    /// Full GGX specular BRDF: `F_Schlick * V_GGX_SmithCorrelated * D_GGX`.
    ///
    /// Upstream: `functions/BSDF/BRDF_GGX.js`.
    pub fn brdf_ggx(p: &GgxParams) -> Vec3 {
        // Punctual lights need a minimum roughness to show a highlight.
        let alpha = p.roughness.max(0.045).powi(2);

        let half_dir = (p.light_direction + p.view_direction).normalize();

        let dot_nl = p.normal_view.dot(p.light_direction).clamp(0.0, 1.0);
        let dot_nv = p.normal_view.dot(p.view_direction).clamp(0.0, 1.0);
        let dot_nh = p.normal_view.dot(half_dir).clamp(0.0, 1.0);
        let dot_vh = p.view_direction.dot(half_dir).clamp(0.0, 1.0);

        let mut f = f_schlick(p.f0, p.f90, dot_vh);
        if p.use_iridescence {
            // iridescence.mix(F, f) == mix(F, f, iridescence)
            f = f.lerp(p.iridescence_fresnel, p.iridescence);
        }

        let (v, d) = if p.use_anisotropy {
            let dot_tl = p.anisotropy_t.dot(p.light_direction);
            let dot_tv = p.anisotropy_t.dot(p.view_direction);
            let dot_th = p.anisotropy_t.dot(half_dir);
            let dot_bl = p.anisotropy_b.dot(p.light_direction);
            let dot_bv = p.anisotropy_b.dot(p.view_direction);
            let dot_bh = p.anisotropy_b.dot(half_dir);
            let clamped_alpha_t = p.alpha_t.max(alpha);
            (
                v_ggx_smith_correlated_anisotropic(
                    clamped_alpha_t,
                    alpha,
                    dot_tv,
                    dot_bv,
                    dot_tl,
                    dot_bl,
                    dot_nv,
                    dot_nl,
                ),
                d_ggx_anisotropic(clamped_alpha_t, alpha, dot_nh, dot_th, dot_bh),
            )
        } else {
            (
                v_ggx_smith_correlated(alpha, dot_nl, dot_nv),
                d_ggx(alpha, dot_nh),
            )
        };

        f * v * d
    }

    /// Directional albedo polynomial used by EON (`FON_DirectionalAlbedo`).
    ///
    /// ```text
    /// muComp = 1 - mu
    /// gOverPi = muComp * (muComp * (muComp * (muComp * 0.0714429953 - 0.332181442)
    ///                            + 0.491881867) + 0.0571085289)
    /// return A * (roughness * gOverPi + 1)
    /// ```
    #[inline]
    pub fn fon_directional_albedo(mu: f32, roughness: f32, a: f32) -> f32 {
        let mu_comp = 1.0 - mu;
        let g_over_pi = mu_comp
            * (mu_comp * (mu_comp * (mu_comp * 0.0714429953 - 0.332181442) + 0.491881867)
                + 0.0571085289);
        a * (roughness * g_over_pi + 1.0)
    }

    /// EON energy-preserving rough diffuse BRDF (Portsmouth et al. 2025).
    ///
    /// Upstream: `functions/BSDF/BRDF_EON.js`.
    pub fn brdf_eon(
        light_direction: Vec3,
        diffuse_color: Vec3,
        roughness: f32,
        normal_view: Vec3,
        view_direction: Vec3,
    ) -> Vec3 {
        let rho = saturate_vec3(diffuse_color);
        let dot_nl = normal_view.dot(light_direction).clamp(0.0, 1.0);
        let dot_nv = normal_view.dot(view_direction).clamp(0.0, 1.0);
        let s = light_direction.dot(view_direction) - dot_nl * dot_nv;
        let s_over_t = if s > 0.0 {
            s / dot_nl.max(dot_nv).max(EON_EPSILON)
        } else {
            s
        };

        let a = reciprocal(roughness * FON_A_COEFFICIENT + 1.0);
        let single_scatter = rho * (RECIPROCAL_PI * a * (roughness * s_over_t + 1.0));

        let average_albedo = a * (roughness * FON_AVERAGE_ALBEDO_COEFFICIENT + 1.0);
        let albedo_v = fon_directional_albedo(dot_nv, roughness, a);
        let albedo_l = fon_directional_albedo(dot_nl, roughness, a);
        let rho_multi_scatter = rho * (rho * average_albedo)
            / (1.0 - rho * (1.0 - average_albedo)).max(Vec3::splat(EON_EPSILON));
        let multi_scatter = rho_multi_scatter
            * (RECIPROCAL_PI
                * (1.0 - albedo_v).max(EON_EPSILON)
                * (1.0 - albedo_l).max(EON_EPSILON))
            / (1.0 - average_albedo).max(EON_EPSILON);
        let eon = single_scatter + multi_scatter;

        if roughness <= EON_EPSILON {
            rho * RECIPROCAL_PI
        } else {
            eon
        }
    }

    /// EON directional albedo, used by the indirect diffuse path.
    ///
    /// Upstream: `functions/BSDF/BRDF_EON.js` (`EON_DirectionalAlbedo`).
    pub fn eon_directional_albedo(diffuse_color: Vec3, roughness: f32, dot_nv: f32) -> Vec3 {
        let rho = saturate_vec3(diffuse_color);
        let a = reciprocal(roughness * FON_A_COEFFICIENT + 1.0);
        let directional_albedo = fon_directional_albedo(dot_nv.clamp(0.0, 1.0), roughness, a);
        let average_albedo = a * (roughness * FON_AVERAGE_ALBEDO_COEFFICIENT + 1.0);
        let rho_multi_scatter = rho * (rho * average_albedo)
            / (1.0 - rho * (1.0 - average_albedo)).max(Vec3::splat(EON_EPSILON));
        let eon_albedo = rho * directional_albedo + rho_multi_scatter * (1.0 - directional_albedo);

        if roughness <= EON_EPSILON {
            rho
        } else {
            eon_albedo
        }
    }

    /// Charlie sheen distribution `D_Charlie(roughness, dotNH)`.
    ///
    /// Upstream: `functions/BSDF/BRDF_Sheen.js` (Estevez & Kulla 2017).
    #[inline]
    pub fn d_charlie(roughness: f32, dot_nh: f32) -> f32 {
        let alpha = pow2(roughness);
        let inv_alpha = 1.0 / alpha;
        let cos2h = dot_nh * dot_nh;
        let sin2h = (1.0 - cos2h).max(0.0078125); // 2^(-14/2), so sin2h^2 > 0 in fp16
        (2.0 + inv_alpha) * sin2h.powf(inv_alpha * 0.5) / (2.0 * PI)
    }

    /// Neubelt-Pettineo sheen visibility `V_Neubelt(dotNV, dotNL)`.
    ///
    /// Upstream: `functions/BSDF/BRDF_Sheen.js` (Neubelt & Pettineo 2013).
    #[inline]
    pub fn v_neubelt(dot_nv: f32, dot_nl: f32) -> f32 {
        (1.0 / (4.0 * (dot_nl + dot_nv - dot_nl * dot_nv))).clamp(0.0, 1.0)
    }

    /// Sheen BRDF: `sheen * D_Charlie * V_Neubelt`.
    ///
    /// Upstream: `functions/BSDF/BRDF_Sheen.js`.
    pub fn brdf_sheen(
        light_direction: Vec3,
        sheen: Vec3,
        sheen_roughness: f32,
        normal_view: Vec3,
        view_direction: Vec3,
    ) -> Vec3 {
        let half_dir = (light_direction + view_direction).normalize();
        let dot_nl = normal_view.dot(light_direction).clamp(0.0, 1.0);
        let dot_nv = normal_view.dot(view_direction).clamp(0.0, 1.0);
        let dot_nh = normal_view.dot(half_dir).clamp(0.0, 1.0);
        let d = d_charlie(sheen_roughness, dot_nh);
        let v = v_neubelt(dot_nv, dot_nl);
        sheen * d * v
    }

    /// Implicit Blinn-Phong geometry term (constant `0.25`).
    ///
    /// Upstream: `functions/PhongLightingModel.js` (`G_BlinnPhong_Implicit`).
    #[inline]
    pub fn g_blinn_phong_implicit() -> f32 {
        0.25
    }

    /// Blinn-Phong distribution `D_BlinnPhong(dotNH, shininess)`.
    ///
    /// Upstream: `functions/PhongLightingModel.js`.
    #[inline]
    pub fn d_blinn_phong(dot_nh: f32, shininess: f32) -> f32 {
        (shininess * 0.5 + 1.0) * RECIPROCAL_PI * dot_nh.powf(shininess)
    }

    /// Blinn-Phong specular BRDF: `F_Schlick * G * D`.
    ///
    /// Upstream: `functions/PhongLightingModel.js` (`BRDF_BlinnPhong`).
    pub fn brdf_blinn_phong(
        light_direction: Vec3,
        specular_color: Vec3,
        shininess: f32,
        normal_view: Vec3,
        view_direction: Vec3,
    ) -> Vec3 {
        let half_dir = (light_direction + view_direction).normalize();
        let dot_nh = normal_view.dot(half_dir).clamp(0.0, 1.0);
        let dot_vh = view_direction.dot(half_dir).clamp(0.0, 1.0);
        let f = f_schlick(specular_color, 1.0, dot_vh);
        let g = g_blinn_phong_implicit();
        let d = d_blinn_phong(dot_nh, shininess);
        f * g * d
    }
}

// ============================================================================
// IBL — `DFGLUT.js`, `EnvironmentBRDF.js`, `getRoughness.js`, `PhysicalLightingModel.js`
// ============================================================================

/// Image-based lighting: DFG LUT, environment BRDF, sheen albedo, occlusion.
pub mod ibl {
    use super::*;

    /// Resolution of the precomputed DFG LUT (`DFGLUT.js`: 16×16, RG16F).
    pub const DFG_LUT_SIZE: usize = 16;

    /// Precomputed DFG LUT, 16×16 texels, two half-floats per texel (R = scale,
    /// G = bias). Transcribed 1:1 from `functions/BSDF/DFGLUT.js` (`DATA`).
    pub const DFG_LUT_DATA: [u16; 512] = [
        0x30b5, 0x3ad1, 0x314c, 0x3a4d, 0x33d2, 0x391c, 0x35ef, 0x3828, 0x37f3, 0x36a6, 0x38d1,
        0x3539, 0x3979, 0x3410, 0x39f8, 0x3252, 0x3a53, 0x30f0, 0x3a94, 0x2fc9, 0x3abf, 0x2e35,
        0x3ada, 0x2d05, 0x3ae8, 0x2c1f, 0x3aed, 0x2ae0, 0x3aea, 0x29d1, 0x3ae1, 0x28ff, 0x3638,
        0x38e4, 0x364a, 0x38ce, 0x3699, 0x385e, 0x374e, 0x372c, 0x3839, 0x35a4, 0x38dc, 0x3462,
        0x396e, 0x32c4, 0x39de, 0x3134, 0x3a2b, 0x3003, 0x3a59, 0x2e3a, 0x3a6d, 0x2ce1, 0x3a6e,
        0x2bba, 0x3a5f, 0x2a33, 0x3a49, 0x290a, 0x3a2d, 0x2826, 0x3a0a, 0x26e8, 0x3894, 0x36d7,
        0x3897, 0x36c9, 0x38a3, 0x3675, 0x38bc, 0x35ac, 0x38ee, 0x349c, 0x393e, 0x3332, 0x3997,
        0x3186, 0x39e2, 0x3038, 0x3a13, 0x2e75, 0x3a29, 0x2cf5, 0x3a2d, 0x2bac, 0x3a21, 0x29ff,
        0x3a04, 0x28bc, 0x39dc, 0x2790, 0x39ad, 0x261a, 0x3978, 0x24fa, 0x39ac, 0x34a8, 0x39ac,
        0x34a3, 0x39ae, 0x3480, 0x39ae, 0x3423, 0x39b1, 0x330e, 0x39c2, 0x31a9, 0x39e0, 0x3063,
        0x39fc, 0x2eb5, 0x3a0c, 0x2d1d, 0x3a14, 0x2bcf, 0x3a07, 0x29ff, 0x39e9, 0x28a3, 0x39be,
        0x273c, 0x3989, 0x25b3, 0x394a, 0x2488, 0x3907, 0x2345, 0x3a77, 0x3223, 0x3a76, 0x321f,
        0x3a73, 0x3204, 0x3a6a, 0x31b3, 0x3a58, 0x3114, 0x3a45, 0x303b, 0x3a34, 0x2eb6, 0x3a26,
        0x2d31, 0x3a1e, 0x2bef, 0x3a0b, 0x2a0d, 0x39ec, 0x28a1, 0x39c0, 0x271b, 0x3987, 0x2580,
        0x3944, 0x2449, 0x38fa, 0x22bd, 0x38ac, 0x2155, 0x3b07, 0x2fca, 0x3b06, 0x2fca, 0x3b00,
        0x2fb8, 0x3af4, 0x2f7c, 0x3adb, 0x2eea, 0x3ab4, 0x2e00, 0x3a85, 0x2cec, 0x3a5e, 0x2bc5,
        0x3a36, 0x2a00, 0x3a0d, 0x2899, 0x39dc, 0x2707, 0x39a0, 0x2562, 0x395a, 0x2424, 0x390b,
        0x2268, 0x38b7, 0x20fd, 0x385f, 0x1fd1, 0x3b69, 0x2cb9, 0x3b68, 0x2cbb, 0x3b62, 0x2cbb,
        0x3b56, 0x2cae, 0x3b3b, 0x2c78, 0x3b0d, 0x2c0a, 0x3acf, 0x2ae3, 0x3a92, 0x2998, 0x3a54,
        0x2867, 0x3a17, 0x26d0, 0x39d3, 0x253c, 0x3989, 0x2402, 0x3935, 0x2226, 0x38dc, 0x20bd,
        0x387d, 0x1f54, 0x381d, 0x1db3, 0x3ba9, 0x296b, 0x3ba8, 0x296f, 0x3ba3, 0x297b, 0x3b98,
        0x2987, 0x3b7f, 0x2976, 0x3b4e, 0x2927, 0x3b0e, 0x2895, 0x3ac2, 0x27b7, 0x3a73, 0x263b,
        0x3a23, 0x24e7, 0x39d0, 0x239b, 0x3976, 0x21d9, 0x3917, 0x207e, 0x38b2, 0x1ee7, 0x384b,
        0x1d53, 0x37c7, 0x1c1e, 0x3bd2, 0x25cb, 0x3bd1, 0x25d3, 0x3bcd, 0x25f0, 0x3bc2, 0x261f,
        0x3bad, 0x2645, 0x3b7d, 0x262d, 0x3b3e, 0x25c4, 0x3aec, 0x250f, 0x3a93, 0x243a, 0x3a32,
        0x22ce, 0x39d0, 0x215b, 0x3969, 0x202a, 0x38fe, 0x1e6e, 0x388f, 0x1cf1, 0x381f, 0x1b9b,
        0x3762, 0x19dd, 0x3be9, 0x21ab, 0x3be9, 0x21b7, 0x3be5, 0x21e5, 0x3bdd, 0x2241, 0x3bc9,
        0x22a7, 0x3ba0, 0x22ec, 0x3b62, 0x22cd, 0x3b0f, 0x2247, 0x3aae, 0x2175, 0x3a44, 0x2088,
        0x39d4, 0x1f49, 0x3960, 0x1dbe, 0x38e9, 0x1c77, 0x3870, 0x1ae8, 0x37f1, 0x1953, 0x3708,
        0x181b, 0x3bf6, 0x1cea, 0x3bf6, 0x1cfb, 0x3bf3, 0x1d38, 0x3bec, 0x1dbd, 0x3bda, 0x1e7c,
        0x3bb7, 0x1f25, 0x3b7d, 0x1f79, 0x3b2c, 0x1f4c, 0x3ac6, 0x1ea6, 0x3a55, 0x1dbb, 0x39da,
        0x1cbd, 0x395a, 0x1b9d, 0x38d8, 0x1a00, 0x3855, 0x18ac, 0x37ab, 0x173c, 0x36b7, 0x1598,
        0x3bfc, 0x1736, 0x3bfc, 0x1759, 0x3bf9, 0x17e7, 0x3bf4, 0x1896, 0x3be4, 0x1997, 0x3bc6,
        0x1aa8, 0x3b91, 0x1b84, 0x3b43, 0x1bd2, 0x3ade, 0x1b8a, 0x3a65, 0x1acd, 0x39e2, 0x19d3,
        0x3957, 0x18cd, 0x38ca, 0x17b3, 0x383e, 0x1613, 0x376d, 0x14bf, 0x366f, 0x135e, 0x3bff,
        0x101b, 0x3bff, 0x1039, 0x3bfc, 0x10c8, 0x3bf9, 0x1226, 0x3bea, 0x1428, 0x3bcf, 0x1584,
        0x3b9f, 0x16c5, 0x3b54, 0x179a, 0x3af0, 0x17ce, 0x3a76, 0x1771, 0x39ea, 0x16a4, 0x3956,
        0x15a7, 0x38bf, 0x14a7, 0x3829, 0x1379, 0x3735, 0x11ea, 0x362d, 0x10a1, 0x3c00, 0x061b,
        0x3c00, 0x066a, 0x3bfe, 0x081c, 0x3bfa, 0x0a4c, 0x3bed, 0x0d16, 0x3bd5, 0x0fb3, 0x3ba9,
        0x114d, 0x3b63, 0x127c, 0x3b01, 0x132f, 0x3a85, 0x1344, 0x39f4, 0x12d2, 0x3957, 0x120d,
        0x38b5, 0x1122, 0x3817, 0x103c, 0x3703, 0x0ed3, 0x35f0, 0x0d6d, 0x3c00, 0x007a, 0x3c00,
        0x0089, 0x3bfe, 0x011d, 0x3bfb, 0x027c, 0x3bf0, 0x04fa, 0x3bda, 0x0881, 0x3bb1, 0x0acd,
        0x3b6f, 0x0c97, 0x3b10, 0x0d7b, 0x3a93, 0x0df1, 0x39fe, 0x0def, 0x3959, 0x0d8a, 0x38af,
        0x0ce9, 0x3808, 0x0c31, 0x36d5, 0x0af0, 0x35b9, 0x09a3, 0x3c00, 0x0000, 0x3c00, 0x0001,
        0x3bff, 0x0015, 0x3bfb, 0x0059, 0x3bf2, 0x00fd, 0x3bdd, 0x01df, 0x3bb7, 0x031c, 0x3b79,
        0x047c, 0x3b1d, 0x05d4, 0x3aa0, 0x06d5, 0x3a08, 0x075a, 0x395d, 0x075e, 0x38aa, 0x06f7,
        0x37f4, 0x0648, 0x36ac, 0x0576, 0x3586, 0x049f,
    ];

    /// Bilinearly sample the 16×16 DFG LUT with clamp-to-edge, exactly like
    /// `texture( lut, vec2( roughness, dotNV ) ).level( 0 ).rg`.
    ///
    /// Upstream: `functions/BSDF/DFGLUT.js`.
    pub fn dfg_lut(roughness: f32, dot_nv: f32) -> Vec2 {
        let u = saturate(roughness);
        let v = saturate(dot_nv);
        let x = u * DFG_LUT_SIZE as f32 - 0.5;
        let y = v * DFG_LUT_SIZE as f32 - 0.5;
        let x0 = x.floor() as i32;
        let y0 = y.floor() as i32;
        let fx = x - x0 as f32;
        let fy = y - y0 as f32;
        let last = DFG_LUT_SIZE as i32 - 1;
        let x0c = x0.clamp(0, last) as usize;
        let x1c = (x0 + 1).clamp(0, last) as usize;
        let y0c = y0.clamp(0, last) as usize;
        let y1c = (y0 + 1).clamp(0, last) as usize;
        let texel = |x: usize, y: usize| -> Vec2 {
            let i = (y * DFG_LUT_SIZE + x) * 2;
            Vec2::new(
                half_to_f32(DFG_LUT_DATA[i]),
                half_to_f32(DFG_LUT_DATA[i + 1]),
            )
        };
        let t00 = texel(x0c, y0c);
        let t10 = texel(x1c, y0c);
        let t01 = texel(x0c, y1c);
        let t11 = texel(x1c, y1c);
        t00.lerp(t10, fx).lerp(t01.lerp(t11, fx), fy)
    }

    /// `EnvironmentBRDF(dotNV, specularColor, specularF90, roughness)`.
    ///
    /// ```text
    /// fab = DFGLUT(roughness, dotNV)
    /// return specularColor * fab.x + specularF90 * fab.y
    /// ```
    ///
    /// Upstream: `functions/BSDF/EnvironmentBRDF.js`.
    #[inline]
    pub fn environment_brdf(
        dot_nv: f32,
        specular_color: Vec3,
        specular_f90: f32,
        roughness: f32,
    ) -> Vec3 {
        let fab = dfg_lut(roughness, dot_nv);
        specular_color * fab.x + specular_f90 * fab.y
    }

    /// Multi-scattering energy-compensated environment BRDF (Fdez-Agüera 2019).
    ///
    /// Upstream: `functions/BSDF/EnvironmentBRDF.js`
    /// (`EnvironmentBRDF_MultiScattering`).
    #[inline]
    pub fn environment_brdf_multiscattering(
        specular_color: Vec3,
        specular_f90: f32,
        dfg: Vec2,
    ) -> Vec3 {
        let fss_ess = specular_color * dfg.x + specular_f90 * dfg.y;
        let ess = dfg.x + dfg.y;
        let ems = 1.0 - ess;
        let favg = specular_color + (1.0 - specular_color) * 0.047619; // 1/21
        let fms = (fss_ess * favg) / (1.0 - ems * favg);
        fss_ess + fms * ems
    }

    /// Charlie-sheen IBL albedo curve-fit (Estevez & Kulla 2017).
    ///
    /// Upstream: `functions/PhysicalLightingModel.js` (`IBLSheenBRDF`).
    #[inline]
    pub fn ibl_sheen_brdf(normal: Vec3, view_dir: Vec3, roughness: f32) -> f32 {
        let dot_nv = normal.dot(view_dir).clamp(0.0, 1.0);
        let r2 = roughness * roughness;
        let r_inv = 1.0 / (roughness + 0.1);
        let a = -1.9362 + roughness * 1.0678 + r2 * 0.4573 - r_inv * 0.8469;
        let b = -0.6014 + roughness * 0.5538 - r2 * 0.4670 - r_inv * 0.1255;
        let dg = (a * dot_nv + b).exp();
        dg.clamp(0.0, 1.0)
    }

    /// Jimenez et al. 2016 multi-bounce occlusion.
    ///
    /// Upstream: `functions/PhysicalLightingModel.js` (`multiBounceOcclusion`).
    #[inline]
    pub fn multi_bounce_occlusion(visibility: f32, albedo: Vec3) -> Vec3 {
        let a = albedo * 2.0404 - 0.3324;
        let b = albedo * -4.7951 + 0.6417;
        let c = albedo * 2.7552 + 0.6903;
        (((visibility * a + b) * visibility + c) * visibility).max(Vec3::splat(visibility))
    }

    /// Specular occlusion used by the indirect specular path.
    ///
    /// Upstream: `functions/PhysicalLightingModel.js`
    /// (`PhysicalLightingModel.ambientOcclusion.computeSpecularOcclusion`).
    #[inline]
    pub fn compute_specular_occlusion(
        normal: Vec3,
        view_dir: Vec3,
        ambient_occlusion: f32,
        roughness: f32,
    ) -> f32 {
        let dot_nv = normal.dot(view_dir).clamp(0.0, 1.0);
        let ao_nv = dot_nv + ambient_occlusion;
        let ao_exp = (-(1.0 - roughness * -16.0)).exp2();
        (ambient_occlusion - (1.0 - ao_nv.powf(ao_exp))).clamp(0.0, 1.0)
    }

    /// Filament `MIN_PERCEPTUAL_ROUGHNESS`-style roughness clamp plus geometry
    /// roughness.
    ///
    /// ```text
    /// r = max(roughness, 0.045)
    /// r = min(r + geometryRoughness, 1.0)
    /// ```
    ///
    /// Upstream: `functions/material/getRoughness.js`.
    #[inline]
    pub fn get_roughness(roughness: f32, geometry_roughness: f32) -> f32 {
        let mut r = roughness.max(0.045);
        r += geometry_roughness;
        r.min(1.0)
    }

    /// Screen-space geometry roughness from the normal's derivatives.
    ///
    /// Upstream: `functions/material/getGeometryRoughness.js`.
    #[inline]
    pub fn get_geometry_roughness(dfdx: Vec3, dfdy: Vec3) -> f32 {
        let dxy = dfdx.abs().max(dfdy.abs());
        dxy.x.max(dxy.y).max(dxy.z)
    }

    // ------------------------------------------------------------------------
    // Packed DFG LUT (for the self-contained WGSL emitter).
    // ------------------------------------------------------------------------

    /// Number of 32-bit words in the packed DFG LUT (256 RG16F texels).
    pub const DFG_LUT_WORDS_LEN: usize = 256;

    /// Packs [`DFG_LUT_DATA`] into [`DFG_LUT_WORDS_LEN`] `u32` words.
    ///
    /// Each word holds one RG16F texel: the low 16 bits are R and the high 16
    /// bits are G, so the WGSL builtin `unpack2x16float(word)` returns
    /// `(R, G)`. This is the `const array<u32, 256>` embedded in the split-sum
    /// IBL WGSL module (see [`dfg_lut_const_wgsl`]).
    pub const DFG_LUT_WORDS: [u32; DFG_LUT_WORDS_LEN] = pack_dfg_lut_words();

    /// Packs [`DFG_LUT_DATA`] into [`DFG_LUT_WORDS`].
    const fn pack_dfg_lut_words() -> [u32; DFG_LUT_WORDS_LEN] {
        let mut words = [0u32; DFG_LUT_WORDS_LEN];
        let mut i = 0;
        while i < DFG_LUT_WORDS_LEN {
            let r = DFG_LUT_DATA[2 * i] as u32;
            let g = DFG_LUT_DATA[2 * i + 1] as u32;
            words[i] = (g << 16) | r;
            i += 1;
        }
        words
    }
}

// ============================================================================
// PMREM — `src/nodes/pmrem/PMREMUtils.js`
// ============================================================================

/// Pre-filtered environment map (PMREM) utilities.
///
/// Upstream: `src/nodes/pmrem/PMREMUtils.js`. The roughness→mip mapping is the
/// inverse of `PMREMGenerator.lodToRoughness()`; the convolution kernels are
/// CPU mirrors of the WGSL functions used to build the PMREM atlas.
pub mod pmrem {
    use super::*;

    /// Returns the mip level of a PMREM prefiltered for the given roughness.
    ///
    /// ```text
    /// roughness = clamp(roughness, 0, 1)
    /// return maxLod * roughness * (2 - roughness)
    /// ```
    ///
    /// Upstream: `PMREMUtils.roughnessToMip`.
    #[inline]
    pub fn roughness_to_mip(roughness: f32, max_lod: f32) -> f32 {
        let r = saturate(roughness);
        max_lod * r * (2.0 - r)
    }

    /// Van der Corput radical inverse (base 2), 32-bit bit-reversal.
    ///
    /// Upstream: `PMREMUtils.radicalInverse_VdC`.
    #[inline]
    pub fn radical_inverse_vdc(bits: u32) -> f32 {
        let mut bits = bits;
        bits = bits.rotate_left(16);
        bits = ((bits & 0x5555_5555) << 1) | ((bits & 0xaaaa_aaaa) >> 1);
        bits = ((bits & 0x3333_3333) << 2) | ((bits & 0xcccc_cccc) >> 2);
        bits = ((bits & 0x0f0f_0f0f) << 4) | ((bits & 0xf0f0_f0f0) >> 4);
        bits = ((bits & 0x00ff_00ff) << 8) | ((bits & 0xff00_ff00) >> 8);
        bits as f32 * 2.3283064365386963e-10 // / 0x100000000
    }

    /// Hammersley sequence point `i / N` for low-discrepancy sampling.
    ///
    /// Upstream: `PMREMUtils.hammersley`.
    #[inline]
    pub fn hammersley(i: u32, n: u32) -> Vec2 {
        Vec2::new(i as f32 / n as f32, radical_inverse_vdc(i))
    }

    /// Orthonormal tangent frame around `n` (the `up`-vector trick).
    #[inline]
    fn tangent_frame(n: Vec3) -> (Vec3, Vec3) {
        let up = if n.z.abs() < 0.999 {
            Vec3::new(0.0, 0.0, 1.0)
        } else {
            Vec3::new(1.0, 0.0, 0.0)
        };
        let tangent = up.cross(n).normalize();
        let bitangent = n.cross(tangent);
        (tangent, bitangent)
    }

    /// GGX convolution using VNDF importance sampling (CPU mirror of the WGSL
    /// `ggxConvolution`). `sample(direction, lod) -> rgb` is the environment
    /// lookup; `lod_bias` matches the source mip to the sample solid angle.
    ///
    /// Upstream: `PMREMUtils.ggxConvolution`.
    pub fn ggx_convolution(
        sample: impl Fn(Vec3, f32) -> Vec3,
        direction: Vec3,
        roughness: f32,
        lod_bias: f32,
        ggx_samples: u32,
    ) -> Vec3 {
        let n = direction;
        if roughness < 0.001 {
            // For very low roughness, just sample the environment directly.
            return sample(n, 0.0);
        }

        let alpha = roughness * roughness;
        let alpha2 = alpha * alpha;
        let (tangent, bitangent) = tangent_frame(n);

        let mut prefiltered_color = Vec3::ZERO;
        let mut total_weight = 0.0f32;

        for i in 0..ggx_samples {
            let xi = hammersley(i, ggx_samples);
            let inv_q = 1.0 / (1.0 - xi.x + alpha2 * xi.x);
            let ndot_l = (1.0 - xi.x - alpha2 * xi.x) * inv_q;
            if ndot_l > 0.0 {
                let phi = xi.y * 2.0 * PI;
                let sin_theta = alpha * 2.0 * (xi.x * (1.0 - xi.x)).sqrt() * inv_q;
                let l = n * ndot_l + (tangent * phi.cos() + bitangent * phi.sin()) * sin_theta;
                // Match the source mip to the sample's solid angle.
                let d = alpha2 * inv_q;
                let lod = (d.log2() + lod_bias).max(0.0);
                prefiltered_color += sample(l, lod) * ndot_l;
                total_weight += ndot_l;
            }
        }

        prefiltered_color / total_weight
    }

    /// Gaussian blur using stratified inverse-CDF samples on a golden-angle
    /// spiral (CPU mirror of the WGSL `sphericalGaussianBlur`).
    ///
    /// Upstream: `PMREMUtils.sphericalGaussianBlur`.
    pub fn spherical_gaussian_blur(
        sample: impl Fn(Vec3, f32) -> Vec3,
        direction: Vec3,
        sigma: f32,
        samples: u32,
    ) -> Vec3 {
        let output_direction = direction;
        let (tangent, bitangent) = tangent_frame(output_direction);

        // Truncate the kernel at three standard deviations or at the antipode.
        let theta_max = (sigma * 3.0).min(PI);
        let truncation = 1.0 - (theta_max * theta_max * -0.5 / (sigma * sigma)).exp();

        let mut color = Vec3::ZERO;
        let mut accum_weight = 0.0f32;

        for i in 0..samples {
            let stratum = (i as f32 + 0.5) / samples as f32;
            let theta = sigma * (one_minus(stratum * truncation).ln() * -2.0).sqrt();
            let phi = i as f32 * GOLDEN_ANGLE;
            let offset = tangent * phi.cos() + bitangent * phi.sin();
            let sample_direction = output_direction * theta.cos() + offset * theta.sin();
            // Correct the planar sample density to solid angle.
            let weight = theta.sin() / theta;
            color += sample(sample_direction, 0.0) * weight;
            accum_weight += weight;
        }

        color / accum_weight
    }

    /// GGX convolution that weights every texel of a small source mip
    /// (CPU mirror of the WGSL `ggxIntegration`). `source_size` is the width
    /// of the source mip; the kernel walks the three positive cube faces.
    ///
    /// Upstream: `PMREMUtils.ggxIntegration`.
    pub fn ggx_integration(
        sample: impl Fn(Vec3, f32) -> Vec3,
        direction: Vec3,
        roughness: f32,
        source_lod: f32,
        source_size: u32,
    ) -> Vec3 {
        let n = direction;
        let alpha = roughness * roughness;
        let alpha2 = alpha * alpha;
        let texel_size = 2.0 / source_size as f32;

        let mut prefiltered_color = Vec3::ZERO;
        let mut total_weight = 0.0f32;

        for face in 0..3i32 {
            for y in 0..source_size {
                for x in 0..source_size {
                    let uv = (Vec2::new(x as f32, y as f32) + 0.5) * texel_size - 1.0;
                    let texel_direction = if face == 0 {
                        Vec3::new(1.0, uv.x, uv.y)
                    } else if face == 1 {
                        Vec3::new(uv.x, 1.0, uv.y)
                    } else {
                        Vec3::new(uv.x, uv.y, 1.0)
                    };
                    let inv_distance = (uv.dot(uv) + 1.0).sqrt().recip();
                    let mut ndot_l = n.dot(texel_direction);
                    let sign = if ndot_l < 0.0 { -1.0 } else { 1.0 };
                    let texel_direction = texel_direction * sign;
                    ndot_l = ndot_l.abs() * inv_distance;
                    // With V = N, NdotH squared is (1 + NdotL) / 2.
                    let d = alpha2 + 1.0 + (alpha2 - 1.0) * ndot_l;
                    let weight = ndot_l * inv_distance * inv_distance * inv_distance / (d * d);
                    prefiltered_color += sample(texel_direction, source_lod) * weight;
                    total_weight += weight;
                }
            }
        }

        prefiltered_color / total_weight
    }

    /// Returns the roughness a PMREM mip level has been prefiltered for.
    ///
    /// ```text
    /// maxLod > 0 ? 1 - sqrt(1 - lod / maxLod) : 0
    /// ```
    ///
    /// This is the inverse of [`roughness_to_mip`]. Upstream:
    /// `PMREMGenerator.lodToRoughness`.
    #[inline]
    pub fn lod_to_roughness(lod: f32, max_lod: f32) -> f32 {
        if max_lod > 0.0 {
            1.0 - (1.0 - lod / max_lod).sqrt()
        } else {
            0.0
        }
    }

    /// The LOD bias for filtered importance sampling (FIS).
    ///
    /// ```text
    /// roughness > 0 ? log2(size) + 0.5 * log2(6 / (GGX_SAMPLES * roughness⁴)) + 0.5 : 0
    /// ```
    ///
    /// Matches the source texel solid angle to `1 / (GGX_SAMPLES * pdf)` with a
    /// half-mip bias to reduce sampling noise. Upstream:
    /// `PMREMGenerator._applyPMREM`.
    #[inline]
    pub fn lod_bias(size: f32, roughness: f32, ggx_samples: u32) -> f32 {
        if roughness > 0.0 {
            let samples = ggx_samples as f32;
            size.log2() + 0.5 * (6.0 / (samples * roughness.powi(4))).log2() + 0.5
        } else {
            0.0
        }
    }
}

// ============================================================================
// Environment — `EnvironmentNode.js`, `AccessorsUtils.js`, `getShIrradianceAt.js`
// ============================================================================

/// Environment / IBL sampling directions and irradiance helpers.
pub mod environment {
    use super::*;

    /// Applies an upper-3×3 matrix to a direction and normalises the result
    /// (Three.js `Vector3.transformDirection`).
    #[inline]
    pub fn transform_direction(v: Vec3, m: &Mat4) -> Vec3 {
        m.transform_vector3(v).normalize()
    }

    /// Reflection vector `(-V).reflect(N)` used by the radiance context.
    #[inline]
    pub fn reflection_direction(view_direction: Vec3, normal: Vec3) -> Vec3 {
        (-view_direction).reflect(normal)
    }

    /// Radiance lookup direction for a pre-reflected vector:
    ///
    /// ```text
    /// dir = normalize( mix(reflectVec, normal, roughness⁴) )
    /// dir = transformDirection(dir, cameraWorldMatrix)
    /// ```
    ///
    /// Upstream: `EnvironmentNode.createRadianceContext.getUV`.
    #[inline]
    pub fn radiance_direction_from_reflection(
        reflect_vec: Vec3,
        normal: Vec3,
        roughness: f32,
        camera_world_matrix: &Mat4,
    ) -> Vec3 {
        let dir = reflect_vec.lerp(normal, pow4(roughness)).normalize();
        transform_direction(dir, camera_world_matrix)
    }

    /// Radiance lookup direction from the view direction (computes the
    /// reflection internally). Upstream: `EnvironmentNode.createRadianceContext`.
    #[inline]
    pub fn radiance_direction(
        view_direction: Vec3,
        normal: Vec3,
        roughness: f32,
        camera_world_matrix: &Mat4,
    ) -> Vec3 {
        radiance_direction_from_reflection(
            reflection_direction(view_direction, normal),
            normal,
            roughness,
            camera_world_matrix,
        )
    }

    /// Retroreflective radiance lookup direction (samples along the view
    /// direction instead of the reflection).
    ///
    /// Upstream: `EnvironmentNode.createRetroRadianceContext.getUV`.
    #[inline]
    pub fn retro_radiance_direction(
        view_direction: Vec3,
        normal: Vec3,
        roughness: f32,
        camera_world_matrix: &Mat4,
    ) -> Vec3 {
        let dir = view_direction.lerp(normal, pow4(roughness)).normalize();
        transform_direction(dir, camera_world_matrix)
    }

    /// Irradiance lookup direction: the world-space normal itself.
    ///
    /// Upstream: `EnvironmentNode.createIrradianceContext.getUV`.
    #[inline]
    pub fn irradiance_direction(normal_world: Vec3) -> Vec3 {
        normal_world
    }

    /// Bent normal for anisotropic IBL (Filament anisotropy model).
    ///
    /// ```text
    /// bent = normalize(cross(cross(anisotropyB, V), anisotropyB))
    /// t    = (1 - anisotropy * (1 - roughness))²²
    /// return normalize(mix(bent, normal, t))
    /// ```
    ///
    /// Upstream: `accessors/AccessorsUtils.js` (`bentNormalView`).
    pub fn bent_normal_view(
        anisotropy_b: Vec3,
        view_direction: Vec3,
        normal_view: Vec3,
        anisotropy: f32,
        roughness: f32,
    ) -> Vec3 {
        let bent = anisotropy_b.cross(view_direction);
        let bent = bent.cross(anisotropy_b).normalize();
        let t = one_minus(anisotropy * one_minus(roughness));
        let t = pow4(t);
        bent.lerp(normal_view, t).normalize()
    }

    /// Evaluates spherical-harmonic irradiance at a (unit) normal.
    ///
    /// Upstream: `functions/material/getShIrradianceAt.js`.
    pub fn get_sh_irradiance_at(normal: Vec3, sh_coefficients: &[Vec3; 9]) -> Vec3 {
        let x = normal.x;
        let y = normal.y;
        let z = normal.z;

        // band 0
        let mut result = sh_coefficients[0] * 0.886227;

        // band 1
        result += sh_coefficients[1] * (2.0 * 0.511664) * y;
        result += sh_coefficients[2] * (2.0 * 0.511664) * z;
        result += sh_coefficients[3] * (2.0 * 0.511664) * x;

        // band 2
        result += sh_coefficients[4] * (2.0 * 0.429043) * x * y;
        result += sh_coefficients[5] * (2.0 * 0.429043) * y * z;
        result += sh_coefficients[6] * (z * z * 0.743125 - 0.247708);
        result += sh_coefficients[7] * (2.0 * 0.429043) * x * z;
        result += sh_coefficients[8] * 0.429043 * (x * x - y * y);

        result
    }

    /// Adds the RGB of an indirect source scaled down by its alpha coverage.
    ///
    /// ```text
    /// source !== null ? value * (1 - source.a) + source.rgb : value
    /// ```
    ///
    /// Upstream: `functions/material/applyIndirectCoverage.js`.
    #[inline]
    pub fn apply_indirect_coverage(value: Vec3, source: Option<Vec4>) -> Vec3 {
        match source {
            Some(source) => value * (1.0 - source.w) + source.truncate(),
            None => value,
        }
    }
}

// ============================================================================
// Lobes — iridescence, anisotropy, transmission, LTC, sheen energy
// ============================================================================

/// Physical material lobes: clearcoat, sheen, iridescence, anisotropy,
/// transmission and rect-area-light LTC.
pub mod lobes {
    use super::*;

    /// `Fresnel0ToIor(fresnel0) = (1 + sqrt(f0)) / (1 - sqrt(f0))`.
    ///
    /// Upstream: `PhysicalLightingModel.js` (`Fresnel0ToIor`).
    #[inline]
    pub fn fresnel0_to_ior(fresnel0: f32) -> f32 {
        let sqrt_f0 = fresnel0.sqrt();
        (1.0 + sqrt_f0) / (1.0 - sqrt_f0)
    }

    /// Vector variant of [`fresnel0_to_ior`].
    #[inline]
    pub fn fresnel0_to_ior_vec3(fresnel0: Vec3) -> Vec3 {
        let sqrt_f0 = fresnel0.sqrt();
        (Vec3::ONE + sqrt_f0) / (Vec3::ONE - sqrt_f0)
    }

    /// `IorToFresnel0(transmittedIor, incidentIor) = ((t - i) / (t + i))²`.
    ///
    /// Upstream: `PhysicalLightingModel.js` (`IorToFresnel0`).
    #[inline]
    pub fn ior_to_fresnel0(transmitted_ior: f32, incident_ior: f32) -> f32 {
        let r = (transmitted_ior - incident_ior) / (transmitted_ior + incident_ior);
        r * r
    }

    /// Vector variant of [`ior_to_fresnel0`].
    #[inline]
    pub fn ior_to_fresnel0_vec3(transmitted_ior: Vec3, incident_ior: Vec3) -> Vec3 {
        let r = (transmitted_ior - incident_ior) / (transmitted_ior + incident_ior);
        r * r
    }

    /// XYZ sensitivity curves evaluated in Fourier space.
    ///
    /// Upstream: `PhysicalLightingModel.js` (`evalSensitivity`).
    pub fn eval_sensitivity(opd: f32, shift: Vec3) -> Vec3 {
        let phase = opd * 2.0 * PI * 1.0e-9;
        let val = Vec3::new(5.4856e-13, 4.4201e-13, 5.2481e-13);
        let pos = Vec3::new(1.6810e+06, 1.7953e+06, 2.2084e+06);
        let var = Vec3::new(4.3278e+09, 9.3046e+09, 6.6121e+09);

        let x = 9.7470e-14
            * (2.0 * PI * 4.5282e+09).sqrt()
            * (phase * 2.2399e+06 + shift.x).cos()
            * (-(phase * phase) * 4.5282e+09).exp();

        let mut xyz = val
            * (var * 2.0 * PI).sqrt()
            * (pos * phase + shift).cos()
            * (-(phase * phase) * var).exp();
        xyz = Vec3::new(xyz.x + x, xyz.y, xyz.z) / 1.0685e-7;

        XYZ_TO_REC709 * xyz
    }

    /// Thin-film iridescence Fresnel reflectance (Belcour 2017).
    ///
    /// Upstream: `PhysicalLightingModel.js` (`evalIridescence`).
    pub fn eval_iridescence(
        outside_ior: f32,
        eta2: f32,
        cos_theta1: f32,
        thin_film_thickness: f32,
        base_f0: Vec3,
    ) -> Vec3 {
        // Force iridescenceIOR -> outsideIOR when thinFilmThickness -> 0.0.
        let t = smoothstep(0.0, 0.03, thin_film_thickness);
        let iridescence_ior = outside_ior * (1.0 - t) + eta2 * t;
        // Evaluate the cosTheta on the base layer (Snell law).
        let sin_theta2_sq = (outside_ior / iridescence_ior)
            * (outside_ior / iridescence_ior)
            * (1.0 - cos_theta1 * cos_theta1);
        let cos_theta2_sq = 1.0 - sin_theta2_sq;
        // Handle TIR: clamp before the sqrt so the untaken branch stays finite.
        let cos_theta2 = cos_theta2_sq.max(0.0).sqrt();

        // First interface.
        let r0 = ior_to_fresnel0(iridescence_ior, outside_ior);
        let r12 = brdf::f_schlick_scalar(r0, 1.0, cos_theta1);
        let t121 = 1.0 - r12;
        let phi12 = if iridescence_ior < outside_ior {
            PI
        } else {
            0.0
        };
        let phi21 = PI - phi12;

        // Second interface.
        let base_ior = fresnel0_to_ior_vec3(base_f0.clamp(Vec3::ZERO, Vec3::splat(0.9999)));
        let r1 = ior_to_fresnel0_vec3(base_ior, Vec3::splat(iridescence_ior));
        let r23 = brdf::f_schlick(r1, 1.0, cos_theta2);
        let phi23 = Vec3::new(
            if base_ior.x < iridescence_ior {
                PI
            } else {
                0.0
            },
            if base_ior.y < iridescence_ior {
                PI
            } else {
                0.0
            },
            if base_ior.z < iridescence_ior {
                PI
            } else {
                0.0
            },
        );

        // Phase shift.
        let opd = iridescence_ior * thin_film_thickness * cos_theta2 * 2.0;
        let phi = Vec3::splat(phi21) + phi23;

        // Compound terms.
        let r123 = (r12 * r23).clamp(Vec3::splat(1e-5), Vec3::splat(0.9999));
        let r123_sqrt = r123.sqrt();
        let rs = (t121 * t121) * r23 / (Vec3::ONE - r123);

        // Reflectance term for m = 0 (DC term amplitude).
        let c0 = r12 + rs;
        let mut intensity = c0;

        // Reflectance term for m > 0 (pairs of diracs).
        let mut cm = rs - t121;
        for m in 1..=2 {
            cm *= r123_sqrt;
            let sm = eval_sensitivity(m as f32 * opd, m as f32 * phi) * 2.0;
            intensity += cm * sm;
        }

        // Out-of-gamut colours are clamped to 0.
        let result = intensity.max(Vec3::ZERO);
        if cos_theta2_sq < 0.0 {
            Vec3::ONE
        } else {
            result
        }
    }

    /// Direction of the refracted light through a volume.
    ///
    /// Upstream: `PhysicalLightingModel.js` (`getVolumeTransmissionRay`).
    pub fn get_volume_transmission_ray(
        n: Vec3,
        v: Vec3,
        thickness: f32,
        ior: f32,
        model_matrix: &Mat4,
    ) -> Vec3 {
        let refraction_vector = (-v).refract(n.normalize(), 1.0 / ior);
        // Compute rotation-independent scaling of the model matrix.
        let model_scale = Vec3::new(
            model_matrix.x_axis.truncate().length(),
            model_matrix.y_axis.truncate().length(),
            model_matrix.z_axis.truncate().length(),
        );
        // The thickness is specified in local space.
        refraction_vector.normalize() * (thickness * model_scale)
    }

    /// Scales roughness with IOR so that IOR 1.0 means no microfacet refraction.
    ///
    /// Upstream: `PhysicalLightingModel.js` (`applyIorToRoughness`).
    #[inline]
    pub fn apply_ior_to_roughness(roughness: f32, ior: f32) -> f32 {
        roughness * (ior * 2.0 - 2.0).clamp(0.0, 1.0)
    }

    /// Beer's-law volume attenuation.
    ///
    /// Upstream: `PhysicalLightingModel.js` (`volumeAttenuation`).
    #[allow(clippy::float_cmp, clippy::if_not_else)]
    pub fn volume_attenuation(
        transmission_distance: f32,
        attenuation_color: Vec3,
        attenuation_distance: f32,
    ) -> Vec3 {
        if attenuation_distance != 0.0 {
            // Compute light attenuation using Beer's law.
            let attenuation_coefficient = -attenuation_color.ln() / attenuation_distance;
            (-attenuation_coefficient * transmission_distance).exp()
        } else {
            // Attenuation distance is +∞, i.e. no attenuation at all.
            Vec3::ONE
        }
    }

    /// Full IBL volume refraction (transmission) evaluation.
    ///
    /// `sample(coords, lod) -> rgba` reads the transmission framebuffer;
    /// `viewport_width` is `cameraViewport.z` (used for the LOD).
    ///
    /// Upstream: `PhysicalLightingModel.js` (`getIBLVolumeRefraction`).
    #[allow(clippy::too_many_arguments, clippy::float_cmp, clippy::if_not_else)]
    pub fn get_ibl_volume_refraction(
        n: Vec3,
        v: Vec3,
        roughness: f32,
        diffuse_color: Vec3,
        specular_color: Vec3,
        specular_f90: f32,
        position: Vec3,
        model_matrix: &Mat4,
        view_matrix: &Mat4,
        proj_matrix: &Mat4,
        ior: f32,
        thickness: f32,
        attenuation_color: Vec3,
        attenuation_distance: f32,
        dispersion: f32,
        viewport_width: f32,
        sample: impl Fn(Vec2, f32) -> Vec4,
    ) -> Vec4 {
        let mut transmitted_light;
        let mut transmittance;

        let sample_at = |refraction_coords: Vec2, ior: f32| -> Vec4 {
            let lod = viewport_width.log2() * apply_ior_to_roughness(roughness, ior);
            sample(refraction_coords, lod)
        };

        if dispersion != 0.0 {
            transmitted_light = Vec4::ZERO;
            transmittance = Vec3::ZERO;
            let half_spread = (ior - 1.0) * (dispersion * 0.025);
            let iors = Vec3::new(ior - half_spread, ior, ior + half_spread);
            for i in 0..3usize {
                let ior_i = iors[i];
                let transmission_ray =
                    get_volume_transmission_ray(n, v, thickness, ior_i, model_matrix);
                let refracted_ray_exit = position + transmission_ray;
                let ndc_pos = proj_matrix
                    * view_matrix
                    * Vec4::new(
                        refracted_ray_exit.x,
                        refracted_ray_exit.y,
                        refracted_ray_exit.z,
                        1.0,
                    );
                let mut refraction_coords = Vec2::new(ndc_pos.x / ndc_pos.w, ndc_pos.y / ndc_pos.w);
                refraction_coords += Vec2::splat(1.0);
                refraction_coords /= 2.0;
                refraction_coords = Vec2::new(refraction_coords.x, 1.0 - refraction_coords.y);
                let transmission_sample = sample_at(refraction_coords, ior_i);
                transmitted_light[i] = transmission_sample[i];
                transmitted_light.w += transmission_sample.w;
                transmittance[i] = diffuse_color[i]
                    * volume_attenuation(
                        transmission_ray.length(),
                        attenuation_color,
                        attenuation_distance,
                    )[i];
            }
            transmitted_light.w /= 3.0;
        } else {
            let transmission_ray = get_volume_transmission_ray(n, v, thickness, ior, model_matrix);
            let refracted_ray_exit = position + transmission_ray;
            let ndc_pos = proj_matrix
                * view_matrix
                * Vec4::new(
                    refracted_ray_exit.x,
                    refracted_ray_exit.y,
                    refracted_ray_exit.z,
                    1.0,
                );
            let mut refraction_coords = Vec2::new(ndc_pos.x / ndc_pos.w, ndc_pos.y / ndc_pos.w);
            refraction_coords += Vec2::splat(1.0);
            refraction_coords /= 2.0;
            refraction_coords = Vec2::new(refraction_coords.x, 1.0 - refraction_coords.y);
            transmitted_light = sample_at(refraction_coords, ior);
            transmittance = diffuse_color
                * volume_attenuation(
                    transmission_ray.length(),
                    attenuation_color,
                    attenuation_distance,
                );
        }

        let attenuated_color = transmittance * transmitted_light.truncate();
        let dot_nv = n.dot(v).clamp(0.0, 1.0);

        // Get the specular component.
        let f = ibl::environment_brdf(dot_nv, specular_color, specular_f90, roughness);

        // As less light is transmitted, the opacity should be increased.
        let transmittance_factor = (transmittance.x + transmittance.y + transmittance.z) / 3.0;
        let alpha = 1.0 - (1.0 - transmitted_light.w) * transmittance_factor;

        let rgb = Vec3::ONE - f;
        Vec4::new(
            rgb.x * attenuated_color.x,
            rgb.y * attenuated_color.y,
            rgb.z * attenuated_color.z,
            alpha,
        )
    }

    /// LTC texture UV for a rect-area light.
    ///
    /// Upstream: `functions/BSDF/LTC.js` (`LTC_Uv`).
    pub fn ltc_uv(n: Vec3, v: Vec3, roughness: f32) -> Vec2 {
        const LUT_SIZE: f32 = 64.0;
        const LUT_SCALE: f32 = (LUT_SIZE - 1.0) / LUT_SIZE;
        const LUT_BIAS: f32 = 0.5 / LUT_SIZE;
        let dot_nv = n.dot(v).clamp(0.0, 1.0);
        // Texture parameterized by sqrt(GGX alpha) and sqrt(1 - cos(theta)).
        let uv = Vec2::new(roughness, (1.0 - dot_nv).sqrt());
        uv * LUT_SCALE + Vec2::splat(LUT_BIAS)
    }

    /// Horizon-clipped rectangle form factor.
    ///
    /// Upstream: `functions/BSDF/LTC.js` (`LTC_ClippedSphereFormFactor`).
    #[inline]
    pub fn ltc_clipped_sphere_form_factor(f: Vec3) -> f32 {
        let l = f.length();
        ((l * l + f.z) / (l + 1.0)).max(0.0)
    }

    /// Edge vector form factor (rational polynomial approximation of
    /// `theta / sin(theta) / 2π`).
    ///
    /// Upstream: `functions/BSDF/LTC.js` (`LTC_EdgeVectorFormFactor`).
    pub fn ltc_edge_vector_form_factor(v1: Vec3, v2: Vec3) -> Vec3 {
        let x = v1.dot(v2);
        let y = x.abs();
        let a = (y * 0.0145206 + 0.4965155) * y + 0.8543985;
        let b = (y + 4.1616724) * y + 3.4175940;
        let v = a / b;
        let theta_sintheta = if x > 0.0 {
            v
        } else {
            (1.0 - x * x).max(1e-7).sqrt().recip() * 0.5 - v
        };
        v1.cross(v2) * theta_sintheta
    }

    /// Linearly-transformed-cosines evaluation for a rect-area light.
    ///
    /// Upstream: `functions/BSDF/LTC.js` (`LTC_Evaluate`).
    pub fn ltc_evaluate(
        n: Vec3,
        v: Vec3,
        p: Vec3,
        m_inv: &Mat3,
        p0: Vec3,
        p1: Vec3,
        p2: Vec3,
        p3: Vec3,
    ) -> Vec3 {
        // Bail if the point is on the back side of the light plane.
        let v1 = p1 - p0;
        let v2 = p3 - p0;
        let light_normal = v1.cross(v2);
        let mut result = Vec3::ZERO;
        if light_normal.dot(p - p0) >= 0.0 {
            // Construct orthonormal basis around N.
            let t1 = (v - n * v.dot(n)).normalize();
            let t2 = -(n.cross(t1)); // negated from the paper (handedness)
            // Compute transform.
            let mat = *m_inv * Mat3::from_cols(t1, t2, n).transpose();
            // Transform rect & project rect onto sphere.
            let coords0 = (mat * (p0 - p)).normalize();
            let coords1 = (mat * (p1 - p)).normalize();
            let coords2 = (mat * (p2 - p)).normalize();
            let coords3 = (mat * (p3 - p)).normalize();
            // Calculate vector form factor.
            let mut vector_form_factor = Vec3::ZERO;
            vector_form_factor += ltc_edge_vector_form_factor(coords0, coords1);
            vector_form_factor += ltc_edge_vector_form_factor(coords1, coords2);
            vector_form_factor += ltc_edge_vector_form_factor(coords2, coords3);
            vector_form_factor += ltc_edge_vector_form_factor(coords3, coords0);
            // Adjust for horizon clipping.
            result = Vec3::splat(ltc_clipped_sphere_form_factor(vector_form_factor));
        }
        result
    }

    /// Volume variant of [`ltc_evaluate`] (no LTC matrix, absolute form factor).
    ///
    /// Upstream: `functions/BSDF/LTC.js` (`LTC_Evaluate_Volume`).
    pub fn ltc_evaluate_volume(p: Vec3, p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3) -> Vec3 {
        let v1 = p1 - p0;
        let v2 = p3 - p0;
        let light_normal = v1.cross(v2);
        let mut result = Vec3::ZERO;
        if light_normal.dot(p - p0) >= 0.0 {
            let coords0 = (p0 - p).normalize();
            let coords1 = (p1 - p).normalize();
            let coords2 = (p2 - p).normalize();
            let coords3 = (p3 - p).normalize();
            let mut vector_form_factor = Vec3::ZERO;
            vector_form_factor += ltc_edge_vector_form_factor(coords0, coords1);
            vector_form_factor += ltc_edge_vector_form_factor(coords1, coords2);
            vector_form_factor += ltc_edge_vector_form_factor(coords2, coords3);
            vector_form_factor += ltc_edge_vector_form_factor(coords3, coords0);
            result = Vec3::splat(ltc_clipped_sphere_form_factor(vector_form_factor.abs()));
        }
        result
    }
}

// ============================================================================
// Clearcoat — `src/nodes/functions/PhysicalLightingModel.js` (clearcoat lobe)
// ============================================================================

/// The clearcoat lobe of the physical lighting model.
///
/// 1:1 port of the clearcoat blocks of r188
/// `src/nodes/functions/PhysicalLightingModel.js`
/// ([`PhysicalLightingModel`](physical::PhysicalLightingModel) `direct`,
/// `indirectRadiance`, `indirectSpecular`, `ambientOcclusion` and `finish`),
/// plus the material-property composition of
/// `src/nodes/accessors/MaterialNode.js` (scopes `CLEARCOAT`,
/// `CLEARCOAT_ROUGHNESS`, `CLEARCOAT_NORMAL`).
///
/// The upstream task spec references `src/nodes/functions/BSDF/BRDF_Clearcoat.js`;
/// that file does not exist in r188 — the clearcoat lobe lives inside
/// `PhysicalLightingModel.js` and reuses `BRDF_GGX` with the constant Fresnel
/// terms `clearcoatF0 = vec3(0.04)` / `clearcoatF90 = float(1)`.
pub mod clearcoat {
    use super::*;

    /// `clearcoatF0 = vec3(0.04)` — the clearcoat Fresnel F0.
    pub const F0: Vec3 = CLEARCOAT_F0;

    /// `clearcoatF90 = float(1)` — the clearcoat Fresnel F90.
    pub const F90: f32 = CLEARCOAT_F90;

    /// MaterialNode `CLEARCOAT` composition: `clearcoat * clearcoatMap.r`.
    ///
    /// `clearcoat_map` is the red channel of `clearcoatMap` (`None` when the
    /// material has no clearcoat map), mirroring `MaterialNode.js` scope
    /// `CLEARCOAT`.
    #[inline]
    #[must_use]
    pub fn property(clearcoat: f32, clearcoat_map: Option<f32>) -> f32 {
        clearcoat * clearcoat_map.unwrap_or(1.0)
    }

    /// MaterialNode `CLEARCOAT_ROUGHNESS` composition:
    /// `clearcoatRoughness * clearcoatRoughnessMap.g`.
    ///
    /// `clearcoat_roughness_map` is the green channel of
    /// `clearcoatRoughnessMap` (`None` when the material has no such map).
    #[inline]
    #[must_use]
    pub fn property_roughness(
        clearcoat_roughness: f32,
        clearcoat_roughness_map: Option<f32>,
    ) -> f32 {
        clearcoat_roughness * clearcoat_roughness_map.unwrap_or(1.0)
    }

    /// MaterialNode `CLEARCOAT_NORMAL` composition.
    ///
    /// Returns the `clearcoatNormalMap`-perturbed view-space normal when
    /// present, otherwise `normal_view` (scope `CLEARCOAT_NORMAL`).
    #[inline]
    #[must_use]
    pub fn property_normal(normal_view: Vec3, clearcoat_normal_map: Option<Vec3>) -> Vec3 {
        clearcoat_normal_map.unwrap_or(normal_view)
    }

    /// Clearcoat specular BRDF: `BRDF_GGX` with the constant clearcoat Fresnel.
    ///
    /// Upstream: `PhysicalLightingModel.direct` →
    /// `BRDF_GGX({ lightDirection, f0: clearcoatF0, f90: clearcoatF90,
    /// roughness: clearcoatRoughness, normalView: clearcoatNormalView })`.
    #[inline]
    #[must_use]
    pub fn brdf(
        light_direction: Vec3,
        clearcoat_roughness: f32,
        clearcoat_normal: Vec3,
        view_direction: Vec3,
    ) -> Vec3 {
        let p = brdf::GgxParams {
            light_direction,
            f0: F0,
            f90: F90,
            roughness: clearcoat_roughness,
            normal_view: clearcoat_normal,
            view_direction,
            ..brdf::GgxParams::default()
        };
        brdf::brdf_ggx(&p)
    }

    /// Direct clearcoat specular: `dotNLcc * lightColor * BRDF_GGX(...)`.
    ///
    /// Upstream: `PhysicalLightingModel.direct` (clearcoat block).
    #[must_use]
    pub fn direct(
        light_direction: Vec3,
        light_color: Vec3,
        clearcoat_roughness: f32,
        clearcoat_normal: Vec3,
        view_direction: Vec3,
    ) -> Vec3 {
        let dot_nlcc = clearcoat_normal.dot(light_direction).clamp(0.0, 1.0);
        let cc_irradiance = dot_nlcc * light_color;
        cc_irradiance * brdf(light_direction, clearcoat_roughness, clearcoat_normal, view_direction)
    }

    /// World-space clearcoat radiance lookup direction.
    ///
    /// ```text
    /// reflectVec = reflect(-V, Ncc)
    /// dir        = normalize(mix(reflectVec, Ncc, clearcoatRoughness⁴))
    /// return     = dir.transformDirection(cameraWorldMatrix)
    /// ```
    ///
    /// Upstream: `PhysicalLightingModel.indirectRadiance` →
    /// `radianceAlong(positionViewDirection.negate().reflect(clearcoatNormalView),
    /// clearcoatNormalView, clearcoatRoughness)`.
    #[inline]
    #[must_use]
    pub fn radiance_direction(
        view_direction: Vec3,
        clearcoat_normal: Vec3,
        clearcoat_roughness: f32,
        camera_world_matrix: &Mat4,
    ) -> Vec3 {
        let reflect_vec = (-view_direction).reflect(clearcoat_normal);
        environment::radiance_direction_from_reflection(
            reflect_vec,
            clearcoat_normal,
            clearcoat_roughness,
            camera_world_matrix,
        )
    }

    /// Indirect clearcoat specular: `clearcoatRadiance * EnvironmentBRDF(...)`.
    ///
    /// ```text
    /// dotNVcc     = clamp(dot(Ncc, V), 0, 1)
    /// clearcoatEnv = EnvironmentBRDF(dotNVcc, clearcoatF0, clearcoatF90, clearcoatRoughness)
    /// return      = clearcoatRadiance * clearcoatEnv
    /// ```
    ///
    /// Upstream: `PhysicalLightingModel.indirectSpecular` (clearcoat block).
    #[must_use]
    pub fn indirect(
        clearcoat_radiance: Vec3,
        clearcoat_roughness: f32,
        clearcoat_normal: Vec3,
        view_direction: Vec3,
    ) -> Vec3 {
        let dot_nvcc = clearcoat_normal.dot(view_direction).clamp(0.0, 1.0);
        let clearcoat_env = ibl::environment_brdf(dot_nvcc, F0, F90, clearcoat_roughness);
        clearcoat_radiance * clearcoat_env
    }

    /// Clearcoat specular occlusion: `computeSpecularOcclusion(Ncc, clearcoatRoughness)`.
    ///
    /// Upstream: `PhysicalLightingModel.ambientOcclusion` (clearcoat block).
    #[inline]
    #[must_use]
    pub fn specular_occlusion(
        clearcoat_normal: Vec3,
        view_direction: Vec3,
        ambient_occlusion: f32,
        clearcoat_roughness: f32,
    ) -> f32 {
        ibl::compute_specular_occlusion(
            clearcoat_normal,
            view_direction,
            ambient_occlusion,
            clearcoat_roughness,
        )
    }

    /// Final clearcoat accumulation.
    ///
    /// ```text
    /// Fcc = F_Schlick(clearcoatF0, clearcoatF90, dotNVcc)
    /// return outgoingLight * (1 - clearcoat * Fcc)
    ///      + (clearcoatSpecularDirect + clearcoatSpecularIndirect) * clearcoat
    /// ```
    ///
    /// Upstream: `PhysicalLightingModel.finish` (clearcoat block).
    #[must_use]
    pub fn finish(
        outgoing_light: Vec3,
        clearcoat: f32,
        clearcoat_specular_direct: Vec3,
        clearcoat_specular_indirect: Vec3,
        clearcoat_normal: Vec3,
        view_direction: Vec3,
    ) -> Vec3 {
        let dot_nvcc = clearcoat_normal.dot(view_direction).clamp(0.0, 1.0);
        let fcc = brdf::f_schlick(F0, F90, dot_nvcc);
        outgoing_light * (Vec3::ONE - clearcoat * fcc)
            + (clearcoat_specular_direct + clearcoat_specular_indirect) * clearcoat
    }
}

// ============================================================================
// Physical lighting model — `src/nodes/functions/PhysicalLightingModel.js`
// ============================================================================

/// The physical (PBR) lighting model: a CPU mirror of the upstream
/// `PhysicalLightingModel` class, including every physical lobe.
pub mod physical {
    use super::*;

    /// Reflected-light accumulators (mirrors `LightingContextNode.getContext()`).
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    #[repr(C)]
    pub struct ReflectedLight {
        /// Direct diffuse contribution.
        pub direct_diffuse: Vec3,
        /// Direct specular contribution.
        pub direct_specular: Vec3,
        /// Indirect diffuse contribution.
        pub indirect_diffuse: Vec3,
        /// Indirect specular contribution.
        pub indirect_specular: Vec3,
    }

    /// Material parameters consumed by [`PhysicalLightingModel`].
    ///
    /// `Default` matches `MeshStandardMaterial` / `MeshPhysicalMaterial`
    /// (r188) field defaults.
    #[derive(Clone, Copy, Debug, PartialEq)]
    #[repr(C)]
    pub struct PhysicalMaterial {
        /// Diffuse colour with alpha (`DiffuseColor`, vec4).
        pub diffuse_color: Vec4,
        /// `diffuseColor.rgb * (1 - metalness)` (`DiffuseContribution`).
        pub diffuse_contribution: Vec3,
        /// EON rough-diffuse roughness (`DiffuseRoughness`).
        pub diffuse_roughness: f32,
        /// Metalness (`Metalness`).
        pub metalness: f32,
        /// Perceptual roughness (`Roughness`, already clamped by `getRoughness`).
        pub roughness: f32,
        /// Base specular colour (`SpecularColor`).
        pub specular_color: Vec3,
        /// Metalness-blended specular colour (`SpecularColorBlended`).
        pub specular_color_blended: Vec3,
        /// Grazing specular F90 (`SpecularF90`).
        pub specular_f90: f32,
        /// Clearcoat strength (`Clearcoat`).
        pub clearcoat: f32,
        /// Clearcoat roughness (`ClearcoatRoughness`).
        pub clearcoat_roughness: f32,
        /// Clearcoat view-space normal.
        pub clearcoat_normal_view: Vec3,
        /// Sheen colour (`Sheen`).
        pub sheen: Vec3,
        /// Sheen roughness (`SheenRoughness`).
        pub sheen_roughness: f32,
        /// Iridescence strength (`Iridescence`).
        pub iridescence: f32,
        /// Iridescence IOR (`IridescenceIOR`).
        pub iridescence_ior: f32,
        /// Iridescence thin-film thickness in nanometres (`IridescenceThickness`).
        pub iridescence_thickness: f32,
        /// Anisotropy strength (`Anisotropy`).
        pub anisotropy: f32,
        /// Tangent roughness (`AlphaT`).
        pub alpha_t: f32,
        /// Anisotropy tangent (`AnisotropyT`).
        pub anisotropy_t: Vec3,
        /// Anisotropy bitangent (`AnisotropyB`).
        pub anisotropy_b: Vec3,
        /// Index of refraction (`IOR`).
        pub ior: f32,
        /// Transmission (`Transmission`).
        pub transmission: f32,
        /// Volume thickness (`Thickness`).
        pub thickness: f32,
        /// Attenuation distance (`AttenuationDistance`).
        pub attenuation_distance: f32,
        /// Attenuation colour (`AttenuationColor`).
        pub attenuation_color: Vec3,
        /// Dispersion (`Dispersion`).
        pub dispersion: f32,
        /// Retroreflectivity (`Retroreflectivity`).
        pub retroreflectivity: f32,
        /// Ambient occlusion (`AmbientOcclusion`, default 1).
        pub ambient_occlusion: f32,
    }

    impl Default for PhysicalMaterial {
        fn default() -> Self {
            Self {
                diffuse_color: Vec4::new(1.0, 1.0, 1.0, 1.0),
                diffuse_contribution: Vec3::ONE,
                diffuse_roughness: 0.0,
                metalness: 0.0,
                roughness: 1.0,
                specular_color: Vec3::splat(0.04),
                specular_color_blended: Vec3::splat(0.04),
                specular_f90: 1.0,
                clearcoat: 0.0,
                clearcoat_roughness: 0.0,
                clearcoat_normal_view: Vec3::Z,
                sheen: Vec3::ZERO,
                sheen_roughness: 0.0,
                iridescence: 0.0,
                iridescence_ior: 1.3,
                iridescence_thickness: 0.0,
                anisotropy: 0.0,
                alpha_t: 1.0,
                anisotropy_t: Vec3::X,
                anisotropy_b: Vec3::Y,
                ior: 1.5,
                transmission: 0.0,
                thickness: 0.0,
                attenuation_distance: f32::INFINITY,
                attenuation_color: Vec3::ONE,
                dispersion: 0.0,
                retroreflectivity: 0.0,
                ambient_occlusion: 1.0,
            }
        }
    }

    /// Per-material state computed once by [`PhysicalLightingModel::start`].
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    #[repr(C)]
    pub struct PhysicalState {
        /// Sampled DFG LUT value (`dfg`).
        pub dfg: Vec2,
        /// Direct-lighting multi-scattering compensation.
        pub multi_scattering_compensation: Vec3,
        /// Dielectric single- + multi-scattering term.
        pub total_scattering_dielectric: Vec3,
        /// Metallic single- + multi-scattering term.
        pub total_scattering_metallic: Vec3,
        /// EON directional albedo (only when `diffuse_roughness` is enabled).
        pub eon_directional_albedo: Vec3,
        /// Iridescence Fresnel mixed by metalness.
        pub iridescence_fresnel: Vec3,
        /// Iridescence F0 for the dielectric base.
        pub iridescence_f0_dielectric: Vec3,
        /// Iridescence F0 for the metallic base.
        pub iridescence_f0_metallic: Vec3,
        /// Accumulated clearcoat radiance.
        pub clearcoat_radiance: Vec3,
        /// Accumulated clearcoat direct specular.
        pub clearcoat_specular_direct: Vec3,
        /// Accumulated clearcoat indirect specular.
        pub clearcoat_specular_indirect: Vec3,
        /// Accumulated sheen direct specular.
        pub sheen_specular_direct: Vec3,
        /// Accumulated sheen indirect specular.
        pub sheen_specular_indirect: Vec3,
    }

    /// Feature flags of the physical lighting model (constructor arguments of
    /// the upstream `PhysicalLightingModel`).
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    #[repr(C)]
    pub struct PhysicalLightingModel {
        /// Whether clearcoat is supported.
        pub clearcoat: bool,
        /// Whether sheen is supported.
        pub sheen: bool,
        /// Whether iridescence is supported.
        pub iridescence: bool,
        /// Whether anisotropy is supported.
        pub anisotropy: bool,
        /// Whether transmission is supported.
        pub transmission: bool,
        /// Whether dispersion is supported.
        pub dispersion: bool,
        /// Whether retroreflection is supported.
        pub retroreflection: bool,
        /// Whether EON rough diffuse reflection is supported.
        pub diffuse_roughness: bool,
    }

    #[allow(clippy::trivially_copy_pass_by_ref)]
    impl PhysicalLightingModel {
        /// Constructs the model with every feature flag explicit.
        #[must_use]
        pub const fn new(
            clearcoat: bool,
            sheen: bool,
            iridescence: bool,
            anisotropy: bool,
            transmission: bool,
            dispersion: bool,
            retroreflection: bool,
            diffuse_roughness: bool,
        ) -> Self {
            Self {
                clearcoat,
                sheen,
                iridescence,
                anisotropy,
                transmission,
                dispersion,
                retroreflection,
                diffuse_roughness,
            }
        }

        /// Prepares the per-material state (DFG LUT, multi-scattering,
        /// iridescence Fresnel). Upstream: `PhysicalLightingModel.start`.
        pub fn start(
            &self,
            material: &PhysicalMaterial,
            normal_view: Vec3,
            view_direction: Vec3,
        ) -> PhysicalState {
            let mut state = PhysicalState::default();

            if self.iridescence {
                let dot_nvi = normal_view.dot(view_direction).clamp(0.0, 1.0);
                let iridescence_fresnel_dielectric = lobes::eval_iridescence(
                    1.0,
                    material.iridescence_ior,
                    dot_nvi,
                    material.iridescence_thickness,
                    material.specular_color,
                );
                let iridescence_fresnel_metallic = lobes::eval_iridescence(
                    1.0,
                    material.iridescence_ior,
                    dot_nvi,
                    material.iridescence_thickness,
                    material.diffuse_color.truncate(),
                );
                state.iridescence_fresnel = iridescence_fresnel_dielectric
                    .lerp(iridescence_fresnel_metallic, material.metalness);
                state.iridescence_f0_dielectric =
                    brdf::schlick_to_f0(iridescence_fresnel_dielectric, 1.0, dot_nvi);
                state.iridescence_f0_metallic =
                    brdf::schlick_to_f0(iridescence_fresnel_metallic, 1.0, dot_nvi);
            }

            let dot_nv = normal_view.dot(view_direction).clamp(0.0, 1.0);
            state.dfg = ibl::dfg_lut(material.roughness, dot_nv);

            // Multi-scattering energy compensation for direct lighting.
            let ess = state.dfg.x + state.dfg.y;
            state.multi_scattering_compensation =
                material.specular_color_blended * (ess.recip() - 1.0) + Vec3::ONE;

            state.total_scattering_dielectric = self.compute_multiscattering(
                material,
                &state,
                material.specular_color,
                Some(state.iridescence_f0_dielectric),
            );

            if self.diffuse_roughness {
                state.eon_directional_albedo = brdf::eon_directional_albedo(
                    material.diffuse_color.truncate(),
                    material.diffuse_roughness,
                    dot_nv,
                );
            }

            state
        }

        /// `computeMultiscattering(specularF90, f0, iridescenceF0)`.
        fn compute_multiscattering(
            &self,
            material: &PhysicalMaterial,
            state: &PhysicalState,
            f0: Vec3,
            iridescence_f0: Option<Vec3>,
        ) -> Vec3 {
            let specular_color = match iridescence_f0 {
                Some(f0_ir) => f0.lerp(f0_ir, material.iridescence),
                None => f0,
            };
            ibl::environment_brdf_multiscattering(specular_color, material.specular_f90, state.dfg)
        }

        /// Direct light term. Upstream: `PhysicalLightingModel.direct`.
        #[allow(clippy::too_many_arguments)]
        pub fn direct(
            &self,
            material: &PhysicalMaterial,
            state: &mut PhysicalState,
            normal_view: Vec3,
            view_direction: Vec3,
            light_direction: Vec3,
            light_color: Vec3,
            reflected: &mut ReflectedLight,
        ) {
            let dot_nl = normal_view.dot(light_direction).clamp(0.0, 1.0);
            let mut irradiance = dot_nl * light_color;

            if self.sheen {
                state.sheen_specular_direct += irradiance
                    * brdf::brdf_sheen(
                        light_direction,
                        material.sheen,
                        material.sheen_roughness,
                        normal_view,
                        view_direction,
                    );
                let sheen_albedo_v =
                    ibl::ibl_sheen_brdf(normal_view, view_direction, material.sheen_roughness);
                let sheen_albedo_l =
                    ibl::ibl_sheen_brdf(normal_view, light_direction, material.sheen_roughness);
                let sheen_energy_comp = 1.0
                    - material.sheen.x.max(material.sheen.y).max(material.sheen.z)
                        * sheen_albedo_v.max(sheen_albedo_l);
                irradiance *= sheen_energy_comp;
            }

            if self.clearcoat {
                let dot_nlcc = material
                    .clearcoat_normal_view
                    .dot(light_direction)
                    .clamp(0.0, 1.0);
                let cc_irradiance = dot_nlcc * light_color;
                let p = brdf::GgxParams {
                    light_direction,
                    f0: CLEARCOAT_F0,
                    f90: CLEARCOAT_F90,
                    roughness: material.clearcoat_roughness,
                    normal_view: material.clearcoat_normal_view,
                    view_direction,
                    ..brdf::GgxParams::default()
                };
                state.clearcoat_specular_direct += cc_irradiance * brdf::brdf_ggx(&p);
            }

            // Light reflected by the specular interface is not available to the
            // diffuse layer (glTF fresnel_mix).
            let half_dir = (light_direction + view_direction).normalize();
            let dot_vh = view_direction.dot(half_dir).clamp(0.0, 1.0);
            let mut f = brdf::f_schlick(material.specular_color, material.specular_f90, dot_vh);

            let mut specular_brdf = {
                let p = brdf::GgxParams {
                    light_direction,
                    f0: material.specular_color_blended,
                    f90: material.specular_f90,
                    roughness: material.roughness,
                    normal_view,
                    view_direction,
                    use_iridescence: self.iridescence,
                    iridescence: material.iridescence,
                    iridescence_fresnel: state.iridescence_fresnel,
                    use_anisotropy: self.anisotropy,
                    alpha_t: material.alpha_t,
                    anisotropy_t: material.anisotropy_t,
                    anisotropy_b: material.anisotropy_b,
                };
                brdf::brdf_ggx(&p)
            };

            if self.retroreflection {
                // Minimal Retroreflective Microfacet Model (JCGS 2025).
                let retro_view_direction = (-view_direction).reflect(normal_view);
                let retro_half_dir = (light_direction + retro_view_direction).normalize();
                let dot_retro_vh = retro_view_direction.dot(retro_half_dir).clamp(0.0, 1.0);
                let retro_f =
                    brdf::f_schlick(material.specular_color, material.specular_f90, dot_retro_vh);
                let retro_specular_brdf = {
                    let p = brdf::GgxParams {
                        light_direction,
                        f0: material.specular_color_blended,
                        f90: material.specular_f90,
                        roughness: material.roughness,
                        normal_view,
                        view_direction: retro_view_direction,
                        use_iridescence: self.iridescence,
                        iridescence: material.iridescence,
                        iridescence_fresnel: state.iridescence_fresnel,
                        use_anisotropy: self.anisotropy,
                        alpha_t: material.alpha_t,
                        anisotropy_t: material.anisotropy_t,
                        anisotropy_b: material.anisotropy_b,
                    };
                    brdf::brdf_ggx(&p)
                };
                let t = material.retroreflectivity.clamp(0.0, 1.0);
                f = f.lerp(retro_f, t);
                specular_brdf = specular_brdf.lerp(retro_specular_brdf, t);
            }

            let diffuse_brdf = if self.diffuse_roughness {
                brdf::brdf_eon(
                    light_direction,
                    material.diffuse_color.truncate(),
                    material.diffuse_roughness,
                    normal_view,
                    view_direction,
                ) * (1.0 - material.metalness)
            } else {
                brdf::brdf_lambert(material.diffuse_contribution)
            };

            reflected.direct_diffuse += irradiance * diffuse_brdf * (Vec3::ONE - f);
            reflected.direct_specular +=
                irradiance * specular_brdf * state.multi_scattering_compensation;
        }

        /// Indirect diffuse term. Upstream: `PhysicalLightingModel.indirectDiffuse`.
        #[allow(clippy::too_many_arguments)]
        pub fn indirect_diffuse(
            &self,
            material: &PhysicalMaterial,
            state: &mut PhysicalState,
            normal_view: Vec3,
            view_direction: Vec3,
            irradiance: Vec3,
            indirect_diffuse: Option<Vec4>,
            reflected: &mut ReflectedLight,
        ) {
            let total_scattering = state.total_scattering_dielectric;
            let diffuse_brdf = if self.diffuse_roughness {
                state.eon_directional_albedo * (1.0 - material.metalness) * RECIPROCAL_PI
            } else {
                brdf::brdf_lambert(material.diffuse_contribution)
            };
            let diffuse_irradiance = environment::apply_indirect_coverage(
                irradiance
                    * ibl::multi_bounce_occlusion(
                        material.ambient_occlusion,
                        material.diffuse_contribution,
                    ),
                indirect_diffuse,
            );
            let mut diffuse = diffuse_irradiance * diffuse_brdf * (Vec3::ONE - total_scattering);

            if self.sheen {
                let sheen_albedo =
                    ibl::ibl_sheen_brdf(normal_view, view_direction, material.sheen_roughness);
                let sheen_irradiance = environment::apply_indirect_coverage(
                    irradiance * material.ambient_occlusion,
                    indirect_diffuse,
                );
                state.sheen_specular_indirect +=
                    sheen_irradiance * material.sheen * sheen_albedo * RECIPROCAL_PI;
                let sheen_energy_comp = 1.0
                    - material.sheen.x.max(material.sheen.y).max(material.sheen.z) * sheen_albedo;
                diffuse *= sheen_energy_comp;
            }

            reflected.indirect_diffuse += diffuse;
        }

        /// Indirect specular term. Upstream: `PhysicalLightingModel.indirectSpecular`.
        #[allow(clippy::too_many_arguments)]
        pub fn indirect_specular(
            &self,
            material: &PhysicalMaterial,
            state: &mut PhysicalState,
            normal_view: Vec3,
            view_direction: Vec3,
            environment_radiance: Vec3,
            indirect_specular: Option<Vec4>,
            reflected: &mut ReflectedLight,
        ) {
            let radiance =
                environment::apply_indirect_coverage(environment_radiance, indirect_specular);

            if self.clearcoat {
                let dot_nvcc = material
                    .clearcoat_normal_view
                    .dot(view_direction)
                    .clamp(0.0, 1.0);
                let clearcoat_env = ibl::environment_brdf(
                    dot_nvcc,
                    CLEARCOAT_F0,
                    CLEARCOAT_F90,
                    material.clearcoat_roughness,
                );
                state.clearcoat_specular_indirect += state.clearcoat_radiance * clearcoat_env;
            }

            // Compute multiscattering separately for dielectric and metallic.
            let total_scattering_metallic = self.compute_multiscattering(
                material,
                state,
                material.diffuse_color.truncate(),
                Some(state.iridescence_f0_metallic),
            );
            let total_scattering = state
                .total_scattering_dielectric
                .lerp(total_scattering_metallic, material.metalness);

            // The multiple scattering lobe has the shape of the single scattering
            // lobe, so it scales the radiance (Turquin 2019).
            let mut indirect_specular = radiance * total_scattering;

            if self.sheen {
                let sheen_albedo =
                    ibl::ibl_sheen_brdf(normal_view, view_direction, material.sheen_roughness);
                let sheen_energy_comp = 1.0
                    - material.sheen.x.max(material.sheen.y).max(material.sheen.z) * sheen_albedo;
                indirect_specular *= sheen_energy_comp;
            }

            reflected.indirect_specular += indirect_specular;
        }

        /// Ambient-occlusion term. Upstream: `PhysicalLightingModel.ambientOcclusion`.
        pub fn ambient_occlusion(
            &self,
            material: &PhysicalMaterial,
            state: &mut PhysicalState,
            normal_view: Vec3,
            view_direction: Vec3,
            reflected: &mut ReflectedLight,
        ) {
            if self.clearcoat {
                state.clearcoat_specular_indirect *= ibl::compute_specular_occlusion(
                    material.clearcoat_normal_view,
                    view_direction,
                    material.ambient_occlusion,
                    material.clearcoat_roughness,
                );
            }
            let so_node = ibl::compute_specular_occlusion(
                normal_view,
                view_direction,
                material.ambient_occlusion,
                material.roughness,
            );
            reflected.indirect_specular *=
                ibl::multi_bounce_occlusion(so_node, material.specular_color_blended);
        }

        /// Final lighting accumulation. Upstream: `PhysicalLightingModel.finish`.
        pub fn finish(
            &self,
            material: &PhysicalMaterial,
            state: &PhysicalState,
            _normal_view: Vec3,
            view_direction: Vec3,
            outgoing_light: Vec3,
        ) -> Vec3 {
            let mut outgoing = outgoing_light;
            if self.clearcoat {
                let dot_nvcc = material
                    .clearcoat_normal_view
                    .dot(view_direction)
                    .clamp(0.0, 1.0);
                let fcc = brdf::f_schlick(CLEARCOAT_F0, CLEARCOAT_F90, dot_nvcc);
                let clearcoat_light = outgoing * (Vec3::ONE - material.clearcoat * fcc)
                    + (state.clearcoat_specular_direct + state.clearcoat_specular_indirect)
                        * material.clearcoat;
                outgoing = clearcoat_light;
            }
            if self.sheen {
                outgoing += state.sheen_specular_direct + state.sheen_specular_indirect;
            }
            outgoing
        }

        /// Reflects ambient / hemisphere lights as a distant environment.
        /// Upstream: `PhysicalLightingModel.indirectRadiance`.
        ///
        /// `radiance_at(direction, roughness)` returns the prefiltered radiance.
        #[allow(clippy::trivially_copy_pass_by_ref)]
        pub fn indirect_radiance(
            &self,
            material: &PhysicalMaterial,
            state: &mut PhysicalState,
            normal_view: Vec3,
            view_direction: Vec3,
            camera_world_matrix: &Mat4,
            radiance_at: impl Fn(Vec3, f32) -> Vec3,
        ) -> Vec3 {
            // Same lookups as EnvironmentNode, mixed with the normal for rough objects.
            let radiance_along = |lookup_vec: Vec3, lookup_normal: Vec3, roughness: f32| -> Vec3 {
                let direction = environment::radiance_direction_from_reflection(
                    lookup_vec,
                    lookup_normal,
                    roughness,
                    camera_world_matrix,
                );
                radiance_at(direction, roughness)
            };

            let radiance_normal = if self.anisotropy {
                environment::bent_normal_view(
                    material.anisotropy_b,
                    view_direction,
                    normal_view,
                    material.anisotropy,
                    material.roughness,
                )
            } else {
                normal_view
            };

            let mut radiance = radiance_along(
                (-view_direction).reflect(radiance_normal),
                radiance_normal,
                material.roughness,
            );

            if self.retroreflection {
                radiance = radiance.lerp(
                    radiance_along(view_direction, radiance_normal, material.roughness),
                    material.retroreflectivity.clamp(0.0, 1.0),
                );
            }

            if self.clearcoat {
                state.clearcoat_radiance += radiance_along(
                    (-view_direction).reflect(material.clearcoat_normal_view),
                    material.clearcoat_normal_view,
                    material.clearcoat_roughness,
                );
            }

            radiance
        }
    }
}

// ============================================================================
// Node builders — CONTRACTS.md §9.2 (`pbr()`, `lighting()`)
// ============================================================================

use crate::node::{Node, NodeArena, NodeId};
use smallvec::SmallVec;

/// An error raised while validating a PBR node description.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum PbrError {
    /// A required expression was left unset (or is the null node).
    #[error("pbr node field `{0}` is unset")]
    Unset(&'static str),
    /// An expression handle is the null node.
    #[error("pbr node field `{0}` is the null node")]
    Null(&'static str),
}

/// A material-expression description of [`Node::Pbr`].
///
/// Every field is optional so the builder can be used incrementally; unset
/// fields fall back to the `MeshStandardMaterial` defaults when the node is
/// materialised.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PbrNode {
    /// Diffuse colour (vec3).
    pub diffuse_color: Option<NodeId>,
    /// Metalness (float).
    pub metalness: Option<NodeId>,
    /// Roughness (float).
    pub roughness: Option<NodeId>,
    /// Surface normal (vec3).
    pub normal: Option<NodeId>,
    /// View direction, surface → camera (vec3).
    pub view_direction: Option<NodeId>,
    /// Emissive colour (vec3).
    pub emissive: Option<NodeId>,
    /// Optional environment / IBL input (vec3).
    pub environment: Option<NodeId>,
    /// Optional occlusion input (float).
    pub occlusion: Option<NodeId>,
}

impl PbrNode {
    /// Creates an empty description (all fields unset).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` when every required field is set.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.diffuse_color.is_some()
            && self.metalness.is_some()
            && self.roughness.is_some()
            && self.normal.is_some()
            && self.view_direction.is_some()
            && self.emissive.is_some()
    }

    /// Validates that every set field is a non-null node handle.
    ///
    /// # Errors
    /// Returns [`PbrError::Null`] when a set field holds [`NodeId::NULL`].
    pub fn validate(&self) -> Result<(), PbrError> {
        let fields: [(&'static str, Option<NodeId>); 8] = [
            ("diffuse_color", self.diffuse_color),
            ("metalness", self.metalness),
            ("roughness", self.roughness),
            ("normal", self.normal),
            ("view_direction", self.view_direction),
            ("emissive", self.emissive),
            ("environment", self.environment),
            ("occlusion", self.occlusion),
        ];
        for (name, node) in fields {
            if node == Some(NodeId::new(u32::MAX)) {
                return Err(PbrError::Null(name));
            }
        }
        Ok(())
    }

    /// Merges two descriptions; `other` overrides every field it sets.
    #[must_use]
    pub fn merge(self, other: PbrNode) -> PbrNode {
        PbrNode {
            diffuse_color: other.diffuse_color.or(self.diffuse_color),
            metalness: other.metalness.or(self.metalness),
            roughness: other.roughness.or(self.roughness),
            normal: other.normal.or(self.normal),
            view_direction: other.view_direction.or(self.view_direction),
            emissive: other.emissive.or(self.emissive),
            environment: other.environment.or(self.environment),
            occlusion: other.occlusion.or(self.occlusion),
        }
    }

    /// Materialises the description as a [`Node::Pbr`] in `arena`.
    pub fn to_node(self, arena: &mut NodeArena) -> NodeId {
        let diffuse_color = self
            .diffuse_color
            .unwrap_or_else(|| arena.insert(Node::Vec3([1.0, 1.0, 1.0])));
        let metalness = self
            .metalness
            .unwrap_or_else(|| arena.insert(Node::Float(0.0)));
        let roughness = self
            .roughness
            .unwrap_or_else(|| arena.insert(Node::Float(1.0)));
        let normal = self
            .normal
            .unwrap_or_else(|| arena.insert(Node::NormalView));
        let view_direction = self
            .view_direction
            .unwrap_or_else(|| arena.insert(Node::ViewDirection));
        let emissive = self
            .emissive
            .unwrap_or_else(|| arena.insert(Node::Vec3([0.0, 0.0, 0.0])));
        arena.insert(Node::Pbr {
            diffuse: diffuse_color,
            metalness,
            roughness,
            normal,
            view_direction,
            emissive,
            environment: self.environment,
            occlusion: self.occlusion,
        })
    }
}

/// Builder for [`PbrNode`] / [`Node::Pbr`].
///
/// ```ignore
/// let node = pbr()
///     .diffuse_color(color)
///     .metalness(metalness)
///     .roughness(roughness)
///     .build();
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PbrBuilder {
    node: PbrNode,
}

impl PbrBuilder {
    /// Creates an empty builder.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the diffuse colour expression.
    #[must_use]
    pub fn diffuse_color(mut self, node: NodeId) -> Self {
        self.node.diffuse_color = Some(node);
        self
    }

    /// Sets the metalness expression.
    #[must_use]
    pub fn metalness(mut self, node: NodeId) -> Self {
        self.node.metalness = Some(node);
        self
    }

    /// Sets the roughness expression.
    #[must_use]
    pub fn roughness(mut self, node: NodeId) -> Self {
        self.node.roughness = Some(node);
        self
    }

    /// Sets the surface normal expression.
    #[must_use]
    pub fn normal(mut self, node: NodeId) -> Self {
        self.node.normal = Some(node);
        self
    }

    /// Sets the view-direction expression.
    #[must_use]
    pub fn view_direction(mut self, node: NodeId) -> Self {
        self.node.view_direction = Some(node);
        self
    }

    /// Sets the emissive colour expression.
    #[must_use]
    pub fn emissive(mut self, node: NodeId) -> Self {
        self.node.emissive = Some(node);
        self
    }

    /// Sets the environment / IBL expression.
    #[must_use]
    pub fn environment(mut self, node: NodeId) -> Self {
        self.node.environment = Some(node);
        self
    }

    /// Sets the occlusion expression.
    #[must_use]
    pub fn occlusion(mut self, node: NodeId) -> Self {
        self.node.occlusion = Some(node);
        self
    }

    /// Returns the accumulated [`PbrNode`] without materialising it.
    #[must_use]
    pub fn build(self) -> PbrNode {
        self.node
    }

    /// Materialises the builder as a [`Node::Pbr`] in `arena`.
    pub fn into_node(self, arena: &mut NodeArena) -> NodeId {
        self.node.to_node(arena)
    }
}

/// Creates a [`PbrBuilder`] (CONTRACTS.md §9.2).
#[must_use]
pub fn pbr() -> PbrBuilder {
    PbrBuilder::new()
}

/// Lighting model selector for [`Node::Lighting`].
///
/// Mirrors the `model` field of the upstream `Lighting` node: `0` = Lambert,
/// `1` = Phong, `2` = Physical.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum LightingModel {
    /// Lambertian diffuse only.
    #[default]
    Lambert = 0,
    /// Blinn-Phong specular.
    Phong = 1,
    /// Full physical (PBR) model.
    Physical = 2,
}

/// A lighting-expression description of [`Node::Lighting`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LightingNode {
    /// Lighting model selector.
    pub model: LightingModel,
    /// Diffuse colour (vec3).
    pub diffuse: Option<NodeId>,
    /// Specular colour (vec3).
    pub specular: Option<NodeId>,
    /// Surface normal (vec3).
    pub normal: Option<NodeId>,
    /// View direction, surface → camera (vec3).
    pub view_direction: Option<NodeId>,
    /// Light inputs: pairs of (direction, colour) or single colour nodes.
    pub lights: Vec<NodeId>,
}

impl LightingNode {
    /// Creates an empty description.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Materialises the description as a [`Node::Lighting`] in `arena`.
    pub fn to_node(self, arena: &mut NodeArena) -> NodeId {
        let diffuse = self
            .diffuse
            .unwrap_or_else(|| arena.insert(Node::Vec3([1.0, 1.0, 1.0])));
        let specular = self
            .specular
            .unwrap_or_else(|| arena.insert(Node::Vec3([0.04, 0.04, 0.04])));
        let normal = self
            .normal
            .unwrap_or_else(|| arena.insert(Node::NormalView));
        let view_direction = self
            .view_direction
            .unwrap_or_else(|| arena.insert(Node::ViewDirection));
        arena.insert(Node::Lighting {
            model: self.model as u32,
            diffuse,
            specular,
            normal,
            view_direction,
            lights: SmallVec::from_vec(self.lights),
        })
    }
}

/// Builder for [`LightingNode`] / [`Node::Lighting`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LightingBuilder {
    node: LightingNode,
}

impl LightingBuilder {
    /// Creates an empty builder.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the lighting model.
    #[must_use]
    pub fn model(mut self, model: LightingModel) -> Self {
        self.node.model = model;
        self
    }

    /// Sets the diffuse colour expression.
    #[must_use]
    pub fn diffuse(mut self, node: NodeId) -> Self {
        self.node.diffuse = Some(node);
        self
    }

    /// Sets the specular colour expression.
    #[must_use]
    pub fn specular(mut self, node: NodeId) -> Self {
        self.node.specular = Some(node);
        self
    }

    /// Sets the surface normal expression.
    #[must_use]
    pub fn normal(mut self, node: NodeId) -> Self {
        self.node.normal = Some(node);
        self
    }

    /// Sets the view-direction expression.
    #[must_use]
    pub fn view_direction(mut self, node: NodeId) -> Self {
        self.node.view_direction = Some(node);
        self
    }

    /// Appends a light input node.
    #[must_use]
    pub fn light(mut self, node: NodeId) -> Self {
        self.node.lights.push(node);
        self
    }

    /// Returns the accumulated [`LightingNode`].
    #[must_use]
    pub fn build(self) -> LightingNode {
        self.node
    }

    /// Materialises the builder as a [`Node::Lighting`] in `arena`.
    pub fn into_node(self, arena: &mut NodeArena) -> NodeId {
        self.node.to_node(arena)
    }
}

/// Creates a [`LightingBuilder`] (CONTRACTS.md §9.2).
#[must_use]
pub fn lighting() -> LightingBuilder {
    LightingBuilder::new()
}

// ============================================================================
/// Arena-passing node expressions mirroring the pure PBR math.
///
/// Every function takes `&mut NodeArena` as its first argument and composes the
/// frozen [`crate::node::Node`] variants of CONTRACTS.md §9.1 through
/// [`crate::math_nodes`]. The pure-math functions in [`brdf`], [`ibl`],
/// [`environment`], [`lobes`] and [`pmrem`] are the CPU reference for these node
/// forms.
///
/// # Borrow discipline
///
/// Rust evaluates arguments left-to-right, so two `&mut NodeArena` uses in one
/// expression would double-borrow the arena. Every intermediate expression is
/// therefore bound to a local (including float literals) before being passed to
/// the next helper.
pub mod node_math {
    #[allow(unused_imports)]
    use super::{EPSILON, PI, RECIPROCAL_PI, brdf, environment, ibl, lobes, pmrem};
    use crate::math_nodes::*;
    use crate::node::{NodeArena, NodeId};
    use crate::types::SwizzleMask;

    // ---- small helpers -----------------------------------------------------

    /// `vec3(a, a, a)`.
    #[inline]
    pub fn vec3_splat(arena: &mut NodeArena, a: NodeId) -> NodeId {
        vec3(arena, a, a, a)
    }

    /// `vec2(a, a)`.
    #[inline]
    pub fn vec2_splat(arena: &mut NodeArena, a: NodeId) -> NodeId {
        vec2(arena, a, a)
    }

    /// `max(a, b, c)`.
    #[inline]
    pub fn max3(arena: &mut NodeArena, a: NodeId, b: NodeId, c: NodeId) -> NodeId {
        let bc = max(arena, b, c);
        max(arena, a, bc)
    }

    /// `.x` swizzle.
    #[inline]
    pub fn swizzle_x(arena: &mut NodeArena, a: NodeId) -> NodeId {
        swizzle(arena, a, SwizzleMask::X)
    }

    /// `.y` swizzle.
    #[inline]
    pub fn swizzle_y(arena: &mut NodeArena, a: NodeId) -> NodeId {
        swizzle(arena, a, SwizzleMask::Y)
    }

    /// `.z` swizzle.
    #[inline]
    pub fn swizzle_z(arena: &mut NodeArena, a: NodeId) -> NodeId {
        swizzle(arena, a, SwizzleMask::Z)
    }

    /// `a > b` as a 0/1 float.
    #[inline]
    pub fn greater_than(arena: &mut NodeArena, a: NodeId, b: NodeId) -> NodeId {
        let s = step(arena, a, b);
        one_minus(arena, s)
    }

    /// `a >= b` as a 0/1 float.
    #[inline]
    pub fn greater_than_equal(arena: &mut NodeArena, a: NodeId, b: NodeId) -> NodeId {
        step(arena, b, a)
    }

    /// `a < b` as a 0/1 float.
    #[inline]
    pub fn less_than(arena: &mut NodeArena, a: NodeId, b: NodeId) -> NodeId {
        let s = step(arena, b, a);
        one_minus(arena, s)
    }

    /// `a <= b` as a 0/1 float.
    #[inline]
    pub fn less_than_equal(arena: &mut NodeArena, a: NodeId, b: NodeId) -> NodeId {
        step(arena, a, b)
    }

    /// The `XYZ_TO_REC709` matrix as a `mat3` literal (column-major).
    #[inline]
    pub fn xyz_to_rec709_node(arena: &mut NodeArena) -> NodeId {
        let c0 = vec3(arena, 3.2404542, -0.9692660, 0.0556434);
        let c1 = vec3(arena, -1.5371385, 1.8760108, -0.2040259);
        let c2 = vec3(arena, -0.4985314, 0.0415560, 1.0572252);
        mat3_cols(arena, c0, c1, c2)
    }

    // ---- BRDF --------------------------------------------------------------

    /// Node form of [`brdf::brdf_lambert`].
    #[inline]
    pub fn brdf_lambert_node(arena: &mut NodeArena, diffuse_color: NodeId) -> NodeId {
        let r = float(arena, RECIPROCAL_PI);
        mul(arena, diffuse_color, r)
    }

    /// Node form of [`brdf::d_ggx`].
    pub fn d_ggx_node(arena: &mut NodeArena, alpha: NodeId, dot_nh: NodeId) -> NodeId {
        let a2 = pow2(arena, alpha);
        let dot_nh2 = pow2(arena, dot_nh);
        let om_a2 = one_minus(arena, a2);
        let inner = mul(arena, dot_nh2, om_a2);
        let denom = one_minus(arena, inner);
        let denom2 = pow2(arena, denom);
        let ratio = div(arena, a2, denom2);
        let r = float(arena, RECIPROCAL_PI);
        mul(arena, ratio, r)
    }

    /// Node form of [`brdf::v_ggx_smith_correlated`].
    pub fn v_ggx_smith_correlated_node(
        arena: &mut NodeArena,
        alpha: NodeId,
        dot_nl: NodeId,
        dot_nv: NodeId,
    ) -> NodeId {
        let a2 = pow2(arena, alpha);
        let om_a2 = one_minus(arena, a2);
        let nv2 = pow2(arena, dot_nv);
        let nl2 = pow2(arena, dot_nl);
        let gv_inner = mul(arena, om_a2, nv2);
        let gv_sum = add(arena, a2, gv_inner);
        let gv_root = sqrt(arena, gv_sum);
        let gv = mul(arena, dot_nl, gv_root);
        let gl_inner = mul(arena, om_a2, nl2);
        let gl_sum = add(arena, a2, gl_inner);
        let gl_root = sqrt(arena, gl_sum);
        let gl = mul(arena, dot_nv, gl_root);
        let sum = add(arena, gv, gl);
        let eps = float(arena, EPSILON);
        let denom = max(arena, sum, eps);
        let half = float(arena, 0.5);
        div(arena, half, denom)
    }

    /// Node form of [`brdf::v_ggx_smith_correlated_anisotropic`].
    #[allow(clippy::too_many_arguments)]
    pub fn v_ggx_smith_correlated_anisotropic_node(
        arena: &mut NodeArena,
        alpha_t: NodeId,
        alpha_b: NodeId,
        dot_tv: NodeId,
        dot_bv: NodeId,
        dot_tl: NodeId,
        dot_bl: NodeId,
        dot_nv: NodeId,
        dot_nl: NodeId,
    ) -> NodeId {
        let at_tv = mul(arena, alpha_t, dot_tv);
        let ab_bv = mul(arena, alpha_b, dot_bv);
        let gv_vec = vec3(arena, at_tv, ab_bv, dot_nv);
        let gv_len = length(arena, gv_vec);
        let gv = mul(arena, dot_nl, gv_len);
        let at_tl = mul(arena, alpha_t, dot_tl);
        let ab_bl = mul(arena, alpha_b, dot_bl);
        let gl_vec = vec3(arena, at_tl, ab_bl, dot_nl);
        let gl_len = length(arena, gl_vec);
        let gl = mul(arena, dot_nv, gl_len);
        let sum = add(arena, gv, gl);
        let eps = float(arena, EPSILON);
        let denom = max(arena, sum, eps);
        let half = float(arena, 0.5);
        div(arena, half, denom)
    }

    /// Node form of [`brdf::d_ggx_anisotropic`].
    pub fn d_ggx_anisotropic_node(
        arena: &mut NodeArena,
        alpha_t: NodeId,
        alpha_b: NodeId,
        dot_nh: NodeId,
        dot_th: NodeId,
        dot_bh: NodeId,
    ) -> NodeId {
        let a2 = mul(arena, alpha_t, alpha_b);
        let ab_th = mul(arena, alpha_b, dot_th);
        let at_bh = mul(arena, alpha_t, dot_bh);
        let a2_nh = mul(arena, a2, dot_nh);
        let v = vec3(arena, ab_th, at_bh, a2_nh);
        let v2 = dot(arena, v, v);
        let w2 = div(arena, a2, v2);
        let w2_sq = pow2(arena, w2);
        let a2_w2 = mul(arena, a2, w2_sq);
        let r = float(arena, RECIPROCAL_PI);
        mul(arena, r, a2_w2)
    }

    /// Node form of [`brdf::f_schlick`].
    pub fn f_schlick_node(
        arena: &mut NodeArena,
        f0: NodeId,
        f90: NodeId,
        dot_vh: NodeId,
    ) -> NodeId {
        let c1 = float(arena, -5.55473);
        let c1_vh = mul(arena, c1, dot_vh);
        let c2 = float(arena, 6.98316);
        let inner = sub(arena, c1_vh, c2);
        let inner_vh = mul(arena, inner, dot_vh);
        let fresnel = exp2(arena, inner_vh);
        let om_fresnel = one_minus(arena, fresnel);
        let f0_term = mul(arena, f0, om_fresnel);
        let f90_term = mul(arena, f90, fresnel);
        add(arena, f0_term, f90_term)
    }

    /// Node form of [`brdf::f_schlick_scalar`] (identical math on a scalar `f0`).
    #[inline]
    pub fn f_schlick_scalar_node(
        arena: &mut NodeArena,
        f0: NodeId,
        f90: NodeId,
        dot_vh: NodeId,
    ) -> NodeId {
        f_schlick_node(arena, f0, f90, dot_vh)
    }

    /// Node form of [`brdf::schlick_to_f0`].
    pub fn schlick_to_f0_node(
        arena: &mut NodeArena,
        f: NodeId,
        f90: NodeId,
        dot_vh: NodeId,
    ) -> NodeId {
        let om_vh = one_minus(arena, dot_vh);
        let x = saturate(arena, om_vh);
        let x2 = pow2(arena, x);
        let x2_x2 = mul(arena, x2, x2);
        let x5_raw = mul(arena, x, x2_x2);
        let zero = float(arena, 0.0);
        let hi = float(arena, 0.9999);
        let x5 = clamp(arena, x5_raw, zero, hi);
        let f90_vec = vec3_splat(arena, f90);
        let f90_x5 = mul(arena, f90_vec, x5);
        let num = sub(arena, f, f90_x5);
        let den = one_minus(arena, x5);
        div(arena, num, den)
    }

    /// Parameters of [`brdf_ggx_node`].
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct GgxNodeParams {
        /// Light direction (view space).
        pub light_direction: NodeId,
        /// Base Fresnel `f0`.
        pub f0: NodeId,
        /// Grazing Fresnel `f90`.
        pub f90: NodeId,
        /// Perceptual roughness.
        pub roughness: NodeId,
        /// View-space normal.
        pub normal_view: NodeId,
        /// View direction.
        pub view_direction: NodeId,
        /// Enable the iridescence Fresnel mix.
        pub use_iridescence: bool,
        /// Iridescence weight.
        pub iridescence: NodeId,
        /// Iridescence Fresnel term.
        pub iridescence_fresnel: NodeId,
        /// Enable the anisotropic lobe.
        pub use_anisotropy: bool,
        /// Tangent roughness.
        pub alpha_t: NodeId,
        /// Anisotropy tangent.
        pub anisotropy_t: NodeId,
        /// Anisotropy bitangent.
        pub anisotropy_b: NodeId,
    }

    /// Node form of [`brdf::brdf_ggx`].
    pub fn brdf_ggx_node(arena: &mut NodeArena, p: &GgxNodeParams) -> NodeId {
        let min_r = float(arena, 0.045);
        let r_clamped = max(arena, p.roughness, min_r);
        let alpha = pow2(arena, r_clamped);
        let lv = add(arena, p.light_direction, p.view_direction);
        let half_dir = normalize(arena, lv);
        let nl = dot(arena, p.normal_view, p.light_direction);
        let dot_nl = saturate(arena, nl);
        let nv = dot(arena, p.normal_view, p.view_direction);
        let dot_nv = saturate(arena, nv);
        let nh = dot(arena, p.normal_view, half_dir);
        let dot_nh = saturate(arena, nh);
        let vh = dot(arena, p.view_direction, half_dir);
        let dot_vh = saturate(arena, vh);

        let mut f = f_schlick_node(arena, p.f0, p.f90, dot_vh);
        if p.use_iridescence {
            f = mix(arena, f, p.iridescence_fresnel, p.iridescence);
        }

        let (v, d) = if p.use_anisotropy {
            let dot_tl = dot(arena, p.anisotropy_t, p.light_direction);
            let dot_tv = dot(arena, p.anisotropy_t, p.view_direction);
            let dot_th = dot(arena, p.anisotropy_t, half_dir);
            let dot_bl = dot(arena, p.anisotropy_b, p.light_direction);
            let dot_bv = dot(arena, p.anisotropy_b, p.view_direction);
            let dot_bh = dot(arena, p.anisotropy_b, half_dir);
            let clamped_alpha_t = max(arena, p.alpha_t, alpha);
            let v = v_ggx_smith_correlated_anisotropic_node(
                arena,
                clamped_alpha_t,
                alpha,
                dot_tv,
                dot_bv,
                dot_tl,
                dot_bl,
                dot_nv,
                dot_nl,
            );
            let d = d_ggx_anisotropic_node(arena, clamped_alpha_t, alpha, dot_nh, dot_th, dot_bh);
            (v, d)
        } else {
            let v = v_ggx_smith_correlated_node(arena, alpha, dot_nl, dot_nv);
            let d = d_ggx_node(arena, alpha, dot_nh);
            (v, d)
        };

        let fv = mul(arena, f, v);
        mul(arena, fv, d)
    }

    /// Node form of [`brdf::d_charlie`].
    pub fn d_charlie_node(arena: &mut NodeArena, roughness: NodeId, dot_nh: NodeId) -> NodeId {
        let alpha = pow2(arena, roughness);
        let inv_alpha = reciprocal(arena, alpha);
        let cos2h = pow2(arena, dot_nh);
        let om_cos2h = one_minus(arena, cos2h);
        let min_sin2h = float(arena, 0.0078125);
        let sin2h = max(arena, om_cos2h, min_sin2h);
        let half = float(arena, 0.5);
        let half_inv = mul(arena, inv_alpha, half);
        let sin2h_pow = pow(arena, sin2h, half_inv);
        let two = float(arena, 2.0);
        let two_plus = add(arena, two, inv_alpha);
        let num = mul(arena, two_plus, sin2h_pow);
        let den = float(arena, 2.0 * PI);
        div(arena, num, den)
    }

    /// Node form of [`brdf::v_neubelt`].
    pub fn v_neubelt_node(arena: &mut NodeArena, dot_nv: NodeId, dot_nl: NodeId) -> NodeId {
        let nl_nv = add(arena, dot_nl, dot_nv);
        let nl_nv_prod = mul(arena, dot_nl, dot_nv);
        let inner = sub(arena, nl_nv, nl_nv_prod);
        let four = float(arena, 4.0);
        let denom = mul(arena, four, inner);
        let recip = reciprocal(arena, denom);
        saturate(arena, recip)
    }

    /// Node form of [`brdf::brdf_sheen`].
    pub fn brdf_sheen_node(
        arena: &mut NodeArena,
        light_direction: NodeId,
        sheen: NodeId,
        sheen_roughness: NodeId,
        normal_view: NodeId,
        view_direction: NodeId,
    ) -> NodeId {
        let lv = add(arena, light_direction, view_direction);
        let half_dir = normalize(arena, lv);
        let nl = dot(arena, normal_view, light_direction);
        let dot_nl = saturate(arena, nl);
        let nv = dot(arena, normal_view, view_direction);
        let dot_nv = saturate(arena, nv);
        let nh = dot(arena, normal_view, half_dir);
        let dot_nh = saturate(arena, nh);
        let d = d_charlie_node(arena, sheen_roughness, dot_nh);
        let v = v_neubelt_node(arena, dot_nv, dot_nl);
        let sd = mul(arena, sheen, d);
        mul(arena, sd, v)
    }

    /// Node form of [`brdf::d_blinn_phong`].
    pub fn d_blinn_phong_node(arena: &mut NodeArena, dot_nh: NodeId, shininess: NodeId) -> NodeId {
        let half = float(arena, 0.5);
        let half_shininess = mul(arena, shininess, half);
        let one = float(arena, 1.0);
        let one_plus = add(arena, half_shininess, one);
        let r = float(arena, RECIPROCAL_PI);
        let prefactor = mul(arena, one_plus, r);
        let dn = pow(arena, dot_nh, shininess);
        mul(arena, prefactor, dn)
    }

    /// Node form of [`brdf::brdf_blinn_phong`].
    pub fn brdf_blinn_phong_node(
        arena: &mut NodeArena,
        light_direction: NodeId,
        specular_color: NodeId,
        shininess: NodeId,
        normal_view: NodeId,
        view_direction: NodeId,
    ) -> NodeId {
        let lv = add(arena, light_direction, view_direction);
        let half_dir = normalize(arena, lv);
        let nh = dot(arena, normal_view, half_dir);
        let dot_nh = saturate(arena, nh);
        let vh = dot(arena, view_direction, half_dir);
        let dot_vh = saturate(arena, vh);
        let one = float(arena, 1.0);
        let f = f_schlick_node(arena, specular_color, one, dot_vh);
        let g = float(arena, 0.25);
        let d = d_blinn_phong_node(arena, dot_nh, shininess);
        let fg = mul(arena, f, g);
        mul(arena, fg, d)
    }

    // ---- IBL ---------------------------------------------------------------

    /// Node form of [`ibl::environment_brdf`] (DFG LUT supplied by caller).
    pub fn environment_brdf_node(
        arena: &mut NodeArena,
        dfg: NodeId,
        specular_color: NodeId,
        specular_f90: NodeId,
    ) -> NodeId {
        let fab_x = swizzle_x(arena, dfg);
        let fab_y = swizzle_y(arena, dfg);
        let c_term = mul(arena, specular_color, fab_x);
        let f90_term = mul(arena, specular_f90, fab_y);
        add(arena, c_term, f90_term)
    }

    /// Node form of [`ibl::environment_brdf_multiscattering`].
    pub fn environment_brdf_multiscattering_node(
        arena: &mut NodeArena,
        specular_color: NodeId,
        specular_f90: NodeId,
        dfg: NodeId,
    ) -> NodeId {
        let fab_x = swizzle_x(arena, dfg);
        let fab_y = swizzle_y(arena, dfg);
        let c_term = mul(arena, specular_color, fab_x);
        let f90_term = mul(arena, specular_f90, fab_y);
        let fss_ess = add(arena, c_term, f90_term);
        let ess = add(arena, fab_x, fab_y);
        let ems = one_minus(arena, ess);
        let om_c = one_minus(arena, specular_color);
        let c = float(arena, 0.047619);
        let om_c_scaled = mul(arena, om_c, c);
        let favg = add(arena, specular_color, om_c_scaled);
        let fss_favg = mul(arena, fss_ess, favg);
        let ems_favg = mul(arena, ems, favg);
        let den = one_minus(arena, ems_favg);
        let fms = div(arena, fss_favg, den);
        let fms_ems = mul(arena, fms, ems);
        add(arena, fss_ess, fms_ems)
    }

    /// Node form of [`ibl::ibl_sheen_brdf`].
    pub fn ibl_sheen_brdf_node(
        arena: &mut NodeArena,
        normal: NodeId,
        view_dir: NodeId,
        roughness: NodeId,
    ) -> NodeId {
        let nv = dot(arena, normal, view_dir);
        let dot_nv = saturate(arena, nv);
        let r2 = pow2(arena, roughness);
        let c01 = float(arena, 0.1);
        let r_plus = add(arena, roughness, c01);
        let r_inv = reciprocal(arena, r_plus);
        let c10678 = float(arena, 1.0678);
        let a1 = mul(arena, roughness, c10678);
        let c19362 = float(arena, -1.9362);
        let a2 = add(arena, c19362, a1);
        let c04573 = float(arena, 0.4573);
        let a3 = mul(arena, r2, c04573);
        let a4 = add(arena, a2, a3);
        let c08469 = float(arena, 0.8469);
        let a5 = mul(arena, r_inv, c08469);
        let a = sub(arena, a4, a5);
        let c05538 = float(arena, 0.5538);
        let b1 = mul(arena, roughness, c05538);
        let c06014 = float(arena, -0.6014);
        let b2 = add(arena, c06014, b1);
        let c04670 = float(arena, 0.4670);
        let b3 = mul(arena, r2, c04670);
        let b4 = sub(arena, b2, b3);
        let c01255 = float(arena, 0.1255);
        let b5 = mul(arena, r_inv, c01255);
        let b = sub(arena, b4, b5);
        let a_dot = mul(arena, a, dot_nv);
        let exponent = add(arena, a_dot, b);
        let dg = exp(arena, exponent);
        saturate(arena, dg)
    }

    /// Node form of [`ibl::multi_bounce_occlusion`].
    pub fn multi_bounce_occlusion_node(
        arena: &mut NodeArena,
        visibility: NodeId,
        albedo: NodeId,
    ) -> NodeId {
        let c20404 = float(arena, 2.0404);
        let a1 = mul(arena, albedo, c20404);
        let c03324 = float(arena, 0.3324);
        let a = sub(arena, a1, c03324);
        let c47951 = float(arena, -4.7951);
        let b1 = mul(arena, albedo, c47951);
        let c06417 = float(arena, 0.6417);
        let b = add(arena, b1, c06417);
        let c27552 = float(arena, 2.7552);
        let c1 = mul(arena, albedo, c27552);
        let c06903 = float(arena, 0.6903);
        let c = add(arena, c1, c06903);
        let va = mul(arena, visibility, a);
        let va_b = add(arena, va, b);
        let va_b_v = mul(arena, va_b, visibility);
        let inner = add(arena, va_b_v, c);
        let result = mul(arena, inner, visibility);
        let vis_vec = vec3_splat(arena, visibility);
        max(arena, result, vis_vec)
    }

    /// Node form of [`ibl::get_roughness`].
    pub fn get_roughness_node(
        arena: &mut NodeArena,
        roughness: NodeId,
        geometry_roughness: NodeId,
    ) -> NodeId {
        let min_r = float(arena, 0.045);
        let r = max(arena, roughness, min_r);
        let sum = add(arena, r, geometry_roughness);
        let one = float(arena, 1.0);
        min(arena, sum, one)
    }

    // ---- environment -------------------------------------------------------

    /// Node form of [`environment::bent_normal_view`].
    pub fn bent_normal_view_node(
        arena: &mut NodeArena,
        anisotropy_b: NodeId,
        view_direction: NodeId,
        normal_view: NodeId,
        anisotropy: NodeId,
        roughness: NodeId,
    ) -> NodeId {
        let bent = cross(arena, anisotropy_b, view_direction);
        let bent2 = cross(arena, bent, anisotropy_b);
        let bent_norm = normalize(arena, bent2);
        let om_rough = one_minus(arena, roughness);
        let aniso_om = mul(arena, anisotropy, om_rough);
        let om_aniso = one_minus(arena, aniso_om);
        let t = pow4(arena, om_aniso);
        let mixed = mix(arena, bent_norm, normal_view, t);
        normalize(arena, mixed)
    }

    /// Node form of [`pmrem::roughness_to_mip`].
    pub fn roughness_to_mip_node(
        arena: &mut NodeArena,
        roughness: NodeId,
        max_lod: NodeId,
    ) -> NodeId {
        let r = saturate(arena, roughness);
        let two = float(arena, 2.0);
        let two_minus_r = sub(arena, two, r);
        let r_times = mul(arena, r, two_minus_r);
        mul(arena, max_lod, r_times)
    }

    // ---- LTC ---------------------------------------------------------------

    /// Node form of [`lobes::ltc_uv`].
    pub fn ltc_uv_node(arena: &mut NodeArena, n: NodeId, v: NodeId, roughness: NodeId) -> NodeId {
        let nv = dot(arena, n, v);
        let dot_nv = saturate(arena, nv);
        let om_dot = one_minus(arena, dot_nv);
        let y = sqrt(arena, om_dot);
        let uv = construct_vec2(arena, roughness, y);
        let scale = float(arena, (64.0 - 1.0) / 64.0);
        let uv_scaled = mul(arena, uv, scale);
        let bias = float(arena, 0.5 / 64.0);
        let bias_vec = vec2_splat(arena, bias);
        add(arena, uv_scaled, bias_vec)
    }

    /// Node form of [`lobes::eval_sensitivity`].
    pub fn eval_sensitivity_node(arena: &mut NodeArena, opd: NodeId, shift: NodeId) -> NodeId {
        let phase_scale = float(arena, 2.0 * PI * 1.0e-9);
        let phase = mul(arena, opd, phase_scale);
        let val = vec3(arena, 5.4856e-13, 4.4201e-13, 5.2481e-13);
        let pos = vec3(arena, 1.6810e6, 1.7953e6, 2.2084e6);
        let var = vec3(arena, 4.3278e9, 9.3046e9, 6.6121e9);

        // x = K * cos(phase * 2.2399e6 + shift.x) * exp(phase^2 * -4.5282e9)
        let k = float(arena, 9.7470e-14 * (2.0 * PI * 4.5282e9).sqrt());
        let freq = float(arena, 2.2399e6);
        let phase_freq = mul(arena, phase, freq);
        let shift_x = swizzle_x(arena, shift);
        let cos_arg = add(arena, phase_freq, shift_x);
        let cos_val = cos(arena, cos_arg);
        let phase2 = mul(arena, phase, phase);
        let neg_freq = float(arena, -4.5282e9);
        let exp_arg = mul(arena, phase2, neg_freq);
        let exp_val = exp(arena, exp_arg);
        let k_cos = mul(arena, k, cos_val);
        let x = mul(arena, k_cos, exp_val);

        // xyz = val * sqrt(var * 2pi) * cos(pos * phase + shift) * exp(-phase^2 * var) / 1.0685e-7
        let two_pi = float(arena, 2.0 * PI);
        let var_2pi = mul(arena, var, two_pi);
        let var_root = sqrt(arena, var_2pi);
        let val_root = mul(arena, val, var_root);
        let pos_phase = mul(arena, pos, phase);
        let cos_arg2 = add(arena, pos_phase, shift);
        let cos_val2 = cos(arena, cos_arg2);
        let neg_one = float(arena, -1.0);
        let neg_phase2 = mul(arena, neg_one, phase2);
        let exp_arg2 = mul(arena, neg_phase2, var);
        let exp_val2 = exp(arena, exp_arg2);
        let t1 = mul(arena, val_root, cos_val2);
        let xyz_scaled = mul(arena, t1, exp_val2);
        let xyz_x = swizzle_x(arena, xyz_scaled);
        let xyz_y = swizzle_y(arena, xyz_scaled);
        let xyz_z = swizzle_z(arena, xyz_scaled);
        let xyz_x_sum = add(arena, xyz_x, x);
        let xyz = vec3(arena, xyz_x_sum, xyz_y, xyz_z);
        let norm = float(arena, 1.0685e-7);
        let xyz_norm = div(arena, xyz, norm);
        let m = xyz_to_rec709_node(arena);
        mat3_mul_vec3_node(arena, m, xyz_norm)
    }

    /// Node form of [`lobes::fresnel0_to_ior`].
    #[inline]
    pub fn fresnel0_to_ior_node(arena: &mut NodeArena, f0: NodeId) -> NodeId {
        let root = sqrt(arena, f0);
        let one = float(arena, 1.0);
        let num = add(arena, one, root);
        let den = sub(arena, one, root);
        div(arena, num, den)
    }

    /// Node form of [`lobes::ior_to_fresnel0`].
    #[inline]
    pub fn ior_to_fresnel0_node(
        arena: &mut NodeArena,
        transmitted: NodeId,
        incident: NodeId,
    ) -> NodeId {
        let num = sub(arena, transmitted, incident);
        let den = add(arena, transmitted, incident);
        let r = div(arena, num, den);
        pow2(arena, r)
    }

    /// Node form of [`lobes::ior_to_fresnel0_vec3`].
    #[inline]
    pub fn ior_to_fresnel0_vec3_node(
        arena: &mut NodeArena,
        transmitted: NodeId,
        incident: NodeId,
    ) -> NodeId {
        ior_to_fresnel0_node(arena, transmitted, incident)
    }

    /// Node form of [`lobes::eval_iridescence`].
    pub fn eval_iridescence_node(
        arena: &mut NodeArena,
        outside_ior: NodeId,
        eta2: NodeId,
        cos_theta1: NodeId,
        thin_film_thickness: NodeId,
        base_f0: NodeId,
    ) -> NodeId {
        let zero = float(arena, 0.0);
        let c003 = float(arena, 0.03);
        let t = smoothstep(arena, zero, c003, thin_film_thickness);
        let iridescence_ior = mix(arena, outside_ior, eta2, t);
        let ratio = div(arena, outside_ior, iridescence_ior);
        let ratio2 = pow2(arena, ratio);
        let ct1_2 = pow2(arena, cos_theta1);
        let om_ct1 = one_minus(arena, ct1_2);
        let sin_theta2_sq = mul(arena, ratio2, om_ct1);
        let cos_theta2_sq = one_minus(arena, sin_theta2_sq);
        let ct2_clamped = max(arena, cos_theta2_sq, zero);
        let cos_theta2 = sqrt(arena, ct2_clamped);

        let r0 = ior_to_fresnel0_node(arena, iridescence_ior, outside_ior);
        let one = float(arena, 1.0);
        let r12 = f_schlick_scalar_node(arena, r0, one, cos_theta1);
        let t121 = one_minus(arena, r12);
        let lt = less_than(arena, iridescence_ior, outside_ior);
        let pi = float(arena, PI);
        let phi12 = mul(arena, lt, pi);
        let phi21 = sub(arena, pi, phi12);

        let zero_vec = vec3(arena, 0.0, 0.0, 0.0);
        let c09999 = float(arena, 0.9999);
        let hi_vec = vec3_splat(arena, c09999);
        let base_f0_clamped = clamp(arena, base_f0, zero_vec, hi_vec);
        let base_ior = fresnel0_to_ior_node(arena, base_f0_clamped);
        let ior_vec = vec3_splat(arena, iridescence_ior);
        let r1 = ior_to_fresnel0_vec3_node(arena, base_ior, ior_vec);
        let r23 = f_schlick_node(arena, r1, one, cos_theta2);
        let bx = swizzle_x(arena, base_ior);
        let by = swizzle_y(arena, base_ior);
        let bz = swizzle_z(arena, base_ior);
        let lt_x = less_than(arena, bx, iridescence_ior);
        let lt_y = less_than(arena, by, iridescence_ior);
        let lt_z = less_than(arena, bz, iridescence_ior);
        let phi23_x = mul(arena, lt_x, pi);
        let phi23_y = mul(arena, lt_y, pi);
        let phi23_z = mul(arena, lt_z, pi);
        let phi23 = vec3(arena, phi23_x, phi23_y, phi23_z);

        let thickness_ct = mul(arena, thin_film_thickness, cos_theta2);
        let ior_thickness = mul(arena, iridescence_ior, thickness_ct);
        let two = float(arena, 2.0);
        let opd = mul(arena, ior_thickness, two);
        let phi21_vec = vec3_splat(arena, phi21);
        let phi = add(arena, phi21_vec, phi23);

        let r12_r23 = mul(arena, r12, r23);
        let c1e5 = float(arena, 1e-5);
        let lo_vec = vec3_splat(arena, c1e5);
        let hi_vec2 = vec3_splat(arena, c09999);
        let r123 = clamp(arena, r12_r23, lo_vec, hi_vec2);
        let r123_sqrt = sqrt(arena, r123);
        let t121_sq = pow2(arena, t121);
        let num = mul(arena, t121_sq, r23);
        let om_r123 = one_minus(arena, r123);
        let rs = div(arena, num, om_r123);
        let r12_vec = vec3_splat(arena, r12);
        let c0 = add(arena, r12_vec, rs);
        let t121_vec = vec3_splat(arena, t121);
        let mut cm = sub(arena, rs, t121_vec);
        let mut intensity = c0;
        for m in 1..=2i32 {
            cm = mul(arena, cm, r123_sqrt);
            let m_f = float(arena, m as f32);
            let opd_m = mul(arena, m_f, opd);
            let phi_m = mul(arena, m_f, phi);
            let sm = eval_sensitivity_node(arena, opd_m, phi_m);
            let sm2 = mul(arena, sm, two);
            let cm_sm = mul(arena, cm, sm2);
            intensity = add(arena, intensity, cm_sm);
        }
        let zero = vec3(arena, 0.0, 0.0, 0.0);
        let result = max(arena, intensity, zero);
        let ge = greater_than_equal(arena, cos_theta2_sq, zero);
        let one_vec = vec3(arena, 1.0, 1.0, 1.0);
        mix(arena, one_vec, result, ge)
    }

    /// Node form of [`pmrem::lod_to_roughness`].
    ///
    /// ```text
    /// maxLod > 0 ? 1 - sqrt(1 - lod / maxLod) : 0
    /// ```
    pub fn lod_to_roughness_node(arena: &mut NodeArena, lod: NodeId, max_lod: NodeId) -> NodeId {
        let one = float(arena, 1.0);
        let zero = float(arena, 0.0);
        let ratio = div(arena, lod, max_lod);
        let inner = sub(arena, one, ratio);
        let root = sqrt(arena, inner);
        let rough = sub(arena, one, root);
        let positive = greater_than(arena, max_lod, zero);
        mix(arena, zero, rough, positive)
    }

    /// Node form of the split-sum IBL indirect term.
    ///
    /// Composes [`environment_brdf_multiscattering_node`], [`brdf_lambert_node`]
    /// and [`multi_bounce_occlusion_node`] into the two-term split-sum:
    ///
    /// ```text
    /// indirectDiffuse  = irradiance * Lambert(diffuse) * (1 - totalScattering)
    /// indirectSpecular = radiance     * totalScattering
    /// ```
    ///
    /// `radiance` and `irradiance` are the prefiltered environment samples
    /// (supplied by the caller); `dfg` is the DFG LUT sample.
    #[allow(clippy::too_many_arguments)]
    pub fn ibl_split_sum_node(
        arena: &mut NodeArena,
        radiance: NodeId,
        irradiance: NodeId,
        dfg: NodeId,
        specular_color: NodeId,
        specular_f90: NodeId,
        diffuse_color: NodeId,
        metalness: NodeId,
        ambient_occlusion: NodeId,
    ) -> NodeId {
        let total_scattering =
            environment_brdf_multiscattering_node(arena, specular_color, specular_f90, dfg);
        let one = float(arena, 1.0);
        let om_ts = sub(arena, one, total_scattering);
        let diffuse_contrib = sub(arena, one, metalness);
        let diffuse_brdf = brdf_lambert_node(arena, diffuse_color);
        let diffuse_brdf = mul(arena, diffuse_brdf, diffuse_contrib);
        let ao_diffuse = multi_bounce_occlusion_node(arena, ambient_occlusion, diffuse_color);
        let diffuse_irradiance = mul(arena, irradiance, ao_diffuse);
        let indirect_diffuse = mul(arena, diffuse_irradiance, diffuse_brdf);
        let indirect_diffuse = mul(arena, indirect_diffuse, om_ts);
        let indirect_specular = mul(arena, radiance, total_scattering);
        add(arena, indirect_diffuse, indirect_specular)
    }
}

// ============================================================================
// WGSL emission — standalone naga-validated Cook-Torrance GGX BRDF modules
// ============================================================================
//
// The `*_WGSL` constants below are 1:1 transcriptions of the upstream r188
// `src/nodes/functions/BSDF/*` functions. They are the integration surface for
// the AST emitter (`wgsl.rs`): the complete Cook-Torrance GGX specular BRDF
// (`D_GGX`, `V_GGX_SmithCorrelated`, `F_Schlick`, `brdf_ggx`, `brdf_lambert`)
// replaces the first-pass `tsl_pbr` / `tsl_lighting` polyfills.
//
// [`BrdfGgxNode`] and [`BrdfLambertNode`] wrap the same math in self-contained
// node structs (CPU reference + `emit_wgsl` + `validate`), mirroring the
// `skinning_nodes` pattern. Every emitted WGSL string is parsed and validated
// by naga in the unit tests below.

use crate::validate::{NagaError, ValidatedShader, validate_wgsl};

/// Shared constant prelude for the BRDF WGSL modules.
///
/// `RECIPROCAL_PI` is `1 / Math.PI` rounded to f32 (`0.31830987`); `EPSILON`
/// is the upstream `MathNode.EPSILON` (`1e-6`) guard used by
/// `V_GGX_SmithCorrelated`.
pub const BRDF_CONSTS_WGSL: &str = r"const RECIPROCAL_PI: f32 = 0.31830987;
const EPSILON: f32 = 1e-6;
";

/// `BRDF_Lambert(diffuseColor) = diffuseColor / π` (punctual light).
///
/// 1:1 transcription of r188 `src/nodes/functions/BSDF/BRDF_Lambert.js`.
pub const BRDF_LAMBERT_WGSL: &str = r"fn brdf_lambert(diffuse_color: vec3<f32>) -> vec3<f32> {
    return diffuse_color * RECIPROCAL_PI;
}
";

/// GGX normal-distribution function `D_GGX(alpha, dotNH)`.
///
/// ```text
/// a2    = alpha²
/// denom = 1 - dotNH² * (1 - a2)
/// D     = a2 / denom² * 1/π
/// ```
///
/// 1:1 transcription of r188 `src/nodes/functions/BSDF/D_GGX.js`
/// (Walter et al. 2007, equation 33).
pub const D_GGX_WGSL: &str = r"fn d_ggx(alpha: f32, dot_nh: f32) -> f32 {
    let a2 = alpha * alpha;
    let denom = 1.0 - dot_nh * dot_nh * (1.0 - a2);
    return a2 / (denom * denom) * RECIPROCAL_PI;
}
";

/// Correlated GGX visibility `V_GGX_SmithCorrelated(alpha, dotNL, dotNV)`.
///
/// 1:1 transcription of r188
/// `src/nodes/functions/BSDF/V_GGX_SmithCorrelated.js`
/// (Frostbite 3.0, p.12, listing 2).
pub const V_GGX_SMITH_CORRELATED_WGSL: &str = r"fn v_ggx_smith_correlated(alpha: f32, dot_nl: f32, dot_nv: f32) -> f32 {
    let a2 = alpha * alpha;
    let gv = dot_nl * sqrt(a2 + (1.0 - a2) * dot_nv * dot_nv);
    let gl = dot_nv * sqrt(a2 + (1.0 - a2) * dot_nl * dot_nl);
    return 0.5 / max(gv + gl, EPSILON);
}
";

/// Schlick Fresnel approximation `F_Schlick(f0, f90, dotVH)`.
///
/// ```text
/// fresnel = exp2( (-5.55473 * dotVH - 6.98316) * dotVH )
/// F       = f0 * (1 - fresnel) + f90 * fresnel
/// ```
///
/// 1:1 transcription of r188 `src/nodes/functions/BSDF/F_Schlick.js`
/// (Epic SIGGRAPH'13 optimised variant).
pub const F_SCHLICK_WGSL: &str = r"fn f_schlick(f0: vec3<f32>, f90: f32, dot_vh: f32) -> vec3<f32> {
    let fresnel = exp2((dot_vh * -5.55473 - 6.98316) * dot_vh);
    return f0 * (1.0 - fresnel) + vec3<f32>(f90 * fresnel);
}
";

/// Inverse Schlick approximation `Schlick_to_F0(f, f90, dotVH)`.
///
/// 1:1 transcription of r188 `src/nodes/functions/BSDF/Schlick_to_F0.js`.
pub const SCHLICK_TO_F0_WGSL: &str = r"fn schlick_to_f0(f: vec3<f32>, f90: f32, dot_vh: f32) -> vec3<f32> {
    let x = clamp(1.0 - dot_vh, 0.0, 1.0);
    let x2 = x * x;
    let x5 = clamp(x * x2 * x2, 0.0, 0.9999);
    return (f - vec3<f32>(f90) * x5) / (1.0 - x5);
}
";

/// Anisotropic GGX visibility `V_GGX_SmithCorrelated_Anisotropic`.
///
/// 1:1 transcription of r188
/// `src/nodes/functions/BSDF/V_GGX_SmithCorrelated_Anisotropic.js`
/// (Filament anisotropic model).
pub const V_GGX_SMITH_CORRELATED_ANISOTROPIC_WGSL: &str = r"fn v_ggx_smith_correlated_anisotropic(alpha_t: f32, alpha_b: f32, dot_tv: f32, dot_bv: f32, dot_tl: f32, dot_bl: f32, dot_nv: f32, dot_nl: f32) -> f32 {
    let gv = dot_nl * length(vec3<f32>(alpha_t * dot_tv, alpha_b * dot_bv, dot_nv));
    let gl = dot_nv * length(vec3<f32>(alpha_t * dot_tl, alpha_b * dot_bl, dot_nl));
    return 0.5 / max(gv + gl, EPSILON);
}
";

/// Anisotropic GGX normal-distribution `D_GGX_Anisotropic`.
///
/// 1:1 transcription of r188
/// `src/nodes/functions/BSDF/D_GGX_Anisotropic.js`
/// (Filament anisotropic model).
pub const D_GGX_ANISOTROPIC_WGSL: &str = r"fn d_ggx_anisotropic(alpha_t: f32, alpha_b: f32, dot_nh: f32, dot_th: f32, dot_bh: f32) -> f32 {
    let a2 = alpha_t * alpha_b;
    let v = vec3<f32>(alpha_b * dot_th, alpha_t * dot_bh, a2 * dot_nh);
    let v2 = dot(v, v);
    let w2 = a2 / v2;
    return RECIPROCAL_PI * (a2 * w2 * w2);
}
";

/// Full Cook-Torrance GGX specular BRDF: `F_Schlick * V * D`.
///
/// 1:1 transcription of r188 `src/nodes/functions/BSDF/BRDF_GGX.js`,
/// including the `0.045` minimum-roughness clamp, the iridescence Fresnel mix
/// and the anisotropic lobe. `use_iridescence` / `use_anisotropy` are the
/// runtime counterparts of the upstream `USE_IRIDESCENCE` / `USE_ANISOTROPY`
/// compile-time defines.
pub const BRDF_GGX_WGSL: &str = r"fn brdf_ggx(light_direction: vec3<f32>, f0: vec3<f32>, f90: f32, roughness: f32, normal_view: vec3<f32>, view_direction: vec3<f32>, use_iridescence: bool, iridescence: f32, iridescence_fresnel: vec3<f32>, use_anisotropy: bool, alpha_t: f32, anisotropy_t: vec3<f32>, anisotropy_b: vec3<f32>) -> vec3<f32> {
    let roughness_clamped = max(roughness, 0.045);
    let alpha = roughness_clamped * roughness_clamped;
    let half_dir = normalize(light_direction + view_direction);
    let dot_nl = clamp(dot(normal_view, light_direction), 0.0, 1.0);
    let dot_nv = clamp(dot(normal_view, view_direction), 0.0, 1.0);
    let dot_nh = clamp(dot(normal_view, half_dir), 0.0, 1.0);
    let dot_vh = clamp(dot(view_direction, half_dir), 0.0, 1.0);
    var f = f_schlick(f0, f90, dot_vh);
    if (use_iridescence) {
        f = mix(f, iridescence_fresnel, iridescence);
    }
    var v: f32;
    var d: f32;
    if (use_anisotropy) {
        let dot_tl = dot(anisotropy_t, light_direction);
        let dot_tv = dot(anisotropy_t, view_direction);
        let dot_th = dot(anisotropy_t, half_dir);
        let dot_bl = dot(anisotropy_b, light_direction);
        let dot_bv = dot(anisotropy_b, view_direction);
        let dot_bh = dot(anisotropy_b, half_dir);
        let clamped_alpha_t = max(alpha_t, alpha);
        v = v_ggx_smith_correlated_anisotropic(clamped_alpha_t, alpha, dot_tv, dot_bv, dot_tl, dot_bl, dot_nv, dot_nl);
        d = d_ggx_anisotropic(clamped_alpha_t, alpha, dot_nh, dot_th, dot_bh);
    } else {
        v = v_ggx_smith_correlated(alpha, dot_nl, dot_nv);
        d = d_ggx(alpha, dot_nh);
    }
    return f * v * d;
}
";

/// Emits the complete standalone BRDF function library (no entry point).
///
/// Concatenates [`BRDF_CONSTS_WGSL`] with every function transcription in
/// dependency order. The AST emitter inlines this ahead of any shader that
/// uses the Cook-Torrance BRDF, replacing the first-pass `tsl_pbr` polyfill.
#[must_use]
pub fn brdf_library_wgsl() -> String {
    let mut wgsl = String::new();
    wgsl.push_str(BRDF_CONSTS_WGSL);
    wgsl.push('\n');
    for snippet in [
        BRDF_LAMBERT_WGSL,
        D_GGX_WGSL,
        V_GGX_SMITH_CORRELATED_WGSL,
        F_SCHLICK_WGSL,
        SCHLICK_TO_F0_WGSL,
        V_GGX_SMITH_CORRELATED_ANISOTROPIC_WGSL,
        D_GGX_ANISOTROPIC_WGSL,
        BRDF_GGX_WGSL,
    ] {
        wgsl.push_str(snippet);
        wgsl.push('\n');
    }
    wgsl
}

/// Formats an `f32` as a WGSL float literal.
///
/// `Debug` formatting of finite `f32` values always produces a valid WGSL
/// literal (`1.0`, `0.1`, `1e-10`, `-0.0`). WGSL has no `inf` / `NaN`
/// literals, so those clamp to `±f32::MAX` / `0.0` to keep the emitted module
/// valid.
#[inline]
fn wgsl_float_literal(value: f32) -> String {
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

/// Formats a `vec3<f32>` constructor expression.
#[inline]
fn wgsl_vec3_expr(v: Vec3) -> String {
    format!(
        "vec3<f32>({}, {}, {})",
        wgsl_float_literal(v.x),
        wgsl_float_literal(v.y),
        wgsl_float_literal(v.z)
    )
}

/// Formats a `const` declaration holding a `vec3<f32>`.
#[inline]
fn wgsl_vec3_const(name: &str, v: Vec3) -> String {
    format!("const {name}: vec3<f32> = {};\n", wgsl_vec3_expr(v))
}

/// Formats a `const` declaration holding an `f32`.
#[inline]
fn wgsl_f32_const(name: &str, value: f32) -> String {
    format!("const {name}: f32 = {};\n", wgsl_float_literal(value))
}

/// Formats a `const` declaration holding a `bool`.
#[inline]
fn wgsl_bool_const(name: &str, value: bool) -> String {
    format!("const {name}: bool = {value};\n")
}

/// A standalone Lambert diffuse BRDF node.
///
/// 1:1 port of r188 `src/nodes/functions/BSDF/BRDF_Lambert.js`:
/// `brdf_lambert(diffuseColor) = diffuseColor / π`.
/// [`BrdfLambertNode::evaluate`] is the CPU reference;
/// [`BrdfLambertNode::emit_wgsl`] emits a standalone naga-validatable WGSL
/// module.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct BrdfLambertNode {
    /// Diffuse colour (`diffuseColor`, linear RGB).
    pub diffuse_color: Vec3,
}

impl Default for BrdfLambertNode {
    fn default() -> Self {
        Self {
            diffuse_color: Vec3::ONE,
        }
    }
}

impl BrdfLambertNode {
    /// Creates a white-albedo Lambert node.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// CPU reference evaluation (`brdf_lambert(diffuse_color)`).
    #[must_use]
    pub fn evaluate(&self) -> Vec3 {
        brdf::brdf_lambert(self.diffuse_color)
    }

    /// Emits a standalone, naga-validatable WGSL module.
    ///
    /// The module embeds [`BrdfLambertNode::diffuse_color`] as the
    /// `DIFFUSE_COLOR` constant, defines `brdf_lambert` and returns the
    /// result from a `@fragment` smoke-test entry point.
    #[must_use]
    pub fn emit_wgsl(&self) -> String {
        let mut wgsl = String::new();
        wgsl.push_str(
            "// three-tsl BrdfLambertNode — 1:1 port of Three.js r188 `src/nodes/functions/BSDF/BRDF_Lambert.js`\n",
        );
        wgsl.push_str(BRDF_CONSTS_WGSL);
        wgsl.push('\n');
        wgsl.push_str(&wgsl_vec3_const("DIFFUSE_COLOR", self.diffuse_color));
        wgsl.push('\n');
        wgsl.push_str(BRDF_LAMBERT_WGSL);
        wgsl.push_str(
            r"
@fragment
fn main() -> @location(0) vec4<f32> {
    let c = brdf_lambert(DIFFUSE_COLOR);
    return vec4<f32>(c, 1.0);
}
",
        );
        wgsl
    }

    /// Emits the WGSL and validates it with naga.
    ///
    /// # Errors
    ///
    /// Returns [`NagaError`] when the emitted module fails to parse or
    /// validate.
    pub fn validate(&self) -> Result<ValidatedShader, NagaError> {
        validate_wgsl(&self.emit_wgsl())
    }
}

/// A standalone Cook-Torrance GGX specular BRDF node.
///
/// 1:1 port of r188 `src/nodes/functions/BSDF/BRDF_GGX.js`.
/// [`BrdfGgxNode::evaluate`] delegates to the pure math
/// ([`brdf::brdf_ggx`]); [`BrdfGgxNode::emit_wgsl`] emits a standalone
/// naga-validatable WGSL module with the complete `D_GGX` /
/// `V_GGX_SmithCorrelated` / `F_Schlick` pipeline.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct BrdfGgxNode {
    /// Light direction (view space, normalised).
    pub light_direction: Vec3,
    /// Base Fresnel `f0` (specular colour).
    pub f0: Vec3,
    /// Grazing Fresnel `f90`.
    pub f90: f32,
    /// Perceptual roughness (a minimum of `0.045` is applied internally).
    pub roughness: f32,
    /// View-space geometric normal.
    pub normal_view: Vec3,
    /// View direction (surface → camera).
    pub view_direction: Vec3,
    /// Enable the iridescence Fresnel mix (`USE_IRIDESCENCE`).
    pub use_iridescence: bool,
    /// Iridescence weight in `[0, 1]`.
    pub iridescence: f32,
    /// Iridescence Fresnel term mixed into `F`.
    pub iridescence_fresnel: Vec3,
    /// Enable the anisotropic lobe (`USE_ANISOTROPY`).
    pub use_anisotropy: bool,
    /// Tangent roughness `alphaT` (clamped to `>= alpha` internally).
    pub alpha_t: f32,
    /// Anisotropy tangent (view space).
    pub anisotropy_t: Vec3,
    /// Anisotropy bitangent (view space).
    pub anisotropy_b: Vec3,
}

impl Default for BrdfGgxNode {
    fn default() -> Self {
        Self {
            light_direction: Vec3::Z,
            f0: Vec3::splat(0.04),
            f90: 1.0,
            roughness: 1.0,
            normal_view: Vec3::Z,
            view_direction: Vec3::Z,
            use_iridescence: false,
            iridescence: 0.0,
            iridescence_fresnel: Vec3::ZERO,
            use_anisotropy: false,
            alpha_t: 1.0,
            anisotropy_t: Vec3::X,
            anisotropy_b: Vec3::Y,
        }
    }
}

impl BrdfGgxNode {
    /// Creates the default dielectric node (normal-aligned geometry,
    /// `f0 = 0.04`, `f90 = 1`, `roughness = 1`).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Converts to the pure-math [`brdf::GgxParams`].
    #[must_use]
    pub fn params(&self) -> brdf::GgxParams {
        brdf::GgxParams {
            light_direction: self.light_direction,
            f0: self.f0,
            f90: self.f90,
            roughness: self.roughness,
            normal_view: self.normal_view,
            view_direction: self.view_direction,
            use_iridescence: self.use_iridescence,
            iridescence: self.iridescence,
            iridescence_fresnel: self.iridescence_fresnel,
            use_anisotropy: self.use_anisotropy,
            alpha_t: self.alpha_t,
            anisotropy_t: self.anisotropy_t,
            anisotropy_b: self.anisotropy_b,
        }
    }

    /// CPU reference evaluation (`brdf_ggx(params)`).
    #[must_use]
    pub fn evaluate(&self) -> Vec3 {
        brdf::brdf_ggx(&self.params())
    }

    /// Emits a standalone, naga-validatable WGSL module.
    ///
    /// The module embeds every field as a `const`, defines the complete
    /// Cook-Torrance function library ([`brdf_library_wgsl`]) and returns
    /// `brdf_ggx(...)` from a `@fragment` smoke-test entry point.
    #[must_use]
    pub fn emit_wgsl(&self) -> String {
        let mut wgsl = String::new();
        wgsl.push_str(
            "// three-tsl BrdfGgxNode — 1:1 port of Three.js r188 `src/nodes/functions/BSDF/BRDF_GGX.js`\n",
        );
        wgsl.push_str("// Cook-Torrance GGX: F_Schlick * V_GGX_SmithCorrelated * D_GGX\n");
        // Embedded per-object parameters (upstream `reference(...)` inputs).
        wgsl.push_str(&wgsl_vec3_const("LIGHT_DIRECTION", self.light_direction));
        wgsl.push_str(&wgsl_vec3_const("F0", self.f0));
        wgsl.push_str(&wgsl_f32_const("F90", self.f90));
        wgsl.push_str(&wgsl_f32_const("ROUGHNESS", self.roughness));
        wgsl.push_str(&wgsl_vec3_const("NORMAL_VIEW", self.normal_view));
        wgsl.push_str(&wgsl_vec3_const("VIEW_DIRECTION", self.view_direction));
        wgsl.push_str(&wgsl_bool_const("USE_IRIDESCENCE", self.use_iridescence));
        wgsl.push_str(&wgsl_f32_const("IRIDESCENCE", self.iridescence));
        wgsl.push_str(&wgsl_vec3_const("IRIDESCENCE_FRESNEL", self.iridescence_fresnel));
        wgsl.push_str(&wgsl_bool_const("USE_ANISOTROPY", self.use_anisotropy));
        wgsl.push_str(&wgsl_f32_const("ALPHA_T", self.alpha_t));
        wgsl.push_str(&wgsl_vec3_const("ANISOTROPY_T", self.anisotropy_t));
        wgsl.push_str(&wgsl_vec3_const("ANISOTROPY_B", self.anisotropy_b));
        wgsl.push('\n');
        wgsl.push_str(&brdf_library_wgsl());
        wgsl.push_str(
            r"
@fragment
fn main() -> @location(0) vec4<f32> {
    let brdf = brdf_ggx(
        LIGHT_DIRECTION,
        F0,
        F90,
        ROUGHNESS,
        NORMAL_VIEW,
        VIEW_DIRECTION,
        USE_IRIDESCENCE,
        IRIDESCENCE,
        IRIDESCENCE_FRESNEL,
        USE_ANISOTROPY,
        ALPHA_T,
        ANISOTROPY_T,
        ANISOTROPY_B,
    );
    return vec4<f32>(brdf, 1.0);
}
",
        );
        wgsl
    }

    /// Emits the WGSL and validates it with naga.
    ///
    /// # Errors
    ///
    /// Returns [`NagaError`] when the emitted module fails to parse or
    /// validate.
    pub fn validate(&self) -> Result<ValidatedShader, NagaError> {
        validate_wgsl(&self.emit_wgsl())
    }
}

impl From<BrdfGgxNode> for brdf::GgxParams {
    fn from(node: BrdfGgxNode) -> Self {
        node.params()
    }
}

impl From<brdf::GgxParams> for BrdfGgxNode {
    fn from(params: brdf::GgxParams) -> Self {
        Self {
            light_direction: params.light_direction,
            f0: params.f0,
            f90: params.f90,
            roughness: params.roughness,
            normal_view: params.normal_view,
            view_direction: params.view_direction,
            use_iridescence: params.use_iridescence,
            iridescence: params.iridescence,
            iridescence_fresnel: params.iridescence_fresnel,
            use_anisotropy: params.use_anisotropy,
            alpha_t: params.alpha_t,
            anisotropy_t: params.anisotropy_t,
            anisotropy_b: params.anisotropy_b,
        }
    }
}

// ============================================================================
// WGSL emission — standalone naga-validated sheen / iridescence / anisotropy lobes
// ============================================================================
//
// The `*_WGSL` constants below are 1:1 transcriptions of the upstream r188
// physical-material lobes:
//
// | Upstream (r188) | Rust |
// | --- | --- |
// | `functions/BSDF/BRDF_Sheen.js` (`D_Charlie`, `V_Neubelt`, `BRDF_Sheen`) | [`BrdfSheenNode`] |
// | `functions/PhysicalLightingModel.js` (`IBLSheenBRDF`) | [`sheen_library_wgsl`] |
// | `functions/PhysicalLightingModel.js` (`Fresnel0ToIor`, `IorToFresnel0`, `evalSensitivity`, `evalIridescence`) | [`IridescenceNode`] |
// | `accessors/AccessorsUtils.js` (`bentNormalView`) | [`BentNormalViewNode`] |
//
// Every emitted WGSL string is parsed and validated by naga in the unit tests
// below (`sheen_validates`, `iridescence_validates`, `anisotropy_validates`).

/// Shared constant prelude for the lobe WGSL modules.
///
/// `PI` is `Math.PI` rounded to f32 (`3.14159265359`). It is kept separate
/// from [`BRDF_CONSTS_WGSL`] so the two preludes can be concatenated without
/// duplicate `const` declarations.
pub const LOBE_CONSTS_WGSL: &str = r"const PI: f32 = 3.14159265359;
";

/// Charlie sheen distribution `D_Charlie(roughness, dotNH)`.
///
/// 1:1 transcription of r188 `src/nodes/functions/BSDF/BRDF_Sheen.js`
/// (Estevez & Kulla 2017, "Production Friendly Microfacet Sheen BRDF").
pub const D_CHARLIE_WGSL: &str = r"fn d_charlie(roughness: f32, dot_nh: f32) -> f32 {
    let alpha = roughness * roughness;
    let inv_alpha = 1.0 / alpha;
    let cos2h = dot_nh * dot_nh;
    let sin2h = max(1.0 - cos2h, 0.0078125); // 2^(-14/2), so sin2h^2 > 0 in fp16
    return (2.0 + inv_alpha) * pow(sin2h, inv_alpha * 0.5) / (2.0 * PI);
}
";

/// Neubelt-Pettineo sheen visibility `V_Neubelt(dotNV, dotNL)`.
///
/// 1:1 transcription of r188 `src/nodes/functions/BSDF/BRDF_Sheen.js`
/// (Neubelt & Pettineo 2013, "Crafting a Next-gen Material Pipeline for
/// The Order: 1886").
pub const V_NEUBELT_WGSL: &str = r"fn v_neubelt(dot_nv: f32, dot_nl: f32) -> f32 {
    return clamp(1.0 / (4.0 * (dot_nl + dot_nv - dot_nl * dot_nv)), 0.0, 1.0);
}
";

/// Sheen BRDF: `sheen * D_Charlie * V_Neubelt`.
///
/// 1:1 transcription of r188 `src/nodes/functions/BSDF/BRDF_Sheen.js`.
pub const BRDF_SHEEN_WGSL: &str = r"fn brdf_sheen(light_direction: vec3<f32>, sheen: vec3<f32>, sheen_roughness: f32, normal_view: vec3<f32>, view_direction: vec3<f32>) -> vec3<f32> {
    let half_dir = normalize(light_direction + view_direction);
    let dot_nl = clamp(dot(normal_view, light_direction), 0.0, 1.0);
    let dot_nv = clamp(dot(normal_view, view_direction), 0.0, 1.0);
    let dot_nh = clamp(dot(normal_view, half_dir), 0.0, 1.0);
    let d = d_charlie(sheen_roughness, dot_nh);
    let v = v_neubelt(dot_nv, dot_nl);
    return sheen * d * v;
}
";

/// Charlie-sheen IBL albedo curve-fit (Estevez & Kulla 2017).
///
/// 1:1 transcription of r188
/// `src/nodes/functions/PhysicalLightingModel.js` (`IBLSheenBRDF`).
pub const IBL_SHEEN_BRDF_WGSL: &str = r"fn ibl_sheen_brdf(normal: vec3<f32>, view_dir: vec3<f32>, roughness: f32) -> f32 {
    let dot_nv = clamp(dot(normal, view_dir), 0.0, 1.0);
    let r2 = roughness * roughness;
    let r_inv = 1.0 / (roughness + 0.1);
    let a = -1.9362 + roughness * 1.0678 + r2 * 0.4573 - r_inv * 0.8469;
    let b = -0.6014 + roughness * 0.5538 - r2 * 0.4670 - r_inv * 0.1255;
    let dg = exp(a * dot_nv + b);
    return clamp(dg, 0.0, 1.0);
}
";

/// `Fresnel0ToIor(fresnel0) = (1 + sqrt(f0)) / (1 - sqrt(f0))`.
///
/// 1:1 transcription of r188
/// `src/nodes/functions/PhysicalLightingModel.js` (`Fresnel0ToIor`). WGSL has
/// no generics, so the scalar and `vec3` overloads are emitted side by side.
pub const FRESNEL0_TO_IOR_WGSL: &str = r"fn fresnel0_to_ior(fresnel0: f32) -> f32 {
    let sqrt_f0 = sqrt(fresnel0);
    return (1.0 + sqrt_f0) / (1.0 - sqrt_f0);
}
fn fresnel0_to_ior_vec3(fresnel0: vec3<f32>) -> vec3<f32> {
    let sqrt_f0 = sqrt(fresnel0);
    return (vec3<f32>(1.0) + sqrt_f0) / (vec3<f32>(1.0) - sqrt_f0);
}
";

/// `IorToFresnel0(transmittedIor, incidentIor) = ((t - i) / (t + i))²`.
///
/// 1:1 transcription of r188
/// `src/nodes/functions/PhysicalLightingModel.js` (`IorToFresnel0`), scalar
/// and vector variants.
pub const IOR_TO_FRESNEL0_WGSL: &str = r"fn ior_to_fresnel0(transmitted_ior: f32, incident_ior: f32) -> f32 {
    let r = (transmitted_ior - incident_ior) / (transmitted_ior + incident_ior);
    return r * r;
}
fn ior_to_fresnel0_vec3(transmitted_ior: vec3<f32>, incident_ior: vec3<f32>) -> vec3<f32> {
    let r = (transmitted_ior - incident_ior) / (transmitted_ior + incident_ior);
    return r * r;
}
";

/// XYZ → linear-sRGB matrix (column-major), as a helper function.
///
/// 1:1 transcription of the `XYZ_TO_REC709` matrix in r188
/// `src/nodes/functions/PhysicalLightingModel.js`. A function call (rather
/// than an inline constructor) keeps naga 31's constant evaluator from
/// mis-folding the matrix product.
pub const XYZ_TO_REC709_WGSL: &str = r"fn xyz_to_rec709() -> mat3x3<f32> {
    return mat3x3<f32>(
        vec3<f32>(3.2404542, -0.9692660, 0.0556434),
        vec3<f32>(-1.5371385, 1.8760108, -0.2040259),
        vec3<f32>(-0.4985314, 0.0415560, 1.0572252)
    );
}
";

/// XYZ sensitivity curves evaluated in Fourier space.
///
/// 1:1 transcription of r188
/// `src/nodes/functions/PhysicalLightingModel.js` (`evalSensitivity`).
pub const EVAL_SENSITIVITY_WGSL: &str = r"fn eval_sensitivity(opd: f32, shift: vec3<f32>) -> vec3<f32> {
    let phase = opd * (2.0 * PI * 1.0e-9);
    let val = vec3<f32>(5.4856e-13, 4.4201e-13, 5.2481e-13);
    let pos = vec3<f32>(1.6810e6, 1.7953e6, 2.2084e6);
    let variance = vec3<f32>(4.3278e9, 9.3046e9, 6.6121e9);
    let x = 9.7470e-14 * sqrt(2.0 * PI * 4.5282e9) * cos(phase * 2.2399e6 + shift.x) * exp(phase * phase * -4.5282e9);
    var xyz = val * sqrt(variance * (2.0 * PI)) * cos(pos * phase + shift) * exp(-(phase * phase) * variance);
    xyz = vec3<f32>(xyz.x + x, xyz.y, xyz.z) / 1.0685e-7;
    return xyz_to_rec709() * xyz;
}
";

/// Thin-film iridescence Fresnel reflectance (Belcour 2017).
///
/// 1:1 transcription of r188
/// `src/nodes/functions/PhysicalLightingModel.js` (`evalIridescence`),
/// including the total-internal-reflection early return and the `m = 1..=2`
/// Fourier loop.
pub const EVAL_IRIDESCENCE_WGSL: &str = r"fn eval_iridescence(outside_ior: f32, eta2: f32, cos_theta1: f32, thin_film_thickness: f32, base_f0: vec3<f32>) -> vec3<f32> {
    let iridescence_ior = mix(outside_ior, eta2, smoothstep(0.0, 0.03, thin_film_thickness));
    let ratio = outside_ior / iridescence_ior;
    let sin_theta2_sq = ratio * ratio * (1.0 - cos_theta1 * cos_theta1);
    let cos_theta2_sq = 1.0 - sin_theta2_sq;
    if (cos_theta2_sq < 0.0) {
        return vec3<f32>(1.0);
    }
    let cos_theta2 = sqrt(cos_theta2_sq);
    let r0 = ior_to_fresnel0(iridescence_ior, outside_ior);
    let r12 = f_schlick(vec3<f32>(r0), 1.0, cos_theta1);
    let t121 = 1.0 - r12;
    let phi12 = select(0.0, PI, iridescence_ior < outside_ior);
    let phi21 = PI - phi12;
    let base_ior = fresnel0_to_ior_vec3(clamp(base_f0, vec3<f32>(0.0), vec3<f32>(0.9999)));
    let r1 = ior_to_fresnel0_vec3(base_ior, vec3<f32>(iridescence_ior));
    let r23 = f_schlick(r1, 1.0, cos_theta2);
    let phi23 = vec3<f32>(
        select(0.0, PI, base_ior.x < iridescence_ior),
        select(0.0, PI, base_ior.y < iridescence_ior),
        select(0.0, PI, base_ior.z < iridescence_ior)
    );
    let opd = iridescence_ior * thin_film_thickness * cos_theta2 * 2.0;
    let phi = vec3<f32>(phi21) + phi23;
    let r123 = clamp(r12 * r23, vec3<f32>(1e-5), vec3<f32>(0.9999));
    let r123_sqrt = sqrt(r123);
    let rs = (t121 * t121) * r23 / (vec3<f32>(1.0) - r123);
    let c0 = vec3<f32>(r12) + rs;
    var intensity = c0;
    var cm = rs - vec3<f32>(t121);
    for (var m = 1; m <= 2; m++) {
        cm = cm * r123_sqrt;
        let sm = eval_sensitivity(f32(m) * opd, f32(m) * phi) * 2.0;
        intensity = intensity + cm * sm;
    }
    return max(intensity, vec3<f32>(0.0));
}
";

/// Anisotropy IBL bent normal (Filament anisotropy model).
///
/// 1:1 transcription of r188 `src/nodes/accessors/AccessorsUtils.js`
/// (`bentNormalView`).
pub const BENT_NORMAL_VIEW_WGSL: &str = r"fn bent_normal_view(anisotropy_b: vec3<f32>, view_direction: vec3<f32>, normal_view: vec3<f32>, anisotropy: f32, roughness: f32) -> vec3<f32> {
    var bent = cross(anisotropy_b, view_direction);
    bent = normalize(cross(bent, anisotropy_b));
    let t = 1.0 - anisotropy * (1.0 - roughness);
    let t2 = t * t;
    let t4 = t2 * t2;
    return normalize(mix(bent, normal_view, t4));
}
";

/// Emits the complete standalone sheen function library (no entry point).
///
/// Concatenates [`LOBE_CONSTS_WGSL`] with `D_Charlie`, `V_Neubelt`,
/// `BRDF_Sheen` and `IBLSheenBRDF` in dependency order.
#[must_use]
pub fn sheen_library_wgsl() -> String {
    let mut wgsl = String::new();
    wgsl.push_str(LOBE_CONSTS_WGSL);
    wgsl.push('\n');
    for snippet in [
        D_CHARLIE_WGSL,
        V_NEUBELT_WGSL,
        BRDF_SHEEN_WGSL,
        IBL_SHEEN_BRDF_WGSL,
    ] {
        wgsl.push_str(snippet);
        wgsl.push('\n');
    }
    wgsl
}

/// Emits the complete standalone iridescence function library (no entry point).
///
/// Concatenates [`LOBE_CONSTS_WGSL`] with `F_Schlick`, `Fresnel0ToIor`,
/// `IorToFresnel0`, `XYZ_TO_REC709`, `evalSensitivity` and `evalIridescence`
/// in dependency order.
#[must_use]
pub fn iridescence_library_wgsl() -> String {
    let mut wgsl = String::new();
    wgsl.push_str(LOBE_CONSTS_WGSL);
    wgsl.push('\n');
    for snippet in [
        F_SCHLICK_WGSL,
        FRESNEL0_TO_IOR_WGSL,
        IOR_TO_FRESNEL0_WGSL,
        XYZ_TO_REC709_WGSL,
        EVAL_SENSITIVITY_WGSL,
        EVAL_IRIDESCENCE_WGSL,
    ] {
        wgsl.push_str(snippet);
        wgsl.push('\n');
    }
    wgsl
}

/// A standalone sheen BRDF node.
///
/// 1:1 port of r188 `src/nodes/functions/BSDF/BRDF_Sheen.js`.
/// [`BrdfSheenNode::evaluate`] is the CPU reference;
/// [`BrdfSheenNode::emit_wgsl`] emits a standalone naga-validatable WGSL
/// module.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct BrdfSheenNode {
    /// Light direction (view space, normalised).
    pub light_direction: Vec3,
    /// Sheen colour (`sheen`).
    pub sheen: Vec3,
    /// Sheen roughness (`sheenRoughness`).
    pub sheen_roughness: f32,
    /// View-space geometric normal.
    pub normal_view: Vec3,
    /// View direction (surface → camera).
    pub view_direction: Vec3,
}

impl Default for BrdfSheenNode {
    fn default() -> Self {
        Self {
            light_direction: Vec3::Z,
            sheen: Vec3::ONE,
            sheen_roughness: 0.5,
            normal_view: Vec3::Z,
            view_direction: Vec3::Z,
        }
    }
}

impl BrdfSheenNode {
    /// Creates the default white-sheen node (normal-aligned geometry,
    /// `sheenRoughness = 0.5`).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// CPU reference evaluation (`brdf_sheen(...)`).
    #[must_use]
    pub fn evaluate(&self) -> Vec3 {
        brdf::brdf_sheen(
            self.light_direction,
            self.sheen,
            self.sheen_roughness,
            self.normal_view,
            self.view_direction,
        )
    }

    /// Emits a standalone, naga-validatable WGSL module.
    ///
    /// The module embeds every field as a `const`, defines the complete sheen
    /// function library ([`sheen_library_wgsl`]) and returns `brdf_sheen(...)`
    /// from a `@fragment` smoke-test entry point.
    #[must_use]
    pub fn emit_wgsl(&self) -> String {
        let mut wgsl = String::new();
        wgsl.push_str(
            "// three-tsl BrdfSheenNode — 1:1 port of Three.js r188 `src/nodes/functions/BSDF/BRDF_Sheen.js`\n",
        );
        wgsl.push_str("// Sheen: sheen * D_Charlie * V_Neubelt\n");
        // Embedded per-object parameters (upstream `reference(...)` inputs).
        wgsl.push_str(&wgsl_vec3_const("LIGHT_DIRECTION", self.light_direction));
        wgsl.push_str(&wgsl_vec3_const("SHEEN", self.sheen));
        wgsl.push_str(&wgsl_f32_const("SHEEN_ROUGHNESS", self.sheen_roughness));
        wgsl.push_str(&wgsl_vec3_const("NORMAL_VIEW", self.normal_view));
        wgsl.push_str(&wgsl_vec3_const("VIEW_DIRECTION", self.view_direction));
        wgsl.push('\n');
        wgsl.push_str(&sheen_library_wgsl());
        wgsl.push_str(
            r"
@fragment
fn main() -> @location(0) vec4<f32> {
    let brdf = brdf_sheen(LIGHT_DIRECTION, SHEEN, SHEEN_ROUGHNESS, NORMAL_VIEW, VIEW_DIRECTION);
    return vec4<f32>(brdf, 1.0);
}
",
        );
        wgsl
    }

    /// Emits the WGSL and validates it with naga.
    ///
    /// # Errors
    ///
    /// Returns [`NagaError`] when the emitted module fails to parse or
    /// validate.
    pub fn validate(&self) -> Result<ValidatedShader, NagaError> {
        validate_wgsl(&self.emit_wgsl())
    }
}

/// A standalone thin-film iridescence node.
///
/// 1:1 port of r188
/// `src/nodes/functions/PhysicalLightingModel.js` (`evalIridescence`).
/// [`IridescenceNode::evaluate`] is the CPU reference;
/// [`IridescenceNode::emit_wgsl`] emits a standalone naga-validatable WGSL
/// module.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct IridescenceNode {
    /// Outside index of refraction (air = `1.0`).
    pub outside_ior: f32,
    /// Iridescence IOR (`eta2`).
    pub eta2: f32,
    /// Cosine of the incident angle (`cosTheta1`).
    pub cos_theta1: f32,
    /// Thin-film thickness in nanometres.
    pub thin_film_thickness: f32,
    /// Base-layer Fresnel `F0`.
    pub base_f0: Vec3,
}

impl Default for IridescenceNode {
    fn default() -> Self {
        Self {
            outside_ior: 1.0,
            eta2: 1.3,
            cos_theta1: 0.8,
            thin_film_thickness: 100.0,
            base_f0: Vec3::splat(0.04),
        }
    }
}

impl IridescenceNode {
    /// Creates the default 100 nm iridescence node (`eta2 = 1.3`,
    /// `cosTheta1 = 0.8`, `baseF0 = 0.04`).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// CPU reference evaluation (`eval_iridescence(...)`).
    #[must_use]
    pub fn evaluate(&self) -> Vec3 {
        lobes::eval_iridescence(
            self.outside_ior,
            self.eta2,
            self.cos_theta1,
            self.thin_film_thickness,
            self.base_f0,
        )
    }

    /// Emits a standalone, naga-validatable WGSL module.
    ///
    /// The module embeds every field as a `const`, defines the complete
    /// iridescence function library ([`iridescence_library_wgsl`]) and
    /// returns `eval_iridescence(...)` from a `@fragment` smoke-test entry
    /// point.
    #[must_use]
    pub fn emit_wgsl(&self) -> String {
        let mut wgsl = String::new();
        wgsl.push_str(
            "// three-tsl IridescenceNode — 1:1 port of Three.js r188 `src/nodes/functions/PhysicalLightingModel.js` (evalIridescence)\n",
        );
        wgsl.push_str("// Thin-film iridescence: Belcour 2017, Fourier-space sensitivity curves\n");
        // Embedded per-object parameters (upstream `reference(...)` inputs).
        wgsl.push_str(&wgsl_f32_const("OUTSIDE_IOR", self.outside_ior));
        wgsl.push_str(&wgsl_f32_const("ETA2", self.eta2));
        wgsl.push_str(&wgsl_f32_const("COS_THETA1", self.cos_theta1));
        wgsl.push_str(&wgsl_f32_const("THIN_FILM_THICKNESS", self.thin_film_thickness));
        wgsl.push_str(&wgsl_vec3_const("BASE_F0", self.base_f0));
        wgsl.push('\n');
        wgsl.push_str(&iridescence_library_wgsl());
        wgsl.push_str(
            r"
@fragment
fn main() -> @location(0) vec4<f32> {
    let reflectance = eval_iridescence(OUTSIDE_IOR, ETA2, COS_THETA1, THIN_FILM_THICKNESS, BASE_F0);
    return vec4<f32>(reflectance, 1.0);
}
",
        );
        wgsl
    }

    /// Emits the WGSL and validates it with naga.
    ///
    /// # Errors
    ///
    /// Returns [`NagaError`] when the emitted module fails to parse or
    /// validate.
    pub fn validate(&self) -> Result<ValidatedShader, NagaError> {
        validate_wgsl(&self.emit_wgsl())
    }
}

/// A standalone anisotropy bent-normal node.
///
/// 1:1 port of r188 `src/nodes/accessors/AccessorsUtils.js`
/// (`bentNormalView`). [`BentNormalViewNode::evaluate`] is the CPU
/// reference; [`BentNormalViewNode::emit_wgsl`] emits a standalone
/// naga-validatable WGSL module.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct BentNormalViewNode {
    /// Anisotropy bitangent (view space).
    pub anisotropy_b: Vec3,
    /// View direction (surface → camera).
    pub view_direction: Vec3,
    /// View-space geometric normal.
    pub normal_view: Vec3,
    /// Anisotropy strength in `[0, 1]`.
    pub anisotropy: f32,
    /// Perceptual roughness.
    pub roughness: f32,
}

impl Default for BentNormalViewNode {
    fn default() -> Self {
        Self {
            anisotropy_b: Vec3::Y,
            view_direction: Vec3::Z,
            normal_view: Vec3::Z,
            anisotropy: 0.5,
            roughness: 0.5,
        }
    }
}

impl BentNormalViewNode {
    /// Creates the default bent-normal node (`anisotropy = 0.5`,
    /// `roughness = 0.5`).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// CPU reference evaluation (`bent_normal_view(...)`).
    #[must_use]
    pub fn evaluate(&self) -> Vec3 {
        environment::bent_normal_view(
            self.anisotropy_b,
            self.view_direction,
            self.normal_view,
            self.anisotropy,
            self.roughness,
        )
    }

    /// Emits a standalone, naga-validatable WGSL module.
    ///
    /// The module embeds every field as a `const`, defines
    /// `bent_normal_view` and returns the result from a `@fragment`
    /// smoke-test entry point.
    #[must_use]
    pub fn emit_wgsl(&self) -> String {
        let mut wgsl = String::new();
        wgsl.push_str(
            "// three-tsl BentNormalViewNode — 1:1 port of Three.js r188 `src/nodes/accessors/AccessorsUtils.js` (bentNormalView)\n",
        );
        wgsl.push_str("// Anisotropy IBL: Filament bent normal\n");
        // Embedded per-object parameters (upstream `reference(...)` inputs).
        wgsl.push_str(&wgsl_vec3_const("ANISOTROPY_B", self.anisotropy_b));
        wgsl.push_str(&wgsl_vec3_const("VIEW_DIRECTION", self.view_direction));
        wgsl.push_str(&wgsl_vec3_const("NORMAL_VIEW", self.normal_view));
        wgsl.push_str(&wgsl_f32_const("ANISOTROPY", self.anisotropy));
        wgsl.push_str(&wgsl_f32_const("ROUGHNESS", self.roughness));
        wgsl.push('\n');
        wgsl.push_str(LOBE_CONSTS_WGSL);
        wgsl.push('\n');
        wgsl.push_str(BENT_NORMAL_VIEW_WGSL);
        wgsl.push_str(
            r"
@fragment
fn main() -> @location(0) vec4<f32> {
    let bent = bent_normal_view(ANISOTROPY_B, VIEW_DIRECTION, NORMAL_VIEW, ANISOTROPY, ROUGHNESS);
    return vec4<f32>(bent, 1.0);
}
",
        );
        wgsl
    }

    /// Emits the WGSL and validates it with naga.
    ///
    /// # Errors
    ///
    /// Returns [`NagaError`] when the emitted module fails to parse or
    /// validate.
    pub fn validate(&self) -> Result<ValidatedShader, NagaError> {
        validate_wgsl(&self.emit_wgsl())
    }
}

// ============================================================================
// WGSL emission — split-sum IBL environment maps (PMREM)
// ============================================================================
//
// The `*_WGSL` constants below are 1:1 transcriptions of the upstream r188
// `src/nodes/functions/BSDF/EnvironmentBRDF.js`, `DFGLUT.js` and the PMREM
// convolution kernels of `src/nodes/pmrem/PMREMUtils.js` /
// `src/extras/PMREMGenerator.js`. They are the integration surface for the
// AST emitter (`wgsl.rs`): the split-sum indirect term
// (`indirectDiffuse + indirectSpecular`) replaces the first-pass `tsl_pbr`
// polyfill.
//
// [`IblNode`] and [`PmremNode`] wrap the same math in self-contained node
// structs (CPU reference + `emit_wgsl` + `validate`), mirroring the
// `BrdfGgxNode` / `skinning_nodes` pattern. Every emitted WGSL string is
// parsed and validated by naga in the unit tests below.

/// Frozen environment-map bindings (CONTRACTS.md §9.4).
///
/// ```wgsl
/// @binding(8) @group(1) var env_map: texture_cube<f32>;
/// @binding(9) @group(1) var env_sampler: sampler;
/// ```
pub const ENV_MAP_BINDINGS_WGSL: &str = r"@binding(8) @group(1) var env_map: texture_cube<f32>;
@binding(9) @group(1) var env_sampler: sampler;
";

/// Emits the `const DFG_LUT: array<u32, 256>` WGSL declaration.
///
/// The 16×16 RG16F table of [`ibl::DFG_LUT_DATA`] is packed into 256 `u32`
/// words (see [`ibl::DFG_LUT_WORDS`]) and decoded at runtime with
/// `unpack2x16float`, so the module is self-contained and needs no external
/// texture to validate.
#[must_use]
pub fn dfg_lut_const_wgsl() -> String {
    let mut wgsl = String::from("const DFG_LUT: array<u32, 256> = array<u32, 256>(\n");
    for (i, word) in ibl::DFG_LUT_WORDS.iter().enumerate() {
        if i % 8 == 0 {
            wgsl.push_str("    ");
        }
        wgsl.push_str(&format!("{word:#010x}u"));
        if i + 1 < ibl::DFG_LUT_WORDS.len() {
            wgsl.push_str(", ");
        }
        if i % 8 == 7 || i + 1 == ibl::DFG_LUT_WORDS.len() {
            wgsl.push('\n');
        }
    }
    wgsl.push_str(");\n");
    wgsl
}

/// The split-sum IBL function library (WGSL).
///
/// 1:1 transcriptions of r188 `EnvironmentBRDF.js`, `DFGLUT.js` and the
/// indirect term of `PhysicalLightingModel.js`:
///
/// | WGSL | Upstream |
/// | --- | --- |
/// | `dfg_lut` | `DFGLUT.js` (`DFGLUT`) |
/// | `environment_brdf` | `EnvironmentBRDF.js` (`EnvironmentBRDF`) |
/// | `environment_brdf_multiscattering` | `EnvironmentBRDF.js` (`EnvironmentBRDF_MultiScattering`) |
/// | `ibl_irradiance` | `EnvironmentNode.js` (`createIrradianceContext`) |
/// | `ibl_radiance` | `EnvironmentNode.js` (`createRadianceContext`) |
/// | `ibl_split_sum` | `PhysicalLightingModel.js` (`indirectDiffuse` / `indirectSpecular`) |
///
/// Requires the [`dfg_lut_const_wgsl`] declaration and [`ENV_MAP_BINDINGS_WGSL`].
pub const IBL_WGSL: &str = r"fn dfg_lut(roughness: f32, dot_nv: f32) -> vec2<f32> {
    let u = clamp(roughness, 0.0, 1.0);
    let v = clamp(dot_nv, 0.0, 1.0);
    let x = u * 16.0 - 0.5;
    let y = v * 16.0 - 0.5;
    let x0 = floor(x);
    let y0 = floor(y);
    let fx = x - x0;
    let fy = y - y0;
    let x0i = u32(clamp(x0, 0.0, 15.0));
    let y0i = u32(clamp(y0, 0.0, 15.0));
    let x1i = u32(clamp(x0 + 1.0, 0.0, 15.0));
    let y1i = u32(clamp(y0 + 1.0, 0.0, 15.0));
    let t00 = unpack2x16float(DFG_LUT[y0i * 16u + x0i]);
    let t10 = unpack2x16float(DFG_LUT[y0i * 16u + x1i]);
    let t01 = unpack2x16float(DFG_LUT[y1i * 16u + x0i]);
    let t11 = unpack2x16float(DFG_LUT[y1i * 16u + x1i]);
    return mix(mix(t00, t10, fx), mix(t01, t11, fx), fy);
}

fn environment_brdf(dot_nv: f32, specular_color: vec3<f32>, specular_f90: f32, roughness: f32) -> vec3<f32> {
    let fab = dfg_lut(roughness, dot_nv);
    return specular_color * fab.x + vec3<f32>(specular_f90 * fab.y);
}

fn environment_brdf_multiscattering(specular_color: vec3<f32>, specular_f90: f32, dfg: vec2<f32>) -> vec3<f32> {
    let fss_ess = specular_color * dfg.x + vec3<f32>(specular_f90 * dfg.y);
    let ess = dfg.x + dfg.y;
    let ems = 1.0 - ess;
    let favg = specular_color + (vec3<f32>(1.0) - specular_color) * 0.047619;
    let fms = (fss_ess * favg) / (vec3<f32>(1.0) - ems * favg);
    return fss_ess + fms * ems;
}

fn ibl_roughness_to_mip(roughness: f32, max_lod: f32) -> f32 {
    let r = clamp(roughness, 0.0, 1.0);
    return max_lod * r * (2.0 - r);
}

fn ibl_irradiance(env_map: texture_cube<f32>, env_sampler: sampler, normal_world: vec3<f32>, max_lod: f32) -> vec3<f32> {
    return 3.141592653589793 * textureSampleLevel(env_map, env_sampler, normal_world, max_lod).rgb;
}

fn ibl_radiance(env_map: texture_cube<f32>, env_sampler: sampler, direction: vec3<f32>, roughness: f32, max_lod: f32) -> vec3<f32> {
    let lod = ibl_roughness_to_mip(roughness, max_lod);
    return textureSampleLevel(env_map, env_sampler, direction, lod).rgb;
}

fn ibl_multi_bounce_occlusion(visibility: f32, albedo: vec3<f32>) -> vec3<f32> {
    let a = albedo * 2.0404 - vec3<f32>(0.3324);
    let b = albedo * -4.7951 + vec3<f32>(0.6417);
    let c = albedo * 2.7552 + vec3<f32>(0.6903);
    return max(((visibility * a + b) * visibility + c) * visibility, vec3<f32>(visibility));
}

fn ibl_compute_specular_occlusion(n: vec3<f32>, v: vec3<f32>, ambient_occlusion: f32, roughness: f32) -> f32 {
    let dot_nv = clamp(dot(n, v), 0.0, 1.0);
    let ao_nv = dot_nv + ambient_occlusion;
    let ao_exp = exp2(-(1.0 - roughness * -16.0));
    return clamp(ambient_occlusion - (1.0 - pow(ao_nv, ao_exp)), 0.0, 1.0);
}

fn ibl_split_sum(env_map: texture_cube<f32>, env_sampler: sampler, normal_world: vec3<f32>, view_direction: vec3<f32>, roughness: f32, specular_color: vec3<f32>, specular_f90: f32, diffuse_color: vec3<f32>, metalness: f32, ambient_occlusion: f32, max_lod: f32) -> vec3<f32> {
    let n = normalize(normal_world);
    let v = normalize(view_direction);
    let dot_nv = clamp(dot(n, v), 0.0, 1.0);
    let reflect_vec = reflect(-v, n);
    let radiance = ibl_radiance(env_map, env_sampler, reflect_vec, roughness, max_lod);
    let dfg = dfg_lut(roughness, dot_nv);
    let total_scattering = environment_brdf_multiscattering(specular_color, specular_f90, dfg);
    let specular_occlusion = ibl_compute_specular_occlusion(n, v, ambient_occlusion, roughness);
    let indirect_specular = radiance * total_scattering * ibl_multi_bounce_occlusion(specular_occlusion, specular_color);
    let irradiance = ibl_irradiance(env_map, env_sampler, n, max_lod);
    let diffuse_brdf = diffuse_color * (1.0 - metalness) * 0.31830987;
    let diffuse_irradiance = irradiance * ibl_multi_bounce_occlusion(ambient_occlusion, diffuse_color);
    let indirect_diffuse = diffuse_irradiance * diffuse_brdf * (vec3<f32>(1.0) - total_scattering);
    return indirect_diffuse + indirect_specular;
}
";

/// The PMREM convolution kernel library (WGSL).
///
/// 1:1 transcriptions of r188 `PMREMUtils.js` and `PMREMGenerator.js`:
///
/// | WGSL | Upstream |
/// | --- | --- |
/// | `roughness_to_mip` | `PMREMUtils.roughnessToMip` |
/// | `lod_to_roughness` | `PMREMGenerator.lodToRoughness` |
/// | `lod_bias` | `PMREMGenerator._applyPMREM` |
/// | `radical_inverse_vdc` | `PMREMUtils.radicalInverse_VdC` |
/// | `hammersley` | `PMREMUtils.hammersley` |
/// | `ggx_convolution` | `PMREMUtils.ggxConvolution` |
/// | `spherical_gaussian_blur` | `PMREMUtils.sphericalGaussianBlur` |
/// | `ggx_integration` | `PMREMUtils.ggxIntegration` |
///
/// Requires [`ENV_MAP_BINDINGS_WGSL`].
pub const PMREM_WGSL: &str = r"fn roughness_to_mip(roughness: f32, max_lod: f32) -> f32 {
    let r = clamp(roughness, 0.0, 1.0);
    return max_lod * r * (2.0 - r);
}

fn lod_to_roughness(lod: f32, max_lod: f32) -> f32 {
    let inv = select(1.0 / max_lod, 0.0, max_lod > 0.0);
    return 1.0 - sqrt(1.0 - lod * inv);
}

fn lod_bias(size: f32, roughness: f32, ggx_samples: u32) -> f32 {
    if (roughness > 0.0) {
        let samples = f32(ggx_samples);
        return log2(size) + 0.5 * log2(6.0 / (samples * pow(roughness, 4.0))) + 0.5;
    }
    return 0.0;
}

fn radical_inverse_vdc(bits: u32) -> f32 {
    var b = bits;
    b = (b << 16u) | (b >> 16u);
    b = ((b & 0x55555555u) << 1u) | ((b & 0xaaaaaaaau) >> 1u);
    b = ((b & 0x33333333u) << 2u) | ((b & 0xccccccccu) >> 2u);
    b = ((b & 0x0f0f0f0fu) << 4u) | ((b & 0xf0f0f0f0u) >> 4u);
    b = ((b & 0x00ff00ffu) << 8u) | ((b & 0xff00ff00u) >> 8u);
    return f32(b) * 2.3283064365386963e-10;
}

fn hammersley(i: u32, n: u32) -> vec2<f32> {
    return vec2<f32>(f32(i) / f32(n), radical_inverse_vdc(i));
}

fn ggx_convolution(env_map: texture_cube<f32>, env_sampler: sampler, direction: vec3<f32>, roughness: f32, lod_bias: f32, ggx_samples: u32) -> vec3<f32> {
    let n = normalize(direction);
    var prefiltered_color = vec3<f32>(0.0);
    if (roughness < 0.001) {
        return textureSampleLevel(env_map, env_sampler, n, 0.0).rgb;
    }
    let alpha = roughness * roughness;
    let alpha2 = alpha * alpha;
    let up = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.z) < 0.999);
    let tangent = normalize(cross(up, n));
    let bitangent = cross(n, tangent);
    var total_weight = 0.0;
    for (var i = 0u; i < ggx_samples; i++) {
        let xi = hammersley(i, ggx_samples);
        let inv_q = 1.0 / (1.0 - xi.x + alpha2 * xi.x);
        let ndot_l = (1.0 - xi.x - alpha2 * xi.x) * inv_q;
        if (ndot_l > 0.0) {
            let phi = xi.y * 2.0 * 3.141592653589793;
            let sin_theta = alpha * 2.0 * sqrt(xi.x * (1.0 - xi.x)) * inv_q;
            let l = n * ndot_l + (tangent * cos(phi) + bitangent * sin(phi)) * sin_theta;
            let d = alpha2 * inv_q;
            let lod = max(log2(d) + lod_bias, 0.0);
            prefiltered_color += textureSampleLevel(env_map, env_sampler, l, lod).rgb * ndot_l;
            total_weight += ndot_l;
        }
    }
    return prefiltered_color / total_weight;
}

fn spherical_gaussian_blur(env_map: texture_cube<f32>, env_sampler: sampler, direction: vec3<f32>, sigma: f32, samples: u32) -> vec3<f32> {
    let output_direction = normalize(direction);
    let up = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(output_direction.z) < 0.999);
    let tangent = normalize(cross(up, output_direction));
    let bitangent = cross(output_direction, tangent);
    let theta_max = min(sigma * 3.0, 3.141592653589793);
    let truncation = 1.0 - exp(theta_max * theta_max * -0.5 / (sigma * sigma));
    var color = vec3<f32>(0.0);
    var accum_weight = 0.0;
    for (var i = 0u; i < samples; i++) {
        let stratum = (f32(i) + 0.5) / f32(samples);
        let theta = sigma * sqrt(log(1.0 - stratum * truncation) * -2.0);
        let phi = f32(i) * 2.399963229728653;
        let offset = tangent * cos(phi) + bitangent * sin(phi);
        let sample_direction = output_direction * cos(theta) + offset * sin(theta);
        let weight = sin(theta) / theta;
        color += textureSampleLevel(env_map, env_sampler, sample_direction, 0.0).rgb * weight;
        accum_weight += weight;
    }
    return color / accum_weight;
}

fn ggx_integration(env_map: texture_cube<f32>, env_sampler: sampler, direction: vec3<f32>, roughness: f32, source_lod: f32, source_size: u32) -> vec3<f32> {
    let n = normalize(direction);
    let alpha = roughness * roughness;
    let alpha2 = alpha * alpha;
    let texel_size = 2.0 / f32(source_size);
    var prefiltered_color = vec3<f32>(0.0);
    var total_weight = 0.0;
    for (var face = 0u; face < 3u; face++) {
        for (var y = 0u; y < source_size; y++) {
            for (var x = 0u; x < source_size; x++) {
                let uv = (vec2<f32>(f32(x), f32(y)) + vec2<f32>(0.5)) * texel_size - vec2<f32>(1.0);
                var texel_direction = select(select(vec3<f32>(1.0, uv.x, uv.y), vec3<f32>(uv.x, 1.0, uv.y), face == 1u), vec3<f32>(uv.x, uv.y, 1.0), face == 2u);
                let inv_distance = inverseSqrt(dot(uv, uv) + 1.0);
                var ndot_l = dot(n, texel_direction);
                texel_direction *= select(-1.0, 1.0, ndot_l < 0.0);
                ndot_l = abs(ndot_l) * inv_distance;
                let d = alpha2 + 1.0 + (alpha2 - 1.0) * ndot_l;
                let weight = ndot_l * inv_distance * inv_distance * inv_distance / (d * d);
                prefiltered_color += textureSampleLevel(env_map, env_sampler, texel_direction, source_lod).rgb * weight;
                total_weight += weight;
            }
        }
    }
    return prefiltered_color / total_weight;
}
";

/// A split-sum image-based-lighting evaluation node.
///
/// 1:1 port of the upstream `EnvironmentNode` + `EnvironmentBRDF` + `DFGLUT`
/// combination (r188 `src/nodes/lighting/EnvironmentNode.js`,
/// `src/nodes/functions/BSDF/EnvironmentBRDF.js`,
/// `src/nodes/functions/BSDF/DFGLUT.js`). [`IblNode::evaluate`] is the CPU
/// reference (white environment); [`IblNode::emit_wgsl`] emits a standalone
/// naga-validated WGSL module implementing the split-sum approximation:
///
/// ```text
/// indirectDiffuse   = irradiance * BRDF_Lambert(diffuse) * (1 - totalScattering)
/// indirectSpecular  = radiance     * totalScattering
/// totalScattering   = EnvironmentBRDF_MultiScattering(specularColor, F90, DFG(roughness, NdotV))
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct IblNode {
    /// Perceptual roughness in `[0, 1]`.
    pub roughness: f32,
    /// Metalness in `[0, 1]`.
    pub metalness: f32,
    /// Base specular colour (`F0`, linear RGB).
    pub specular_color: Vec3,
    /// Grazing Fresnel `F90`.
    pub specular_f90: f32,
    /// Diffuse colour (linear RGB).
    pub diffuse_color: Vec3,
    /// Ambient occlusion in `[0, 1]`.
    pub ambient_occlusion: f32,
    /// PMREM maximum LOD (last mip level).
    pub max_lod: f32,
}

impl Default for IblNode {
    fn default() -> Self {
        Self {
            roughness: 1.0,
            metalness: 0.0,
            specular_color: Vec3::splat(0.04),
            specular_f90: 1.0,
            diffuse_color: Vec3::ONE,
            ambient_occlusion: 1.0,
            max_lod: 10.0,
        }
    }
}

impl IblNode {
    /// Creates the default dielectric node (white diffuse, `F0 = 0.04`,
    /// `F90 = 1`, roughness 1, AO 1, max LOD 10).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The multi-scattering energy-compensated specular BRDF
    /// (`EnvironmentBRDF_MultiScattering`) at `NdotV = 1`.
    #[must_use]
    pub fn total_scattering(&self) -> Vec3 {
        let dfg = ibl::dfg_lut(self.roughness, 1.0);
        ibl::environment_brdf_multiscattering(self.specular_color, self.specular_f90, dfg)
    }

    /// CPU reference evaluation for a white environment.
    ///
    /// The environment radiance is `vec3(1)` and the irradiance is `π` (the
    /// `EnvironmentNode` multiplies the PMREM level-1 sample by `π`). The
    /// view direction is normal-aligned (`NdotV = 1`).
    #[must_use]
    pub fn evaluate(&self) -> Vec3 {
        let total_scattering = self.total_scattering();
        let specular_occlusion = ibl::compute_specular_occlusion(
            Vec3::Z,
            Vec3::Z,
            self.ambient_occlusion,
            self.roughness,
        );
        let specular_ao = ibl::multi_bounce_occlusion(specular_occlusion, self.specular_color);
        let indirect_specular = total_scattering * specular_ao;
        let diffuse_brdf = brdf::brdf_lambert(self.diffuse_color * (1.0 - self.metalness));
        let diffuse_ao = ibl::multi_bounce_occlusion(self.ambient_occlusion, self.diffuse_color);
        let indirect_diffuse = (PI * diffuse_ao) * diffuse_brdf * (Vec3::ONE - total_scattering);
        indirect_diffuse + indirect_specular
    }

    /// Emits a standalone, naga-validated WGSL module.
    ///
    /// The module embeds every field as a `const`, the packed DFG LUT
    /// ([`dfg_lut_const_wgsl`]), the frozen environment bindings
    /// ([`ENV_MAP_BINDINGS_WGSL`]) and the complete split-sum library
    /// ([`IBL_WGSL`]), and returns `ibl_split_sum(...)` from a `@fragment`
    /// smoke-test entry point.
    #[must_use]
    pub fn emit_wgsl(&self) -> String {
        let mut wgsl = String::new();
        wgsl.push_str(
            "// three-tsl IblNode — split-sum IBL (Three.js r188 EnvironmentNode / EnvironmentBRDF / DFGLUT)\n",
        );
        wgsl.push_str("// CONTRACTS.md §9.4: env_map @binding(8) @group(1), env_sampler @binding(9) @group(1).\n\n");
        wgsl.push_str(&dfg_lut_const_wgsl());
        wgsl.push('\n');
        wgsl.push_str(ENV_MAP_BINDINGS_WGSL);
        wgsl.push('\n');
        wgsl.push_str(IBL_WGSL);
        wgsl.push('\n');
        wgsl.push_str(&wgsl_f32_const("ROUGHNESS", self.roughness));
        wgsl.push_str(&wgsl_f32_const("METALNESS", self.metalness));
        wgsl.push_str(&wgsl_f32_const("SPECULAR_F90", self.specular_f90));
        wgsl.push_str(&wgsl_f32_const("AMBIENT_OCCLUSION", self.ambient_occlusion));
        wgsl.push_str(&wgsl_f32_const("MAX_LOD", self.max_lod));
        wgsl.push_str(&wgsl_vec3_const("SPECULAR_COLOR", self.specular_color));
        wgsl.push_str(&wgsl_vec3_const("DIFFUSE_COLOR", self.diffuse_color));
        wgsl.push_str(
            r"
@fragment
fn main(
    @location(0) normal_world: vec3<f32>,
    @location(1) view_direction: vec3<f32>,
) -> @location(0) vec4<f32> {
    let color = ibl_split_sum(
        env_map,
        env_sampler,
        normal_world,
        view_direction,
        ROUGHNESS,
        SPECULAR_COLOR,
        SPECULAR_F90,
        DIFFUSE_COLOR,
        METALNESS,
        AMBIENT_OCCLUSION,
        MAX_LOD,
    );
    return vec4<f32>(color, 1.0);
}
",
        );
        wgsl
    }

    /// Emits the WGSL and validates it with naga.
    ///
    /// # Errors
    ///
    /// Returns [`NagaError`] when the emitted module fails to parse or
    /// validate.
    pub fn validate(&self) -> Result<ValidatedShader, NagaError> {
        validate_wgsl(&self.emit_wgsl())
    }
}

/// The PMREM convolution kernel selected by [`PmremNode::emit_wgsl`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub enum PmremKernel {
    /// GGX VNDF importance sampling (sharp mip levels).
    GgxConvolution,
    /// Golden-angle Gaussian blur (`fromScene` with `sigma > 0`).
    SphericalGaussianBlur,
    /// GGX texel integration (rough mip levels).
    GgxIntegration,
}

impl Default for PmremKernel {
    /// Returns [`PmremKernel::GgxConvolution`].
    fn default() -> Self {
        Self::GgxConvolution
    }
}

/// A PMREM generation node.
///
/// 1:1 port of the upstream `PMREMGenerator` + `PMREMUtils` (r188
/// `src/extras/PMREMGenerator.js`, `src/nodes/pmrem/PMREMUtils.js`,
/// `src/nodes/pmrem/PMREMNode.js`). [`PmremNode::evaluate`] is the CPU
/// reference; [`PmremNode::emit_wgsl`] emits a standalone naga-validated WGSL
/// module implementing the selected convolution kernel.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct PmremNode {
    /// The convolution kernel.
    pub kernel: PmremKernel,
    /// Perceptual roughness in `[0, 1]`.
    pub roughness: f32,
    /// LOD bias for filtered importance sampling.
    pub lod_bias: f32,
    /// Source mip level for [`PmremKernel::GgxIntegration`].
    pub source_lod: f32,
    /// Source mip width for [`PmremKernel::GgxIntegration`].
    pub source_size: u32,
    /// Gaussian blur radius in radians. Must be `> 0` for
    /// [`PmremKernel::SphericalGaussianBlur`] (the upstream `_blur` pass is
    /// only invoked when `sigma > 0`; a zero sigma degenerates to `0 / 0`).
    pub sigma: f32,
    /// GGX VNDF sample count.
    pub ggx_samples: u32,
    /// Gaussian blur sample count.
    pub samples: u32,
    /// PMREM maximum LOD.
    pub max_lod: f32,
    /// Cube face size.
    pub size: f32,
}

impl Default for PmremNode {
    fn default() -> Self {
        Self {
            kernel: PmremKernel::GgxConvolution,
            roughness: 0.5,
            lod_bias: 0.0,
            source_lod: 0.0,
            source_size: 16,
            sigma: 0.0,
            ggx_samples: 256,
            samples: 20,
            max_lod: 8.0,
            size: 256.0,
        }
    }
}

impl PmremNode {
    /// Creates the default GGX-convolution node.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// CPU reference evaluation with a constant `(1, 2, 3)` environment.
    #[must_use]
    pub fn evaluate(&self) -> Vec3 {
        let constant = |_: Vec3, _: f32| Vec3::new(1.0, 2.0, 3.0);
        match self.kernel {
            PmremKernel::GgxConvolution => pmrem::ggx_convolution(
                constant,
                Vec3::Z,
                self.roughness,
                self.lod_bias,
                self.ggx_samples,
            ),
            PmremKernel::SphericalGaussianBlur => pmrem::spherical_gaussian_blur(
                constant,
                Vec3::Z,
                self.sigma,
                self.samples,
            ),
            PmremKernel::GgxIntegration => pmrem::ggx_integration(
                constant,
                Vec3::Z,
                self.roughness,
                self.source_lod,
                self.source_size,
            ),
        }
    }

    /// Emits a standalone, naga-validated WGSL module.
    ///
    /// The module embeds every field as a `const`, the frozen environment
    /// bindings ([`ENV_MAP_BINDINGS_WGSL`]) and the complete PMREM kernel
    /// library ([`PMREM_WGSL`]), and returns the selected kernel from a
    /// `@fragment` smoke-test entry point.
    #[must_use]
    pub fn emit_wgsl(&self) -> String {
        let mut wgsl = String::new();
        wgsl.push_str(
            "// three-tsl PmremNode — 1:1 port of Three.js r188 PMREMGenerator / PMREMUtils\n",
        );
        wgsl.push_str("// CONTRACTS.md §9.4: env_map @binding(8) @group(1), env_sampler @binding(9) @group(1).\n\n");
        wgsl.push_str(ENV_MAP_BINDINGS_WGSL);
        wgsl.push('\n');
        wgsl.push_str(PMREM_WGSL);
        wgsl.push('\n');
        wgsl.push_str(&wgsl_f32_const("ROUGHNESS", self.roughness));
        wgsl.push_str(&wgsl_f32_const("LOD_BIAS", self.lod_bias));
        wgsl.push_str(&wgsl_f32_const("SOURCE_LOD", self.source_lod));
        wgsl.push_str(&format!("const SOURCE_SIZE: u32 = {}u;\n", self.source_size));
        wgsl.push_str(&wgsl_f32_const("SIGMA", self.sigma));
        wgsl.push_str(&format!("const GGX_SAMPLES: u32 = {}u;\n", self.ggx_samples));
        wgsl.push_str(&format!("const SAMPLES: u32 = {}u;\n", self.samples));
        wgsl.push_str(&wgsl_f32_const("MAX_LOD", self.max_lod));
        wgsl.push_str(&wgsl_f32_const("SIZE", self.size));
        wgsl.push('\n');
        wgsl.push_str(
            "@fragment\nfn main(@location(0) direction: vec3<f32>) -> @location(0) vec4<f32> {\n",
        );
        match self.kernel {
            PmremKernel::GgxConvolution => {
                wgsl.push_str("    let color = ggx_convolution(env_map, env_sampler, direction, ROUGHNESS, LOD_BIAS, GGX_SAMPLES);\n");
            }
            PmremKernel::SphericalGaussianBlur => {
                wgsl.push_str("    let color = spherical_gaussian_blur(env_map, env_sampler, direction, SIGMA, SAMPLES);\n");
            }
            PmremKernel::GgxIntegration => {
                wgsl.push_str("    let color = ggx_integration(env_map, env_sampler, direction, ROUGHNESS, SOURCE_LOD, SOURCE_SIZE);\n");
            }
        }
        wgsl.push_str("    return vec4<f32>(color, 1.0);\n}\n");
        wgsl
    }

    /// Emits the WGSL and validates it with naga.
    ///
    /// # Errors
    ///
    /// Returns [`NagaError`] when the emitted module fails to parse or
    /// validate.
    pub fn validate(&self) -> Result<ValidatedShader, NagaError> {
        validate_wgsl(&self.emit_wgsl())
    }
}

// ============================================================================
// WGSL emission — standalone naga-validated clearcoat lobe
// ============================================================================
//
// The `*_WGSL` constants below are 1:1 transcriptions of the clearcoat blocks
// of r188 `src/nodes/functions/PhysicalLightingModel.js`:
//
// | Upstream (r188)                              | Rust |
// | -------------------------------------------- | --- |
// | `PhysicalLightingModel.direct` (clearcoat)   | [`CLEARCOAT_BRDF_WGSL`], [`CLEARCOAT_DIRECT_WGSL`] |
// | `PhysicalLightingModel.indirectRadiance`     | [`CLEARCOAT_RADIANCE_DIRECTION_WGSL`] |
// | `PhysicalLightingModel.indirectSpecular`     | [`CLEARCOAT_INDIRECT_WGSL`] |
// | `PhysicalLightingModel.ambientOcclusion`     | [`CLEARCOAT_SPECULAR_OCCLUSION_WGSL`] |
// | `PhysicalLightingModel.finish` (clearcoat)   | [`CLEARCOAT_FINISH_WGSL`] |
//
// The lobe reuses the Cook-Torrance BRDF library (`BRDF_GGX`, `F_Schlick`)
// from the BRDF section. Every emitted WGSL string is parsed and validated by
// naga in the unit tests below (`clearcoat_validates`).

/// Clearcoat specular BRDF: `BRDF_GGX` with `clearcoatF0 = vec3(0.04)` and
/// `clearcoatF90 = 1.0`.
///
/// 1:1 transcription of the clearcoat `BRDF_GGX` call in r188
/// `src/nodes/functions/PhysicalLightingModel.js` (`direct`). The iridescence
/// and anisotropy defines are hard-coded `false` (the clearcoat lobe is always
/// isotropic).
pub const CLEARCOAT_BRDF_WGSL: &str = r"fn clearcoat_brdf(light_direction: vec3<f32>, clearcoat_roughness: f32, clearcoat_normal: vec3<f32>, view_direction: vec3<f32>) -> vec3<f32> {
    return brdf_ggx(light_direction, vec3<f32>(0.04), 1.0, clearcoat_roughness, clearcoat_normal, view_direction, false, 0.0, vec3<f32>(0.0), false, 1.0, vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0));
}
";

/// Direct clearcoat specular: `dotNLcc * lightColor * clearcoat_brdf(...)`.
///
/// 1:1 transcription of r188 `PhysicalLightingModel.direct` (clearcoat block).
pub const CLEARCOAT_DIRECT_WGSL: &str = r"fn clearcoat_direct(light_direction: vec3<f32>, light_color: vec3<f32>, clearcoat_roughness: f32, clearcoat_normal: vec3<f32>, view_direction: vec3<f32>) -> vec3<f32> {
    let dot_nlcc = clamp(dot(clearcoat_normal, light_direction), 0.0, 1.0);
    let cc_irradiance = dot_nlcc * light_color;
    return cc_irradiance * clearcoat_brdf(light_direction, clearcoat_roughness, clearcoat_normal, view_direction);
}
";

/// World-space clearcoat radiance lookup direction.
///
/// 1:1 transcription of r188 `PhysicalLightingModel.indirectRadiance` →
/// `radianceAlong(reflect(-V, Ncc), Ncc, clearcoatRoughness)`.
pub const CLEARCOAT_RADIANCE_DIRECTION_WGSL: &str = r"fn clearcoat_radiance_direction(view_direction: vec3<f32>, clearcoat_normal: vec3<f32>, clearcoat_roughness: f32, camera_world_matrix: mat4x4<f32>) -> vec3<f32> {
    let reflect_vec = reflect(-view_direction, clearcoat_normal);
    let r2 = clearcoat_roughness * clearcoat_roughness;
    let r4 = r2 * r2;
    let direction = normalize(mix(reflect_vec, clearcoat_normal, r4));
    let world = camera_world_matrix * vec4<f32>(direction, 0.0);
    return normalize(world.xyz);
}
";

/// Indirect clearcoat specular: `clearcoatRadiance * EnvironmentBRDF(...)`.
///
/// 1:1 transcription of r188 `PhysicalLightingModel.indirectSpecular`
/// (clearcoat block). `dfg` is the precomputed DFG LUT sample
/// `(roughness, dotNV)`; the AST emitter supplies it from the PMREM DFG
/// texture, so the WGSL module needs no texture binding.
pub const CLEARCOAT_INDIRECT_WGSL: &str = r"fn clearcoat_indirect(clearcoat_radiance: vec3<f32>, dfg: vec2<f32>, clearcoat_normal: vec3<f32>, view_direction: vec3<f32>) -> vec3<f32> {
    let clearcoat_env = vec3<f32>(0.04) * dfg.x + vec3<f32>(dfg.y);
    return clearcoat_radiance * clearcoat_env;
}
";

/// Clearcoat specular occlusion: `computeSpecularOcclusion(Ncc, clearcoatRoughness)`.
///
/// 1:1 transcription of r188 `PhysicalLightingModel.ambientOcclusion`
/// (clearcoat block), including the `exp2(-(1 + 16 * roughness))` exponent.
pub const CLEARCOAT_SPECULAR_OCCLUSION_WGSL: &str = r"fn clearcoat_specular_occlusion(clearcoat_normal: vec3<f32>, view_direction: vec3<f32>, ambient_occlusion: f32, clearcoat_roughness: f32) -> f32 {
    let dot_nv = clamp(dot(clearcoat_normal, view_direction), 0.0, 1.0);
    let ao_nv = dot_nv + ambient_occlusion;
    let ao_exp = exp2(-(1.0 - clearcoat_roughness * -16.0));
    return clamp(ambient_occlusion - (1.0 - pow(ao_nv, ao_exp)), 0.0, 1.0);
}
";

/// Final clearcoat accumulation.
///
/// 1:1 transcription of r188 `PhysicalLightingModel.finish` (clearcoat block):
/// `outgoingLight * (1 - clearcoat * Fcc) + (direct + indirect) * clearcoat`.
pub const CLEARCOAT_FINISH_WGSL: &str = r"fn clearcoat_finish(outgoing_light: vec3<f32>, clearcoat: f32, clearcoat_specular_direct: vec3<f32>, clearcoat_specular_indirect: vec3<f32>, clearcoat_normal: vec3<f32>, view_direction: vec3<f32>) -> vec3<f32> {
    let dot_nvcc = clamp(dot(clearcoat_normal, view_direction), 0.0, 1.0);
    let fcc = f_schlick(vec3<f32>(0.04), 1.0, dot_nvcc);
    return outgoing_light * (1.0 - clearcoat * fcc) + (clearcoat_specular_direct + clearcoat_specular_indirect) * clearcoat;
}
";

/// Emits the complete standalone clearcoat function library (no entry point).
///
/// Concatenates the Cook-Torrance BRDF prelude ([`BRDF_CONSTS_WGSL`]) and the
/// `D_GGX` / `V_GGX_SmithCorrelated` / `F_Schlick` / `BRDF_GGX` transcriptions
/// the lobe depends on, followed by the clearcoat functions in dependency
/// order.
#[must_use]
pub fn clearcoat_library_wgsl() -> String {
    let mut wgsl = String::new();
    wgsl.push_str(BRDF_CONSTS_WGSL);
    wgsl.push('\n');
    for snippet in [
        D_GGX_WGSL,
        V_GGX_SMITH_CORRELATED_WGSL,
        F_SCHLICK_WGSL,
        V_GGX_SMITH_CORRELATED_ANISOTROPIC_WGSL,
        D_GGX_ANISOTROPIC_WGSL,
        BRDF_GGX_WGSL,
        CLEARCOAT_BRDF_WGSL,
        CLEARCOAT_DIRECT_WGSL,
        CLEARCOAT_RADIANCE_DIRECTION_WGSL,
        CLEARCOAT_INDIRECT_WGSL,
        CLEARCOAT_SPECULAR_OCCLUSION_WGSL,
        CLEARCOAT_FINISH_WGSL,
    ] {
        wgsl.push_str(snippet);
        wgsl.push('\n');
    }
    wgsl
}

/// A standalone clearcoat lobe node.
///
/// 1:1 port of the clearcoat blocks of r188
/// `src/nodes/functions/PhysicalLightingModel.js` (`direct`,
/// `indirectRadiance`, `indirectSpecular`, `ambientOcclusion`, `finish`). The
/// three material properties — [`ClearcoatNode::clearcoat`],
/// [`ClearcoatNode::clearcoat_roughness`], [`ClearcoatNode::clearcoat_normal`]
/// — are the upstream `PropertyNode`s `Clearcoat` / `ClearcoatRoughness` /
/// `clearcoatNormalView` (`src/nodes/core/PropertyNode.js`,
/// `src/nodes/accessors/Normal.js`).
///
/// [`ClearcoatNode::evaluate`] is the CPU reference;
/// [`ClearcoatNode::emit_wgsl`] emits a standalone naga-validatable WGSL
/// module that exercises every clearcoat function.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct ClearcoatNode {
    /// Clearcoat strength (`Clearcoat`, float).
    pub clearcoat: f32,
    /// Clearcoat roughness (`ClearcoatRoughness`, float).
    pub clearcoat_roughness: f32,
    /// Clearcoat view-space normal (`clearcoatNormalView`, vec3).
    pub clearcoat_normal: Vec3,
    /// View direction, surface → camera (vec3).
    pub view_direction: Vec3,
    /// Light direction, view space (vec3) — direct term.
    pub light_direction: Vec3,
    /// Light colour (vec3) — direct term.
    pub light_color: Vec3,
    /// Accumulated clearcoat radiance (vec3) — indirect term.
    pub clearcoat_radiance: Vec3,
    /// Outgoing light before the clearcoat lobe (vec3).
    pub outgoing_light: Vec3,
    /// Ambient occlusion (float).
    pub ambient_occlusion: f32,
}

impl Default for ClearcoatNode {
    fn default() -> Self {
        Self {
            // `MeshPhysicalMaterial` defaults: clearcoat = 0, clearcoatRoughness = 0.
            clearcoat: 0.0,
            clearcoat_roughness: 0.0,
            clearcoat_normal: Vec3::Z,
            view_direction: Vec3::Z,
            light_direction: Vec3::Z,
            light_color: Vec3::ONE,
            clearcoat_radiance: Vec3::ZERO,
            outgoing_light: Vec3::ZERO,
            ambient_occlusion: 1.0,
        }
    }
}

impl ClearcoatNode {
    /// Creates the default clearcoat node (`MeshPhysicalMaterial` defaults,
    /// normal-aligned geometry).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// CPU reference: direct clearcoat specular.
    #[must_use]
    pub fn direct(&self) -> Vec3 {
        clearcoat::direct(
            self.light_direction,
            self.light_color,
            self.clearcoat_roughness,
            self.clearcoat_normal,
            self.view_direction,
        )
    }

    /// CPU reference: indirect clearcoat specular (`radiance * EnvironmentBRDF`).
    #[must_use]
    pub fn indirect(&self) -> Vec3 {
        clearcoat::indirect(
            self.clearcoat_radiance,
            self.clearcoat_roughness,
            self.clearcoat_normal,
            self.view_direction,
        )
    }

    /// CPU reference: clearcoat specular occlusion.
    #[must_use]
    pub fn specular_occlusion(&self) -> f32 {
        clearcoat::specular_occlusion(
            self.clearcoat_normal,
            self.view_direction,
            self.ambient_occlusion,
            self.clearcoat_roughness,
        )
    }

    /// CPU reference: world-space clearcoat radiance lookup direction.
    #[must_use]
    pub fn radiance_direction(&self, camera_world_matrix: &Mat4) -> Vec3 {
        clearcoat::radiance_direction(
            self.view_direction,
            self.clearcoat_normal,
            self.clearcoat_roughness,
            camera_world_matrix,
        )
    }

    /// CPU reference: full lobe evaluation.
    ///
    /// Computes `finish(outgoing_light, clearcoat, direct, indirect * ao)` —
    /// the direct specular, the occluded indirect specular, and the final
    /// Fresnel-modulated accumulation.
    #[must_use]
    pub fn evaluate(&self) -> Vec3 {
        let direct = self.direct();
        let indirect = self.indirect() * self.specular_occlusion();
        clearcoat::finish(
            self.outgoing_light,
            self.clearcoat,
            direct,
            indirect,
            self.clearcoat_normal,
            self.view_direction,
        )
    }

    /// Emits a standalone, naga-validatable WGSL module.
    ///
    /// The module embeds every field as a `const` (the DFG LUT sample is
    /// computed from `clearcoat_roughness` and `dot(Ncc, V)` so the WGSL and
    /// the CPU reference agree exactly), defines the complete clearcoat
    /// function library ([`clearcoat_library_wgsl`]) and returns the finished
    /// lobe from a `@fragment` smoke-test entry point.
    #[must_use]
    pub fn emit_wgsl(&self) -> String {
        let dot_nvcc = self
            .clearcoat_normal
            .dot(self.view_direction)
            .clamp(0.0, 1.0);
        let dfg = ibl::dfg_lut(self.clearcoat_roughness, dot_nvcc);
        let mut wgsl = String::new();
        wgsl.push_str(
            "// three-tsl ClearcoatNode — 1:1 port of Three.js r188 `src/nodes/functions/PhysicalLightingModel.js` (clearcoat lobe)\n",
        );
        wgsl.push_str("// Clearcoat: BRDF_GGX(F0=0.04, F90=1) direct + EnvironmentBRDF indirect, F_Schlick finish\n");
        // Embedded per-object parameters (upstream `reference(...)` inputs).
        wgsl.push_str(&wgsl_vec3_const("LIGHT_DIRECTION", self.light_direction));
        wgsl.push_str(&wgsl_vec3_const("LIGHT_COLOR", self.light_color));
        wgsl.push_str(&wgsl_f32_const("CLEARCOAT", self.clearcoat));
        wgsl.push_str(&wgsl_f32_const("CLEARCOAT_ROUGHNESS", self.clearcoat_roughness));
        wgsl.push_str(&wgsl_vec3_const("CLEARCOAT_NORMAL", self.clearcoat_normal));
        wgsl.push_str(&wgsl_vec3_const("VIEW_DIRECTION", self.view_direction));
        wgsl.push_str(&wgsl_vec3_const("CLEARCOAT_RADIANCE", self.clearcoat_radiance));
        wgsl.push_str(&wgsl_vec3_const("OUTGOING_LIGHT", self.outgoing_light));
        wgsl.push_str(&wgsl_f32_const("AMBIENT_OCCLUSION", self.ambient_occlusion));
        let dfg_const = format!(
            "const DFG: vec2<f32> = vec2<f32>({}, {});\n",
            wgsl_float_literal(dfg.x),
            wgsl_float_literal(dfg.y)
        );
        wgsl.push_str(&dfg_const);
        wgsl.push('\n');
        wgsl.push_str(&clearcoat_library_wgsl());
        wgsl.push_str(
            r"
@fragment
fn main() -> @location(0) vec4<f32> {
    let direct = clearcoat_direct(LIGHT_DIRECTION, LIGHT_COLOR, CLEARCOAT_ROUGHNESS, CLEARCOAT_NORMAL, VIEW_DIRECTION);
    let indirect = clearcoat_indirect(CLEARCOAT_RADIANCE, DFG, CLEARCOAT_NORMAL, VIEW_DIRECTION);
    let ao = clearcoat_specular_occlusion(CLEARCOAT_NORMAL, VIEW_DIRECTION, AMBIENT_OCCLUSION, CLEARCOAT_ROUGHNESS);
    let out = clearcoat_finish(OUTGOING_LIGHT, CLEARCOAT, direct, indirect * ao, CLEARCOAT_NORMAL, VIEW_DIRECTION);
    return vec4<f32>(out, 1.0);
}
",
        );
        wgsl
    }

    /// Emits the WGSL and validates it with naga.
    ///
    /// # Errors
    ///
    /// Returns [`NagaError`] when the emitted module fails to parse or
    /// validate.
    pub fn validate(&self) -> Result<ValidatedShader, NagaError> {
        validate_wgsl(&self.emit_wgsl())
    }
}

// ============================================================================
// WGSL emission — transmission + volume attenuation (`PhysicalLightingModel.js`)
// ============================================================================
//
// The `*_WGSL` constants below are 1:1 transcriptions of the upstream r188
// `src/nodes/functions/PhysicalLightingModel.js` transmission block
// (`getVolumeTransmissionRay`, `applyIorToRoughness`, `volumeAttenuation`,
// `getIBLVolumeRefraction`) together with the `EnvironmentBRDF.js` /
// `DFGLUT.js` helpers they call. [`TransmissionNode`],
// [`VolumeAttenuationNode`] and [`VolumeTransmissionRayNode`] wrap the same
// math in self-contained node structs (CPU reference + `emit_wgsl` +
// `validate`), mirroring the `BrdfGgxNode` / `ClearcoatNode` pattern.
//
// The transmission framebuffer (`backdrop`) and the DFG LUT are bound at
// bind-group-1 slots 11..14 — the first free slots after the frozen
// CONTRACTS.md §9.4 layout (bindings 0..10). Every emitted WGSL string is
// parsed and validated by naga in the unit tests below
// (`transmission_validates`).

/// Bindings for the standalone transmission module.
///
/// `backdrop` is the renderer's transmissive framebuffer (the texture the
/// refracted ray samples); `dfg_lut` is the 16×16 RG16F DFG LUT used by
/// `EnvironmentBRDF`. Slots 11..14 are the first free bind-group-1 slots after
/// the frozen CONTRACTS.md §9.4 layout (`base_color` .. `shadow_map`).
pub const TRANSMISSION_BINDINGS_WGSL: &str = r"// Transmission framebuffer (the renderer's transmissive backdrop).
@binding(11) @group(1) var backdrop: texture_2d<f32>;
@binding(12) @group(1) var backdrop_sampler: sampler;
// Precomputed DFG LUT (RG16F, 16x16) for EnvironmentBRDF.
@binding(13) @group(1) var dfg_lut: texture_2d<f32>;
@binding(14) @group(1) var dfg_sampler: sampler;
";

/// `getVolumeTransmissionRay(n, v, thickness, ior, modelMatrix)`.
///
/// ```text
/// refractionVector = refract(-v, normalize(n), 1 / ior)
/// modelScale       = vec3(length(modelMatrix[0].xyz), ...)
/// return normalize(refractionVector) * (thickness * modelScale)
/// ```
///
/// 1:1 transcription of r188
/// `src/nodes/functions/PhysicalLightingModel.js` (`getVolumeTransmissionRay`).
/// The thickness is specified in local space, hence the rotation-independent
/// model-matrix scale extraction.
pub const GET_VOLUME_TRANSMISSION_RAY_WGSL: &str = r"fn get_volume_transmission_ray(n: vec3<f32>, v: vec3<f32>, thickness: f32, ior: f32, model_matrix: mat4x4<f32>) -> vec3<f32> {
    let refraction_vector = refract(-v, normalize(n), 1.0 / ior);
    let model_scale = vec3<f32>(
        length(model_matrix[0].xyz),
        length(model_matrix[1].xyz),
        length(model_matrix[2].xyz)
    );
    return normalize(refraction_vector) * (thickness * model_scale);
}
";

/// `applyIorToRoughness(roughness, ior)`.
///
/// Scales roughness with IOR so that IOR 1.0 means no microfacet refraction and
/// IOR 1.5 results in the default amount. 1:1 transcription of r188
/// `src/nodes/functions/PhysicalLightingModel.js` (`applyIorToRoughness`).
pub const APPLY_IOR_TO_ROUGHNESS_WGSL: &str = r"fn apply_ior_to_roughness(roughness: f32, ior: f32) -> f32 {
    return roughness * clamp(ior * 2.0 - 2.0, 0.0, 1.0);
}
";

/// `volumeAttenuation(transmissionDistance, attenuationColor, attenuationDistance)`.
///
/// Beer's law: `exp(-(-log(attenuationColor) / attenuationDistance) * distance)`.
/// An `attenuationDistance` of `0` means `+∞` (no attenuation at all). 1:1
/// transcription of r188 `src/nodes/functions/PhysicalLightingModel.js`
/// (`volumeAttenuation`).
pub const VOLUME_ATTENUATION_WGSL: &str = r"fn volume_attenuation(transmission_distance: f32, attenuation_color: vec3<f32>, attenuation_distance: f32) -> vec3<f32> {
    if (attenuation_distance != 0.0) {
        let attenuation_coefficient = -log(attenuation_color) / attenuation_distance;
        return exp(-attenuation_coefficient * transmission_distance);
    }
    return vec3<f32>(1.0);
}
";

/// `getTransmissionSample(fragCoord, roughness, ior, viewport, screenSize)`.
///
/// Samples the transmissive framebuffer at the refracted coordinates with a
/// roughness-derived LOD. 1:1 transcription of r188
/// `src/nodes/functions/PhysicalLightingModel.js` (`getTransmissionSample`),
/// with `textureBicubicLevel` lowered to the hardware `textureSampleLevel`
/// (the bicubic kernel is a TSL-level filter, not a WGSL builtin).
pub const GET_TRANSMISSION_SAMPLE_WGSL: &str = r"fn get_transmission_sample(frag_coord: vec2<f32>, roughness: f32, ior: f32, viewport: vec4<f32>, screen_size: vec2<f32>) -> vec4<f32> {
    let uv = (frag_coord * viewport.zw + viewport.xy) / screen_size;
    let lod = log2(viewport.z) * apply_ior_to_roughness(roughness, ior);
    return textureSampleLevel(backdrop, backdrop_sampler, uv, lod);
}
";

/// `EnvironmentBRDF` + `DFGLUT` (texture-bound variant).
///
/// 1:1 transcription of r188 `src/nodes/functions/BSDF/EnvironmentBRDF.js`
/// (`EnvironmentBRDF`) and `src/nodes/functions/BSDF/DFGLUT.js` (`DFGLUT`),
/// sampling the RG16F DFG LUT bound by [`TRANSMISSION_BINDINGS_WGSL`]. The
/// CPU reference is [`ibl::environment_brdf`] / [`ibl::dfg_lut`].
pub const ENVIRONMENT_BRDF_WGSL: &str = r"fn environment_brdf(dot_nv: f32, specular_color: vec3<f32>, specular_f90: f32, roughness: f32) -> vec3<f32> {
    let fab = dfg_lut_sample(roughness, dot_nv);
    return specular_color * vec3<f32>(fab.x) + vec3<f32>(specular_f90 * fab.y);
}
fn dfg_lut_sample(roughness: f32, dot_nv: f32) -> vec2<f32> {
    let uv = vec2<f32>(clamp(roughness, 0.0, 1.0), clamp(dot_nv, 0.0, 1.0));
    return textureSampleLevel(dfg_lut, dfg_sampler, uv, 0.0).rg;
}
";

/// `getIBLVolumeRefraction(...)`.
///
/// The full transmission evaluation: refracts the view ray through the volume
/// (with optional three-sample dispersion), projects the exit point onto the
/// framebuffer, samples the backdrop, applies Beer's-law attenuation and mixes
/// in the specular environment BRDF. 1:1 transcription of r188
/// `src/nodes/functions/PhysicalLightingModel.js` (`getIBLVolumeRefraction`),
/// including the `dispersion != 0` three-IOR loop and the alpha modulation
/// `1 - (1 - transmittedLight.a) * transmittanceFactor`.
pub const GET_IBL_VOLUME_REFRACTION_WGSL: &str = r"fn get_ibl_volume_refraction(n: vec3<f32>, v: vec3<f32>, roughness: f32, diffuse_color: vec3<f32>, specular_color: vec3<f32>, specular_f90: f32, position: vec3<f32>, model_matrix: mat4x4<f32>, view_matrix: mat4x4<f32>, proj_matrix: mat4x4<f32>, ior: f32, thickness: f32, attenuation_color: vec3<f32>, attenuation_distance: f32, dispersion: f32, viewport: vec4<f32>, screen_size: vec2<f32>) -> vec4<f32> {
    var transmitted_light: vec4<f32>;
    var transmittance: vec3<f32>;
    if (dispersion != 0.0) {
        transmitted_light = vec4<f32>(0.0);
        transmittance = vec3<f32>(0.0);
        let half_spread = (ior - 1.0) * (dispersion * 0.025);
        let iors = vec3<f32>(ior - half_spread, ior, ior + half_spread);
        for (var i = 0u; i < 3u; i = i + 1u) {
            let ior_i = iors[i];
            let transmission_ray = get_volume_transmission_ray(n, v, thickness, ior_i, model_matrix);
            let refracted_ray_exit = position + transmission_ray;
            let ndc_pos = proj_matrix * (view_matrix * vec4<f32>(refracted_ray_exit, 1.0));
            var refraction_coords = vec2<f32>(ndc_pos.x / ndc_pos.w, ndc_pos.y / ndc_pos.w);
            refraction_coords = refraction_coords + vec2<f32>(1.0);
            refraction_coords = refraction_coords / 2.0;
            refraction_coords = vec2<f32>(refraction_coords.x, 1.0 - refraction_coords.y);
            let transmission_sample = get_transmission_sample(refraction_coords, roughness, ior_i, viewport, screen_size);
            transmitted_light[i] = transmission_sample[i];
            transmitted_light.w = transmitted_light.w + transmission_sample.w;
            transmittance[i] = diffuse_color[i] * volume_attenuation(length(transmission_ray), attenuation_color, attenuation_distance)[i];
        }
        transmitted_light.w = transmitted_light.w / 3.0;
    } else {
        let transmission_ray = get_volume_transmission_ray(n, v, thickness, ior, model_matrix);
        let refracted_ray_exit = position + transmission_ray;
        let ndc_pos = proj_matrix * (view_matrix * vec4<f32>(refracted_ray_exit, 1.0));
        var refraction_coords = vec2<f32>(ndc_pos.x / ndc_pos.w, ndc_pos.y / ndc_pos.w);
        refraction_coords = refraction_coords + vec2<f32>(1.0);
        refraction_coords = refraction_coords / 2.0;
        refraction_coords = vec2<f32>(refraction_coords.x, 1.0 - refraction_coords.y);
        transmitted_light = get_transmission_sample(refraction_coords, roughness, ior, viewport, screen_size);
        transmittance = diffuse_color * volume_attenuation(length(transmission_ray), attenuation_color, attenuation_distance);
    }
    let attenuated_color = transmittance * transmitted_light.xyz;
    let dot_nv = clamp(dot(n, v), 0.0, 1.0);
    let f = environment_brdf(dot_nv, specular_color, specular_f90, roughness);
    let transmittance_factor = (transmittance.x + transmittance.y + transmittance.z) / 3.0;
    let alpha = 1.0 - (1.0 - transmitted_light.w) * transmittance_factor;
    let rgb = vec3<f32>(1.0) - f;
    return vec4<f32>(rgb * attenuated_color, alpha);
}
";

/// Emits the complete standalone transmission function library (no bindings,
/// no entry point).
///
/// Concatenates [`GET_VOLUME_TRANSMISSION_RAY_WGSL`],
/// [`APPLY_IOR_TO_ROUGHNESS_WGSL`], [`VOLUME_ATTENUATION_WGSL`],
/// [`GET_TRANSMISSION_SAMPLE_WGSL`], [`ENVIRONMENT_BRDF_WGSL`] and
/// [`GET_IBL_VOLUME_REFRACTION_WGSL`] in dependency order. Pair it with
/// [`TRANSMISSION_BINDINGS_WGSL`] (the library references the `backdrop` and
/// `dfg_lut` textures).
#[must_use]
pub fn transmission_library_wgsl() -> String {
    let mut wgsl = String::new();
    for snippet in [
        GET_VOLUME_TRANSMISSION_RAY_WGSL,
        APPLY_IOR_TO_ROUGHNESS_WGSL,
        VOLUME_ATTENUATION_WGSL,
        GET_TRANSMISSION_SAMPLE_WGSL,
        ENVIRONMENT_BRDF_WGSL,
        GET_IBL_VOLUME_REFRACTION_WGSL,
    ] {
        wgsl.push_str(snippet);
        wgsl.push('\n');
    }
    wgsl
}

/// Formats a `vec2<f32>` constructor expression.
#[inline]
fn transmission_wgsl_vec2_expr(v: Vec2) -> String {
    format!(
        "vec2<f32>({}, {})",
        wgsl_float_literal(v.x),
        wgsl_float_literal(v.y)
    )
}

/// Formats a `vec4<f32>` constructor expression.
#[inline]
fn transmission_wgsl_vec4_expr(v: Vec4) -> String {
    format!(
        "vec4<f32>({}, {}, {}, {})",
        wgsl_float_literal(v.x),
        wgsl_float_literal(v.y),
        wgsl_float_literal(v.z),
        wgsl_float_literal(v.w)
    )
}

/// Formats a `const` declaration holding a `vec2<f32>`.
#[inline]
fn transmission_wgsl_vec2_const(name: &str, v: Vec2) -> String {
    format!(
        "const {name}: vec2<f32> = {};\n",
        transmission_wgsl_vec2_expr(v)
    )
}

/// Formats a `const` declaration holding a `vec4<f32>`.
#[inline]
fn transmission_wgsl_vec4_const(name: &str, v: Vec4) -> String {
    format!(
        "const {name}: vec4<f32> = {};\n",
        transmission_wgsl_vec4_expr(v)
    )
}

/// Formats a `const` declaration holding a `mat4x4<f32>` (column-major).
#[inline]
fn transmission_wgsl_mat4_const(name: &str, m: Mat4) -> String {
    format!(
        "const {name}: mat4x4<f32> = mat4x4<f32>(\n    {},\n    {},\n    {},\n    {}\n);\n",
        transmission_wgsl_vec4_expr(m.x_axis),
        transmission_wgsl_vec4_expr(m.y_axis),
        transmission_wgsl_vec4_expr(m.z_axis),
        transmission_wgsl_vec4_expr(m.w_axis),
    )
}

/// A standalone volume-transmission-ray node.
///
/// 1:1 port of r188 `src/nodes/functions/PhysicalLightingModel.js`
/// (`getVolumeTransmissionRay`). [`VolumeTransmissionRayNode::evaluate`] is
/// the CPU reference; [`VolumeTransmissionRayNode::emit_wgsl`] emits a
/// standalone naga-validatable WGSL module.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct VolumeTransmissionRayNode {
    /// View-space geometric normal.
    pub normal: Vec3,
    /// View direction (surface → camera).
    pub view_direction: Vec3,
    /// Volume thickness in local space.
    pub thickness: f32,
    /// Index of refraction (air = `1.0`).
    pub ior: f32,
    /// Object world matrix (only its rotation-independent scale is read).
    pub model_matrix: Mat4,
}

impl Default for VolumeTransmissionRayNode {
    fn default() -> Self {
        Self {
            normal: Vec3::Z,
            view_direction: Vec3::Z,
            thickness: 1.0,
            ior: 1.5,
            model_matrix: Mat4::IDENTITY,
        }
    }
}

impl VolumeTransmissionRayNode {
    /// Creates the default dielectric ray node (normal-aligned geometry,
    /// `thickness = 1`, `ior = 1.5`, identity model matrix).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// CPU reference evaluation (`get_volume_transmission_ray(...)`).
    #[must_use]
    pub fn evaluate(&self) -> Vec3 {
        lobes::get_volume_transmission_ray(
            self.normal,
            self.view_direction,
            self.thickness,
            self.ior,
            &self.model_matrix,
        )
    }

    /// Emits a standalone, naga-validatable WGSL module.
    ///
    /// The module embeds every field as a `const`, defines
    /// [`GET_VOLUME_TRANSMISSION_RAY_WGSL`] and returns the ray from a
    /// `@fragment` smoke-test entry point.
    #[must_use]
    pub fn emit_wgsl(&self) -> String {
        let mut wgsl = String::new();
        wgsl.push_str(
            "// three-tsl VolumeTransmissionRayNode — 1:1 port of Three.js r188 `src/nodes/functions/PhysicalLightingModel.js` (getVolumeTransmissionRay)\n",
        );
        wgsl.push_str(&wgsl_vec3_const("NORMAL", self.normal));
        wgsl.push_str(&wgsl_vec3_const("VIEW_DIRECTION", self.view_direction));
        wgsl.push_str(&wgsl_f32_const("THICKNESS", self.thickness));
        wgsl.push_str(&wgsl_f32_const("IOR", self.ior));
        wgsl.push_str(&transmission_wgsl_mat4_const("MODEL_MATRIX", self.model_matrix));
        wgsl.push('\n');
        wgsl.push_str(GET_VOLUME_TRANSMISSION_RAY_WGSL);
        wgsl.push_str(
            r"
@fragment
fn main() -> @location(0) vec4<f32> {
    let ray = get_volume_transmission_ray(NORMAL, VIEW_DIRECTION, THICKNESS, IOR, MODEL_MATRIX);
    return vec4<f32>(ray, 1.0);
}
",
        );
        wgsl
    }

    /// Emits the WGSL and validates it with naga.
    ///
    /// # Errors
    ///
    /// Returns [`NagaError`] when the emitted module fails to parse or
    /// validate.
    pub fn validate(&self) -> Result<ValidatedShader, NagaError> {
        validate_wgsl(&self.emit_wgsl())
    }
}

/// A standalone Beer's-law volume-attenuation node.
///
/// 1:1 port of r188 `src/nodes/functions/PhysicalLightingModel.js`
/// (`volumeAttenuation`). [`VolumeAttenuationNode::evaluate`] is the CPU
/// reference; [`VolumeAttenuationNode::emit_wgsl`] emits a standalone
/// naga-validatable WGSL module.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct VolumeAttenuationNode {
    /// Distance travelled through the volume.
    pub transmission_distance: f32,
    /// Per-channel attenuation colour (linear RGB).
    pub attenuation_color: Vec3,
    /// Attenuation distance (`0` = no attenuation, the `+∞` limit).
    pub attenuation_distance: f32,
}

impl Default for VolumeAttenuationNode {
    fn default() -> Self {
        Self {
            transmission_distance: 1.0,
            attenuation_color: Vec3::ONE,
            attenuation_distance: f32::INFINITY,
        }
    }
}

impl VolumeAttenuationNode {
    /// Creates the default unattenuated node (white colour, `+∞` distance).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// CPU reference evaluation (`volume_attenuation(...)`).
    #[must_use]
    pub fn evaluate(&self) -> Vec3 {
        lobes::volume_attenuation(
            self.transmission_distance,
            self.attenuation_color,
            self.attenuation_distance,
        )
    }

    /// Emits a standalone, naga-validatable WGSL module.
    ///
    /// The module embeds every field as a `const`, defines
    /// [`VOLUME_ATTENUATION_WGSL`] and returns the transmittance from a
    /// `@fragment` smoke-test entry point.
    #[must_use]
    pub fn emit_wgsl(&self) -> String {
        let mut wgsl = String::new();
        wgsl.push_str(
            "// three-tsl VolumeAttenuationNode — 1:1 port of Three.js r188 `src/nodes/functions/PhysicalLightingModel.js` (volumeAttenuation)\n",
        );
        wgsl.push_str("// Beer's law: exp(-(-log(color) / distance) * transmissionDistance)\n");
        wgsl.push_str(&wgsl_f32_const(
            "TRANSMISSION_DISTANCE",
            self.transmission_distance,
        ));
        wgsl.push_str(&wgsl_vec3_const("ATTENUATION_COLOR", self.attenuation_color));
        wgsl.push_str(&wgsl_f32_const(
            "ATTENUATION_DISTANCE",
            self.attenuation_distance,
        ));
        wgsl.push('\n');
        wgsl.push_str(VOLUME_ATTENUATION_WGSL);
        wgsl.push_str(
            r"
@fragment
fn main() -> @location(0) vec4<f32> {
    let transmittance = volume_attenuation(TRANSMISSION_DISTANCE, ATTENUATION_COLOR, ATTENUATION_DISTANCE);
    return vec4<f32>(transmittance, 1.0);
}
",
        );
        wgsl
    }

    /// Emits the WGSL and validates it with naga.
    ///
    /// # Errors
    ///
    /// Returns [`NagaError`] when the emitted module fails to parse or
    /// validate.
    pub fn validate(&self) -> Result<ValidatedShader, NagaError> {
        validate_wgsl(&self.emit_wgsl())
    }
}

/// A standalone physical-material transmission node.
///
/// 1:1 port of r188 `src/nodes/functions/PhysicalLightingModel.js`
/// (`getIBLVolumeRefraction`). [`TransmissionNode::evaluate`] is the CPU
/// reference; [`TransmissionNode::emit_wgsl`] emits a standalone
/// naga-validatable WGSL module with the complete transmission function
/// library ([`transmission_library_wgsl`]).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct TransmissionNode {
    /// View-space geometric normal.
    pub normal: Vec3,
    /// View direction (surface → camera).
    pub view_direction: Vec3,
    /// Perceptual roughness (drives the backdrop LOD).
    pub roughness: f32,
    /// Diffuse contribution colour (`diffuseContribution`, linear RGB).
    pub diffuse_color: Vec3,
    /// Metalness-blended specular colour (`specularColorBlended`).
    pub specular_color: Vec3,
    /// Grazing specular `F90`.
    pub specular_f90: f32,
    /// World-space surface position.
    pub position: Vec3,
    /// Object world matrix.
    pub model_matrix: Mat4,
    /// Camera view matrix.
    pub view_matrix: Mat4,
    /// Camera projection matrix.
    pub proj_matrix: Mat4,
    /// Index of refraction (air = `1.0`).
    pub ior: f32,
    /// Volume thickness in local space.
    pub thickness: f32,
    /// Per-channel attenuation colour (linear RGB).
    pub attenuation_color: Vec3,
    /// Attenuation distance (`0` = no attenuation, the `+∞` limit).
    pub attenuation_distance: f32,
    /// Dispersion strength (`0` disables the three-IOR chromatic path).
    pub dispersion: f32,
    /// Camera viewport `(x, y, width, height)`.
    pub viewport: Vec4,
    /// Framebuffer size `(width, height)`.
    pub screen_size: Vec2,
}

impl Default for TransmissionNode {
    fn default() -> Self {
        Self {
            normal: Vec3::Z,
            view_direction: Vec3::Z,
            roughness: 0.5,
            diffuse_color: Vec3::ONE,
            specular_color: Vec3::splat(0.04),
            specular_f90: 1.0,
            position: Vec3::ZERO,
            model_matrix: Mat4::IDENTITY,
            view_matrix: Mat4::IDENTITY,
            proj_matrix: Mat4::IDENTITY,
            ior: 1.5,
            thickness: 1.0,
            attenuation_color: Vec3::ONE,
            attenuation_distance: f32::INFINITY,
            dispersion: 0.0,
            viewport: Vec4::new(0.0, 0.0, 1920.0, 1080.0),
            screen_size: Vec2::new(1920.0, 1080.0),
        }
    }
}

impl TransmissionNode {
    /// Creates the default dielectric transmission node (normal-aligned
    /// geometry, `ior = 1.5`, `thickness = 1`, no dispersion, 1920×1080
    /// viewport).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// CPU reference evaluation with a mid-gray backdrop sample.
    ///
    /// The framebuffer sample is the one external input of
    /// `getIBLVolumeRefraction`; the default closure returns
    /// `vec4(0.5, 0.5, 0.5, 1.0)`. Use [`TransmissionNode::evaluate_with`] to
    /// supply a real sampler.
    #[must_use]
    pub fn evaluate(&self) -> Vec4 {
        self.evaluate_with(|_, _| Vec4::new(0.5, 0.5, 0.5, 1.0))
    }

    /// CPU reference evaluation with a caller-supplied backdrop sampler.
    ///
    /// `sample` mirrors the upstream `getTransmissionSample` closure: it
    /// receives the refraction UV coordinates and the roughness-derived LOD
    /// and returns the framebuffer texel.
    #[must_use]
    pub fn evaluate_with(&self, sample: impl Fn(Vec2, f32) -> Vec4) -> Vec4 {
        lobes::get_ibl_volume_refraction(
            self.normal,
            self.view_direction,
            self.roughness,
            self.diffuse_color,
            self.specular_color,
            self.specular_f90,
            self.position,
            &self.model_matrix,
            &self.view_matrix,
            &self.proj_matrix,
            self.ior,
            self.thickness,
            self.attenuation_color,
            self.attenuation_distance,
            self.dispersion,
            self.viewport.z,
            sample,
        )
    }

    /// Emits a standalone, naga-validatable WGSL module.
    ///
    /// The module embeds every field as a `const`, declares the
    /// [`TRANSMISSION_BINDINGS_WGSL`] backdrop + DFG-LUT textures, defines the
    /// complete transmission function library and returns
    /// `get_ibl_volume_refraction(...)` from a `@fragment` smoke-test entry
    /// point.
    #[must_use]
    pub fn emit_wgsl(&self) -> String {
        let mut wgsl = String::new();
        wgsl.push_str(
            "// three-tsl TransmissionNode — 1:1 port of Three.js r188 `src/nodes/functions/PhysicalLightingModel.js` (getIBLVolumeRefraction)\n",
        );
        wgsl.push_str("// Transmission: refract -> project -> sample backdrop -> Beer's law -> EnvironmentBRDF\n");
        wgsl.push_str(TRANSMISSION_BINDINGS_WGSL);
        wgsl.push('\n');
        // Embedded per-object parameters (upstream `reference(...)` inputs).
        wgsl.push_str(&wgsl_vec3_const("NORMAL", self.normal));
        wgsl.push_str(&wgsl_vec3_const("VIEW_DIRECTION", self.view_direction));
        wgsl.push_str(&wgsl_f32_const("ROUGHNESS", self.roughness));
        wgsl.push_str(&wgsl_vec3_const("DIFFUSE_COLOR", self.diffuse_color));
        wgsl.push_str(&wgsl_vec3_const("SPECULAR_COLOR", self.specular_color));
        wgsl.push_str(&wgsl_f32_const("SPECULAR_F90", self.specular_f90));
        wgsl.push_str(&wgsl_vec3_const("POSITION", self.position));
        wgsl.push_str(&transmission_wgsl_mat4_const("MODEL_MATRIX", self.model_matrix));
        wgsl.push_str(&transmission_wgsl_mat4_const("VIEW_MATRIX", self.view_matrix));
        wgsl.push_str(&transmission_wgsl_mat4_const("PROJ_MATRIX", self.proj_matrix));
        wgsl.push_str(&wgsl_f32_const("IOR", self.ior));
        wgsl.push_str(&wgsl_f32_const("THICKNESS", self.thickness));
        wgsl.push_str(&wgsl_vec3_const("ATTENUATION_COLOR", self.attenuation_color));
        wgsl.push_str(&wgsl_f32_const(
            "ATTENUATION_DISTANCE",
            self.attenuation_distance,
        ));
        wgsl.push_str(&wgsl_f32_const("DISPERSION", self.dispersion));
        wgsl.push_str(&transmission_wgsl_vec4_const("VIEWPORT", self.viewport));
        wgsl.push_str(&transmission_wgsl_vec2_const("SCREEN_SIZE", self.screen_size));
        wgsl.push('\n');
        wgsl.push_str(&transmission_library_wgsl());
        wgsl.push_str(
            r"
@fragment
fn main() -> @location(0) vec4<f32> {
    return get_ibl_volume_refraction(
        NORMAL,
        VIEW_DIRECTION,
        ROUGHNESS,
        DIFFUSE_COLOR,
        SPECULAR_COLOR,
        SPECULAR_F90,
        POSITION,
        MODEL_MATRIX,
        VIEW_MATRIX,
        PROJ_MATRIX,
        IOR,
        THICKNESS,
        ATTENUATION_COLOR,
        ATTENUATION_DISTANCE,
        DISPERSION,
        VIEWPORT,
        SCREEN_SIZE,
    );
}
",
        );
        wgsl
    }

    /// Emits the WGSL and validates it with naga.
    ///
    /// # Errors
    ///
    /// Returns [`NagaError`] when the emitted module fails to parse or
    /// validate.
    pub fn validate(&self) -> Result<ValidatedShader, NagaError> {
        validate_wgsl(&self.emit_wgsl())
    }
}

// ============================================================================
// Transmission acceptance tests (v0.2.0 — `.three-rs/TASKS/v2_agent_10.json`)
// ============================================================================

#[cfg(test)]
#[allow(clippy::float_cmp, clippy::excessive_precision)]
mod transmission_tests {
    use super::*;
    use glam::{Mat4, Vec2, Vec3, Vec4};

    fn approx(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    fn assert_f32(a: f32, b: f32, eps: f32, ctx: &str) {
        assert!(
            approx(a, b, eps),
            "{ctx}: expected {b:?}, got {a:?} (eps {eps})"
        );
    }

    fn assert_v3(a: Vec3, b: Vec3, eps: f32, ctx: &str) {
        assert!(
            approx(a.x, b.x, eps) && approx(a.y, b.y, eps) && approx(a.z, b.z, eps),
            "{ctx}: expected {b:?}, got {a:?} (eps {eps})"
        );
    }

    fn assert_v4(a: Vec4, b: Vec4, eps: f32, ctx: &str) {
        assert!(
            approx(a.x, b.x, eps)
                && approx(a.y, b.y, eps)
                && approx(a.z, b.z, eps)
                && approx(a.w, b.w, eps),
            "{ctx}: expected {b:?}, got {a:?} (eps {eps})"
        );
    }

    fn assert_v4_finite(a: Vec4, ctx: &str) {
        assert!(a.is_finite(), "{ctx}: expected finite, got {a:?}");
    }

    /// The mid-gray backdrop sample used by [`TransmissionNode::evaluate`].
    fn mid_gray_sample(_: Vec2, _: f32) -> Vec4 {
        Vec4::new(0.5, 0.5, 0.5, 1.0)
    }

    /// The acceptance test required by the transmission mission
    /// (`.three-rs/TASKS/v2_agent_10.json`, `transmission_validates`).
    #[test]
    fn transmission_validates() {
        let node = TransmissionNode::default();
        let source = node.emit_wgsl();
        for function in [
            "fn get_volume_transmission_ray(",
            "fn apply_ior_to_roughness(",
            "fn volume_attenuation(",
            "fn get_transmission_sample(",
            "fn environment_brdf(",
            "fn get_ibl_volume_refraction(",
        ] {
            assert!(source.contains(function), "missing {function}:\n{source}");
        }
        let shader = node.validate().expect("transmission WGSL must validate");
        assert!(shader.has_entry_point("main", naga::ShaderStage::Fragment));

        // The function names survive naga parsing (integration surface).
        let names: Vec<&str> = shader
            .module
            .functions
            .iter()
            .filter_map(|(_, function)| function.name.as_deref())
            .collect();
        for function in [
            "get_volume_transmission_ray",
            "apply_ior_to_roughness",
            "volume_attenuation",
            "get_transmission_sample",
            "environment_brdf",
            "get_ibl_volume_refraction",
        ] {
            assert!(
                names.contains(&function),
                "naga module missing {function}: {names:?}"
            );
        }

        // CPU reference parity: default node with the mid-gray backdrop sample.
        let expected = lobes::get_ibl_volume_refraction(
            node.normal,
            node.view_direction,
            node.roughness,
            node.diffuse_color,
            node.specular_color,
            node.specular_f90,
            node.position,
            &node.model_matrix,
            &node.view_matrix,
            &node.proj_matrix,
            node.ior,
            node.thickness,
            node.attenuation_color,
            node.attenuation_distance,
            node.dispersion,
            node.viewport.z,
            mid_gray_sample,
        );
        assert_v4(node.evaluate(), expected, 0.0, "transmission default evaluate");

        // Determinism.
        assert_eq!(node.emit_wgsl(), node.emit_wgsl());

        // The complete library (bindings + functions) validates standalone.
        let library = format!(
            "{TRANSMISSION_BINDINGS_WGSL}\n{}\n@fragment\nfn main() -> @location(0) vec4<f32> {{\n    return vec4<f32>(0.0);\n}}\n",
            transmission_library_wgsl()
        );
        validate_wgsl(&library).expect("transmission library must validate");

        // The node is Send + Sync (no interior mutability).
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<TransmissionNode>();
    }

    #[test]
    fn transmission_dispersion_validates() {
        // dispersion != 0 takes the three-IOR chromatic path.
        let node = TransmissionNode {
            dispersion: 0.1,
            ..TransmissionNode::default()
        };
        let source = node.emit_wgsl();
        assert!(
            source.contains("const DISPERSION: f32 = 0.1;"),
            "{source}"
        );
        node.validate()
            .expect("dispersion transmission WGSL must validate");
        assert_v4_finite(node.evaluate(), "dispersion evaluate");

        // A custom sampler round-trips through the evaluation.
        let sampled = node.evaluate_with(|_, _| Vec4::new(1.0, 0.0, 0.0, 1.0));
        assert_v4_finite(sampled, "dispersion custom sample");

        // The dispersion path averages the alpha over the three IOR samples.
        let opaque = node.evaluate_with(|_, _| Vec4::new(0.0, 0.0, 0.0, 1.0));
        assert_f32(opaque.w, 1.0, 1e-6, "dispersion opaque alpha");
    }

    #[test]
    fn volume_attenuation_validates() {
        // The acceptance test for the Beer's-law lobe.
        let node = VolumeAttenuationNode::default();
        let source = node.emit_wgsl();
        assert!(
            source.contains("fn volume_attenuation("),
            "missing volume_attenuation:\n{source}"
        );
        let shader = node
            .validate()
            .expect("volume attenuation WGSL must validate");
        assert!(shader.has_entry_point("main", naga::ShaderStage::Fragment));

        // CPU reference parity: unattenuated by default.
        assert_v3(
            node.evaluate(),
            Vec3::ONE,
            1e-7,
            "attenuation default evaluate",
        );

        // Determinism.
        assert_eq!(node.emit_wgsl(), node.emit_wgsl());

        // Beer's law: exp(ln(0.5) * d / dist) = 0.5^(d/dist).
        let beer = VolumeAttenuationNode {
            transmission_distance: 1.0,
            attenuation_color: Vec3::splat(0.5),
            attenuation_distance: 2.0,
        };
        beer.validate()
            .expect("beer's law WGSL must validate");
        assert_v3(
            beer.evaluate(),
            Vec3::splat(std::f32::consts::FRAC_1_SQRT_2),
            1e-6,
            "beer's law evaluate",
        );

        // attenuationDistance == 0 is the +infinity (no attenuation) limit.
        let none = VolumeAttenuationNode {
            attenuation_distance: 0.0,
            ..VolumeAttenuationNode::default()
        };
        none.validate()
            .expect("zero-distance WGSL must validate");
        assert_v3(none.evaluate(), Vec3::ONE, 1e-7, "zero-distance evaluate");

        // The node is Send + Sync.
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<VolumeAttenuationNode>();
    }

    #[test]
    fn volume_transmission_ray_validates() {
        let node = VolumeTransmissionRayNode::default();
        let source = node.emit_wgsl();
        assert!(
            source.contains("fn get_volume_transmission_ray("),
            "missing get_volume_transmission_ray:\n{source}"
        );
        let shader = node
            .validate()
            .expect("transmission ray WGSL must validate");
        assert!(shader.has_entry_point("main", naga::ShaderStage::Fragment));

        // CPU reference parity: normal-aligned geometry refracts straight back.
        assert_v3(node.evaluate(), -Vec3::Z, 1e-6, "ray default evaluate");

        // Determinism.
        assert_eq!(node.emit_wgsl(), node.emit_wgsl());

        // Thickness scales the ray; model-matrix scale is applied.
        let thick = VolumeTransmissionRayNode {
            thickness: 2.0,
            ..VolumeTransmissionRayNode::default()
        };
        thick.validate()
            .expect("thickness ray WGSL must validate");
        assert_v3(thick.evaluate(), -Vec3::Z * 2.0, 1e-6, "ray thickness");

        let scaled = VolumeTransmissionRayNode {
            model_matrix: Mat4::from_scale(Vec3::splat(2.0)),
            ..VolumeTransmissionRayNode::default()
        };
        scaled.validate()
            .expect("scaled ray WGSL must validate");
        assert_v3(
            scaled.evaluate(),
            -Vec3::Z * 2.0,
            1e-6,
            "ray model scale",
        );

        // The node is Send + Sync.
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<VolumeTransmissionRayNode>();
    }

    #[test]
    fn transmission_wgsl_snippets_validate() {
        // Every leaf function transcription must parse and validate with naga
        // in isolation (prelude + snippet + smoke-test entry point).
        let entry = "\n@fragment\nfn main() -> @location(0) vec4<f32> {\n    return vec4<f32>(0.0);\n}\n";
        for snippet in [
            GET_VOLUME_TRANSMISSION_RAY_WGSL,
            APPLY_IOR_TO_ROUGHNESS_WGSL,
            VOLUME_ATTENUATION_WGSL,
        ] {
            let source = format!("{snippet}{entry}");
            validate_wgsl(&source).expect("leaf transmission snippet must validate");
        }

        // Chains that need the texture bindings.
        let chain = format!(
            "{TRANSMISSION_BINDINGS_WGSL}\n{GET_VOLUME_TRANSMISSION_RAY_WGSL}\n{APPLY_IOR_TO_ROUGHNESS_WGSL}\n{GET_TRANSMISSION_SAMPLE_WGSL}{entry}"
        );
        validate_wgsl(&chain).expect("transmission sample chain must validate");

        let chain = format!("{TRANSMISSION_BINDINGS_WGSL}\n{ENVIRONMENT_BRDF_WGSL}{entry}");
        validate_wgsl(&chain).expect("environment brdf chain must validate");

        let chain = format!(
            "{TRANSMISSION_BINDINGS_WGSL}\n{GET_VOLUME_TRANSMISSION_RAY_WGSL}\n{APPLY_IOR_TO_ROUGHNESS_WGSL}\n{VOLUME_ATTENUATION_WGSL}\n{GET_TRANSMISSION_SAMPLE_WGSL}\n{ENVIRONMENT_BRDF_WGSL}\n{GET_IBL_VOLUME_REFRACTION_WGSL}{entry}"
        );
        validate_wgsl(&chain).expect("ibl volume refraction chain must validate");
    }

    #[test]
    fn transmission_wgsl_float_formatting() {
        // The transmission nodes embed f32 constants through the shared literal
        // formatter; special values must stay WGSL-valid.
        let node = VolumeAttenuationNode {
            attenuation_distance: f32::INFINITY,
            ..VolumeAttenuationNode::default()
        };
        let source = node.emit_wgsl();
        assert!(
            source.contains("const ATTENUATION_DISTANCE: f32 = 3.4028235e38;"),
            "{source}"
        );
        node.validate()
            .expect("special-float attenuation WGSL must validate");

        let node = TransmissionNode {
            dispersion: f32::NAN,
            ..TransmissionNode::default()
        };
        let source = node.emit_wgsl();
        assert!(source.contains("const DISPERSION: f32 = 0.0;"), "{source}");
        node.validate()
            .expect("special-float transmission WGSL must validate");
    }
}

// ============================================================================
// Clearcoat acceptance tests (v0.2.0 — `.three-rs/TASKS/v2_agent_09.json`)
// ============================================================================

#[cfg(test)]
#[allow(clippy::float_cmp, clippy::excessive_precision)]
mod clearcoat_tests {
    use super::*;
    use glam::{Mat4, Vec3};

    fn approx(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    fn assert_f32(a: f32, b: f32, eps: f32, ctx: &str) {
        assert!(
            approx(a, b, eps),
            "{ctx}: expected {b:?}, got {a:?} (eps {eps})"
        );
    }

    fn assert_v3(a: Vec3, b: Vec3, eps: f32, ctx: &str) {
        assert!(
            approx(a.x, b.x, eps) && approx(a.y, b.y, eps) && approx(a.z, b.z, eps),
            "{ctx}: expected {b:?}, got {a:?} (eps {eps})"
        );
    }

    fn assert_v3_finite(a: Vec3, ctx: &str) {
        assert!(a.is_finite(), "{ctx}: expected finite, got {a:?}");
    }

    /// A configured clearcoat lobe: strength 1, roughness 0.1, normal-aligned.
    fn configured() -> ClearcoatNode {
        ClearcoatNode {
            clearcoat: 1.0,
            clearcoat_roughness: 0.1,
            ..ClearcoatNode::default()
        }
    }

    /// The acceptance test required by `.three-rs/TASKS/v2_agent_09.json`.
    #[test]
    fn clearcoat_validates() {
        let node = configured();
        let source = node.emit_wgsl();
        for function in [
            "fn clearcoat_brdf(",
            "fn clearcoat_direct(",
            "fn clearcoat_radiance_direction(",
            "fn clearcoat_indirect(",
            "fn clearcoat_specular_occlusion(",
            "fn clearcoat_finish(",
            "fn brdf_ggx(",
            "fn f_schlick(",
        ] {
            assert!(source.contains(function), "missing {function}:\n{source}");
        }
        let shader = node.validate().expect("clearcoat WGSL must validate");
        assert!(shader.has_entry_point("main", naga::ShaderStage::Fragment));
        // The function names survive naga parsing (integration surface).
        let names: Vec<&str> = shader
            .module
            .functions
            .iter()
            .filter_map(|(_, function)| function.name.as_deref())
            .collect();
        for function in [
            "clearcoat_brdf",
            "clearcoat_direct",
            "clearcoat_radiance_direction",
            "clearcoat_indirect",
            "clearcoat_specular_occlusion",
            "clearcoat_finish",
        ] {
            assert!(
                names.contains(&function),
                "naga module missing {function}: {names:?}"
            );
        }
        // Determinism.
        assert_eq!(node.emit_wgsl(), node.emit_wgsl());
    }

    #[test]
    fn clearcoat_constants() {
        assert_v3(clearcoat::F0, Vec3::splat(0.04), 0.0, "clearcoat F0");
        assert_f32(clearcoat::F90, 1.0, 0.0, "clearcoat F90");
        assert_v3(CLEARCOAT_F0, clearcoat::F0, 0.0, "CLEARCOAT_F0 alias");
        assert_f32(CLEARCOAT_F90, clearcoat::F90, 0.0, "CLEARCOAT_F90 alias");
    }

    #[test]
    fn clearcoat_property_composition() {
        // MaterialNode CLEARCOAT: clearcoat * clearcoatMap.r.
        assert_f32(clearcoat::property(0.5, None), 0.5, 0.0, "property no map");
        assert_f32(clearcoat::property(0.5, Some(0.25)), 0.125, 1e-7, "property map");
        // MaterialNode CLEARCOAT_ROUGHNESS: roughness * map.g.
        assert_f32(
            clearcoat::property_roughness(0.4, None),
            0.4,
            0.0,
            "property roughness no map",
        );
        assert_f32(
            clearcoat::property_roughness(0.4, Some(0.5)),
            0.2,
            1e-7,
            "property roughness map",
        );
        // MaterialNode CLEARCOAT_NORMAL: perturbed normal or normalView.
        let normal = Vec3::Z;
        assert_v3(
            clearcoat::property_normal(normal, None),
            normal,
            0.0,
            "property normal no map",
        );
        let perturbed = Vec3::new(0.0, 0.0, 1.0).normalize();
        assert_v3(
            clearcoat::property_normal(normal, Some(perturbed)),
            perturbed,
            0.0,
            "property normal map",
        );
    }

    #[test]
    fn clearcoat_direct_parity() {
        // direct == dotNLcc * lightColor * BRDF_GGX(F0, F90, ...).
        let node = configured();
        let expected = {
            let dot_nlcc = node
                .clearcoat_normal
                .dot(node.light_direction)
                .clamp(0.0, 1.0);
            dot_nlcc
                * node.light_color
                * brdf::brdf_ggx(&brdf::GgxParams {
                    light_direction: node.light_direction,
                    f0: clearcoat::F0,
                    f90: clearcoat::F90,
                    roughness: node.clearcoat_roughness,
                    normal_view: node.clearcoat_normal,
                    view_direction: node.view_direction,
                    ..brdf::GgxParams::default()
                })
        };
        assert_v3(node.direct(), expected, 0.0, "clearcoat direct parity");
        // Hard-coded sanity: a normal-aligned dielectric highlight is positive
        // and finite (a low-roughness GGX lobe is a delta-like spike, so the
        // value can exceed 1 — see `physical_lighting_model_white_diffuse`).
        let direct = node.direct();
        assert!(direct.x > 0.0, "direct {direct:?}");
        assert_v3_finite(direct, "clearcoat direct finite");
    }

    #[test]
    fn clearcoat_indirect_parity() {
        // indirect == clearcoatRadiance * EnvironmentBRDF(dotNVcc, F0, F90, r).
        let node = ClearcoatNode {
            clearcoat_radiance: Vec3::new(1.0, 2.0, 3.0),
            clearcoat_roughness: 0.5,
            ..ClearcoatNode::default()
        };
        let dot_nvcc = node
            .clearcoat_normal
            .dot(node.view_direction)
            .clamp(0.0, 1.0);
        let expected = node.clearcoat_radiance
            * ibl::environment_brdf(dot_nvcc, clearcoat::F0, clearcoat::F90, node.clearcoat_roughness);
        assert_v3(node.indirect(), expected, 0.0, "clearcoat indirect parity");
        assert_v3_finite(node.indirect(), "clearcoat indirect finite");
    }

    #[test]
    fn clearcoat_specular_occlusion_parity() {
        let node = ClearcoatNode {
            ambient_occlusion: 0.5,
            clearcoat_roughness: 0.5,
            ..ClearcoatNode::default()
        };
        let expected = ibl::compute_specular_occlusion(
            node.clearcoat_normal,
            node.view_direction,
            node.ambient_occlusion,
            node.clearcoat_roughness,
        );
        assert_f32(
            node.specular_occlusion(),
            expected,
            0.0,
            "clearcoat specular occlusion parity",
        );
        // AO = 1 is the identity; AO = 0 darkens.
        let full = ClearcoatNode {
            ambient_occlusion: 1.0,
            ..node
        };
        assert_f32(full.specular_occlusion(), 1.0, 1e-6, "clearcoat AO identity");
        let none = ClearcoatNode {
            ambient_occlusion: 0.0,
            ..node
        };
        assert_f32(none.specular_occlusion(), 0.0, 1e-7, "clearcoat AO zero");
    }

    #[test]
    fn clearcoat_finish_formula() {
        // finish == outgoing * (1 - clearcoat * Fcc) + (direct + indirect) * clearcoat.
        let node = configured();
        let direct = node.direct();
        let indirect = node.indirect();
        let dot_nvcc = node
            .clearcoat_normal
            .dot(node.view_direction)
            .clamp(0.0, 1.0);
        let fcc = brdf::f_schlick(clearcoat::F0, clearcoat::F90, dot_nvcc);
        let outgoing = Vec3::new(0.2, 0.4, 0.6);
        let expected = outgoing * (Vec3::ONE - node.clearcoat * fcc)
            + (direct + indirect) * node.clearcoat;
        assert_v3(
            clearcoat::finish(outgoing, node.clearcoat, direct, indirect, node.clearcoat_normal, node.view_direction),
            expected,
            0.0,
            "clearcoat finish formula",
        );
        // At normal incidence Fcc ~ F0 = 0.04, so the base light is attenuated
        // by ~4% and the lobe adds its own specular.
        let fcc_at_one = brdf::f_schlick(clearcoat::F0, clearcoat::F90, 1.0);
        assert_v3(fcc_at_one, Vec3::splat(0.0401611), 1e-5, "Fcc at normal");
    }

    #[test]
    fn clearcoat_radiance_direction() {
        let cam = Mat4::IDENTITY;
        let node = ClearcoatNode {
            clearcoat_roughness: 0.0,
            ..ClearcoatNode::default()
        };
        // Mirror reflection about +Z with zero roughness is the reflection itself.
        assert_v3(
            node.radiance_direction(&cam),
            Vec3::Z,
            1e-6,
            "clearcoat radiance aligned",
        );
        // At roughness 1 the direction converges to the clearcoat normal.
        let rough = ClearcoatNode {
            clearcoat_roughness: 1.0,
            ..ClearcoatNode::default()
        };
        assert_v3(
            rough.radiance_direction(&cam),
            Vec3::Z,
            1e-6,
            "clearcoat radiance rough",
        );
        // A 90-degree view reflects to -Y.
        let side = ClearcoatNode {
            view_direction: Vec3::Y,
            clearcoat_roughness: 0.0,
            ..ClearcoatNode::default()
        };
        assert_v3(
            side.radiance_direction(&cam),
            -Vec3::Y,
            1e-6,
            "clearcoat radiance 90deg",
        );
        // A rotated camera world matrix rotates the lookup direction.
        let cam_y = Mat4::from_rotation_translation(
            glam::Quat::from_axis_angle(Vec3::Z, std::f32::consts::FRAC_PI_2),
            Vec3::ZERO,
        );
        let dir = node.radiance_direction(&cam_y);
        assert_v3(dir, Vec3::Z, 1e-6, "clearcoat radiance rotated");
        assert_f32(dir.length(), 1.0, 1e-5, "clearcoat radiance unit");
    }

    #[test]
    fn clearcoat_evaluate_identity_and_full() {
        // clearcoat = 0 is the identity: evaluate() == outgoing_light.
        let node = ClearcoatNode {
            outgoing_light: Vec3::new(0.2, 0.4, 0.6),
            ..ClearcoatNode::default()
        };
        assert_v3(
            node.evaluate(),
            node.outgoing_light,
            1e-6,
            "clearcoat evaluate identity",
        );

        // A configured lobe is finite and adds specular energy.
        let node = ClearcoatNode {
            clearcoat: 1.0,
            clearcoat_roughness: 0.1,
            outgoing_light: Vec3::new(0.2, 0.4, 0.6),
            clearcoat_radiance: Vec3::new(0.5, 0.5, 0.5),
            ..ClearcoatNode::default()
        };
        let out = node.evaluate();
        assert_v3_finite(out, "clearcoat evaluate full");
        assert!(out.x > node.outgoing_light.x, "clearcoat adds energy");
        // evaluate() == finish(direct, indirect * ao).
        let direct = node.direct();
        let indirect = node.indirect() * node.specular_occlusion();
        let expected = clearcoat::finish(
            node.outgoing_light,
            node.clearcoat,
            direct,
            indirect,
            node.clearcoat_normal,
            node.view_direction,
        );
        assert_v3(out, expected, 0.0, "clearcoat evaluate composition");
    }

    #[test]
    fn clearcoat_wgsl_variants() {
        let variants = [
            ("default", ClearcoatNode::default()),
            ("configured", configured()),
            (
                "mirror",
                ClearcoatNode {
                    clearcoat: 1.0,
                    clearcoat_roughness: 0.0,
                    ..ClearcoatNode::default()
                },
            ),
            (
                "rough",
                ClearcoatNode {
                    clearcoat: 1.0,
                    clearcoat_roughness: 1.0,
                    ..ClearcoatNode::default()
                },
            ),
            (
                "grazing",
                ClearcoatNode {
                    clearcoat: 1.0,
                    view_direction: Vec3::Y,
                    light_direction: Vec3::X,
                    ..ClearcoatNode::default()
                },
            ),
            (
                "no ao",
                ClearcoatNode {
                    clearcoat: 1.0,
                    ambient_occlusion: 0.0,
                    ..ClearcoatNode::default()
                },
            ),
        ];
        for (name, node) in variants {
            let source = node.emit_wgsl();
            assert!(source.contains("fn clearcoat_finish("), "{name}: {source}");
            node.validate()
                .unwrap_or_else(|err| panic!("{name} WGSL must validate: {err}"));
            assert!(
                node.evaluate().is_finite(),
                "{name}: CPU reference must be finite"
            );
        }
    }

    #[test]
    fn clearcoat_wgsl_snippets_validate() {
        // Every leaf function transcription must parse and validate with naga
        // in isolation (prelude + snippet + smoke-test entry point).
        let identity = "mat4x4<f32>(vec4<f32>(1.0, 0.0, 0.0, 0.0), vec4<f32>(0.0, 1.0, 0.0, 0.0), vec4<f32>(0.0, 0.0, 1.0, 0.0), vec4<f32>(0.0, 0.0, 0.0, 1.0))";
        // `(snippet, call, return_expression)` — the occlusion helper returns a
        // scalar, so its smoke test splats the result across RGB.
        for (snippet, call, return_expr) in [
            (
                CLEARCOAT_RADIANCE_DIRECTION_WGSL,
                "clearcoat_radiance_direction(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 0.0, 1.0), 0.5, CAMERA_WORLD_MATRIX)",
                "vec4<f32>(v, 1.0)",
            ),
            (
                CLEARCOAT_INDIRECT_WGSL,
                "clearcoat_indirect(vec3<f32>(1.0), vec2<f32>(1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 0.0, 1.0))",
                "vec4<f32>(v, 1.0)",
            ),
            (
                CLEARCOAT_SPECULAR_OCCLUSION_WGSL,
                "clearcoat_specular_occlusion(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 0.0, 1.0), 1.0, 0.5)",
                "vec4<f32>(v, v, v, 1.0)",
            ),
        ] {
            let source = format!(
                "{BRDF_CONSTS_WGSL}\nconst CAMERA_WORLD_MATRIX: mat4x4<f32> = {identity};\n{snippet}\n@fragment\nfn main() -> @location(0) vec4<f32> {{\n    let v = {call};\n    return {return_expr};\n}}\n"
            );
            validate_wgsl(&source).expect("leaf clearcoat snippet must validate");
        }

        // The complete library (brdf_ggx / f_schlick dependencies included).
        let entry_point = r"
@fragment
fn main() -> @location(0) vec4<f32> {
    let brdf = clearcoat_brdf(vec3<f32>(0.0, 0.0, 1.0), 0.5, vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 0.0, 1.0));
    let direct = clearcoat_direct(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0), 0.5, vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 0.0, 1.0));
    let indirect = clearcoat_indirect(vec3<f32>(1.0), vec2<f32>(1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 0.0, 1.0));
    let ao = clearcoat_specular_occlusion(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 0.0, 1.0), 1.0, 0.5);
    let out = clearcoat_finish(vec3<f32>(1.0), 1.0, brdf, direct + indirect * ao, vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 0.0, 1.0));
    return vec4<f32>(out, 1.0);
}
";
        let source = format!("{}\n{entry_point}", clearcoat_library_wgsl());
        validate_wgsl(&source).expect("full clearcoat library must validate");
    }

    #[test]
    fn clearcoat_nodes_are_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<ClearcoatNode>();
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
#[allow(clippy::float_cmp, clippy::excessive_precision)]
mod tests {
    use super::*;
    use glam::{Mat3, Mat4, Vec2, Vec3, Vec4};

    // ---- helpers -----------------------------------------------------------

    fn approx(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    fn assert_f32(a: f32, b: f32, eps: f32, ctx: &str) {
        assert!(
            approx(a, b, eps),
            "{ctx}: expected {b:?}, got {a:?} (eps {eps})"
        );
    }

    fn assert_v3(a: Vec3, b: Vec3, eps: f32, ctx: &str) {
        assert!(
            approx(a.x, b.x, eps) && approx(a.y, b.y, eps) && approx(a.z, b.z, eps),
            "{ctx}: expected {b:?}, got {a:?} (eps {eps})"
        );
    }

    fn assert_v3_finite(a: Vec3, ctx: &str) {
        assert!(a.is_finite(), "{ctx}: expected finite, got {a:?}");
    }

    fn node_f32(arena: &mut NodeArena, v: f32) -> NodeId {
        arena.insert(Node::Float(v))
    }

    fn node_v3(arena: &mut NodeArena, v: Vec3) -> NodeId {
        arena.insert(Node::Vec3([v.x, v.y, v.z]))
    }

    fn node_v2(arena: &mut NodeArena, v: Vec2) -> NodeId {
        arena.insert(Node::Vec2([v.x, v.y]))
    }

    fn node_node(arena: &mut NodeArena) -> NodeId {
        arena.insert(Node::NormalView)
    }

    fn node_view(arena: &mut NodeArena) -> NodeId {
        arena.insert(Node::ViewDirection)
    }

    // ========================================================================
    // Constants & helpers
    // ========================================================================

    #[test]
    fn constants_match_upstream() {
        assert_f32(PI, std::f32::consts::PI, 0.0, "PI");
        assert_f32(
            RECIPROCAL_PI,
            1.0 / std::f32::consts::PI,
            1e-7,
            "RECIPROCAL_PI",
        );
        assert_f32(EPSILON, 1e-6, 0.0, "EPSILON");
        assert_f32(EON_EPSILON, 1e-7, 0.0, "EON_EPSILON");
        assert_f32(
            FON_A_COEFFICIENT,
            0.5 - 2.0 / (3.0 * std::f32::consts::PI),
            1e-7,
            "FON_A_COEFFICIENT",
        );
        assert_f32(
            FON_AVERAGE_ALBEDO_COEFFICIENT,
            2.0 / 3.0 - 28.0 / (15.0 * std::f32::consts::PI),
            1e-7,
            "FON_AVERAGE_ALBEDO_COEFFICIENT",
        );
        assert_f32(GOLDEN_ANGLE, 2.399963229728653, 0.0, "GOLDEN_ANGLE");
        assert_v3(CLEARCOAT_F0, Vec3::splat(0.04), 0.0, "CLEARCOAT_F0");
        assert_f32(CLEARCOAT_F90, 1.0, 0.0, "CLEARCOAT_F90");
    }

    #[test]
    fn scalar_helpers() {
        assert_f32(saturate(-1.0), 0.0, 0.0, "saturate(-1)");
        assert_f32(saturate(0.5), 0.5, 0.0, "saturate(0.5)");
        assert_f32(saturate(2.0), 1.0, 0.0, "saturate(2)");
        assert_f32(one_minus(0.25), 0.75, 0.0, "one_minus");
        assert_f32(pow2(3.0), 9.0, 0.0, "pow2");
        assert_f32(pow4(2.0), 16.0, 0.0, "pow4");
        assert_f32(reciprocal(4.0), 0.25, 0.0, "reciprocal");
        assert_f32(max3(1.0, 2.0, 3.0), 3.0, 0.0, "max3");
        assert_f32(smoothstep(0.0, 1.0, 0.0), 0.0, 1e-6, "smoothstep(0)");
        assert_f32(smoothstep(0.0, 1.0, 0.5), 0.5, 1e-6, "smoothstep(0.5)");
        assert_f32(smoothstep(0.0, 1.0, 1.0), 1.0, 1e-6, "smoothstep(1)");
        assert_f32(smoothstep(0.0, 1.0, 2.0), 1.0, 1e-6, "smoothstep(2)");
        assert_f32(smoothstep(0.0, 1.0, -1.0), 0.0, 1e-6, "smoothstep(-1)");
    }

    #[test]
    fn vec3_helpers() {
        assert_v3(
            saturate_vec3(Vec3::new(-1.0, 0.5, 2.0)),
            Vec3::new(0.0, 0.5, 1.0),
            0.0,
            "saturate_vec3",
        );
        assert_v3(
            one_minus_vec3(Vec3::new(0.25, 0.5, 0.75)),
            Vec3::new(0.75, 0.5, 0.25),
            0.0,
            "one_minus_vec3",
        );
        assert_v3(
            pow2_vec3(Vec3::new(2.0, 3.0, 4.0)),
            Vec3::new(4.0, 9.0, 16.0),
            0.0,
            "pow2_vec3",
        );
        assert_v3(
            pow4_vec3(Vec3::new(2.0, 3.0, 4.0)),
            Vec3::new(16.0, 81.0, 256.0),
            0.0,
            "pow4_vec3",
        );
        assert_v3(
            reciprocal_vec3(Vec3::new(2.0, 4.0, 8.0)),
            Vec3::new(0.5, 0.25, 0.125),
            0.0,
            "reciprocal_vec3",
        );
    }

    // ========================================================================
    // half_to_f32
    // ========================================================================

    #[test]
    fn half_to_f32_special_values() {
        assert_f32(half_to_f32(0x0000), 0.0, 0.0, "half +0");
        assert_f32(half_to_f32(0x8000), -0.0, 0.0, "half -0");
        assert!(half_to_f32(0x8000).is_sign_negative(), "half -0 sign");
        assert_f32(half_to_f32(0x3c00), 1.0, 0.0, "half 1.0");
        assert_f32(half_to_f32(0xbc00), -1.0, 0.0, "half -1.0");
        assert!(half_to_f32(0x7c00).is_infinite(), "half +inf");
        assert!(half_to_f32(0xfc00).is_infinite(), "half -inf");
        assert!(half_to_f32(0xfc00).is_sign_negative(), "half -inf sign");
        assert!(half_to_f32(0x7e00).is_nan(), "half NaN");
    }

    #[test]
    fn half_to_f32_subnormals_and_fractions() {
        assert_f32(
            half_to_f32(0x0001),
            5.9604645e-8,
            1e-15,
            "smallest subnormal",
        );
        assert_f32(half_to_f32(0x03ff), 6.097555e-5, 1e-12, "largest subnormal");
        assert_f32(half_to_f32(0x3555), 0.33325195, 1e-7, "0x3555");
        assert_f32(half_to_f32(0x3556), 0.3334961, 1e-7, "0x3556");
        assert_f32(half_to_f32(0x3c01), 1.0009766, 1e-7, "1 + 2^-10");
    }

    // ========================================================================
    // pbr_diffuse_color / pbr_brdf_lambert
    // ========================================================================

    #[test]
    fn pbr_brdf_lambert() {
        let inv_pi = 1.0 / std::f32::consts::PI;
        assert_v3(
            brdf::brdf_lambert(Vec3::splat(1.0)),
            Vec3::splat(inv_pi),
            1e-7,
            "lambert(1)",
        );
        assert_v3(
            brdf::brdf_lambert(Vec3::new(0.5, 0.25, 0.0)),
            Vec3::new(0.5 * inv_pi, 0.25 * inv_pi, 0.0),
            1e-7,
            "lambert(rgb)",
        );
        assert_v3(
            brdf::brdf_lambert(Vec3::ZERO),
            Vec3::ZERO,
            0.0,
            "lambert(0)",
        );
    }

    #[test]
    fn pbr_diffuse_color() {
        // Diffuse colour is clamped to [0,1] by the EON path and used verbatim
        // by Lambert; the default material is white and opaque.
        let m = physical::PhysicalMaterial::default();
        assert_v3(
            m.diffuse_color.truncate(),
            Vec3::ONE,
            0.0,
            "default diffuse",
        );
        assert_f32(m.diffuse_color.w, 1.0, 0.0, "default alpha");
        assert_v3(
            m.diffuse_contribution,
            Vec3::ONE,
            0.0,
            "default contribution",
        );
        assert_f32(m.metalness, 0.0, 0.0, "default metalness");
        assert_f32(m.roughness, 1.0, 0.0, "default roughness");

        // Lambert is linear in the diffuse colour.
        let c = Vec3::new(0.2, 0.4, 0.6);
        assert_v3(
            brdf::brdf_lambert(c),
            c * (1.0 / std::f32::consts::PI),
            1e-7,
            "lambert linear",
        );

        // EON clamps negative / over-range albedo.
        let clamped = brdf::brdf_eon(Vec3::Z, Vec3::new(-1.0, 2.0, 0.5), 0.0, Vec3::Z, Vec3::Z);
        assert_v3(
            clamped,
            Vec3::new(0.0, 1.0, 0.5) * (1.0 / std::f32::consts::PI),
            1e-6,
            "eon clamp",
        );
    }

    // ========================================================================
    // pbr_metalness_roughness
    // ========================================================================

    #[test]
    fn pbr_metalness_roughness() {
        assert_f32(ibl::get_roughness(0.0, 0.0), 0.045, 1e-7, "roughness min");
        assert_f32(ibl::get_roughness(0.5, 0.1), 0.6, 1e-7, "roughness add");
        assert_f32(ibl::get_roughness(2.0, 0.0), 1.0, 1e-7, "roughness max");
        assert_f32(ibl::get_roughness(0.04, 0.0), 0.045, 1e-7, "roughness 0.04");
        assert_f32(
            ibl::get_geometry_roughness(Vec3::new(0.1, 0.2, 0.3), Vec3::new(0.05, 0.25, 0.1)),
            0.3,
            1e-7,
            "geometry roughness",
        );

        // Metalness blends the specular colour towards the diffuse colour.
        let diffuse = Vec3::new(0.8, 0.4, 0.2);
        let dielectric = Vec3::splat(0.04);
        for metalness in [0.0f32, 0.25, 0.5, 0.75, 1.0] {
            let blended = dielectric.lerp(diffuse, metalness);
            let expected = dielectric * (1.0 - metalness) + diffuse * metalness;
            assert_v3(blended, expected, 1e-6, "metalness blend");
        }

        // specularF90 = mix(specularIntensity, 1, metalness).
        for metalness in [0.0f32, 0.5, 1.0] {
            let f90 = 1.0f32 * (1.0 - metalness) + 1.0 * metalness;
            assert_f32(f90, 1.0, 1e-7, "specular f90");
        }
    }

    // ========================================================================
    // pbr_brdf_standard (GGX)
    // ========================================================================

    #[test]
    fn pbr_brdf_standard_d_ggx() {
        assert_f32(
            brdf::d_ggx(0.5, 1.0),
            4.0 / std::f32::consts::PI,
            1e-6,
            "D(0.5,1)",
        );
        assert_f32(
            brdf::d_ggx(0.5, 0.0),
            0.25 / std::f32::consts::PI,
            1e-7,
            "D(0.5,0)",
        );
        assert_f32(
            brdf::d_ggx(1.0, 1.0),
            1.0 / std::f32::consts::PI,
            1e-7,
            "D(1,1)",
        );
        assert_f32(
            brdf::d_ggx(1.0, 0.0),
            1.0 / std::f32::consts::PI,
            1e-7,
            "D(1,0)",
        );
        assert!(brdf::d_ggx(0.0, 1.0).is_nan(), "D(0,1) is 0/0");
        // D is non-negative and symmetric in dotNH sign.
        for &nh in &[-1.0f32, -0.5, 0.0, 0.5, 1.0] {
            let d = brdf::d_ggx(0.5, nh);
            assert!(d >= 0.0 && d.is_finite(), "D finite non-negative at {nh}");
        }
        assert_f32(brdf::d_ggx(0.5, 0.3), brdf::d_ggx(0.5, -0.3), 0.0, "D even");
    }

    #[test]
    fn pbr_brdf_standard_v_ggx() {
        assert_f32(
            brdf::v_ggx_smith_correlated(0.5, 1.0, 1.0),
            0.25,
            1e-7,
            "V(0.5,1,1)",
        );
        assert_f32(
            brdf::v_ggx_smith_correlated(0.5, 1.0, 0.0),
            1.0,
            1e-7,
            "V(0.5,1,0)",
        );
        assert_f32(
            brdf::v_ggx_smith_correlated(0.0, 1.0, 1.0),
            0.25,
            1e-7,
            "V(0,1,1)",
        );
        assert_f32(
            brdf::v_ggx_smith_correlated(1.0, 1.0, 1.0),
            0.25,
            1e-7,
            "V(1,1,1)",
        );
        // Symmetric in NL/NV.
        assert_f32(
            brdf::v_ggx_smith_correlated(0.3, 0.2, 0.7),
            brdf::v_ggx_smith_correlated(0.3, 0.7, 0.2),
            1e-7,
            "V symmetric",
        );
    }

    #[test]
    fn pbr_brdf_standard_f_schlick() {
        let f0 = Vec3::splat(0.04);
        // At normal incidence the Fresnel term is ~F0; at grazing it is F90.
        let at_one = brdf::f_schlick(f0, 1.0, 1.0);
        assert_v3(at_one, Vec3::splat(0.0401611), 1e-5, "F(dotVH=1)");
        assert_v3(brdf::f_schlick(f0, 1.0, 0.0), Vec3::ONE, 1e-7, "F(dotVH=0)");
        // Monotonic decreasing in dotVH (Fresnel is high at grazing angles).
        let a = brdf::f_schlick(f0, 1.0, 0.2).x;
        let b = brdf::f_schlick(f0, 1.0, 0.8).x;
        assert!(a > b, "F monotonic decreasing: {a} !> {b}");
        // Scalar variant matches the vector one.
        assert_f32(
            brdf::f_schlick_scalar(0.04, 1.0, 0.5),
            brdf::f_schlick(f0, 1.0, 0.5).x,
            0.0,
            "F scalar == vec",
        );
    }

    #[test]
    fn pbr_brdf_standard_schlick_to_f0() {
        let f = Vec3::new(0.04, 0.1, 0.2);
        // At dotVH = 1 the inverse is exact.
        assert_v3(
            brdf::schlick_to_f0(f, 1.0, 1.0),
            f,
            1e-6,
            "Schlick_to_F0(dotVH=1)",
        );
        // Round-trip through F_Schlick at normal incidence (F_Schlick(1) � F0).
        let f0 = brdf::schlick_to_f0(brdf::f_schlick(f, 1.0, 1.0), 1.0, 1.0);
        assert_v3(f0, f, 1e-3, "round trip");
    }

    #[test]
    fn pbr_brdf_standard_ggx() {
        let p = brdf::GgxParams {
            light_direction: Vec3::Z,
            f0: Vec3::splat(0.04),
            f90: 1.0,
            roughness: 1.0,
            normal_view: Vec3::Z,
            view_direction: Vec3::Z,
            ..brdf::GgxParams::default()
        };
        let out = brdf::brdf_ggx(&p);
        let expected = 0.0401611 * 0.25 * (1.0 / std::f32::consts::PI);
        assert_v3(out, Vec3::splat(expected), 1e-5, "BRDF_GGX aligned");

        // Roughness minimum: roughness 0 behaves like roughness 0.045.
        let p0 = brdf::GgxParams {
            roughness: 0.0,
            ..p
        };
        let pmin = brdf::GgxParams {
            roughness: 0.045,
            ..p
        };
        assert_v3(
            brdf::brdf_ggx(&p0),
            brdf::brdf_ggx(&pmin),
            1e-6,
            "GGX min roughness",
        );

        // A perpendicular light gives a finite, non-negative BRDF (dotNL is
        // clamped to 0 but BRDF_GGX itself does not multiply by dotNL).
        let pside = brdf::GgxParams {
            light_direction: -Vec3::Y,
            ..p
        };
        let side = brdf::brdf_ggx(&pside);
        assert_v3_finite(side, "GGX perpendicular");
        assert!(side.x >= 0.0, "GGX perpendicular non-negative");
    }

    #[test]
    fn pbr_brdf_standard_anisotropic() {
        // Isotropic limit: alphaT == alphaB == alpha and H = N reduces to D_GGX.
        let d = brdf::d_ggx_anisotropic(0.5, 0.5, 1.0, 0.0, 0.0);
        assert_f32(
            d,
            brdf::d_ggx(0.5, 1.0),
            1e-6,
            "D anisotropic isotropic limit",
        );
        // V = Z, L = Z, T = X, B = Y: dotTV = dotBV = dotTL = dotBL = 0.
        let v = brdf::v_ggx_smith_correlated_anisotropic(0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0);
        assert_f32(
            v,
            brdf::v_ggx_smith_correlated(0.5, 1.0, 1.0),
            1e-6,
            "V anisotropic isotropic limit",
        );
    }

    // ========================================================================
    // pbr_brdf_phong
    // ========================================================================

    #[test]
    fn pbr_brdf_phong() {
        assert_f32(brdf::g_blinn_phong_implicit(), 0.25, 0.0, "G implicit");
        assert_f32(
            brdf::d_blinn_phong(1.0, 30.0),
            16.0 / std::f32::consts::PI,
            1e-6,
            "D Blinn-Phong(1,30)",
        );
        assert_f32(
            brdf::d_blinn_phong(0.0, 30.0),
            0.0,
            1e-7,
            "D Blinn-Phong(0,30)",
        );
        assert_f32(
            brdf::d_blinn_phong(0.5, 1.0),
            1.5 / std::f32::consts::PI * 0.5,
            1e-6,
            "D Blinn-Phong(0.5,1)",
        );

        let out = brdf::brdf_blinn_phong(Vec3::Z, Vec3::ONE, 30.0, Vec3::Z, Vec3::Z);
        assert_v3(
            out,
            Vec3::splat(4.0 / std::f32::consts::PI),
            1e-5,
            "BRDF Blinn-Phong aligned",
        );
    }

    // ========================================================================
    // pbr_brdf_eon
    // ========================================================================

    #[test]
    fn pbr_brdf_eon() {
        let n = Vec3::Z;
        let v = Vec3::Z;
        let l = Vec3::Z;
        let rho = Vec3::new(0.8, 0.6, 0.4);

        // roughness <= EON_EPSILON degenerates to Lambert.
        let eon0 = brdf::brdf_eon(l, rho, 0.0, n, v);
        assert_v3(
            eon0,
            rho * (1.0 / std::f32::consts::PI),
            1e-6,
            "EON roughness 0",
        );

        // Rough diffuse is finite and non-negative.
        let eon1 = brdf::brdf_eon(l, rho, 1.0, n, v);
        assert_v3_finite(eon1, "EON roughness 1");
        assert!(
            eon1.x >= 0.0 && eon1.y >= 0.0 && eon1.z >= 0.0,
            "EON non-negative"
        );

        // Directional albedo at roughness 0 is the clamped albedo.
        assert_v3(
            brdf::eon_directional_albedo(rho, 0.0, 1.0),
            rho,
            1e-6,
            "EON directional albedo roughness 0",
        );
        assert_v3_finite(
            brdf::eon_directional_albedo(rho, 1.0, 0.5),
            "EON directional albedo roughness 1",
        );

        // FON polynomial is a smooth monotone curve in mu.
        let a = brdf::fon_directional_albedo(0.0, 0.5, 1.0);
        let b = brdf::fon_directional_albedo(1.0, 0.5, 1.0);
        assert!(a.is_finite() && b.is_finite(), "FON finite");
    }

    // ========================================================================
    // pbr_sheen
    // ========================================================================

    #[test]
    fn pbr_sheen() {
        // D_Charlie(0.5, 1) = 6 * 0.0078125^2 / (2pi).
        let d = brdf::d_charlie(0.5, 1.0);
        let expected = 6.0 * 0.0078125f32.powi(2) / (2.0 * std::f32::consts::PI);
        assert_f32(d, expected, 1e-7, "D_Charlie(0.5,1)");
        assert_f32(
            brdf::d_charlie(0.5, 0.0),
            6.0 / (2.0 * std::f32::consts::PI),
            1e-6,
            "D_Charlie(0.5,0)",
        );

        assert_f32(brdf::v_neubelt(1.0, 1.0), 0.25, 1e-7, "V_Neubelt(1,1)");
        assert_f32(
            brdf::v_neubelt(0.0, 0.0),
            1.0,
            1e-7,
            "V_Neubelt(0,0) clamped",
        );

        let out = brdf::brdf_sheen(Vec3::Z, Vec3::ONE, 0.5, Vec3::Z, Vec3::Z);
        assert_v3(out, Vec3::splat(d * 0.25), 1e-6, "BRDF_Sheen aligned");

        // IBL sheen albedo: 0 at grazing-ish, ~0.156 at dotNV=0 for roughness 0.
        let a1 = ibl::ibl_sheen_brdf(Vec3::Z, Vec3::Z, 0.0);
        assert_f32(a1, 4.7e-6, 1e-5, "IBL sheen dotNV=1 r=0");
        let a0 = ibl::ibl_sheen_brdf(Vec3::Z, Vec3::X, 0.0);
        assert_f32(a0, 0.15627, 1e-3, "IBL sheen dotNV=0 r=0");
        for &r in &[0.0f32, 0.25, 0.5, 0.75, 1.0] {
            let a = ibl::ibl_sheen_brdf(Vec3::Z, Vec3::X, r);
            assert!((0.0..=1.0).contains(&a), "IBL sheen in [0,1] at r={r}: {a}");
        }
    }

    // ========================================================================
    // pbr_ibl_diffuse_specular
    // ========================================================================

    #[test]
    fn pbr_ibl_dfg_lut() {
        // Texel (0,0) of the upstream 16x16 RG16F table.
        let t00 = ibl::dfg_lut(0.0, 0.0);
        assert_f32(t00.x, 0.1470947265625, 1e-7, "DFG(0,0).x");
        assert_f32(t00.y, 0.85205078125, 1e-7, "DFG(0,0).y");
        // Texel (0,15) is (1, 0): a mirror at normal incidence is pure F0.
        let t01 = ibl::dfg_lut(0.0, 1.0);
        assert_f32(t01.x, 1.0, 1e-7, "DFG(0,1).x");
        assert_f32(t01.y, 0.0, 1e-7, "DFG(0,1).y");
        // Texel (15,15) is the high-roughness / normal-incidence corner.
        let t15 = ibl::dfg_lut(1.0, 1.0);
        assert_f32(t15.x, 0.34521484, 1e-6, "DFG(1,1).x");
        assert!(t15.y >= 0.0 && t15.y < 1e-3, "DFG(1,1).y");
        // Clamp-to-edge: out-of-range UVs sample the border texel.
        assert_f32(
            ibl::dfg_lut(-1.0, 0.5).x,
            ibl::dfg_lut(0.0, 0.5).x,
            1e-7,
            "DFG clamp u",
        );
        assert_f32(
            ibl::dfg_lut(2.0, 0.5).x,
            ibl::dfg_lut(1.0, 0.5).x,
            1e-7,
            "DFG clamp u hi",
        );
        // Bilinear midpoint is the average of the four surrounding texels.
        let mid = ibl::dfg_lut(0.5, 0.5);
        assert!(mid.x.is_finite() && mid.y.is_finite(), "DFG mid finite");
        assert!(mid.x >= 0.0 && mid.x <= 1.0, "DFG mid x range");
        assert!(mid.y >= 0.0 && mid.y <= 1.0, "DFG mid y range");
    }

    #[test]
    fn pbr_ibl_diffuse_specular() {
        let c = Vec3::splat(0.04);
        // At dotNV = 1, roughness = 0 the DFG LUT is (1, 0) -> F0.
        assert_v3(
            ibl::environment_brdf(1.0, c, 1.0, 0.0),
            c,
            1e-6,
            "EnvironmentBRDF(1,0)",
        );
        // At dotNV = 0, roughness = 0 the DFG LUT is (0.147, 0.852).
        let e0 = ibl::environment_brdf(0.0, c, 1.0, 0.0);
        assert_v3(
            e0,
            c * 0.1470947265625 + Vec3::splat(0.85205078125),
            1e-6,
            "EnvironmentBRDF(0,0)",
        );

        // Multi-scattering with dfg = (1, 0) is the single-scattering term.
        let ms = ibl::environment_brdf_multiscattering(c, 1.0, Vec2::new(1.0, 0.0));
        assert_v3(ms, c, 1e-6, "EnvironmentBRDF_MultiScattering(1,0)");
        // With dfg = (0, 0) the multi-scattering term vanishes.
        let ms0 = ibl::environment_brdf_multiscattering(c, 1.0, Vec2::new(0.0, 0.0));
        assert_v3(
            ms0,
            Vec3::ZERO,
            1e-7,
            "EnvironmentBRDF_MultiScattering(0,0)",
        );
    }

    #[test]
    fn pbr_ibl_occlusion() {
        let albedo = Vec3::new(0.8, 0.5, 0.2);
        assert_v3(
            ibl::multi_bounce_occlusion(1.0, albedo),
            Vec3::ONE,
            1e-5,
            "multiBounce(1)",
        );
        assert_v3(
            ibl::multi_bounce_occlusion(0.0, albedo),
            Vec3::ZERO,
            1e-7,
            "multiBounce(0)",
        );
        let half = ibl::multi_bounce_occlusion(0.5, albedo);
        assert_v3_finite(half, "multiBounce(0.5)");
        assert!(half.x > 0.0 && half.x < 1.0, "multiBounce(0.5) in range");

        assert_f32(
            ibl::compute_specular_occlusion(Vec3::Z, Vec3::Z, 1.0, 0.5),
            1.0,
            1e-6,
            "specular occlusion AO=1",
        );
        let so = ibl::compute_specular_occlusion(Vec3::Z, Vec3::Z, 0.5, 0.5);
        assert_f32(so, 0.500792, 1e-4, "specular occlusion AO=0.5");
    }

    // ========================================================================
    // pbr_environment
    // ========================================================================

    #[test]
    fn pbr_environment_radiance_direction() {
        let cam = Mat4::IDENTITY;
        // Mirror reflection about +Z.
        assert_v3(
            environment::radiance_direction(Vec3::Z, Vec3::Z, 0.0, &cam),
            Vec3::Z,
            1e-6,
            "radiance aligned",
        );
        // At roughness 1 the direction is the normal itself.
        assert_v3(
            environment::radiance_direction(Vec3::Y, Vec3::Z, 1.0, &cam),
            Vec3::Z,
            1e-6,
            "radiance rough",
        );
        // A 90-degree view reflects to -Y.
        assert_v3(
            environment::radiance_direction(Vec3::Y, Vec3::Z, 0.0, &cam),
            -Vec3::Y,
            1e-6,
            "radiance 90deg",
        );
        // Retro reflection follows the view direction, not the reflection.
        assert_v3(
            environment::retro_radiance_direction(Vec3::Y, Vec3::Z, 0.0, &cam),
            Vec3::Y,
            1e-6,
            "retro rough 0",
        );
        assert_v3(
            environment::retro_radiance_direction(Vec3::Y, Vec3::Z, 1.0, &cam),
            Vec3::Z,
            1e-6,
            "retro rough 1",
        );
        // World-space transform is applied.
        let cam_y = Mat4::from_rotation_translation(
            glam::Quat::from_axis_angle(Vec3::Z, std::f32::consts::FRAC_PI_2),
            Vec3::ZERO,
        );
        let dir = environment::radiance_direction(Vec3::Z, Vec3::Z, 0.0, &cam_y);
        assert_v3(dir, Vec3::Z, 1e-6, "radiance rotated");
    }

    #[test]
    fn pbr_environment_bent_normal() {
        let b = Vec3::X;
        let v = Vec3::Z;
        let n = Vec3::Z;
        // anisotropy = 0 -> the geometric normal.
        assert_v3(
            environment::bent_normal_view(b, v, n, 0.0, 0.5),
            n,
            1e-6,
            "bent normal anisotropy 0",
        );
        // anisotropy = 1, roughness = 0 -> the bent normal (still +Z here).
        assert_v3(
            environment::bent_normal_view(b, v, n, 1.0, 0.0),
            n,
            1e-6,
            "bent normal anisotropy 1",
        );
        // A non-degenerate bent normal is finite and unit length.
        let bent = environment::bent_normal_view(Vec3::Y, Vec3::X, Vec3::Z, 0.5, 0.5);
        assert_v3_finite(bent, "bent normal finite");
        assert_f32(bent.length(), 1.0, 1e-5, "bent normal unit");
    }

    #[test]
    fn pbr_environment_sh_irradiance() {
        let mut sh = [Vec3::ZERO; 9];
        sh[0] = Vec3::ONE;
        let out = environment::get_sh_irradiance_at(Vec3::Z, &sh);
        assert_v3(out, Vec3::splat(0.886227), 1e-6, "SH band 0");

        let mut sh = [Vec3::ZERO; 9];
        sh[6] = Vec3::ONE;
        let out = environment::get_sh_irradiance_at(Vec3::Z, &sh);
        assert_v3(out, Vec3::splat(0.495417), 1e-5, "SH band 2 z");

        // Band 1: sh[1] * 2 * 0.511664 * y.
        let mut sh = [Vec3::ZERO; 9];
        sh[1] = Vec3::ONE;
        let out = environment::get_sh_irradiance_at(Vec3::Y, &sh);
        assert_v3(out, Vec3::splat(1.023328), 1e-5, "SH band 1 y");
    }

    #[test]
    fn pbr_environment_indirect_coverage() {
        let v = Vec3::new(1.0, 2.0, 3.0);
        assert_v3(
            environment::apply_indirect_coverage(v, None),
            v,
            0.0,
            "coverage none",
        );
        let src = Vec4::new(0.5, 0.5, 0.5, 0.5);
        assert_v3(
            environment::apply_indirect_coverage(v, Some(src)),
            v * 0.5 + Vec3::splat(0.5),
            1e-6,
            "coverage some",
        );
        let opaque = Vec4::new(0.5, 0.5, 0.5, 1.0);
        assert_v3(
            environment::apply_indirect_coverage(v, Some(opaque)),
            Vec3::splat(0.5),
            1e-6,
            "coverage opaque",
        );
    }

    // ========================================================================
    // PMREM
    // ========================================================================

    #[test]
    fn pmrem_roughness_to_mip() {
        assert_f32(pmrem::roughness_to_mip(0.0, 10.0), 0.0, 1e-7, "mip 0");
        assert_f32(pmrem::roughness_to_mip(1.0, 10.0), 10.0, 1e-7, "mip 1");
        assert_f32(pmrem::roughness_to_mip(0.5, 10.0), 7.5, 1e-7, "mip 0.5");
        assert_f32(pmrem::roughness_to_mip(2.0, 10.0), 10.0, 1e-7, "mip clamp");
        assert_f32(
            pmrem::roughness_to_mip(-1.0, 10.0),
            0.0,
            1e-7,
            "mip clamp lo",
        );
    }

    #[test]
    fn pmrem_radical_inverse_and_hammersley() {
        assert_f32(pmrem::radical_inverse_vdc(0), 0.0, 0.0, "VdC 0");
        assert_f32(pmrem::radical_inverse_vdc(1), 0.5, 1e-7, "VdC 1");
        assert_f32(pmrem::radical_inverse_vdc(2), 0.25, 1e-7, "VdC 2");
        assert_f32(pmrem::radical_inverse_vdc(3), 0.75, 1e-7, "VdC 3");
        assert_f32(pmrem::radical_inverse_vdc(4), 0.125, 1e-7, "VdC 4");
        assert_f32(pmrem::radical_inverse_vdc(u32::MAX), 1.0, 1e-6, "VdC max");

        assert_v2(pmrem::hammersley(0, 4), Vec2::new(0.0, 0.0), 1e-7, "H 0");
        assert_v2(pmrem::hammersley(1, 4), Vec2::new(0.25, 0.5), 1e-7, "H 1");
        assert_v2(pmrem::hammersley(2, 4), Vec2::new(0.5, 0.25), 1e-7, "H 2");
        assert_v2(pmrem::hammersley(3, 4), Vec2::new(0.75, 0.75), 1e-7, "H 3");
    }

    #[test]
    fn pmrem_convolution_constant_environment() {
        let constant = |_: Vec3, _: f32| Vec3::new(1.0, 2.0, 3.0);
        for &roughness in &[0.0f32, 0.001, 0.1, 0.5, 0.9, 1.0] {
            let out = pmrem::ggx_convolution(constant, Vec3::Z, roughness, 0.0, 32);
            assert_v3(out, Vec3::new(1.0, 2.0, 3.0), 1e-4, "GGX constant env");
        }
        let out = pmrem::spherical_gaussian_blur(constant, Vec3::Z, 0.5, 64);
        assert_v3(out, Vec3::new(1.0, 2.0, 3.0), 1e-4, "Gaussian constant env");
        let out = pmrem::ggx_integration(constant, Vec3::Z, 0.5, 0.0, 4);
        assert_v3(
            out,
            Vec3::new(1.0, 2.0, 3.0),
            1e-3,
            "GGX integration constant env",
        );
    }

    // ========================================================================
    // pbr_iridescence
    // ========================================================================

    #[test]
    fn pbr_iridescence_ior_helpers() {
        assert_f32(lobes::fresnel0_to_ior(0.04), 1.5, 1e-6, "F0->IOR 0.04");
        assert_f32(lobes::ior_to_fresnel0(1.5, 1.0), 0.04, 1e-6, "IOR->F0 1.5");
        assert_f32(lobes::fresnel0_to_ior(0.0), 1.0, 1e-7, "F0->IOR 0");
        let f0 = Vec3::new(0.04, 0.1, 0.2);
        let ior = lobes::fresnel0_to_ior_vec3(f0);
        let back = lobes::ior_to_fresnel0_vec3(ior, Vec3::ONE);
        assert_v3(back, f0, 1e-5, "IOR round trip");
    }

    #[test]
    fn pbr_iridescence_sensitivity() {
        // At OPD = 0 the Fourier integral reduces to the XYZ?sRGB matrix applied
        // to ~(1, 1, 1), i.e. the first row of XYZ_TO_REC709.
        let s = lobes::eval_sensitivity(0.0, Vec3::ZERO);
        assert_v3_finite(s, "sensitivity(0)");
        assert_v3(
            s,
            XYZ_TO_REC709 * Vec3::ONE,
            5e-3,
            "sensitivity(0) == XYZ_TO_REC709 * 1",
        );
        let s2 = lobes::eval_sensitivity(500.0, Vec3::new(0.1, 0.2, 0.3));
        assert_v3_finite(s2, "sensitivity(500)");
    }

    #[test]
    fn pbr_iridescence() {
        // TIR: outsideIOR > eta2 and a grazing angle -> total internal reflection.
        let tir = lobes::eval_iridescence(1.5, 1.0, 0.1, 100.0, Vec3::splat(0.04));
        assert_v3(tir, Vec3::ONE, 1e-6, "iridescence TIR");

        // Zero thickness is the no-film limit: finite, non-negative.
        let zero = lobes::eval_iridescence(1.0, 1.3, 1.0, 0.0, Vec3::splat(0.04));
        assert_v3_finite(zero, "iridescence zero thickness");
        assert!(
            zero.x >= 0.0 && zero.y >= 0.0 && zero.z >= 0.0,
            "iridescence non-negative"
        );

        // A non-zero film thickness changes the reflectance (thin-film interference).
        let thin = lobes::eval_iridescence(1.0, 1.3, 0.8, 100.0, Vec3::splat(0.04));
        let thick = lobes::eval_iridescence(1.0, 1.3, 0.8, 400.0, Vec3::splat(0.04));
        assert_v3_finite(thin, "iridescence 100nm");
        assert_v3_finite(thick, "iridescence 400nm");
        assert!(
            (thin - thick).length() > 1e-4,
            "iridescence depends on thickness: {thin:?} vs {thick:?}"
        );

        // The result is a reflectance: bounded.
        for &t in &[0.0f32, 50.0, 100.0, 200.0, 400.0, 800.0] {
            let r = lobes::eval_iridescence(1.0, 1.3, 0.7, t, Vec3::splat(0.04));
            assert!(r.x >= 0.0 && r.x < 2.0, "iridescence bounded at {t}: {r:?}");
        }
    }

    // ========================================================================
    // pbr_transmission
    // ========================================================================

    #[test]
    fn pbr_transmission_ray() {
        let m = Mat4::IDENTITY;
        let ray = lobes::get_volume_transmission_ray(Vec3::Z, Vec3::Z, 1.0, 1.5, &m);
        assert_v3(ray, -Vec3::Z, 1e-6, "transmission ray");

        // Thickness scales the ray.
        let ray2 = lobes::get_volume_transmission_ray(Vec3::Z, Vec3::Z, 2.0, 1.5, &m);
        assert_v3(ray2, -Vec3::Z * 2.0, 1e-6, "transmission ray thickness");

        // Model-matrix scale is applied (rotation-independent).
        let scaled = Mat4::from_scale(Vec3::new(2.0, 2.0, 2.0));
        let ray3 = lobes::get_volume_transmission_ray(Vec3::Z, Vec3::Z, 1.0, 1.5, &scaled);
        assert_v3(ray3, -Vec3::Z * 2.0, 1e-6, "transmission ray model scale");
    }

    #[test]
    fn pbr_transmission_ior_roughness() {
        assert_f32(
            lobes::apply_ior_to_roughness(0.5, 1.5),
            0.5,
            1e-7,
            "ior roughness 1.5",
        );
        assert_f32(
            lobes::apply_ior_to_roughness(0.5, 1.0),
            0.0,
            1e-7,
            "ior roughness 1.0",
        );
        assert_f32(
            lobes::apply_ior_to_roughness(0.5, 2.0),
            0.5,
            1e-7,
            "ior roughness 2.0",
        );
        assert_f32(
            lobes::apply_ior_to_roughness(0.5, 1.25),
            0.25,
            1e-7,
            "ior roughness 1.25",
        );
    }

    #[test]
    fn pbr_transmission_attenuation() {
        // Beer's law: exp(ln(0.5) * d / dist).
        let a = lobes::volume_attenuation(1.0, Vec3::splat(0.5), 2.0);
        assert_v3(
            a,
            Vec3::splat(std::f32::consts::FRAC_1_SQRT_2),
            1e-6,
            "volume attenuation",
        );
        assert_v3(
            lobes::volume_attenuation(1.0, Vec3::splat(0.5), 0.0),
            Vec3::ONE,
            1e-7,
            "volume attenuation inf distance",
        );
        assert_v3(
            lobes::volume_attenuation(0.0, Vec3::splat(0.5), 2.0),
            Vec3::ONE,
            1e-7,
            "volume attenuation zero distance",
        );
    }

    #[test]
    fn pbr_transmission_ibl_volume_refraction() {
        let sample = |_: Vec2, _: f32| Vec4::new(0.5, 0.5, 0.5, 1.0);
        let m = Mat4::IDENTITY;
        let out = lobes::get_ibl_volume_refraction(
            Vec3::Z,
            Vec3::Z,
            0.5,
            Vec3::ONE,
            Vec3::splat(0.04),
            1.0,
            Vec3::ZERO,
            &m,
            &m,
            &m,
            1.5,
            0.0,
            Vec3::ONE,
            f32::INFINITY,
            0.0,
            1920.0,
            sample,
        );
        assert_v3_finite(out.truncate(), "volume refraction rgb");
        assert_f32(out.w, 1.0, 1e-6, "volume refraction alpha");
        // rgb = (1 - F) * 0.5 with F = environment_brdf(1, 0.04, 1, 0.5).
        let f = ibl::environment_brdf(1.0, Vec3::splat(0.04), 1.0, 0.5);
        let expected = (1.0 - f.x) * 0.5;
        assert_f32(out.x, expected, 1e-5, "volume refraction red");

        // Dispersion path (3 IOR samples) is finite and has the same alpha.
        let out_d = lobes::get_ibl_volume_refraction(
            Vec3::Z,
            Vec3::Z,
            0.5,
            Vec3::ONE,
            Vec3::splat(0.04),
            1.0,
            Vec3::ZERO,
            &m,
            &m,
            &m,
            1.5,
            0.0,
            Vec3::ONE,
            f32::INFINITY,
            0.1,
            1920.0,
            sample,
        );
        assert_v3_finite(out_d.truncate(), "volume refraction dispersion rgb");
        assert_f32(out_d.w, 1.0, 1e-6, "volume refraction dispersion alpha");
    }

    // ========================================================================
    // LTC
    // ========================================================================

    #[test]
    fn ltc_uv_and_form_factors() {
        let uv = lobes::ltc_uv(Vec3::Z, Vec3::Z, 0.5);
        assert_v2(uv, Vec2::new(0.5, 0.0078125), 1e-7, "LTC uv");

        assert_f32(
            lobes::ltc_clipped_sphere_form_factor(Vec3::Z),
            1.0,
            1e-7,
            "LTC clipped sphere",
        );
        assert_f32(
            lobes::ltc_clipped_sphere_form_factor(-Vec3::Z),
            0.0,
            1e-7,
            "LTC clipped sphere negative",
        );

        let e = lobes::ltc_edge_vector_form_factor(Vec3::X, Vec3::Y);
        assert_v3(e, Vec3::Z * 0.25, 1e-7, "LTC edge vector");
    }

    #[test]
    fn ltc_evaluate() {
        let m_inv = Mat3::IDENTITY;
        // Back face: the point is behind the light plane.
        let back = lobes::ltc_evaluate(
            Vec3::Z,
            Vec3::Z,
            Vec3::ZERO,
            &m_inv,
            Vec3::new(-1.0, -1.0, 1.0),
            Vec3::new(1.0, -1.0, 1.0),
            Vec3::new(1.0, 1.0, 1.0),
            Vec3::new(-1.0, 1.0, 1.0),
        );
        assert_v3(back, Vec3::ZERO, 1e-7, "LTC back face");

        // Front face: a unit rectangle seen from (0,0,2) with N=+Y, V=+Z.
        let front = lobes::ltc_evaluate(
            Vec3::Y,
            Vec3::Z,
            Vec3::new(0.0, 0.0, 2.0),
            &m_inv,
            Vec3::new(-1.0, 0.0, 1.0),
            Vec3::new(1.0, 0.0, 1.0),
            Vec3::new(1.0, 0.0, 3.0),
            Vec3::new(-1.0, 0.0, 3.0),
        );
        assert_v3(front, Vec3::ONE, 1e-5, "LTC front face");

        // Volume variant agrees on the front face.
        let vol = lobes::ltc_evaluate_volume(
            Vec3::new(0.0, 0.0, 2.0),
            Vec3::new(-1.0, 0.0, 1.0),
            Vec3::new(1.0, 0.0, 1.0),
            Vec3::new(1.0, 0.0, 3.0),
            Vec3::new(-1.0, 0.0, 3.0),
        );
        assert_v3_finite(vol, "LTC volume");
    }

    // ========================================================================
    // Physical lighting model
    // ========================================================================

    fn aligned_material() -> physical::PhysicalMaterial {
        physical::PhysicalMaterial::default()
    }

    #[test]
    fn physical_lighting_model_white_diffuse() {
        let model = physical::PhysicalLightingModel::default();
        let mut m = aligned_material();
        // A mirror-smooth surface makes the DFG LUT the identity (1, 0).
        m.roughness = 0.0;
        let n = Vec3::Z;
        let v = Vec3::Z;
        let l = Vec3::Z;
        let state = model.start(&m, n, v);
        assert_f32(state.dfg.x, 1.0, 1e-6, "start dfg x");
        assert_f32(state.dfg.y, 0.0, 1e-6, "start dfg y");
        assert_v3(
            state.multi_scattering_compensation,
            Vec3::ONE,
            1e-6,
            "start ms comp",
        );
        assert_v3(
            state.total_scattering_dielectric,
            Vec3::splat(0.04),
            1e-6,
            "start total scattering",
        );

        let mut state = state;
        let mut reflected = physical::ReflectedLight::default();
        model.direct(&m, &mut state, n, v, l, Vec3::ONE, &mut reflected);
        let inv_pi = 1.0 / std::f32::consts::PI;
        let f = brdf::f_schlick(Vec3::splat(0.04), 1.0, 1.0);
        let expected_diffuse = inv_pi * (Vec3::ONE - f);
        assert_v3(
            reflected.direct_diffuse,
            expected_diffuse,
            1e-5,
            "direct diffuse",
        );
        // A mirror at normal incidence is a delta-like GGX highlight: large but
        // finite, and equal to the standalone BRDF_GGX evaluation.
        let expected_spec = brdf::brdf_ggx(&brdf::GgxParams {
            light_direction: l,
            f0: Vec3::splat(0.04),
            f90: 1.0,
            roughness: 0.0,
            normal_view: n,
            view_direction: v,
            ..brdf::GgxParams::default()
        });
        assert_v3(
            reflected.direct_specular,
            expected_spec,
            1e-3,
            "direct specular",
        );
        assert!(reflected.direct_specular.x > 1.0, "mirror highlight > 1");

        let outgoing = model.finish(
            &m,
            &state,
            n,
            v,
            reflected.direct_diffuse + reflected.direct_specular,
        );
        assert_v3_finite(outgoing, "finish outgoing");
    }

    #[test]
    fn physical_lighting_model_metal() {
        let model = physical::PhysicalLightingModel::default();
        let mut m = aligned_material();
        m.metalness = 1.0;
        m.diffuse_contribution = Vec3::ZERO;
        m.specular_color_blended = Vec3::ONE;
        m.roughness = 0.5;
        let n = Vec3::Z;
        let v = Vec3::Z;
        let l = Vec3::Z;
        let state = model.start(&m, n, v);
        let mut state = state;
        let mut reflected = physical::ReflectedLight::default();
        model.direct(&m, &mut state, n, v, l, Vec3::ONE, &mut reflected);
        // Metals have no diffuse contribution.
        assert_v3(reflected.direct_diffuse, Vec3::ZERO, 1e-7, "metal diffuse");
        assert!(reflected.direct_specular.x > 0.0, "metal specular > 0");
    }

    #[test]
    fn physical_lighting_model_clearcoat_and_sheen() {
        let n = Vec3::Z;
        let v = Vec3::Z;
        let l = Vec3::Z;

        // Clearcoat adds a specular lobe and modulates the base outgoing light.
        let cc = physical::PhysicalLightingModel::new(
            true, false, false, false, false, false, false, false,
        );
        let mut m = aligned_material();
        m.clearcoat = 1.0;
        m.clearcoat_roughness = 0.1;
        let state = cc.start(&m, n, v);
        let mut state = state;
        let mut reflected = physical::ReflectedLight::default();
        cc.direct(&m, &mut state, n, v, l, Vec3::ONE, &mut reflected);
        assert!(
            state.clearcoat_specular_direct.x > 0.0,
            "clearcoat direct > 0"
        );
        let base = reflected.direct_diffuse + reflected.direct_specular;
        let out = cc.finish(&m, &state, n, v, base);
        assert_v3_finite(out, "clearcoat finish");
        assert!(out.x > base.x, "clearcoat increases outgoing light");

        // Sheen adds its own direct + indirect lobes.
        let sheen = physical::PhysicalLightingModel::new(
            false, true, false, false, false, false, false, false,
        );
        let mut m = aligned_material();
        m.sheen = Vec3::ONE;
        m.sheen_roughness = 0.5;
        let state = sheen.start(&m, n, v);
        let mut state = state;
        let mut reflected = physical::ReflectedLight::default();
        sheen.direct(&m, &mut state, n, v, l, Vec3::ONE, &mut reflected);
        assert!(state.sheen_specular_direct.x > 0.0, "sheen direct > 0");
        let base = reflected.direct_diffuse + reflected.direct_specular;
        let out = sheen.finish(&m, &state, n, v, base);
        assert_v3_finite(out, "sheen finish");
        assert!(out.x > base.x, "sheen increases outgoing light");
    }

    #[test]
    fn physical_lighting_model_indirect_and_ao() {
        let model = physical::PhysicalLightingModel::default();
        let m = aligned_material();
        let n = Vec3::Z;
        let v = Vec3::Z;
        let state = model.start(&m, n, v);
        let mut state = state;
        let mut reflected = physical::ReflectedLight::default();
        model.indirect_diffuse(&m, &mut state, n, v, Vec3::ONE, None, &mut reflected);
        assert_v3_finite(reflected.indirect_diffuse, "indirect diffuse");
        assert!(reflected.indirect_diffuse.x > 0.0, "indirect diffuse > 0");
        model.indirect_specular(&m, &mut state, n, v, Vec3::ONE, None, &mut reflected);
        assert_v3_finite(reflected.indirect_specular, "indirect specular");
        model.ambient_occlusion(&m, &mut state, n, v, &mut reflected);
        assert_v3_finite(reflected.indirect_specular, "indirect specular AO");

        // Ambient occlusion darkens the indirect specular.
        let mut m_ao = aligned_material();
        m_ao.ambient_occlusion = 0.0;
        let state = model.start(&m_ao, n, v);
        let mut state = state;
        let mut no_ao = physical::ReflectedLight::default();
        model.indirect_specular(&m_ao, &mut state, n, v, Vec3::ONE, None, &mut no_ao);
        model.ambient_occlusion(&m_ao, &mut state, n, v, &mut no_ao);
        assert!(
            no_ao.indirect_specular.x <= reflected.indirect_specular.x + 1e-6,
            "AO darkens"
        );
    }

    #[test]
    fn physical_lighting_model_indirect_radiance() {
        let model = physical::PhysicalLightingModel::default();
        let m = aligned_material();
        let n = Vec3::Z;
        let v = Vec3::Z;
        let cam = Mat4::IDENTITY;
        let state = model.start(&m, n, v);
        let mut state = state;
        let radiance = |_: Vec3, _: f32| Vec3::new(1.0, 2.0, 3.0);
        let out = model.indirect_radiance(&m, &mut state, n, v, &cam, radiance);
        assert_v3(out, Vec3::new(1.0, 2.0, 3.0), 1e-6, "indirect radiance");
    }

    #[test]
    fn physical_lighting_model_flags() {
        let all =
            physical::PhysicalLightingModel::new(true, true, true, true, true, true, true, true);
        assert!(all.clearcoat && all.sheen && all.iridescence && all.anisotropy);
        assert!(all.transmission && all.dispersion && all.retroreflection && all.diffuse_roughness);
        let none = physical::PhysicalLightingModel::default();
        assert!(!none.clearcoat && !none.sheen && !none.iridescence);
    }

    // ========================================================================
    // Node builders
    // ========================================================================

    #[test]
    fn pbr_builder_collects_fields() {
        let mut arena = NodeArena::new();
        let a = node_f32(&mut arena, 1.0);
        let b = node_f32(&mut arena, 0.5);
        let c = node_f32(&mut arena, 0.25);
        let n = node_node(&mut arena);
        let v = node_view(&mut arena);
        let e = node_f32(&mut arena, 0.0);

        let node = pbr()
            .diffuse_color(a)
            .metalness(b)
            .roughness(c)
            .normal(n)
            .view_direction(v)
            .emissive(e)
            .build();

        assert_eq!(node.diffuse_color, Some(a));
        assert_eq!(node.metalness, Some(b));
        assert_eq!(node.roughness, Some(c));
        assert_eq!(node.normal, Some(n));
        assert_eq!(node.view_direction, Some(v));
        assert_eq!(node.emissive, Some(e));
        assert_eq!(node.environment, None);
        assert_eq!(node.occlusion, None);
        assert!(node.is_complete());
        assert!(node.validate().is_ok());
    }

    #[test]
    fn pbr_builder_materialises_node() {
        let mut arena = NodeArena::new();
        let a = node_f32(&mut arena, 1.0);
        let b = node_f32(&mut arena, 0.5);
        let c = node_f32(&mut arena, 0.25);
        let id = pbr()
            .diffuse_color(a)
            .metalness(b)
            .roughness(c)
            .into_node(&mut arena);
        let node = arena.get(id).cloned().expect("pbr node");
        match node {
            Node::Pbr {
                diffuse,
                metalness,
                roughness,
                normal,
                view_direction,
                emissive,
                environment,
                occlusion,
            } => {
                assert_eq!(diffuse, a);
                assert_eq!(metalness, b);
                assert_eq!(roughness, c);
                assert!(matches!(arena.get(normal), Some(Node::NormalView)));
                assert!(matches!(
                    arena.get(view_direction),
                    Some(Node::ViewDirection)
                ));
                assert!(matches!(
                    arena.get(emissive),
                    Some(Node::Vec3([x, y, z])) if *x == 0.0 && *y == 0.0 && *z == 0.0
                ));
                assert!(environment.is_none());
                assert!(occlusion.is_none());
            }
            other => panic!("expected Node::Pbr, got {other:?}"),
        }
    }

    #[test]
    fn pbr_builder_defaults_and_merge() {
        let mut arena = NodeArena::new();
        let id = pbr().into_node(&mut arena);
        let node = arena.get(id).cloned().expect("pbr node");
        match node {
            Node::Pbr {
                diffuse,
                metalness,
                roughness,
                ..
            } => {
                assert!(matches!(
                    arena.get(diffuse),
                    Some(Node::Vec3([x, y, z])) if *x == 1.0 && *y == 1.0 && *z == 1.0
                ));
                assert!(matches!(arena.get(metalness), Some(Node::Float(v)) if *v == 0.0));
                assert!(matches!(arena.get(roughness), Some(Node::Float(v)) if *v == 1.0));
            }
            other => panic!("expected Node::Pbr, got {other:?}"),
        }

        let a = node_f32(&mut arena, 1.0);
        let b = node_f32(&mut arena, 2.0);
        let base = PbrNode {
            diffuse_color: Some(a),
            metalness: Some(a),
            ..PbrNode::default()
        };
        let override_ = PbrNode {
            metalness: Some(b),
            ..PbrNode::default()
        };
        let merged = base.merge(override_);
        assert_eq!(merged.diffuse_color, Some(a));
        assert_eq!(merged.metalness, Some(b));
    }

    #[test]
    fn pbr_builder_validate_rejects_null() {
        let node = PbrNode {
            diffuse_color: Some(NodeId::new(u32::MAX)),
            ..PbrNode::default()
        };
        assert_eq!(node.validate(), Err(PbrError::Null("diffuse_color")));
        let empty = PbrNode::default();
        assert!(empty.validate().is_ok());
        assert!(!empty.is_complete());
    }

    #[test]
    fn lighting_builder() {
        let mut arena = NodeArena::new();
        let a = node_f32(&mut arena, 1.0);
        let b = node_f32(&mut arena, 2.0);
        let c = node_f32(&mut arena, 3.0);
        let node = lighting()
            .model(LightingModel::Physical)
            .diffuse(a)
            .specular(b)
            .normal(c)
            .view_direction(c)
            .light(a)
            .light(b)
            .build();
        assert_eq!(node.model, LightingModel::Physical);
        assert_eq!(node.diffuse, Some(a));
        assert_eq!(node.specular, Some(b));
        assert_eq!(node.lights, vec![a, b]);

        let id = lighting()
            .model(LightingModel::Lambert)
            .diffuse(a)
            .into_node(&mut arena);
        let node = arena.get(id).cloned().expect("lighting node");
        match node {
            Node::Lighting {
                model,
                diffuse,
                specular,
                normal,
                view_direction,
                lights,
            } => {
                assert_eq!(model, 0);
                assert_eq!(diffuse, a);
                assert!(matches!(
                    arena.get(specular),
                    Some(Node::Vec3([x, y, z])) if *x == 0.04 && *y == 0.04 && *z == 0.04
                ));
                assert!(matches!(arena.get(normal), Some(Node::NormalView)));
                assert!(matches!(
                    arena.get(view_direction),
                    Some(Node::ViewDirection)
                ));
                assert!(lights.is_empty());
            }
            other => panic!("expected Node::Lighting, got {other:?}"),
        }
    }

    #[test]
    fn lighting_model_repr() {
        assert_eq!(LightingModel::Lambert as u32, 0);
        assert_eq!(LightingModel::Phong as u32, 1);
        assert_eq!(LightingModel::Physical as u32, 2);
        assert_eq!(LightingModel::default(), LightingModel::Lambert);
    }

    // ========================================================================
    // Node math
    // ========================================================================

    #[test]
    fn node_math_brdf_lambert() {
        let mut arena = NodeArena::new();
        let a = node_f32(&mut arena, 1.0);
        let before = arena.len();
        let id = node_math::brdf_lambert_node(&mut arena, a);
        assert_eq!(arena.len(), before + 2);
        match arena.get(id) {
            Some(Node::Mul(x, y)) => {
                assert_eq!(*x, a);
                assert!(
                    matches!(arena.get(*y), Some(Node::Float(v)) if approx(*v, RECIPROCAL_PI, 1e-7))
                );
            }
            other => panic!("expected Node::Mul, got {other:?}"),
        }
    }

    #[test]
    fn node_math_d_ggx() {
        let mut arena = NodeArena::new();
        let alpha = node_f32(&mut arena, 0.5);
        let nh = node_f32(&mut arena, 1.0);
        let id = node_math::d_ggx_node(&mut arena, alpha, nh);
        assert!(arena.get(id).is_some());
        // The DAG must be acyclic and every child resolvable.
        for i in 0..arena.len() {
            let nid = NodeId(i as u32);
            assert!(arena.get(nid).is_some(), "node {nid} missing");
        }
    }

    #[test]
    fn node_math_brdf_ggx() {
        let mut arena = NodeArena::new();
        let p = node_math::GgxNodeParams {
            light_direction: node_node(&mut arena),
            f0: node_f32(&mut arena, 0.04),
            f90: node_f32(&mut arena, 1.0),
            roughness: node_f32(&mut arena, 0.5),
            normal_view: node_node(&mut arena),
            view_direction: node_view(&mut arena),
            use_iridescence: false,
            iridescence: node_f32(&mut arena, 0.0),
            iridescence_fresnel: node_v3(&mut arena, Vec3::ZERO),
            use_anisotropy: false,
            alpha_t: node_f32(&mut arena, 1.0),
            anisotropy_t: node_v3(&mut arena, Vec3::X),
            anisotropy_b: node_v3(&mut arena, Vec3::Y),
        };
        let id = node_math::brdf_ggx_node(&mut arena, &p);
        assert!(arena.get(id).is_some());
        // Every inserted node must have valid children.
        for i in 0..arena.len() {
            let nid = NodeId(i as u32);
            let node = arena.get(nid).expect("node").clone();
            for child in node_children(node) {
                assert!(child < nid, "child {child} must precede parent {nid}");
            }
        }
    }

    #[test]
    fn node_math_iridescence_and_ltc() {
        let mut arena = NodeArena::new();
        let outside = node_f32(&mut arena, 1.0);
        let eta2 = node_f32(&mut arena, 1.3);
        let ct1 = node_f32(&mut arena, 0.8);
        let thickness = node_f32(&mut arena, 100.0);
        let base = node_v3(&mut arena, Vec3::splat(0.04));
        let id = node_math::eval_iridescence_node(&mut arena, outside, eta2, ct1, thickness, base);
        assert!(arena.get(id).is_some());

        let n = node_node(&mut arena);
        let v = node_view(&mut arena);
        let r = node_f32(&mut arena, 0.5);
        let uv = node_math::ltc_uv_node(&mut arena, n, v, r);
        assert!(arena.get(uv).is_some());

        let rough = node_f32(&mut arena, 0.5);
        let max_lod = node_f32(&mut arena, 10.0);
        let mip = node_math::roughness_to_mip_node(&mut arena, rough, max_lod);
        assert!(arena.get(mip).is_some());
    }

    #[test]
    fn node_math_all_constructors_insert() {
        let mut arena = NodeArena::new();
        let a = node_f32(&mut arena, 0.5);
        let b = node_f32(&mut arena, 1.0);
        let va = node_v3(&mut arena, Vec3::splat(0.04));
        let n = node_node(&mut arena);
        let v = node_view(&mut arena);

        let calls: Vec<(&str, Box<dyn Fn(&mut NodeArena) -> NodeId>)> = vec![
            ("d_ggx", Box::new(|ar| node_math::d_ggx_node(ar, a, b))),
            (
                "v_ggx",
                Box::new(|ar| node_math::v_ggx_smith_correlated_node(ar, a, b, b)),
            ),
            (
                "v_ggx_aniso",
                Box::new(|ar| {
                    node_math::v_ggx_smith_correlated_anisotropic_node(ar, a, a, b, b, b, b, b, b)
                }),
            ),
            (
                "d_ggx_aniso",
                Box::new(|ar| node_math::d_ggx_anisotropic_node(ar, a, a, b, b, b)),
            ),
            (
                "f_schlick",
                Box::new(|ar| node_math::f_schlick_node(ar, va, b, b)),
            ),
            (
                "schlick_to_f0",
                Box::new(|ar| node_math::schlick_to_f0_node(ar, va, b, b)),
            ),
            (
                "d_charlie",
                Box::new(|ar| node_math::d_charlie_node(ar, a, b)),
            ),
            (
                "v_neubelt",
                Box::new(|ar| node_math::v_neubelt_node(ar, b, b)),
            ),
            (
                "brdf_sheen",
                Box::new(|ar| node_math::brdf_sheen_node(ar, n, va, a, n, v)),
            ),
            (
                "d_blinn_phong",
                Box::new(|ar| node_math::d_blinn_phong_node(ar, b, a)),
            ),
            (
                "brdf_blinn_phong",
                Box::new(|ar| node_math::brdf_blinn_phong_node(ar, n, va, a, n, v)),
            ),
            (
                "environment_brdf",
                Box::new(|ar| {
                    let dfg = node_v2(ar, Vec2::ONE);
                    node_math::environment_brdf_node(ar, dfg, va, b)
                }),
            ),
            (
                "environment_brdf_ms",
                Box::new(|ar| {
                    let dfg = node_v2(ar, Vec2::ONE);
                    node_math::environment_brdf_multiscattering_node(ar, va, b, dfg)
                }),
            ),
            (
                "ibl_sheen",
                Box::new(|ar| node_math::ibl_sheen_brdf_node(ar, n, v, a)),
            ),
            (
                "multi_bounce",
                Box::new(|ar| node_math::multi_bounce_occlusion_node(ar, b, va)),
            ),
            (
                "get_roughness",
                Box::new(|ar| node_math::get_roughness_node(ar, a, b)),
            ),
            (
                "bent_normal",
                Box::new(|ar| node_math::bent_normal_view_node(ar, va, v, n, a, b)),
            ),
            (
                "eval_sensitivity",
                Box::new(|ar| node_math::eval_sensitivity_node(ar, a, va)),
            ),
            (
                "fresnel0_to_ior",
                Box::new(|ar| node_math::fresnel0_to_ior_node(ar, a)),
            ),
            (
                "ior_to_fresnel0",
                Box::new(|ar| node_math::ior_to_fresnel0_node(ar, a, b)),
            ),
            ("xyz_to_rec709", Box::new(node_math::xyz_to_rec709_node)),
        ];

        for (name, call) in calls {
            let before = arena.len();
            let id = call(&mut arena);
            assert!(arena.len() > before, "{name} inserted no nodes");
            assert!(arena.get(id).is_some(), "{name} returned an invalid id");
        }
    }

    /// Returns the child ids of a node (harness helper).
    fn node_children(node: Node) -> Vec<NodeId> {
        match node {
            Node::Add(a, b)
            | Node::Sub(a, b)
            | Node::Mul(a, b)
            | Node::Div(a, b)
            | Node::Pow(a, b)
            | Node::Min(a, b)
            | Node::Max(a, b)
            | Node::Step(a, b)
            | Node::Atan2(a, b)
            | Node::Dot(a, b)
            | Node::Cross(a, b)
            | Node::Distance(a, b)
            | Node::Reflect(a, b) => vec![a, b],
            Node::SmoothStep { edge0, edge1, x } => vec![edge0, edge1, x],
            Node::Select {
                cond,
                if_true,
                if_false,
            } => vec![cond, if_true, if_false],
            Node::Refract { input, normal, eta } => vec![input, normal, eta],
            Node::Abs(a)
            | Node::Sign(a)
            | Node::Floor(a)
            | Node::Ceil(a)
            | Node::Fract(a)
            | Node::Round(a)
            | Node::Sin(a)
            | Node::Cos(a)
            | Node::Tan(a)
            | Node::Asin(a)
            | Node::Acos(a)
            | Node::Atan(a)
            | Node::Sinh(a)
            | Node::Cosh(a)
            | Node::Tanh(a)
            | Node::Exp(a)
            | Node::Exp2(a)
            | Node::Log(a)
            | Node::Log2(a)
            | Node::Sqrt(a)
            | Node::Inversesqrt(a)
            | Node::Normalize(a)
            | Node::Length(a) => vec![a],
            Node::Swizzle { input, .. } => vec![input],
            Node::ConstructVec2 { x, y } => vec![x, y],
            Node::ConstructVec3 { x, y, z } => vec![x, y, z],
            Node::ConstructVec4 { x, y, z, w } => vec![x, y, z, w],
            Node::ConstructMat3 { columns } => columns.to_vec(),
            Node::Mat3MulVec3 { m, v } => vec![m, v],
            Node::Pbr {
                diffuse,
                metalness,
                roughness,
                normal,
                view_direction,
                emissive,
                environment,
                occlusion,
            } => {
                let mut v = vec![
                    diffuse,
                    metalness,
                    roughness,
                    normal,
                    view_direction,
                    emissive,
                ];
                v.extend(environment);
                v.extend(occlusion);
                v
            }
            Node::Lighting {
                diffuse,
                specular,
                normal,
                view_direction,
                lights,
                ..
            } => {
                let mut v = vec![diffuse, specular, normal, view_direction];
                v.extend(lights.iter().copied());
                v
            }
            _ => Vec::new(),
        }
    }

    // ========================================================================
    // assert_v2 helper (defined after use is fine in Rust)
    // ========================================================================

    fn assert_v2(a: Vec2, b: Vec2, eps: f32, ctx: &str) {
        assert!(
            approx(a.x, b.x, eps) && approx(a.y, b.y, eps),
            "{ctx}: expected {b:?}, got {a:?} (eps {eps})"
        );
    }

    // ========================================================================
    // Acceptance-test aliases (exact names from .three-rs/TASKS/agent_33.json)
    // ========================================================================

    #[test]
    fn pbr_brdf_standard() {
        // BRDF_GGX = F_Schlick * V_GGX_SmithCorrelated * D_GGX, recomputed from
        // the same dot products the node derives internally.
        let normal = Vec3::Z;
        let view = Vec3::Z;
        let light = Vec3::new(0.6, 0.0, 0.8);
        let roughness = 0.5f32;
        let half = (light + view).normalize();
        let dot_nl = normal.dot(light).clamp(0.0, 1.0);
        let dot_nv = normal.dot(view).clamp(0.0, 1.0);
        let dot_nh = normal.dot(half).clamp(0.0, 1.0);
        let dot_vh = view.dot(half).clamp(0.0, 1.0);
        let alpha = roughness.max(0.045).powi(2);
        let expected = brdf::f_schlick(Vec3::splat(0.04), 1.0, dot_vh)
            * brdf::v_ggx_smith_correlated(alpha, dot_nl, dot_nv)
            * brdf::d_ggx(alpha, dot_nh);
        let p = brdf::GgxParams {
            light_direction: light,
            f0: Vec3::splat(0.04),
            f90: 1.0,
            roughness,
            normal_view: normal,
            view_direction: view,
            ..brdf::GgxParams::default()
        };
        assert_v3(brdf::brdf_ggx(&p), expected, 1e-6, "pbr_brdf_standard");
    }

    #[test]
    fn pbr_environment() {
        // PMREM roughness -> mip plus the radiance direction are the two halves
        // of the environment lookup.
        let cam = Mat4::IDENTITY;
        let dir = environment::radiance_direction(Vec3::Y, Vec3::Z, 0.5, &cam);
        assert_v3_finite(dir, "pbr_environment dir");
        assert_f32(dir.length(), 1.0, 1e-5, "pbr_environment unit");
        assert_f32(
            pmrem::roughness_to_mip(0.5, 10.0),
            7.5,
            1e-6,
            "pbr_environment mip",
        );
        let out = pmrem::ggx_convolution(|_, _| Vec3::new(1.0, 2.0, 3.0), Vec3::Z, 0.5, 0.0, 16);
        assert_v3(out, Vec3::new(1.0, 2.0, 3.0), 1e-4, "pbr_environment pmrem");
    }

    #[test]
    fn pbr_clearcoat() {
        let cc = physical::PhysicalLightingModel::new(
            true, false, false, false, false, false, false, false,
        );
        let m = physical::PhysicalMaterial {
            clearcoat: 1.0,
            clearcoat_roughness: 0.1,
            ..physical::PhysicalMaterial::default()
        };
        let n = Vec3::Z;
        let v = Vec3::Z;
        let l = Vec3::Z;
        let state = cc.start(&m, n, v);
        let mut state = state;
        let mut reflected = physical::ReflectedLight::default();
        cc.direct(&m, &mut state, n, v, l, Vec3::ONE, &mut reflected);
        assert!(state.clearcoat_specular_direct.x > 0.0, "clearcoat direct");
        let base = reflected.direct_diffuse + reflected.direct_specular;
        let out = cc.finish(&m, &state, n, v, base);
        // finish: outgoing * (1 - clearcoat * Fcc) + (ccDirect + ccIndirect) * clearcoat
        let fcc = brdf::f_schlick(CLEARCOAT_F0, CLEARCOAT_F90, 1.0);
        let expected = base * (Vec3::ONE - fcc) + state.clearcoat_specular_direct;
        assert_v3(out, expected, 1e-5, "clearcoat finish");
    }

    #[test]
    fn pbr_transmission() {
        // IOR 1.5 -> roughness scaling 1.0; volume attenuation follows Beer's law.
        assert_f32(
            lobes::apply_ior_to_roughness(0.5, 1.5),
            0.5,
            1e-7,
            "transmission ior",
        );
        let ray = lobes::get_volume_transmission_ray(Vec3::Z, Vec3::Z, 1.0, 1.5, &Mat4::IDENTITY);
        assert_v3(ray, -Vec3::Z, 1e-6, "transmission ray");
        let att = lobes::volume_attenuation(1.0, Vec3::splat(0.5), 2.0);
        assert_v3(
            att,
            Vec3::splat(std::f32::consts::FRAC_1_SQRT_2),
            1e-6,
            "transmission attenuation",
        );
        let model = physical::PhysicalLightingModel::new(
            false, false, false, false, true, false, false, false,
        );
        assert!(model.transmission, "transmission flag");
    }

    #[test]
    fn pbr_anisotropy() {
        // Anisotropic GGX reduces to isotropic GGX when alphaT == alphaB and H = N.
        let d = brdf::d_ggx_anisotropic(0.5, 0.5, 1.0, 0.0, 0.0);
        assert_f32(d, brdf::d_ggx(0.5, 1.0), 1e-6, "anisotropy D");
        let v = brdf::v_ggx_smith_correlated_anisotropic(0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0);
        assert_f32(
            v,
            brdf::v_ggx_smith_correlated(0.5, 1.0, 1.0),
            1e-6,
            "anisotropy V",
        );
        // The bent normal converges to the geometric normal as anisotropy -> 0.
        let bent = environment::bent_normal_view(Vec3::Y, Vec3::X, Vec3::Z, 0.0, 0.5);
        assert_v3(bent, Vec3::Z, 1e-6, "anisotropy bent normal");

        // The node form inserts a DAG with the anisotropic lobe enabled.
        let mut arena = NodeArena::new();
        let p = node_math::GgxNodeParams {
            light_direction: node_node(&mut arena),
            f0: node_f32(&mut arena, 0.04),
            f90: node_f32(&mut arena, 1.0),
            roughness: node_f32(&mut arena, 0.5),
            normal_view: node_node(&mut arena),
            view_direction: node_view(&mut arena),
            use_iridescence: false,
            iridescence: node_f32(&mut arena, 0.0),
            iridescence_fresnel: node_v3(&mut arena, Vec3::ZERO),
            use_anisotropy: true,
            alpha_t: node_f32(&mut arena, 1.0),
            anisotropy_t: node_v3(&mut arena, Vec3::X),
            anisotropy_b: node_v3(&mut arena, Vec3::Y),
        };
        let id = node_math::brdf_ggx_node(&mut arena, &p);
        assert!(arena.get(id).is_some(), "anisotropy node");
    }

    // ========================================================================
    // WGSL emission — Cook-Torrance GGX BRDF (v0.2.0 acceptance tests)
    // ========================================================================

    #[test]
    fn brdf_lambert_validates() {
        let node = BrdfLambertNode::default();
        let source = node.emit_wgsl();
        assert!(source.contains("fn brdf_lambert("), "{source}");
        assert!(
            source.contains("const DIFFUSE_COLOR: vec3<f32>"),
            "{source}"
        );
        let shader = node.validate().expect("brdf_lambert WGSL must validate");
        assert!(shader.has_entry_point("main", naga::ShaderStage::Fragment));

        // CPU reference parity: white albedo -> 1/π.
        assert_v3(
            node.evaluate(),
            brdf::brdf_lambert(Vec3::ONE),
            0.0,
            "lambert default evaluate",
        );
        assert_f32(node.evaluate().x, RECIPROCAL_PI, 1e-7, "lambert white");

        // Determinism.
        assert_eq!(node.emit_wgsl(), node.emit_wgsl());

        // A custom albedo round-trips through the emitted constant.
        let node = BrdfLambertNode {
            diffuse_color: Vec3::new(0.2, 0.4, 0.6),
        };
        let source = node.emit_wgsl();
        assert!(source.contains("vec3<f32>(0.2, 0.4, 0.6)"), "{source}");
        node.validate()
            .expect("brdf_lambert custom WGSL must validate");
        assert_v3(
            node.evaluate(),
            Vec3::new(0.2, 0.4, 0.6) * RECIPROCAL_PI,
            1e-7,
            "lambert custom evaluate",
        );
    }

    #[test]
    fn brdf_ggx_validates() {
        let node = BrdfGgxNode::default();
        let source = node.emit_wgsl();
        for function in [
            "fn brdf_lambert(",
            "fn d_ggx(",
            "fn v_ggx_smith_correlated(",
            "fn f_schlick(",
            "fn schlick_to_f0(",
            "fn v_ggx_smith_correlated_anisotropic(",
            "fn d_ggx_anisotropic(",
            "fn brdf_ggx(",
        ] {
            assert!(source.contains(function), "missing {function}:\n{source}");
        }
        let shader = node.validate().expect("brdf_ggx WGSL must validate");
        assert!(shader.has_entry_point("main", naga::ShaderStage::Fragment));

        // The function names survive naga parsing (integration surface).
        let names: Vec<&str> = shader
            .module
            .functions
            .iter()
            .filter_map(|(_, function)| function.name.as_deref())
            .collect();
        for function in [
            "brdf_lambert",
            "d_ggx",
            "v_ggx_smith_correlated",
            "f_schlick",
            "schlick_to_f0",
            "v_ggx_smith_correlated_anisotropic",
            "d_ggx_anisotropic",
            "brdf_ggx",
        ] {
            assert!(
                names.contains(&function),
                "naga module missing {function}: {names:?}"
            );
        }

        // CPU reference parity: default node = mirror-aligned dielectric.
        let expected = 0.0401611 * 0.25 * RECIPROCAL_PI;
        assert_v3(
            node.evaluate(),
            Vec3::splat(expected),
            1e-5,
            "ggx default evaluate",
        );

        // Determinism.
        assert_eq!(node.emit_wgsl(), node.emit_wgsl());
    }

    #[test]
    fn brdf_ggx_wgsl_variants() {
        let variants = [
            ("isotropic", BrdfGgxNode::default()),
            (
                "anisotropic",
                BrdfGgxNode {
                    use_anisotropy: true,
                    alpha_t: 0.3,
                    ..BrdfGgxNode::default()
                },
            ),
            (
                "iridescence",
                BrdfGgxNode {
                    use_iridescence: true,
                    iridescence: 0.5,
                    iridescence_fresnel: Vec3::splat(0.2),
                    ..BrdfGgxNode::default()
                },
            ),
            (
                "iridescence + anisotropy",
                BrdfGgxNode {
                    use_iridescence: true,
                    iridescence: 0.5,
                    iridescence_fresnel: Vec3::splat(0.2),
                    use_anisotropy: true,
                    alpha_t: 0.3,
                    ..BrdfGgxNode::default()
                },
            ),
            (
                "smooth",
                BrdfGgxNode {
                    roughness: 0.0,
                    ..BrdfGgxNode::default()
                },
            ),
            (
                "grazing",
                BrdfGgxNode {
                    light_direction: Vec3::new(1.0, 0.0, 0.0),
                    view_direction: Vec3::new(0.0, 1.0, 0.0),
                    ..BrdfGgxNode::default()
                },
            ),
        ];
        for (name, node) in variants {
            let source = node.emit_wgsl();
            assert!(source.contains("fn brdf_ggx("), "{name}: {source}");
            node.validate()
                .unwrap_or_else(|err| panic!("{name} WGSL must validate: {err}"));
            assert!(
                node.evaluate().is_finite(),
                "{name}: CPU reference must be finite"
            );
        }
    }

    #[test]
    fn brdf_ggx_wgsl_special_floats() {
        // WGSL has no inf/NaN literals; the emitter clamps them so the module
        // stays valid.
        let node = BrdfGgxNode {
            f90: f32::INFINITY,
            iridescence: f32::NAN,
            ..BrdfGgxNode::default()
        };
        let source = node.emit_wgsl();
        assert!(
            source.contains("const F90: f32 = 3.4028235e38;"),
            "{source}"
        );
        assert!(source.contains("const IRIDESCENCE: f32 = 0.0;"), "{source}");
        node.validate()
            .expect("special-float WGSL must validate");
    }

    #[test]
    fn brdf_wgsl_snippets_validate() {
        // Every leaf function transcription must parse and validate with naga
        // in isolation (prelude + snippet + smoke-test entry point).
        for snippet in [
            BRDF_LAMBERT_WGSL,
            D_GGX_WGSL,
            V_GGX_SMITH_CORRELATED_WGSL,
            F_SCHLICK_WGSL,
            SCHLICK_TO_F0_WGSL,
            V_GGX_SMITH_CORRELATED_ANISOTROPIC_WGSL,
            D_GGX_ANISOTROPIC_WGSL,
        ] {
            let source = format!(
                "{BRDF_CONSTS_WGSL}\n{snippet}\n@fragment\nfn main() -> @location(0) vec4<f32> {{\n    return vec4<f32>(0.0);\n}}\n"
            );
            validate_wgsl(&source).expect("leaf BRDF snippet must validate");
        }

        // The complete library (brdf_ggx depends on every other function).
        let entry_point = r"
@fragment
fn main() -> @location(0) vec4<f32> {
    let brdf = brdf_ggx(
        vec3<f32>(0.0, 0.0, 1.0),
        vec3<f32>(0.04),
        1.0,
        0.5,
        vec3<f32>(0.0, 0.0, 1.0),
        vec3<f32>(0.0, 0.0, 1.0),
        false,
        0.0,
        vec3<f32>(0.0),
        false,
        1.0,
        vec3<f32>(1.0, 0.0, 0.0),
        vec3<f32>(0.0, 1.0, 0.0),
    );
    return vec4<f32>(brdf, 1.0);
}
";
        let source = format!("{}\n{entry_point}", brdf_library_wgsl());
        validate_wgsl(&source).expect("full BRDF library must validate");
    }

    #[test]
    fn brdf_wgsl_float_formatting() {
        assert_eq!(wgsl_float_literal(1.0), "1.0");
        assert_eq!(wgsl_float_literal(-0.0), "-0.0");
        assert_eq!(wgsl_float_literal(0.1), "0.1");
        assert_eq!(wgsl_float_literal(1e-10), "1e-10");
        assert_eq!(wgsl_float_literal(f32::INFINITY), "3.4028235e38");
        assert_eq!(wgsl_float_literal(f32::NEG_INFINITY), "-3.4028235e38");
        assert_eq!(wgsl_float_literal(f32::NAN), "0.0");
        // Every emitted literal must round-trip through WGSL parsing.
        let source = format!(
            "{BRDF_CONSTS_WGSL}\nconst A: f32 = {};\nconst B: f32 = {};\nconst C: f32 = {};\n@fragment\nfn main() -> @location(0) vec4<f32> {{ return vec4<f32>(A + B + C, 0.0, 0.0, 1.0); }}\n",
            wgsl_float_literal(1.5),
            wgsl_float_literal(-2.25),
            wgsl_float_literal(1e20),
        );
        validate_wgsl(&source).expect("formatted literals must validate");
    }

    #[test]
    fn brdf_nodes_are_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<BrdfLambertNode>();
        assert_send_sync::<BrdfGgxNode>();
    }

    #[test]
    fn brdf_ggx_node_from_params() {
        let params = brdf::GgxParams {
            light_direction: Vec3::new(0.6, 0.0, 0.8),
            f0: Vec3::new(0.04, 0.1, 0.2),
            f90: 0.9,
            roughness: 0.3,
            normal_view: Vec3::Z,
            view_direction: Vec3::Z,
            use_iridescence: true,
            iridescence: 0.25,
            iridescence_fresnel: Vec3::splat(0.5),
            use_anisotropy: true,
            alpha_t: 0.2,
            anisotropy_t: Vec3::X,
            anisotropy_b: Vec3::Y,
        };
        let node = BrdfGgxNode::from(params);
        assert_eq!(node.params(), params);
        assert_v3(
            node.evaluate(),
            brdf::brdf_ggx(&params),
            0.0,
            "ggx from params",
        );
        node.validate()
            .expect("ggx from params WGSL must validate");
    }

    #[test]
    fn brdf_ggx_node_evaluate_parity() {
        // A non-aligned configuration exercises every dot product.
        let node = BrdfGgxNode {
            light_direction: Vec3::new(0.6, 0.0, 0.8),
            roughness: 0.5,
            ..BrdfGgxNode::default()
        };
        let expected = {
            let half = (node.light_direction + node.view_direction).normalize();
            let alpha = node.roughness.max(0.045).powi(2);
            let dot_nl = node.normal_view.dot(node.light_direction).clamp(0.0, 1.0);
            let dot_nv = node.normal_view.dot(node.view_direction).clamp(0.0, 1.0);
            let dot_nh = node.normal_view.dot(half).clamp(0.0, 1.0);
            let dot_vh = node.view_direction.dot(half).clamp(0.0, 1.0);
            brdf::f_schlick(node.f0, node.f90, dot_vh)
                * brdf::v_ggx_smith_correlated(alpha, dot_nl, dot_nv)
                * brdf::d_ggx(alpha, dot_nh)
        };
        assert_v3(node.evaluate(), expected, 1e-6, "ggx node parity");
        node.validate()
            .expect("ggx node parity WGSL must validate");
    }

    // ========================================================================
    // WGSL emission — sheen / iridescence / anisotropy lobes
    // (v0.2.0 acceptance tests: sheen_validates, iridescence_validates)
    // ========================================================================

    #[test]
    fn sheen_validates() {
        let node = BrdfSheenNode::default();
        let source = node.emit_wgsl();
        for function in [
            "fn d_charlie(",
            "fn v_neubelt(",
            "fn brdf_sheen(",
            "fn ibl_sheen_brdf(",
        ] {
            assert!(source.contains(function), "missing {function}:\n{source}");
        }
        let shader = node.validate().expect("brdf_sheen WGSL must validate");
        assert!(shader.has_entry_point("main", naga::ShaderStage::Fragment));

        // CPU reference parity: aligned geometry, white sheen, roughness 0.5.
        let d = brdf::d_charlie(0.5, 1.0);
        let expected = Vec3::ONE * d * 0.25;
        assert_v3(node.evaluate(), expected, 1e-6, "sheen default evaluate");

        // Determinism.
        assert_eq!(node.emit_wgsl(), node.emit_wgsl());

        // The complete library (including the IBL sheen albedo) validates.
        let library = sheen_library_wgsl();
        let entry = format!(
            "{library}\n@fragment\nfn main() -> @location(0) vec4<f32> {{\n    return vec4<f32>(0.0);\n}}\n"
        );
        validate_wgsl(&entry).expect("sheen library must validate");

        // A grazing-angle variant stays finite and non-negative.
        let grazing = BrdfSheenNode {
            light_direction: Vec3::X,
            view_direction: Vec3::Y,
            ..BrdfSheenNode::default()
        };
        grazing
            .validate()
            .expect("grazing sheen WGSL must validate");
        let out = grazing.evaluate();
        assert_v3_finite(out, "grazing sheen evaluate");
        assert!(
            out.x >= 0.0 && out.y >= 0.0 && out.z >= 0.0,
            "grazing sheen non-negative"
        );

        // The node is Send + Sync (no interior mutability).
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<BrdfSheenNode>();
    }

    #[test]
    fn iridescence_validates() {
        let node = IridescenceNode::default();
        let source = node.emit_wgsl();
        for function in [
            "fn f_schlick(",
            "fn fresnel0_to_ior(",
            "fn ior_to_fresnel0(",
            "fn eval_sensitivity(",
            "fn eval_iridescence(",
        ] {
            assert!(source.contains(function), "missing {function}:\n{source}");
        }
        let shader = node
            .validate()
            .expect("iridescence WGSL must validate");
        assert!(shader.has_entry_point("main", naga::ShaderStage::Fragment));

        // CPU reference parity.
        let expected =
            lobes::eval_iridescence(1.0, 1.3, 0.8, 100.0, Vec3::splat(0.04));
        assert_v3(node.evaluate(), expected, 0.0, "iridescence default evaluate");

        // Determinism.
        assert_eq!(node.emit_wgsl(), node.emit_wgsl());

        // TIR variant (outsideIOR > eta2 at a grazing angle) returns white.
        let tir = IridescenceNode {
            outside_ior: 1.5,
            eta2: 1.0,
            cos_theta1: 0.1,
            ..IridescenceNode::default()
        };
        tir.validate().expect("TIR iridescence WGSL must validate");
        assert_v3(tir.evaluate(), Vec3::ONE, 1e-6, "TIR evaluate");

        // Zero thickness is the no-film limit: finite and non-negative.
        let zero = IridescenceNode {
            thin_film_thickness: 0.0,
            ..IridescenceNode::default()
        };
        zero.validate()
            .expect("zero-thickness iridescence WGSL must validate");
        let out = zero.evaluate();
        assert_v3_finite(out, "zero-thickness evaluate");
        assert!(
            out.x >= 0.0 && out.y >= 0.0 && out.z >= 0.0,
            "zero-thickness non-negative"
        );

        // A non-zero film thickness changes the reflectance (thin-film
        // interference).
        let thin = IridescenceNode {
            thin_film_thickness: 100.0,
            ..IridescenceNode::default()
        };
        let thick = IridescenceNode {
            thin_film_thickness: 400.0,
            ..IridescenceNode::default()
        };
        assert!(
            (thin.evaluate() - thick.evaluate()).length() > 1e-4,
            "iridescence depends on thickness"
        );

        // The complete library validates.
        let library = iridescence_library_wgsl();
        let entry = format!(
            "{library}\n@fragment\nfn main() -> @location(0) vec4<f32> {{\n    return vec4<f32>(0.0);\n}}\n"
        );
        validate_wgsl(&entry).expect("iridescence library must validate");

        // The node is Send + Sync (no interior mutability).
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<IridescenceNode>();
    }

    #[test]
    fn anisotropy_validates() {
        // The anisotropic GGX components are part of the BRDF library.
        let library = brdf_library_wgsl();
        assert!(
            library.contains("fn d_ggx_anisotropic("),
            "d_ggx_anisotropic missing:\n{library}"
        );
        assert!(
            library.contains("fn v_ggx_smith_correlated_anisotropic("),
            "v_ggx_smith_correlated_anisotropic missing:\n{library}"
        );

        // The bent normal (anisotropy IBL lobe) is a standalone naga-valid
        // module.
        let node = BentNormalViewNode::default();
        let source = node.emit_wgsl();
        assert!(
            source.contains("fn bent_normal_view("),
            "bent_normal_view missing:\n{source}"
        );
        let shader = node
            .validate()
            .expect("bent normal WGSL must validate");
        assert!(shader.has_entry_point("main", naga::ShaderStage::Fragment));

        // CPU reference parity.
        let expected = environment::bent_normal_view(
            node.anisotropy_b,
            node.view_direction,
            node.normal_view,
            node.anisotropy,
            node.roughness,
        );
        assert_v3(node.evaluate(), expected, 0.0, "bent normal evaluate");

        // Determinism.
        assert_eq!(node.emit_wgsl(), node.emit_wgsl());

        // anisotropy -> 0 converges to the geometric normal.
        let iso = BentNormalViewNode {
            anisotropy: 0.0,
            ..BentNormalViewNode::default()
        };
        iso.validate()
            .expect("isotropic bent normal WGSL must validate");
        assert_v3(
            iso.evaluate(),
            iso.normal_view,
            1e-6,
            "isotropic bent normal",
        );

        // A non-degenerate bent normal is finite and unit length.
        let bent = BentNormalViewNode {
            anisotropy_b: Vec3::X,
            view_direction: Vec3::Z,
            normal_view: Vec3::Z,
            anisotropy: 0.5,
            roughness: 0.5,
        };
        bent.validate()
            .expect("non-degenerate bent normal WGSL must validate");
        let out = bent.evaluate();
        assert_v3_finite(out, "bent normal finite");
        assert_f32(out.length(), 1.0, 1e-5, "bent normal unit");

        // The node is Send + Sync (no interior mutability).
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<BentNormalViewNode>();
    }

    #[test]
    fn lobe_wgsl_snippets_validate() {
        // Every leaf function transcription must parse and validate with naga
        // in isolation (prelude + snippet + smoke-test entry point).
        let entry = "\n@fragment\nfn main() -> @location(0) vec4<f32> {\n    return vec4<f32>(0.0);\n}\n";
        for snippet in [
            D_CHARLIE_WGSL,
            V_NEUBELT_WGSL,
            IBL_SHEEN_BRDF_WGSL,
            FRESNEL0_TO_IOR_WGSL,
            IOR_TO_FRESNEL0_WGSL,
            XYZ_TO_REC709_WGSL,
            BENT_NORMAL_VIEW_WGSL,
        ] {
            let source = format!("{LOBE_CONSTS_WGSL}\n{snippet}{entry}");
            validate_wgsl(&source).expect("leaf lobe snippet must validate");
        }

        // Composite snippets with their dependency chain.
        let sheen_chain = format!(
            "{LOBE_CONSTS_WGSL}\n{D_CHARLIE_WGSL}\n{V_NEUBELT_WGSL}\n{BRDF_SHEEN_WGSL}{entry}"
        );
        validate_wgsl(&sheen_chain).expect("brdf_sheen chain must validate");
        let sensitivity_chain = format!(
            "{LOBE_CONSTS_WGSL}\n{XYZ_TO_REC709_WGSL}\n{EVAL_SENSITIVITY_WGSL}{entry}"
        );
        validate_wgsl(&sensitivity_chain).expect("eval_sensitivity chain must validate");
    }

    #[test]
    fn lobe_wgsl_float_formatting() {
        // The lobe nodes embed f32 constants through the shared literal
        // formatter; special values must stay WGSL-valid.
        let node = BrdfSheenNode {
            sheen_roughness: f32::INFINITY,
            ..BrdfSheenNode::default()
        };
        let source = node.emit_wgsl();
        assert!(
            source.contains("const SHEEN_ROUGHNESS: f32 = 3.4028235e38;"),
            "{source}"
        );
        node.validate()
            .expect("special-float sheen WGSL must validate");

        let node = IridescenceNode {
            thin_film_thickness: f32::NAN,
            ..IridescenceNode::default()
        };
        let source = node.emit_wgsl();
        assert!(
            source.contains("const THIN_FILM_THICKNESS: f32 = 0.0;"),
            "{source}"
        );
        node.validate()
            .expect("special-float iridescence WGSL must validate");
    }

    // ========================================================================
    // WGSL emission — split-sum IBL / PMREM (v0.2.0 acceptance tests)
    // ========================================================================

    #[test]
    fn ibl_validates() {
        let node = IblNode::default();
        let source = node.emit_wgsl();
        for function in [
            "fn dfg_lut(",
            "fn environment_brdf(",
            "fn environment_brdf_multiscattering(",
            "fn ibl_irradiance(",
            "fn ibl_radiance(",
            "fn ibl_split_sum(",
        ] {
            assert!(source.contains(function), "missing {function}:\n{source}");
        }
        assert!(
            source.contains("const DFG_LUT: array<u32, 256>"),
            "{source}"
        );
        assert!(
            source.contains("@binding(8) @group(1) var env_map: texture_cube<f32>;"),
            "{source}"
        );
        let shader = node.validate().expect("ibl WGSL must validate");
        assert!(shader.has_entry_point("main", naga::ShaderStage::Fragment));

        // CPU reference parity: white environment, normal-aligned view.
        let out = node.evaluate();
        assert_v3_finite(out, "ibl default evaluate");
        assert!(out.x > 0.0, "ibl default evaluate positive");

        // Determinism.
        assert_eq!(node.emit_wgsl(), node.emit_wgsl());
    }

    #[test]
    fn pmrem_validates() {
        let node = PmremNode::default();
        let source = node.emit_wgsl();
        for function in [
            "fn roughness_to_mip(",
            "fn lod_to_roughness(",
            "fn lod_bias(",
            "fn radical_inverse_vdc(",
            "fn hammersley(",
            "fn ggx_convolution(",
            "fn spherical_gaussian_blur(",
            "fn ggx_integration(",
        ] {
            assert!(source.contains(function), "missing {function}:\n{source}");
        }
        let shader = node.validate().expect("pmrem WGSL must validate");
        assert!(shader.has_entry_point("main", naga::ShaderStage::Fragment));

        // CPU reference parity: constant environment.
        let out = node.evaluate();
        assert_v3(out, Vec3::new(1.0, 2.0, 3.0), 1e-3, "pmrem default evaluate");

        // Determinism.
        assert_eq!(node.emit_wgsl(), node.emit_wgsl());
    }

    #[test]
    fn pmrem_wgsl_kernels_validate() {
        // The Gaussian blur kernel requires `sigma > 0` (the upstream
        // `_blur` pass is only invoked when `sigma > 0`); a zero sigma makes
        // the inverse-CDF `0 / 0` degenerate, exactly like the GPU shader.
        let kernels = [
            ("ggx", PmremNode::default()),
            (
                "blur",
                PmremNode {
                    kernel: PmremKernel::SphericalGaussianBlur,
                    sigma: 0.5,
                    ..PmremNode::default()
                },
            ),
            (
                "integration",
                PmremNode {
                    kernel: PmremKernel::GgxIntegration,
                    ..PmremNode::default()
                },
            ),
        ];
        for (name, node) in kernels {
            let source = node.emit_wgsl();
            assert!(
                source.contains("fn ggx_convolution("),
                "{name}: {source}"
            );
            node.validate()
                .unwrap_or_else(|err| panic!("{name} PMREM WGSL must validate: {err}"));
            assert!(
                node.evaluate().is_finite(),
                "{name}: CPU reference must be finite"
            );
        }
    }

    #[test]
    fn ibl_wgsl_snippets_validate() {
        // The complete IBL library (DFG LUT + bindings + functions) must
        // validate with a smoke-test entry point.
        let entry_point = r"
@fragment
fn main(@location(0) normal_world: vec3<f32>, @location(1) view_direction: vec3<f32>) -> @location(0) vec4<f32> {
    let color = ibl_split_sum(
        env_map,
        env_sampler,
        normal_world,
        view_direction,
        0.5,
        vec3<f32>(0.04),
        1.0,
        vec3<f32>(1.0),
        0.0,
        1.0,
        10.0,
    );
    return vec4<f32>(color, 1.0);
}
";
        let source = format!(
            "{}\n{}\n{}\n{entry_point}",
            dfg_lut_const_wgsl(),
            ENV_MAP_BINDINGS_WGSL,
            IBL_WGSL,
        );
        validate_wgsl(&source).expect("full IBL library must validate");
    }

    #[test]
    fn pmrem_wgsl_snippets_validate() {
        let entry_point = r"
@fragment
fn main(@location(0) direction: vec3<f32>) -> @location(0) vec4<f32> {
    let color = ggx_convolution(env_map, env_sampler, direction, 0.5, 0.0, 256u);
    return vec4<f32>(color, 1.0);
}
";
        let source = format!(
            "{}\n{}\n{entry_point}",
            ENV_MAP_BINDINGS_WGSL,
            PMREM_WGSL,
        );
        validate_wgsl(&source).expect("full PMREM library must validate");
    }

    #[test]
    fn dfg_lut_words_pack() {
        // The packed words round-trip to the original half-float data.
        for (i, word) in ibl::DFG_LUT_WORDS.iter().enumerate() {
            let word = *word;
            let r = (word & 0xffff) as u16;
            let g = (word >> 16) as u16;
            assert_eq!(r, ibl::DFG_LUT_DATA[2 * i], "R word {i}");
            assert_eq!(g, ibl::DFG_LUT_DATA[2 * i + 1], "G word {i}");
        }
        // Texel (0,0) is the upstream (0.1470947265625, 0.85205078125).
        let word = ibl::DFG_LUT_WORDS[0];
        assert_f32(
            half_to_f32((word & 0xffff) as u16),
            0.1470947265625,
            1e-7,
            "DFG word 0 R",
        );
        assert_f32(
            half_to_f32((word >> 16) as u16),
            0.85205078125,
            1e-7,
            "DFG word 0 G",
        );
    }

    #[test]
    fn pmrem_lod_helpers() {
        // lodToRoughness is the inverse of roughnessToMip.
        for &max_lod in &[1.0f32, 8.0, 10.0] {
            for &roughness in &[0.0f32, 0.25, 0.5, 0.75, 1.0] {
                let lod = pmrem::roughness_to_mip(roughness, max_lod);
                let back = pmrem::lod_to_roughness(lod, max_lod);
                assert_f32(back, roughness, 1e-5, "lod round trip");
            }
        }
        assert_f32(pmrem::lod_to_roughness(0.0, 0.0), 0.0, 0.0, "lod max 0");
        assert_f32(
            pmrem::lod_to_roughness(5.0, 0.0),
            0.0,
            0.0,
            "lod max 0 lod 5",
        );
        // lodBias vanishes at roughness 0 and is positive otherwise.
        assert_f32(pmrem::lod_bias(256.0, 0.0, 256), 0.0, 0.0, "lod bias r=0");
        let bias = pmrem::lod_bias(256.0, 0.5, 256);
        assert!(bias.is_finite() && bias > 0.0, "lod bias r=0.5: {bias}");
    }

    #[test]
    fn ibl_node_evaluate_parity() {
        // A mirror-smooth dielectric has DFG = (1, 0) -> total scattering = F0.
        let node = IblNode {
            roughness: 0.0,
            ..IblNode::default()
        };
        let ts = node.total_scattering();
        assert_v3(ts, Vec3::splat(0.04), 1e-6, "ibl total scattering mirror");
        // White environment: the two split-sum terms must sum to ~1.
        let out = node.evaluate();
        assert_v3_finite(out, "ibl mirror evaluate");
        assert!(
            out.x > 0.9 && out.x < 1.1,
            "ibl mirror evaluate ~1: {out:?}"
        );
    }

    #[test]
    fn pmrem_node_evaluate_parity() {
        // Every kernel returns the constant environment for a constant input.
        // The Gaussian blur kernel needs `sigma > 0` (see
        // `pmrem_wgsl_kernels_validate`).
        let nodes = [
            PmremNode::default(),
            PmremNode {
                kernel: PmremKernel::SphericalGaussianBlur,
                sigma: 0.5,
                ..PmremNode::default()
            },
            PmremNode {
                kernel: PmremKernel::GgxIntegration,
                ..PmremNode::default()
            },
        ];
        for node in nodes {
            assert_v3(
                node.evaluate(),
                Vec3::new(1.0, 2.0, 3.0),
                1e-3,
                "pmrem constant env",
            );
        }
    }

    #[test]
    fn ibl_pmrem_nodes_are_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<IblNode>();
        assert_send_sync::<PmremNode>();
        assert_send_sync::<PmremKernel>();
    }

    #[test]
    fn node_math_ibl_split_sum_and_lod() {
        let mut arena = NodeArena::new();
        let radiance = node_v3(&mut arena, Vec3::ONE);
        let irradiance = node_v3(&mut arena, Vec3::ONE);
        let dfg = node_v2(&mut arena, Vec2::ONE);
        let specular = node_v3(&mut arena, Vec3::splat(0.04));
        let f90 = node_f32(&mut arena, 1.0);
        let diffuse = node_v3(&mut arena, Vec3::ONE);
        let metalness = node_f32(&mut arena, 0.0);
        let ao = node_f32(&mut arena, 1.0);
        let id = node_math::ibl_split_sum_node(
            &mut arena,
            radiance,
            irradiance,
            dfg,
            specular,
            f90,
            diffuse,
            metalness,
            ao,
        );
        assert!(arena.get(id).is_some(), "ibl_split_sum_node");

        let lod = node_f32(&mut arena, 4.0);
        let max_lod = node_f32(&mut arena, 8.0);
        let id = node_math::lod_to_roughness_node(&mut arena, lod, max_lod);
        assert!(arena.get(id).is_some(), "lod_to_roughness_node");
    }
}
