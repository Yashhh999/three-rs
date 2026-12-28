//! `LightProbe` — 1:1 Rust port of Three.js r188 `src/lights/LightProbe.js`.
//!
//! Light probes are an alternative way of adding light to a 3D scene. Unlike
//! classical light sources (e.g. directional, point or spot lights), light
//! probes do not emit light. Instead they store information about light
//! passing through 3D space, encoded as third-order spherical harmonics
//! (see [`SphericalHarmonics3`]).
//!
//! # Deprecation
//!
//! **Deprecated since r188.** Upstream `LightProbe` is no longer evaluated by
//! `WebGLRenderer` or `WebGPURenderer`, so adding one to a scene has no effect.
//! Use `LightProbeGrid` or `Scene.environment` instead. The type is kept for
//! 1:1 API parity.
//!
//! Upstream's constructor emits a `warnOnce` deprecation warning. A pure-data
//! crate has no global once-warning facility, so the deprecation is documented
//! here instead.
//!
//! # Numerical parity
//!
//! * Defaults: `sh = SphericalHarmonics3::new()` (all-zero coefficients) and
//!   `intensity = 1`.
//! * [`LightProbe::copy`] mirrors upstream `LightProbe.copy(source, recursive)`:
//!   the spherical harmonics are deep-copied.
//! * Upstream `Light` is constructed with an `undefined` color, which
//!   `Color` normalizes to white; [`Light::color`] therefore returns white.
//!
//! # Extensions
//!
//! * [`LightProbe::new_with`] is a Rust-friendly constructor for the two
//!   upstream constructor arguments.
//! * Upstream `toJSON` is not ported: the frozen contract does not specify a
//!   serialization surface and `serde_json` is not a dependency of this crate.

#![allow(clippy::trivially_copy_pass_by_ref)] // JS-style `&self` API.
#![allow(clippy::missing_const_for_fn)] // Parity beats `const` where harmonics are involved.
#![allow(clippy::float_cmp)] // 1:1 JS parity requires exact `==` comparisons.
#![allow(clippy::imprecise_flops)] // Mirror the JS source bit-for-bit.
#![allow(clippy::suboptimal_flops)] // `4.0 * PI` etc. mirror the JS source.
#![allow(clippy::unreadable_literal)] // Hex color triplets (0xff0000) are the domain language.

use std::any::Any;

use three_math::{Color, SphericalHarmonics3};

use crate::light::{DEFAULT_INTENSITY, Light};

/// A light probe: spherical-harmonics-encoded lighting information.
///
/// Light probes do not emit light; they store information about light passing
/// through 3D space. The [`sh`](LightProbe::sh) field holds the nine
/// third-order spherical-harmonics coefficients and
/// [`intensity`](LightProbe::intensity) scales the result.
///
/// **Deprecated since r188.** Use `LightProbeGrid` or `Scene.environment`
/// instead.
///
/// ```rust
/// use three_lights::LightProbe;
/// use three_math::{SphericalHarmonics3, Vector3};
///
/// let mut sh = SphericalHarmonics3::new();
/// sh.coefficients[0] = Vector3::new(1.0, 1.0, 1.0);
/// let probe = LightProbe::new_with(sh, 2.0);
/// assert_eq!(probe.intensity, 2.0);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct LightProbe {
    /// The spherical harmonics which represent encoded lighting information.
    pub sh: SphericalHarmonics3,
    /// The light's strength/intensity.
    pub intensity: f32,
    /// Whether the light is visible.
    ///
    /// Upstream this is an `Object3D` property; it lives on the light payload
    /// here so the renderer can sync it onto the `Object3D` node.
    pub visible: bool,
}

impl LightProbe {
    /// The Three.js `type` string: `"LightProbe"`.
    pub const TYPE: &str = "LightProbe";

    /// Constructs a light probe with the upstream defaults.
    ///
    /// All-zero spherical harmonics, intensity `1` and the probe visible.
    #[must_use]
    pub fn new() -> Self {
        Self::new_with(SphericalHarmonics3::new(), DEFAULT_INTENSITY)
    }

    /// Constructs a light probe with explicit spherical harmonics and intensity.
    ///
    /// * `sh` — the spherical harmonics encoding the lighting information.
    /// * `intensity` — the light's strength/intensity (upstream default `1`).
    #[must_use]
    pub fn new_with(sh: SphericalHarmonics3, intensity: f32) -> Self {
        Self {
            sh,
            intensity,
            visible: true,
        }
    }

    /// Type-testing flag, mirroring upstream `isLightProbe` (always `true`).
    #[must_use]
    pub fn is_light_probe(&self) -> bool {
        true
    }

    /// Copies the values of `source` into this light probe.
    ///
    /// Mirrors upstream `LightProbe.copy(source, recursive)`: the spherical
    /// harmonics are deep-copied, so the two probes never share state. Returns
    /// `&mut self` for chaining.
    pub fn copy_from(&mut self, source: &Self) -> &mut Self {
        self.sh = source.sh.clone();
        self.intensity = source.intensity;
        self.visible = source.visible;
        self
    }

    /// Alias of [`LightProbe::copy_from`], mirroring the upstream method name
    /// `LightProbe.copy(source, recursive)`.
    pub fn copy(&mut self, source: &Self) -> &mut Self {
        self.copy_from(source)
    }
}

impl Default for LightProbe {
    /// Returns [`LightProbe::new`].
    fn default() -> Self {
        Self::new()
    }
}

impl Light for LightProbe {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn color(&self) -> Color {
        // Upstream constructs `Light` with an `undefined` color, which
        // `Color` normalizes to white.
        Color::new()
    }

    fn intensity(&self) -> f32 {
        self.intensity
    }

    fn cast_shadow(&self) -> bool {
        // Light probes do not emit light and never cast shadows.
        false
    }

    fn is_visible(&self) -> bool {
        self.visible
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use three_math::Vector3;

    #[test]
    fn light_probe_defaults() {
        let probe = LightProbe::new();
        assert_eq!(probe.intensity, 1.0);
        assert!(probe.visible);
        assert_eq!(LightProbe::TYPE, "LightProbe");
        assert!(probe.is_light_probe());
        assert_eq!(LightProbe::default(), probe);

        // All nine SH coefficients default to zero.
        for coefficient in probe.sh.coefficients.iter() {
            assert_eq!(*coefficient, Vector3::ZERO);
        }
    }

    #[test]
    fn light_probe_sh_intensity() {
        let mut sh = SphericalHarmonics3::new();
        sh.coefficients[0] = Vector3::new(1.0, 2.0, 3.0);
        sh.coefficients[1] = Vector3::new(4.0, 5.0, 6.0);
        sh.coefficients[8] = Vector3::new(7.0, 8.0, 9.0);

        let probe = LightProbe::new_with(sh, 2.5);
        assert_eq!(probe.intensity, 2.5);
        assert_eq!(probe.sh.coefficients[0], Vector3::new(1.0, 2.0, 3.0));
        assert_eq!(probe.sh.coefficients[1], Vector3::new(4.0, 5.0, 6.0));
        assert_eq!(probe.sh.coefficients[8], Vector3::new(7.0, 8.0, 9.0));
        assert!(probe.visible);

        // Direct field mutation is the upstream idiom.
        let mut probe = LightProbe::new();
        probe.intensity = 0.5;
        probe.sh.coefficients[0] = Vector3::new(0.25, 0.5, 0.75);
        assert_eq!(probe.intensity, 0.5);
        assert_eq!(probe.sh.coefficients[0], Vector3::new(0.25, 0.5, 0.75));
    }

    #[test]
    fn light_probe_copy_deep_copies_sh() {
        let mut sh = SphericalHarmonics3::new();
        sh.coefficients[0] = Vector3::new(1.0, 0.0, 0.0);
        let mut source = LightProbe::new_with(sh, 3.0);
        source.visible = false;

        let mut target = LightProbe::new();
        target.copy_from(&source);
        assert_eq!(target, source);

        // The upstream-named alias behaves identically.
        let mut alias = LightProbe::new();
        alias.copy(&source);
        assert_eq!(alias, source);

        // The SH is deep-copied: mutating the source does not affect the copy.
        source.sh.coefficients[0] = Vector3::new(9.0, 9.0, 9.0);
        assert_eq!(source.sh.coefficients[0], Vector3::new(9.0, 9.0, 9.0));
        assert_eq!(target.sh.coefficients[0], Vector3::new(1.0, 0.0, 0.0));
    }

    #[test]
    fn light_probe_trait_object() {
        let probe = LightProbe::new();
        let trait_obj: &dyn Light = &probe;
        // Upstream constructs `Light` with an `undefined` color -> white.
        assert_eq!(trait_obj.color(), Color::WHITE);
        assert_eq!(trait_obj.intensity(), 1.0);
        assert!(!trait_obj.cast_shadow());
        assert!(trait_obj.is_visible());
        assert!(trait_obj.as_any().is::<LightProbe>());

        let mut probe = LightProbe::new();
        probe.intensity = 4.0;
        let trait_obj: &mut dyn Light = &mut probe;
        assert_eq!(trait_obj.intensity(), 4.0);
        assert!(trait_obj.as_any_mut().is::<LightProbe>());
    }

    #[test]
    fn light_probe_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<LightProbe>();
    }
}
