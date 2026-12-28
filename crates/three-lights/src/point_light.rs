//! `PointLight` — 1:1 Rust port of Three.js r188 `src/lights/PointLight.js`.
//!
//! A point light emits from a single point in all directions, like a bare
//! lightbulb. It can cast shadows; the shadow configuration lives in
//! [`PointLightShadow`].
//!
//! # Numerical parity
//!
//! * Defaults: `distance = 0` (no limit) and `decay = 2` (inverse-square
//!   falloff). A `distance` of `0` means the light attenuates according to the
//!   inverse-square law to infinite distance.
//! * [`PointLight::power`] is the luminous power in lumens (lm). For an
//!   isotropic source, `power = 4π * intensity`.
//! * [`PointLight::copy`] mirrors upstream `PointLight.copy(source, recursive)`:
//!   the shadow configuration is deep-cloned.
//!
//! # Extensions
//!
//! * [`PointLight::new_with`] is a Rust-friendly constructor for the four
//!   upstream constructor arguments.
//! * `cast_shadow` and `visible` live on the light payload (upstream they are
//!   `Object3D` properties); the renderer syncs them onto the `Object3D` node.
//! * [`PointLight::dispose`] is a no-op: `three-lights` is a pure-data crate and
//!   GPU resources are owned by the renderer's shadow-map atlas.
//! * Upstream `toJSON` is not ported: the frozen contract does not specify a
//!   serialization surface and `serde_json` is not a dependency of this crate.

#![allow(clippy::trivially_copy_pass_by_ref)] // JS-style `&self` API.
#![allow(clippy::missing_const_for_fn)] // Parity beats `const` where shadows are involved.
#![allow(clippy::float_cmp)] // 1:1 JS parity requires exact `==` comparisons.
#![allow(clippy::imprecise_flops)] // Mirror the JS source bit-for-bit.
#![allow(clippy::suboptimal_flops)] // `4.0 * PI` etc. mirror the JS source.
#![allow(clippy::unreadable_literal)] // Hex color triplets (0xff0000) are the domain language.

use std::any::Any;
use std::f32::consts::PI;

use three_math::Color;

use crate::light::{DEFAULT_INTENSITY, Light};
use crate::point_shadow::PointLightShadow;

/// A light that gets emitted from a single point in all directions.
///
/// A common use case is to replicate the light emitted from a bare lightbulb.
/// The light's color and intensity are measured in candela (cd); the
/// [`distance`](PointLight::distance) and [`decay`](PointLight::decay) fields
/// control the distance falloff.
///
/// ```rust
/// use three_lights::PointLight;
/// use three_math::Color;
///
/// let light = PointLight::new_with(Color::new_hex(0xff0000), 1.0, 100.0, 2.0);
/// assert_eq!(light.distance, 100.0);
/// assert_eq!(light.decay, 2.0);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct PointLight {
    /// The light's color.
    pub color: Color,
    /// The light's strength/intensity measured in candela (cd).
    pub intensity: f32,
    /// Maximum range of the light. `0` means no limit.
    ///
    /// When `distance` is zero the light attenuates according to the
    /// inverse-square law to infinite distance. When it is non-zero the light
    /// attenuates according to the inverse-square law until near the distance
    /// cutoff, where it then attenuates quickly and smoothly to zero.
    pub distance: f32,
    /// The exponent of the light's distance falloff (`1 / distance^decay`).
    ///
    /// The default `2` gives physically correct inverse-square falloff and
    /// should not be changed in the context of physically-correct rendering.
    pub decay: f32,
    /// Whether the light casts shadows.
    ///
    /// Upstream this is an `Object3D` property; it lives on the light payload
    /// here so the renderer can sync it onto the `Object3D` node.
    pub cast_shadow: bool,
    /// Whether the light is visible.
    ///
    /// Upstream this is an `Object3D` property; it lives on the light payload
    /// here so the renderer can sync it onto the `Object3D` node.
    pub visible: bool,
    /// The light's shadow configuration.
    pub shadow: PointLightShadow,
}

impl PointLight {
    /// The Three.js `type` string: `"PointLight"`.
    pub const TYPE: &str = "PointLight";

    /// Constructs a point light with the upstream defaults.
    ///
    /// Color white, intensity `1`, distance `0` (no limit), decay `2`,
    /// shadows disabled and the light visible.
    #[must_use]
    pub fn new() -> Self {
        Self::new_with(Color::new(), DEFAULT_INTENSITY, 0.0, 2.0)
    }

    /// Constructs a point light with explicit parameters.
    ///
    /// * `color` — the light's color (upstream default `0xffffff`).
    /// * `intensity` — the light's strength in candela (upstream default `1`).
    /// * `distance` — maximum range, `0` means no limit (upstream default `0`).
    /// * `decay` — the distance-falloff exponent (upstream default `2`).
    #[must_use]
    pub fn new_with(color: Color, intensity: f32, distance: f32, decay: f32) -> Self {
        Self {
            color,
            intensity,
            distance,
            decay,
            cast_shadow: false,
            visible: true,
            shadow: PointLightShadow::new(),
        }
    }

    /// Type-testing flag, mirroring upstream `isPointLight` (always `true`).
    #[must_use]
    pub fn is_point_light(&self) -> bool {
        true
    }

    /// The light's luminous power in lumens (lm).
    ///
    /// For an isotropic light source, luminous power (lm) is
    /// `4π * luminous intensity (cd)`.
    #[must_use]
    pub fn power(&self) -> f32 {
        self.intensity * 4.0 * PI
    }

    /// Sets the light's intensity from a desired luminous power in lumens.
    ///
    /// Mirrors upstream `pointLight.power = power`.
    pub fn set_power(&mut self, power: f32) {
        self.intensity = power / (4.0 * PI);
    }

    /// Copies the values of `source` into this light.
    ///
    /// Mirrors upstream `PointLight.copy(source, recursive)`: the shadow
    /// configuration is deep-cloned, so the two lights never share state.
    /// Returns `&mut self` for chaining.
    pub fn copy_from(&mut self, source: &Self) -> &mut Self {
        self.color = source.color;
        self.intensity = source.intensity;
        self.distance = source.distance;
        self.decay = source.decay;
        self.cast_shadow = source.cast_shadow;
        self.visible = source.visible;
        self.shadow = source.shadow.clone();
        self
    }

    /// Alias of [`PointLight::copy_from`], mirroring the upstream method name
    /// `PointLight.copy(source, recursive)`.
    pub fn copy(&mut self, source: &Self) -> &mut Self {
        self.copy_from(source)
    }

    /// Frees the resources held by this light.
    ///
    /// No-op: `three-lights` is a pure-data crate, so GPU resources are owned
    /// by the renderer's shadow-map atlas. Kept for upstream API parity
    /// (`PointLight.dispose()`).
    pub fn dispose(&mut self) {}
}

impl Default for PointLight {
    /// Returns [`PointLight::new`].
    fn default() -> Self {
        Self::new()
    }
}

impl Light for PointLight {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn color(&self) -> Color {
        self.color
    }

    fn intensity(&self) -> f32 {
        self.intensity
    }

    fn cast_shadow(&self) -> bool {
        self.cast_shadow
    }

    fn is_visible(&self) -> bool {
        self.visible
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Absolute tolerance for floating-point parity assertions (1e-6).
    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-6
    }

    #[test]
    fn point_light_defaults() {
        let light = PointLight::new();
        assert_eq!(light.color, Color::WHITE);
        assert_eq!(light.intensity, 1.0);
        assert_eq!(light.distance, 0.0);
        assert_eq!(light.decay, 2.0);
        assert!(!light.cast_shadow);
        assert!(light.visible);
        assert_eq!(PointLight::TYPE, "PointLight");
        assert!(light.is_point_light());
        assert_eq!(PointLight::default(), light);
    }

    #[test]
    fn point_distance_decay() {
        let light = PointLight::new_with(Color::new_hex(0xff0000), 2.5, 100.0, 1.5);
        assert_eq!(light.color, Color::new_hex(0xff0000));
        assert_eq!(light.intensity, 2.5);
        assert_eq!(light.distance, 100.0);
        assert_eq!(light.decay, 1.5);
        assert!(!light.cast_shadow);

        // Direct field mutation is the upstream idiom.
        let mut light = PointLight::new();
        light.distance = 0.0;
        light.decay = 2.0;
        assert_eq!(light.distance, 0.0);
        assert_eq!(light.decay, 2.0);
    }

    #[test]
    fn point_power_roundtrip() {
        let mut light = PointLight::new_with(Color::WHITE, 3.0, 0.0, 2.0);
        let power = light.power();
        assert!(approx(power, 3.0 * 4.0 * PI));
        light.set_power(power * 2.0);
        assert!(approx(light.intensity, 6.0));
        light.set_power(0.0);
        assert!(approx(light.intensity, 0.0));
        // Negative power is preserved verbatim (JS has no validation).
        light.set_power(-12.0 * PI);
        assert!(approx(light.intensity, -3.0));
    }

    #[test]
    fn point_copy_deep_clones_shadow() {
        let mut source = PointLight::new_with(Color::new_hex(0x00ff00), 4.0, 10.0, 2.0);
        source.cast_shadow = true;
        source.visible = false;
        let mut target = PointLight::new();
        target.copy_from(&source);
        assert_eq!(target, source);

        // The upstream-named alias behaves identically.
        let mut alias = PointLight::new();
        alias.copy(&source);
        assert_eq!(alias, source);

        // The shadow is deep-cloned: mutating the source does not affect the copy.
        source.shadow.bias = 0.5;
        assert!(approx(source.shadow.bias, 0.5));
        assert!(approx(target.shadow.bias, 0.0));
    }

    #[test]
    fn point_shadow_cube_camera() {
        let light = PointLight::new();
        // PointLightShadow mirrors upstream PerspectiveCamera(90, 1, 0.5, 500).
        let camera = &light.shadow.camera;
        assert_eq!(camera.fov, 90.0);
        assert_eq!(camera.aspect, 1.0);
        assert!(approx(camera.near, 0.5));
        assert!(approx(camera.far, 500.0));
        // Contract shadow defaults: 512x512 map, no bias, radius 1, 8 samples.
        assert!(approx(light.shadow.bias, 0.0));
        assert!(approx(light.shadow.normal_bias, 0.0));
        assert!(approx(light.shadow.radius, 1.0));
        assert_eq!(light.shadow.blur_samples, 8);
    }

    #[test]
    fn point_dispose_is_a_noop() {
        // three-lights is a pure-data crate; dispose is kept for upstream API
        // parity and releases nothing.
        let mut light = PointLight::new();
        light.dispose();
        assert_eq!(light, PointLight::new());
    }

    #[test]
    fn point_light_trait_object() {
        let light = PointLight::new();
        let trait_obj: &dyn Light = &light;
        assert_eq!(trait_obj.intensity(), 1.0);
        assert_eq!(trait_obj.color(), Color::WHITE);
        assert!(!trait_obj.cast_shadow());
        assert!(trait_obj.is_visible());
        assert!(trait_obj.as_any().is::<PointLight>());

        let mut light = PointLight::new();
        light.intensity = 7.0;
        let trait_obj: &mut dyn Light = &mut light;
        assert_eq!(trait_obj.intensity(), 7.0);
        assert!(trait_obj.as_any_mut().is::<PointLight>());
    }

    #[test]
    fn point_light_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<PointLight>();
    }
}
