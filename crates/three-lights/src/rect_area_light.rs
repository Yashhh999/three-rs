//! `RectAreaLight` — 1:1 Rust port of Three.js r188 `src/lights/RectAreaLight.js`.
//!
//! A rectangular area light emits light uniformly across the face of a
//! rectangular plane. It can be used to simulate light sources such as bright
//! windows or strip lighting.
//!
//! Important notes (upstream):
//!
//! * There is no shadow support.
//! * Only PBR materials are supported.
//! * The renderer must include the rect-area-light LTC uniforms/textures
//!   (`RectAreaLightUniformsLib` / `RectAreaLightTexturesLib`).
//!
//! # Numerical parity
//!
//! * Defaults: `width = 10`, `height = 10`.
//! * [`RectAreaLight::power`] is the luminous power in lumens (lm). The
//!   intensity is measured in nits (cd/m²), so
//!   `power = intensity * width * height * π`.
//! * There is no shadow: [`Light::cast_shadow`] always returns `false` and the
//!   struct has no `shadow` field.
//!
//! # Extensions / contract clarifications
//!
//! * Upstream inherits `lookAt` from `Object3D`. A light payload in `three-rs`
//!   is not an `Object3D`, so this struct carries its own
//!   [`position`](RectAreaLight::position) and
//!   [`quaternion`](RectAreaLight::quaternion) so that
//!   [`RectAreaLight::look_at`] can compute the emitting plane's orientation.
//!   The renderer should sync both onto the `Object3D` node.
//! * [`RectAreaLight::look_at`] uses the camera-like convention (lights look
//!   down `-Z`), matching `Object3D::look_at` for `ObjectKind::Light`.
//! * Upstream `toJSON` is not ported: the frozen contract does not specify a
//!   serialization surface and `serde_json` is not a dependency of this crate.

#![allow(clippy::trivially_copy_pass_by_ref)] // JS-style `&self` API.
#![allow(clippy::missing_const_for_fn)] // Parity beats `const` where matrices are involved.
#![allow(clippy::float_cmp)] // 1:1 JS parity requires exact `==` comparisons.
#![allow(clippy::imprecise_flops)] // Mirror the JS source bit-for-bit.
#![allow(clippy::suboptimal_flops)] // `4.0 * PI` etc. mirror the JS source.
#![allow(clippy::unreadable_literal)] // Hex color triplets (0xff0000) are the domain language.

use std::any::Any;
use std::f32::consts::{FRAC_1_SQRT_2, PI};

use three_math::{Color, Matrix4, Quaternion, Vector3};

use crate::light::{DEFAULT_INTENSITY, Light};

/// A light that emits uniformly across the face of a rectangular plane.
///
/// This light type can be used to simulate light sources such as bright
/// windows or strip lighting. The light emits from the plane's front face,
/// which is oriented by [`RectAreaLight::look_at`].
///
/// ```rust
/// use three_lights::RectAreaLight;
/// use three_math::{Color, Vector3};
///
/// let mut light = RectAreaLight::new_with(Color::new_hex(0xffffff), 1.0, 10.0, 10.0);
/// light.position = Vector3::new(5.0, 5.0, 0.0);
/// let _ = light.look_at(Vector3::new(0.0, 0.0, 0.0));
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct RectAreaLight {
    /// The light's color.
    pub color: Color,
    /// The light's strength/intensity measured in nits (cd/m²).
    pub intensity: f32,
    /// The width of the light.
    pub width: f32,
    /// The height of the light.
    pub height: f32,
    /// Whether the light is visible.
    ///
    /// Upstream this is an `Object3D` property; it lives on the light payload
    /// here so the renderer can sync it onto the `Object3D` node.
    pub visible: bool,
    /// The position of the light's center in world space.
    ///
    /// Upstream this is an `Object3D` property; it lives on the light payload
    /// here so that [`RectAreaLight::look_at`] has an eye position.
    pub position: Vector3,
    /// The orientation of the emitting plane.
    ///
    /// The plane's front face points along the local `-Z` axis, matching
    /// `Object3D::lookAt` for lights. Upstream this is an `Object3D` property.
    pub quaternion: Quaternion,
}

impl RectAreaLight {
    /// The Three.js `type` string: `"RectAreaLight"`.
    pub const TYPE: &str = "RectAreaLight";

    /// Constructs a rectangular area light with the upstream defaults.
    ///
    /// Color white, intensity `1`, width `10`, height `10`, visible, positioned
    /// at the origin and facing `-Z` (identity orientation).
    #[must_use]
    pub fn new() -> Self {
        Self::new_with(Color::new(), DEFAULT_INTENSITY, 10.0, 10.0)
    }

    /// Constructs a rectangular area light with explicit parameters.
    ///
    /// * `color` — the light's color (upstream default `0xffffff`).
    /// * `intensity` — the light's strength in nits (upstream default `1`).
    /// * `width` — the width of the light (upstream default `10`).
    /// * `height` — the height of the light (upstream default `10`).
    #[must_use]
    pub fn new_with(color: Color, intensity: f32, width: f32, height: f32) -> Self {
        Self {
            color,
            intensity,
            width,
            height,
            visible: true,
            position: Vector3::ZERO,
            quaternion: Quaternion::identity(),
        }
    }

    /// Type-testing flag, mirroring upstream `isRectAreaLight` (always `true`).
    #[must_use]
    pub fn is_rect_area_light(&self) -> bool {
        true
    }

    /// The light's luminous power in lumens (lm).
    ///
    /// The intensity is measured in nits (cd/m²), so the luminous power is
    /// `intensity * width * height * π`.
    #[must_use]
    pub fn power(&self) -> f32 {
        self.intensity * self.width * self.height * PI
    }

    /// Sets the light's intensity from a desired luminous power in lumens.
    ///
    /// Mirrors upstream `rectAreaLight.power = power`.
    pub fn set_power(&mut self, power: f32) {
        self.intensity = power / (self.width * self.height * PI);
    }

    /// Orients the emitting plane to face `target` in world space.
    ///
    /// Mirrors `Object3D::lookAt` for lights: the light looks down `-Z`, so the
    /// rotation is computed from `Matrix4::make_look_at(position, target, up)`
    /// with `up = (0, 1, 0)`. Returns `&mut self` for chaining.
    #[must_use]
    pub fn look_at(&mut self, target: Vector3) -> &mut Self {
        let matrix = Matrix4::make_look_at(&self.position, &target, &Vector3::UNIT_Y);
        self.quaternion.set_from_rotation_matrix(&matrix);
        self
    }

    /// Copies the values of `source` into this light.
    ///
    /// Mirrors upstream `RectAreaLight.copy(source, recursive)`. Returns
    /// `&mut self` for chaining.
    pub fn copy_from(&mut self, source: &Self) -> &mut Self {
        self.color = source.color;
        self.intensity = source.intensity;
        self.width = source.width;
        self.height = source.height;
        self.visible = source.visible;
        self.position = source.position;
        self.quaternion = source.quaternion;
        self
    }

    /// Alias of [`RectAreaLight::copy_from`], mirroring the upstream method name
    /// `RectAreaLight.copy(source, recursive)`.
    pub fn copy(&mut self, source: &Self) -> &mut Self {
        self.copy_from(source)
    }
}

impl Default for RectAreaLight {
    /// Returns [`RectAreaLight::new`].
    fn default() -> Self {
        Self::new()
    }
}

impl Light for RectAreaLight {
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
        // Rectangular area lights have no shadow support (upstream).
        false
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
    fn rect_area_light_defaults() {
        let light = RectAreaLight::new();
        assert_eq!(light.color, Color::WHITE);
        assert_eq!(light.intensity, 1.0);
        assert_eq!(light.width, 10.0);
        assert_eq!(light.height, 10.0);
        assert!(light.visible);
        assert_eq!(light.position, Vector3::ZERO);
        assert_eq!(light.quaternion, Quaternion::identity());
        assert_eq!(RectAreaLight::TYPE, "RectAreaLight");
        assert!(light.is_rect_area_light());
        assert_eq!(RectAreaLight::default(), light);
    }

    #[test]
    fn rect_area_width_height_look_at() {
        let mut light = RectAreaLight::new_with(Color::new_hex(0xffffff), 2.0, 5.0, 3.0);
        assert_eq!(light.width, 5.0);
        assert_eq!(light.height, 3.0);
        assert_eq!(light.intensity, 2.0);

        // Facing -Z from the origin is the identity orientation.
        let _ = light.look_at(Vector3::new(0.0, 0.0, -1.0));
        assert!(approx(light.quaternion.x, 0.0));
        assert!(approx(light.quaternion.y, 0.0));
        assert!(approx(light.quaternion.z, 0.0));
        assert!(approx(light.quaternion.w, 1.0));

        // Facing +Z is a 180-degree rotation about Y.
        let _ = light.look_at(Vector3::new(0.0, 0.0, 1.0));
        assert!(approx(light.quaternion.x, 0.0));
        assert!(approx(light.quaternion.y, 1.0));
        assert!(approx(light.quaternion.z, 0.0));
        assert!(approx(light.quaternion.w, 0.0));

        // The eye position is honoured: looking from (1, 0, 0) at the origin
        // is a +90-degree rotation about Y.
        light.position = Vector3::new(1.0, 0.0, 0.0);
        let _ = light.look_at(Vector3::new(0.0, 0.0, 0.0));
        assert!(approx(light.quaternion.x, 0.0));
        assert!(approx(light.quaternion.y, FRAC_1_SQRT_2));
        assert!(approx(light.quaternion.z, 0.0));
        assert!(approx(light.quaternion.w, FRAC_1_SQRT_2));
    }

    #[test]
    fn rect_area_power_roundtrip() {
        let mut light = RectAreaLight::new_with(Color::WHITE, 2.0, 4.0, 5.0);
        let power = light.power();
        assert!(approx(power, 2.0 * 4.0 * 5.0 * PI));
        light.set_power(power * 2.0);
        assert!(approx(light.intensity, 4.0));
        light.set_power(0.0);
        assert!(approx(light.intensity, 0.0));
    }

    #[test]
    fn rect_area_copy() {
        let mut source = RectAreaLight::new_with(Color::new_hex(0xff00ff), 3.0, 2.0, 7.0);
        source.visible = false;
        source.position.set(1.0, 2.0, 3.0);
        let _ = source.look_at(Vector3::new(0.0, 0.0, 0.0));

        let mut target = RectAreaLight::new();
        target.copy_from(&source);
        assert_eq!(target, source);

        // The upstream-named alias behaves identically.
        let mut alias = RectAreaLight::new();
        alias.copy(&source);
        assert_eq!(alias, source);
    }

    #[test]
    fn rect_area_no_shadow() {
        let light = RectAreaLight::new();
        let trait_obj: &dyn Light = &light;
        // RectAreaLight has no shadow support: cast_shadow is always false.
        assert!(!trait_obj.cast_shadow());
        assert!(trait_obj.is_visible());
        assert_eq!(trait_obj.color(), Color::WHITE);
        assert_eq!(trait_obj.intensity(), 1.0);
        assert!(trait_obj.as_any().is::<RectAreaLight>());
    }

    #[test]
    fn rect_area_light_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<RectAreaLight>();
    }
}
