//! `SpotLight` — 1:1 Rust port of Three.js r188 `src/lights/SpotLight.js`.
//!
//! A spot light emits from a single point in one direction, along a cone that
//! increases in size the further from the light it gets. It can cast shadows;
//! the shadow configuration lives in [`SpotLightShadow`].
//!
//! # Numerical parity
//!
//! * Defaults: `distance = 0`, `angle = PI/3`, `penumbra = 0`, `decay = 2`.
//! * [`SpotLight::power`] is the luminous power in lumens (lm). By convention
//!   for a spotlight, `power = π * intensity`.
//! * [`SpotLight::angle`] is clamped into the open interval `(0, PI/2)` by
//!   [`SpotLight::set_angle`] and by [`SpotLight::new_with`]. Upstream does not
//!   clamp; the task contract requires it.
//! * [`SpotLight::copy`] mirrors upstream `SpotLight.copy(source, recursive)`:
//!   the target handle is copied and the shadow configuration is deep-cloned.
//!
//! # Extensions / contract clarifications
//!
//! * [`SpotLight::new_with`] is a Rust-friendly constructor for the six
//!   upstream constructor arguments.
//! * Upstream's constructor sets the default position to `Object3D.DEFAULT_UP`
//!   `(0, 1, 0)`. Transforms live on the `Object3D` node in `three-core`, so
//!   this payload does not store a position.
//! * Upstream's `target` is a fresh `Object3D` at the origin. In `three-rs` the
//!   target object is created by the `Scene`; the default payload value is
//!   therefore [`ObjectHandle::NULL`].
//! * Upstream's `map` (a projected texture) is not represented: the frozen
//!   contract does not list it. Tracked as a contract gap.
//! * Upstream `toJSON` is not ported: the frozen contract does not specify a
//!   serialization surface and `serde_json` is not a dependency of this crate.

#![allow(clippy::trivially_copy_pass_by_ref)] // JS-style `&self` API.
#![allow(clippy::missing_const_for_fn)] // Parity beats `const` where shadows are involved.
#![allow(clippy::float_cmp)] // 1:1 JS parity requires exact `==` comparisons.
#![allow(clippy::imprecise_flops)] // Mirror the JS source bit-for-bit.
#![allow(clippy::suboptimal_flops)] // `4.0 * PI` etc. mirror the JS source.
#![allow(clippy::unreadable_literal)] // Hex color triplets (0xff0000) are the domain language.

use std::any::Any;
use std::f32::consts::{FRAC_PI_2, PI};

use three_core::ObjectHandle;
use three_math::Color;

use crate::light::{DEFAULT_INTENSITY, Light};
use crate::spot_shadow::SpotLightShadow;

/// Clamps a spotlight angle into the open interval `(0, PI/2)`.
///
/// `NaN` is mapped to the lower bound, matching the "reject invalid input"
/// intent of the task contract.
fn clamp_angle(angle: f32) -> f32 {
    if angle.is_nan() {
        f32::EPSILON
    } else {
        angle.clamp(f32::EPSILON, FRAC_PI_2 - f32::EPSILON)
    }
}

/// A light that gets emitted from a single point in one direction, along a cone.
///
/// The spot light points from its position to the
/// [`target`](SpotLight::target)'s position. For the target's position to be
/// changed to anything other than the default, it must be added to the scene.
///
/// ```rust
/// use three_lights::SpotLight;
/// use three_math::Color;
///
/// let light = SpotLight::new_with(Color::new_hex(0xffffff), 1.0, 0.0, std::f32::consts::FRAC_PI_4, 0.5, 2.0);
/// assert_eq!(light.penumbra, 0.5);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct SpotLight {
    /// The light's color.
    pub color: Color,
    /// The light's strength/intensity measured in candela (cd).
    pub intensity: f32,
    /// Maximum range of the light. `0` means no limit.
    pub distance: f32,
    /// Maximum angle of light dispersion from its direction.
    ///
    /// The upper bound is `PI/2`. The value is always kept inside the open
    /// interval `(0, PI/2)` by [`SpotLight::set_angle`].
    pub angle: f32,
    /// Percent of the spotlight cone that is attenuated due to penumbra.
    ///
    /// Upstream documents the value range as `[0, 1]`.
    pub penumbra: f32,
    /// The exponent of the light's distance falloff (`1 / distance^decay`).
    pub decay: f32,
    /// The object the light points at.
    ///
    /// The light points from its position to this object's position. Defaults to
    /// [`ObjectHandle::NULL`]; the `Scene` creates the target `Object3D`.
    pub target: ObjectHandle,
    /// Whether the light casts shadows.
    pub cast_shadow: bool,
    /// Whether the light is visible.
    pub visible: bool,
    /// The light's shadow configuration.
    pub shadow: SpotLightShadow,
}

impl SpotLight {
    /// The Three.js `type` string: `"SpotLight"`.
    pub const TYPE: &str = "SpotLight";

    /// The lower bound of [`SpotLight::angle`] (exclusive, open interval).
    pub const MIN_ANGLE: f32 = f32::EPSILON;

    /// The upper bound of [`SpotLight::angle`] (exclusive, open interval).
    pub const MAX_ANGLE: f32 = FRAC_PI_2 - f32::EPSILON;

    /// Constructs a spot light with the upstream defaults.
    ///
    /// Color white, intensity `1`, distance `0`, angle `PI/3`, penumbra `0`,
    /// decay `2`, shadows disabled, a null target and the light visible.
    #[must_use]
    pub fn new() -> Self {
        Self::new_with(Color::new(), DEFAULT_INTENSITY, 0.0, PI / 3.0, 0.0, 2.0)
    }

    /// Constructs a spot light with explicit parameters.
    ///
    /// * `color` — the light's color (upstream default `0xffffff`).
    /// * `intensity` — the light's strength in candela (upstream default `1`).
    /// * `distance` — maximum range, `0` means no limit (upstream default `0`).
    /// * `angle` — maximum dispersion angle, clamped to `(0, PI/2)`
    ///   (upstream default `PI/3`).
    /// * `penumbra` — cone attenuation percentage (upstream default `0`).
    /// * `decay` — the distance-falloff exponent (upstream default `2`).
    #[must_use]
    pub fn new_with(
        color: Color,
        intensity: f32,
        distance: f32,
        angle: f32,
        penumbra: f32,
        decay: f32,
    ) -> Self {
        Self {
            color,
            intensity,
            distance,
            angle: clamp_angle(angle),
            penumbra,
            decay,
            target: ObjectHandle::NULL,
            cast_shadow: false,
            visible: true,
            shadow: SpotLightShadow::new(),
        }
    }

    /// Type-testing flag, mirroring upstream `isSpotLight` (always `true`).
    #[must_use]
    pub fn is_spot_light(&self) -> bool {
        true
    }

    /// The light's luminous power in lumens (lm).
    ///
    /// By convention for a spotlight, luminous power (lm) is
    /// `π * luminous intensity (cd)`.
    #[must_use]
    pub fn power(&self) -> f32 {
        self.intensity * PI
    }

    /// Sets the light's intensity from a desired luminous power in lumens.
    ///
    /// Mirrors upstream `spotLight.power = power`.
    pub fn set_power(&mut self, power: f32) {
        self.intensity = power / PI;
    }

    /// Sets the maximum dispersion angle, clamping into `(0, PI/2)`.
    ///
    /// Upstream stores the value verbatim; the task contract requires the
    /// clamp so the shadow camera's field of view stays well-defined.
    pub fn set_angle(&mut self, angle: f32) {
        self.angle = clamp_angle(angle);
    }

    /// Sets the penumbra percentage.
    ///
    /// Upstream documents the value range as `[0, 1]` but does not validate it;
    /// this setter likewise stores the value verbatim.
    pub fn set_penumbra(&mut self, penumbra: f32) {
        self.penumbra = penumbra;
    }

    /// Sets the target object handle.
    ///
    /// The light points from its position to the target object's position. The
    /// target object must be added to the scene for its position to be
    /// meaningful.
    pub fn set_target(&mut self, target: ObjectHandle) {
        self.target = target;
    }

    /// Sets the target object handle and returns `self` (builder pattern).
    ///
    /// Mirrors [`SpotLight::set_target`] but consumes and returns `self`, so
    /// `SpotLight::new().with_target(target)` works.
    #[must_use]
    pub fn with_target(mut self, target: ObjectHandle) -> Self {
        self.target = target;
        self
    }

    /// Copies the values of `source` into this light.
    ///
    /// Mirrors upstream `SpotLight.copy(source, recursive)`: the target handle
    /// is copied and the shadow configuration is deep-cloned. Returns
    /// `&mut self` for chaining.
    pub fn copy_from(&mut self, source: &Self) -> &mut Self {
        self.color = source.color;
        self.intensity = source.intensity;
        self.distance = source.distance;
        self.angle = source.angle;
        self.penumbra = source.penumbra;
        self.decay = source.decay;
        self.target = source.target;
        self.cast_shadow = source.cast_shadow;
        self.visible = source.visible;
        self.shadow = source.shadow.clone();
        self
    }

    /// Alias of [`SpotLight::copy_from`], mirroring the upstream method name
    /// `SpotLight.copy(source, recursive)`.
    pub fn copy(&mut self, source: &Self) -> &mut Self {
        self.copy_from(source)
    }

    /// Frees the resources held by this light.
    ///
    /// No-op: `three-lights` is a pure-data crate, so GPU resources are owned
    /// by the renderer's shadow-map atlas. Kept for upstream API parity
    /// (`SpotLight.dispose()`).
    pub fn dispose(&mut self) {}
}

impl Default for SpotLight {
    /// Returns [`SpotLight::new`].
    fn default() -> Self {
        Self::new()
    }
}

impl Light for SpotLight {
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
    use three_core::Handle;

    /// Absolute tolerance for floating-point parity assertions (1e-6).
    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-6
    }

    #[test]
    fn spot_light_defaults() {
        let light = SpotLight::new();
        assert_eq!(light.color, Color::WHITE);
        assert_eq!(light.intensity, 1.0);
        assert_eq!(light.distance, 0.0);
        assert!(approx(light.angle, PI / 3.0));
        assert_eq!(light.penumbra, 0.0);
        assert_eq!(light.decay, 2.0);
        assert!(light.target.is_null());
        assert!(!light.cast_shadow);
        assert!(light.visible);
        assert_eq!(SpotLight::TYPE, "SpotLight");
        assert!(light.is_spot_light());
        assert_eq!(SpotLight::default(), light);
    }

    #[test]
    fn spot_angle_penumbra() {
        let light = SpotLight::new_with(Color::new_hex(0xffff00), 2.0, 50.0, PI / 4.0, 0.25, 1.5);
        assert_eq!(light.color, Color::new_hex(0xffff00));
        assert_eq!(light.intensity, 2.0);
        assert_eq!(light.distance, 50.0);
        assert!(approx(light.angle, PI / 4.0));
        assert_eq!(light.penumbra, 0.25);
        assert_eq!(light.decay, 1.5);

        let mut light = SpotLight::new();
        light.set_penumbra(0.75);
        assert_eq!(light.penumbra, 0.75);
    }

    #[test]
    fn spot_angle_clamp() {
        let mut light = SpotLight::new();

        // In-range values are preserved exactly.
        light.set_angle(PI / 4.0);
        assert!(approx(light.angle, PI / 4.0));

        // Below the open lower bound.
        light.set_angle(0.0);
        assert!(light.angle > 0.0);
        assert!(light.angle <= SpotLight::MIN_ANGLE);
        light.set_angle(-1.0);
        assert!(light.angle > 0.0);
        assert!(light.angle <= SpotLight::MIN_ANGLE);

        // Above the open upper bound.
        light.set_angle(FRAC_PI_2);
        assert!(light.angle < FRAC_PI_2);
        assert!(light.angle >= SpotLight::MAX_ANGLE);
        light.set_angle(PI);
        assert!(light.angle < FRAC_PI_2);
        assert!(light.angle >= SpotLight::MAX_ANGLE);

        // NaN is rejected to the lower bound.
        light.set_angle(f32::NAN);
        assert!(approx(light.angle, SpotLight::MIN_ANGLE));

        // The constructor clamps too.
        let light = SpotLight::new_with(Color::WHITE, 1.0, 0.0, 2.0 * PI, 0.0, 2.0);
        assert!(light.angle > 0.0);
        assert!(light.angle < FRAC_PI_2);
    }

    #[test]
    fn spot_target() {
        let mut light = SpotLight::new();
        assert!(light.target.is_null());

        let target = ObjectHandle::new(Handle::new(7, 2));
        light.set_target(target);
        assert_eq!(light.target, target);
        assert!(!light.target.is_null());

        // Direct field mutation is the upstream idiom.
        let other = ObjectHandle::new(Handle::new(0, 0));
        light.target = other;
        assert_eq!(light.target, other);

        // Builder form.
        let built = SpotLight::new().with_target(target);
        assert_eq!(built.target, target);
    }

    #[test]
    fn spot_shadow_camera() {
        let light = SpotLight::new();
        // SpotLightShadow mirrors upstream PerspectiveCamera(50, 1, 0.5, 500).
        let camera = &light.shadow.camera;
        assert_eq!(camera.fov, 50.0);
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
    fn spot_power_roundtrip() {
        let mut light = SpotLight::new_with(Color::WHITE, 3.0, 0.0, PI / 3.0, 0.0, 2.0);
        let power = light.power();
        assert!(approx(power, 3.0 * PI));
        light.set_power(power * 2.0);
        assert!(approx(light.intensity, 6.0));
        light.set_power(0.0);
        assert!(approx(light.intensity, 0.0));
    }

    #[test]
    fn spot_copy_deep_clones_shadow() {
        let mut source =
            SpotLight::new_with(Color::new_hex(0x0000ff), 4.0, 10.0, PI / 6.0, 0.5, 2.0);
        source.cast_shadow = true;
        source.visible = false;
        source.set_target(ObjectHandle::new(Handle::new(1, 0)));

        let mut target = SpotLight::new();
        target.copy_from(&source);
        assert_eq!(target, source);

        // The upstream-named alias behaves identically.
        let mut alias = SpotLight::new();
        alias.copy(&source);
        assert_eq!(alias, source);

        // The shadow is deep-cloned: mutating the source does not affect the copy.
        source.shadow.bias = 0.5;
        assert!(approx(source.shadow.bias, 0.5));
        assert!(approx(target.shadow.bias, 0.0));
    }

    #[test]
    fn spot_dispose_is_a_noop() {
        // three-lights is a pure-data crate; dispose is kept for upstream API
        // parity and releases nothing.
        let mut light = SpotLight::new();
        light.dispose();
        assert_eq!(light, SpotLight::new());
    }

    #[test]
    fn spot_light_trait_object() {
        let light = SpotLight::new();
        let trait_obj: &dyn Light = &light;
        assert_eq!(trait_obj.intensity(), 1.0);
        assert_eq!(trait_obj.color(), Color::WHITE);
        assert!(!trait_obj.cast_shadow());
        assert!(trait_obj.is_visible());
        assert!(trait_obj.as_any().is::<SpotLight>());

        let mut light = SpotLight::new();
        light.intensity = 9.0;
        let trait_obj: &mut dyn Light = &mut light;
        assert_eq!(trait_obj.intensity(), 9.0);
        assert!(trait_obj.as_any_mut().is::<SpotLight>());
    }

    #[test]
    fn spot_light_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<SpotLight>();
    }
}
