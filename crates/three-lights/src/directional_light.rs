//! Directional light: [`DirectionalLight`].
//!
//! 1:1 port of Three.js r188's
//! [`src/lights/DirectionalLight.js`](https://github.com/mrdoob/three.js/blob/dev/src/lights/DirectionalLight.js).
//!
//! A light that gets emitted in a specific direction. This light behaves as
//! though it is infinitely far away and the rays produced from it are all
//! parallel. The common use case is to simulate daylight; the sun is far enough
//! away that its position can be considered to be infinite, and all light rays
//! coming from it are parallel.
//!
//! ```rust
//! # use three_lights::DirectionalLight;
//! let light = DirectionalLight::new(); // white, intensity 1
//! ```
//!
//! # Upstream parity
//!
//! * `color` — inherited `Light.color` (default white `0xffffff`).
//! * `intensity` — inherited `Light.intensity` (default `1`).
//! * `cast_shadow` — `Object3D.castShadow` (default `false`).
//! * `visible` — `Object3D.visible` (default `true`).
//! * `target` — upstream `DirectionalLight.target`, a standalone `Object3D`
//!   at the origin. In `three-rs` it is an [`ObjectHandle`] into the world's
//!   object arena; the default is [`ObjectHandle::NULL`], which the renderer
//!   interprets as "aim at the world origin". Assign a real object handle to
//!   track a moving target.
//! * `shadow` — a [`DirectionalLightShadow`] (see
//!   [`crate::directional_shadow`]).
//! * `isDirectionalLight` — the JS type-test flag is replaced by the
//!   [`Light`] trait plus downcasting.
//!
//! # Direction semantics
//!
//! A common point of confusion is that setting the rotation has no effect:
//! three.js's `DirectionalLight` is a *target direct light*. Its direction is
//! calculated as pointing from the light's `position` to the `target`
//! position. The light's own transform lives on the arena `Object3D` node.
//!
//! # Position
//!
//! Upstream's constructor sets `position.copy(Object3D.DEFAULT_UP)` — i.e. the
//! light sits at `(0, 1, 0)` — and calls `updateMatrix()`. In `three-rs` the
//! equivalent setup is:
//!
//! ```rust,ignore
//! let handle = scene.create_light();
//! scene.set_position(handle, 0.0, 1.0, 0.0);
//! ```
//!
//! # Shadow integration
//!
//! [`DirectionalLightShadow`] lives in [`crate::directional_shadow`] (shared
//! with the other shadow types). This module relies on the contract shape:
//!
//! * `DirectionalLightShadow::new()` — constructs the shadow with the upstream
//!   defaults.
//! * `shadow.camera: OrthographicCamera` — the shadow camera, with
//!   `left / right / top / bottom = -5 / 5 / 5 / -5`, `near = 0.5`,
//!   `far = 500` (upstream `new OrthographicCamera(-5, 5, 5, -5, 0.5, 500)`).
//! * `shadow.map_size: Vector2` — `512 x 512`.
//! * `shadow.bias: f32` — `0`.
//! * `shadow.normal_bias: f32` — `0`.
//! * `shadow.radius: f32` — `1`.
//! * `shadow.blur_samples: u32` — `8`.
//!
//! [`Light`]: crate::Light
//! [`ObjectHandle`]: three_core::ObjectHandle
//! [`ObjectHandle::NULL`]: three_core::ObjectHandle::NULL
//! [`DirectionalLightShadow`]: crate::directional_shadow::DirectionalLightShadow

#![allow(clippy::missing_const_for_fn)] // const-ness depends on dependency crates
#![allow(clippy::float_cmp)] // exact f32 equality is intentional (JS parity)
#![allow(clippy::unreadable_literal)] // hex color triplets (0xff0000) are the domain language

use std::any::Any;

use three_core::ObjectHandle;
use three_math::Color;

use crate::directional_shadow::DirectionalLightShadow;
use crate::light::{DEFAULT_INTENSITY, Light};

/// A light that gets emitted in a specific direction.
///
/// This light behaves as though it is infinitely far away and the rays
/// produced from it are all parallel. The common use case is to simulate
/// daylight.
///
/// ```rust
/// # use three_lights::DirectionalLight;
/// let light = DirectionalLight::new();
/// assert_eq!(light.intensity, 1.0);
/// assert!(light.target.is_null());
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct DirectionalLight {
    /// The light's color. Default white (`0xffffff`).
    pub color: Color,
    /// The light's intensity. Default `1`.
    pub intensity: f32,
    /// Whether the light casts shadows. Default `false`.
    pub cast_shadow: bool,
    /// Whether the light is visible. Default `true`.
    pub visible: bool,
    /// The directional light points from its position to the target's
    /// position.
    ///
    /// For the target's position to be changed to anything other than the
    /// default, it must be added to the scene. It is also possible to set the
    /// target to be another 3D object in the scene; the light will then track
    /// that object. The default [`ObjectHandle::NULL`] means "aim at the
    /// world origin".
    pub target: ObjectHandle,
    /// This property holds the light's shadow configuration.
    pub shadow: DirectionalLightShadow,
}

impl Default for DirectionalLight {
    /// Returns [`DirectionalLight::new`] (white, intensity `1`, null target,
    /// default shadow).
    fn default() -> Self {
        Self::new()
    }
}

impl DirectionalLight {
    /// Constructs a new directional light with the upstream defaults:
    /// white color, intensity `1`, `cast_shadow = false`, `visible = true`,
    /// a null target and a default [`DirectionalLightShadow`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            color: Color::new(),
            intensity: DEFAULT_INTENSITY,
            cast_shadow: false,
            visible: true,
            target: ObjectHandle::NULL,
            shadow: DirectionalLightShadow::new(),
        }
    }

    /// Constructs a new directional light with the given `color` and
    /// `intensity`.
    ///
    /// Mirrors the upstream constructor `new DirectionalLight(color,
    /// intensity)`. `cast_shadow` is `false`, `visible` is `true`, the target
    /// is [`ObjectHandle::NULL`] and the shadow uses the upstream defaults.
    #[must_use]
    pub fn new_with(color: Color, intensity: f32) -> Self {
        Self {
            color,
            intensity,
            cast_shadow: false,
            visible: true,
            target: ObjectHandle::NULL,
            shadow: DirectionalLightShadow::new(),
        }
    }

    /// Sets the light's target and returns `self` (builder pattern).
    ///
    /// The target is the object the light points at; the light direction is
    /// `target.position - light.position`. See [`DirectionalLight::target`].
    #[must_use]
    pub fn with_target(mut self, target: ObjectHandle) -> Self {
        self.target = target;
        self
    }

    /// Copies the values of `source` into this light.
    ///
    /// Port of upstream `DirectionalLight.copy(source)`: the target handle is
    /// copied and the shadow is deep-cloned, so the two lights never share
    /// shadow state.
    pub fn copy_from(&mut self, source: &Self) {
        self.color = source.color;
        self.intensity = source.intensity;
        self.cast_shadow = source.cast_shadow;
        self.visible = source.visible;
        self.target = source.target;
        self.shadow = source.shadow.clone();
    }
}

impl Light for DirectionalLight {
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
    use crate::Light;
    use three_core::Handle;
    use three_math::{Color, Vector2};

    #[test]
    fn directional_defaults() {
        let light = DirectionalLight::new();
        assert_eq!(light.color, Color::WHITE);
        assert_eq!(light.intensity, 1.0);
        assert!(!light.cast_shadow);
        assert!(light.visible);
        assert!(light.target.is_null());
    }

    #[test]
    fn directional_default_impl_matches_new() {
        assert_eq!(DirectionalLight::default(), DirectionalLight::new());
    }

    #[test]
    fn directional_new_with_color_intensity() {
        let color = Color::new_hex(0xff0000);
        let light = DirectionalLight::new_with(color, 0.5);
        assert_eq!(light.color, color);
        assert_eq!(light.intensity, 0.5);
        assert!(!light.cast_shadow);
        assert!(light.visible);
        assert!(light.target.is_null());
    }

    #[test]
    fn directional_target() {
        // The default target is the null handle (aim at the world origin).
        let light = DirectionalLight::new();
        assert!(light.target.is_null());
        assert_eq!(light.target, ObjectHandle::NULL);

        // A real target handle can be assigned directly ...
        let target = ObjectHandle::from_handle(Handle::new(7, 1));
        let mut light = DirectionalLight::new();
        light.target = target;
        assert_eq!(light.target, target);
        assert!(!light.target.is_null());

        // ... or through the builder / constructor.
        let light = DirectionalLight::new().with_target(target);
        assert_eq!(light.target, target);
    }

    #[test]
    fn directional_shadow_camera() {
        // Upstream: new OrthographicCamera(-5, 5, 5, -5, 0.5, 500).
        let light = DirectionalLight::new();
        let camera = &light.shadow.camera;
        assert_eq!(camera.left, -5.0);
        assert_eq!(camera.right, 5.0);
        assert_eq!(camera.top, 5.0);
        assert_eq!(camera.bottom, -5.0);
        assert_eq!(camera.near, 0.5);
        assert_eq!(camera.far, 500.0);
        assert_eq!(camera.zoom, 1.0);
    }

    #[test]
    fn directional_shadow_bias_normal_bias() {
        let light = DirectionalLight::new();
        assert_eq!(light.shadow.bias, 0.0);
        assert_eq!(light.shadow.normal_bias, 0.0);

        let mut light = DirectionalLight::new();
        light.shadow.bias = -0.0001;
        light.shadow.normal_bias = 0.02;
        assert_eq!(light.shadow.bias, -0.0001);
        assert_eq!(light.shadow.normal_bias, 0.02);
    }

    #[test]
    fn directional_shadow_map_size_radius_blur() {
        // Upstream LightShadow defaults: mapSize (512, 512), radius 1,
        // blurSamples 8.
        let light = DirectionalLight::new();
        assert_eq!(light.shadow.map_size, Vector2::new(512.0, 512.0));
        assert_eq!(light.shadow.radius, 1.0);
        assert_eq!(light.shadow.blur_samples, 8);

        let mut light = DirectionalLight::new();
        light.shadow.map_size = Vector2::new(1024.0, 1024.0);
        light.shadow.radius = 4.0;
        light.shadow.blur_samples = 16;
        assert_eq!(light.shadow.map_size, Vector2::new(1024.0, 1024.0));
        assert_eq!(light.shadow.radius, 4.0);
        assert_eq!(light.shadow.blur_samples, 16);
    }

    #[test]
    fn directional_shadow_is_per_light() {
        // Each light owns an independent shadow: mutating one must not affect
        // another (upstream `new DirectionalLightShadow()` per instance).
        let mut a = DirectionalLight::new();
        let b = DirectionalLight::new();
        a.shadow.bias = 0.5;
        a.shadow.map_size = Vector2::new(2048.0, 2048.0);
        assert_eq!(a.shadow.bias, 0.5);
        assert_eq!(a.shadow.map_size, Vector2::new(2048.0, 2048.0));
        assert_eq!(b.shadow.bias, 0.0);
        assert_eq!(b.shadow.map_size, Vector2::new(512.0, 512.0));
    }

    #[test]
    fn directional_copy_from() {
        let mut source = DirectionalLight::new_with(Color::new_hex(0x00ff00), 2.5);
        source.cast_shadow = true;
        source.visible = false;
        source.target = ObjectHandle::from_handle(Handle::new(3, 2));
        source.shadow.bias = 0.5;
        source.shadow.map_size = Vector2::new(2048.0, 2048.0);

        let mut target = DirectionalLight::new();
        target.copy_from(&source);
        assert_eq!(target.color, source.color);
        assert_eq!(target.intensity, source.intensity);
        assert_eq!(target.cast_shadow, source.cast_shadow);
        assert_eq!(target.visible, source.visible);
        assert_eq!(target.target, source.target);
        assert_eq!(target.shadow, source.shadow);

        // copy_from deep-copies the shadow: mutating the source afterwards
        // must not affect the target.
        source.shadow.bias = 0.0;
        assert_eq!(source.shadow.bias, 0.0);
        assert_eq!(target.shadow.bias, 0.5);
    }

    #[test]
    fn directional_light_trait() {
        let color = Color::new_hex(0x0000ff);
        let light = DirectionalLight::new_with(color, 0.25);
        assert_eq!(light.color(), color);
        assert_eq!(light.intensity(), 0.25);
        assert!(!light.cast_shadow());
        assert!(light.is_visible());
    }

    #[test]
    fn directional_trait_object_downcast() {
        let light: &dyn Light = &DirectionalLight::new();
        assert!(light.downcast_ref::<DirectionalLight>().is_some());
        assert!(light.downcast_ref::<crate::AmbientLight>().is_none());
    }

    #[test]
    fn directional_visibility_and_shadow_flags() {
        let mut light = DirectionalLight::new();
        light.visible = false;
        light.cast_shadow = true;
        assert!(!light.is_visible());
        assert!(light.cast_shadow());
    }
}
