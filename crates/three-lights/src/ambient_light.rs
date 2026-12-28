//! Ambient light: [`AmbientLight`].
//!
//! 1:1 port of Three.js r188's
//! [`src/lights/AmbientLight.js`](https://github.com/mrdoob/three.js/blob/dev/src/lights/AmbientLight.js).
//!
//! An ambient light globally illuminates all objects in the scene equally. It
//! cannot be used to cast shadows as it does not have a direction.
//!
//! ```rust
//! # use three_lights::AmbientLight;
//! # use three_math::Color;
//! let light = AmbientLight::new(); // soft white light, intensity 1
//! let soft = AmbientLight::new_with(Color::new_hex(0x404040), 1.0);
//! ```
//!
//! # Upstream parity
//!
//! * `color` — inherited `Light.color` (default white `0xffffff`).
//! * `intensity` — inherited `Light.intensity` (default `1`).
//! * `cast_shadow` — `Object3D.castShadow` (default `false`). Upstream
//!   documents that ambient lights cannot cast shadows; the flag is kept for
//!   API uniformity with the other light types.
//! * `visible` — `Object3D.visible` (default `true`).
//! * `isAmbientLight` — the JS type-test flag is replaced by the [`Light`]
//!   trait plus downcasting (`as_any().is::<AmbientLight>()`).
//!
//! [`Light`]: crate::Light

#![allow(clippy::missing_const_for_fn)] // const-ness depends on dependency crates
#![allow(clippy::float_cmp)] // exact f32 equality is intentional (JS parity)
#![allow(clippy::unreadable_literal)] // hex color triplets (0xff0000) are the domain language

use std::any::Any;

use three_math::Color;

use crate::light::{DEFAULT_INTENSITY, Light};

/// This light globally illuminates all objects in the scene equally.
///
/// It cannot be used to cast shadows as it does not have a direction.
///
/// ```rust
/// # use three_lights::AmbientLight;
/// let light = AmbientLight::new();
/// assert_eq!(light.intensity, 1.0);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct AmbientLight {
    /// The light's color. Default white (`0xffffff`).
    pub color: Color,
    /// The light's intensity. Default `1`.
    pub intensity: f32,
    /// Whether the light casts shadows. Default `false`.
    pub cast_shadow: bool,
    /// Whether the light is visible. Default `true`.
    pub visible: bool,
}

impl Default for AmbientLight {
    /// Returns [`AmbientLight::new`] (white, intensity `1`).
    fn default() -> Self {
        Self::new()
    }
}

impl AmbientLight {
    /// Constructs a new ambient light with the upstream defaults:
    /// white color, intensity `1`, `cast_shadow = false`, `visible = true`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            color: Color::new(),
            intensity: DEFAULT_INTENSITY,
            cast_shadow: false,
            visible: true,
        }
    }

    /// Constructs a new ambient light with the given `color` and `intensity`.
    ///
    /// Mirrors the upstream constructor `new AmbientLight(color, intensity)`.
    /// `cast_shadow` is `false` and `visible` is `true`.
    #[must_use]
    pub fn new_with(color: Color, intensity: f32) -> Self {
        Self {
            color,
            intensity,
            cast_shadow: false,
            visible: true,
        }
    }

    /// Copies the values of `source` into this light.
    ///
    /// Port of upstream `Light.copy(source)` (the `Object3D`-level fields are
    /// not part of this payload; they live on the arena `Object3D` node).
    pub fn copy_from(&mut self, source: &Self) {
        self.color = source.color;
        self.intensity = source.intensity;
        self.cast_shadow = source.cast_shadow;
        self.visible = source.visible;
    }
}

impl Light for AmbientLight {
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
    use three_math::Color;

    #[test]
    fn ambient_default_intensity() {
        let light = AmbientLight::new();
        assert_eq!(light.color, Color::WHITE);
        assert_eq!(light.intensity, 1.0);
        assert!(!light.cast_shadow);
        assert!(light.visible);
    }

    #[test]
    fn ambient_default_impl_matches_new() {
        assert_eq!(AmbientLight::default(), AmbientLight::new());
    }

    #[test]
    fn ambient_new_with_color_intensity() {
        let color = Color::new_hex(0x404040);
        let light = AmbientLight::new_with(color, 0.5);
        assert_eq!(light.color, color);
        assert_eq!(light.intensity, 0.5);
        assert!(!light.cast_shadow);
        assert!(light.visible);
    }

    #[test]
    fn ambient_color_hex_roundtrip() {
        // Pure primaries are unchanged by the sRGB -> linear conversion, so
        // the round-trip is exact.
        let light = AmbientLight::new_with(Color::new_hex(0xff0000), 1.0);
        assert_eq!(light.color, Color::new_hex(0xff0000));
        assert_eq!(light.color, Color::new_rgb(1.0, 0.0, 0.0));
    }

    #[test]
    fn ambient_copy_from() {
        let mut source = AmbientLight::new_with(Color::new_hex(0x00ff00), 2.5);
        source.cast_shadow = true;
        source.visible = false;

        let mut target = AmbientLight::new();
        target.copy_from(&source);
        assert_eq!(target, source);

        // copy_from is a value copy: mutating the source afterwards must not
        // affect the target.
        source.intensity = 0.0;
        assert_eq!(source.intensity, 0.0);
        assert_eq!(target.intensity, 2.5);
    }

    #[test]
    fn ambient_light_trait() {
        let light = AmbientLight::new_with(Color::new_hex(0x0000ff), 0.25);
        assert_eq!(light.color(), Color::new_hex(0x0000ff));
        assert_eq!(light.intensity(), 0.25);
        assert!(!light.cast_shadow());
        assert!(light.is_visible());
    }

    #[test]
    fn ambient_trait_object_downcast() {
        let light: &dyn Light = &AmbientLight::new();
        assert!(light.downcast_ref::<AmbientLight>().is_some());
    }

    #[test]
    fn ambient_visibility_and_shadow_flags() {
        let mut light = AmbientLight::new();
        light.visible = false;
        light.cast_shadow = true;
        assert!(!light.is_visible());
        assert!(light.cast_shadow());
    }
}
