//! Hemisphere light: [`HemisphereLight`].
//!
//! 1:1 port of Three.js r188's
//! [`src/lights/HemisphereLight.js`](https://github.com/mrdoob/three.js/blob/dev/src/lights/HemisphereLight.js).
//!
//! A light source positioned directly above the scene, with color fading from
//! the sky color to the ground color. This light cannot be used to cast
//! shadows.
//!
//! ```rust
//! # use three_lights::HemisphereLight;
//! # use three_math::Color;
//! let light = HemisphereLight::new_with(
//!     Color::new_hex(0xffffbb), // sky
//!     Color::new_hex(0x080820), // ground
//!     1.0,
//! );
//! ```
//!
//! # Upstream parity
//!
//! * `color` — the **sky** color, inherited from `Light.color`
//!   (default white `0xffffff`). Upstream stores the sky color in the
//!   inherited `color` property; there is no separate `skyColor` field.
//! * `ground_color` — `HemisphereLight.groundColor` (default white
//!   `0xffffff`).
//! * `intensity` — inherited `Light.intensity` (default `1`).
//! * `cast_shadow` — `Object3D.castShadow` (default `false`). Upstream
//!   documents that hemisphere lights cannot cast shadows.
//! * `visible` — `Object3D.visible` (default `true`).
//! * `isHemisphereLight` — the JS type-test flag is replaced by the
//!   [`Light`] trait plus downcasting.
//!
//! # Position
//!
//! Upstream's constructor sets `position.copy(Object3D.DEFAULT_UP)` — i.e. the
//! light sits at `(0, 1, 0)` — and calls `updateMatrix()`. In `three-rs` the
//! transform lives on the arena `Object3D` node, so the equivalent setup is:
//!
//! ```rust,ignore
//! let handle = scene.create_light();
//! scene.set_position(handle, 0.0, 1.0, 0.0);
//! ```
//!
//! [`Light`]: crate::Light

#![allow(clippy::missing_const_for_fn)] // const-ness depends on dependency crates
#![allow(clippy::float_cmp)] // exact f32 equality is intentional (JS parity)
#![allow(clippy::unreadable_literal)] // hex color triplets (0xff0000) are the domain language

use std::any::Any;

use three_math::Color;

use crate::light::{DEFAULT_INTENSITY, Light};

/// A light source positioned directly above the scene, with color fading from
/// the sky color to the ground color.
///
/// This light cannot be used to cast shadows.
///
/// ```rust
/// # use three_lights::HemisphereLight;
/// let light = HemisphereLight::new();
/// assert_eq!(light.ground_color, three_math::Color::WHITE);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct HemisphereLight {
    /// The sky color (upstream `Light.color`). Default white (`0xffffff`).
    pub color: Color,
    /// The ground color (upstream `HemisphereLight.groundColor`). Default
    /// white (`0xffffff`).
    pub ground_color: Color,
    /// The light's intensity. Default `1`.
    pub intensity: f32,
    /// Whether the light casts shadows. Default `false`.
    pub cast_shadow: bool,
    /// Whether the light is visible. Default `true`.
    pub visible: bool,
}

impl Default for HemisphereLight {
    /// Returns [`HemisphereLight::new`] (white sky and ground, intensity `1`).
    fn default() -> Self {
        Self::new()
    }
}

impl HemisphereLight {
    /// Constructs a new hemisphere light with the upstream defaults:
    /// white sky color, white ground color, intensity `1`,
    /// `cast_shadow = false`, `visible = true`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            color: Color::new(),
            ground_color: Color::new(),
            intensity: DEFAULT_INTENSITY,
            cast_shadow: false,
            visible: true,
        }
    }

    /// Constructs a new hemisphere light with the given sky color, ground
    /// color and intensity.
    ///
    /// Mirrors the upstream constructor
    /// `new HemisphereLight(skyColor, groundColor, intensity)`.
    /// `cast_shadow` is `false` and `visible` is `true`.
    #[must_use]
    pub fn new_with(sky_color: Color, ground_color: Color, intensity: f32) -> Self {
        Self {
            color: sky_color,
            ground_color,
            intensity,
            cast_shadow: false,
            visible: true,
        }
    }

    /// Copies the values of `source` into this light.
    ///
    /// Port of upstream `HemisphereLight.copy(source)` (the `Object3D`-level
    /// fields are not part of this payload; they live on the arena `Object3D`
    /// node).
    pub fn copy_from(&mut self, source: &Self) {
        self.color = source.color;
        self.ground_color = source.ground_color;
        self.intensity = source.intensity;
        self.cast_shadow = source.cast_shadow;
        self.visible = source.visible;
    }
}

impl Light for HemisphereLight {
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
    fn hemisphere_defaults() {
        let light = HemisphereLight::new();
        assert_eq!(light.color, Color::WHITE);
        assert_eq!(light.ground_color, Color::WHITE);
        assert_eq!(light.intensity, 1.0);
        assert!(!light.cast_shadow);
        assert!(light.visible);
    }

    #[test]
    fn hemisphere_default_impl_matches_new() {
        assert_eq!(HemisphereLight::default(), HemisphereLight::new());
    }

    #[test]
    fn hemisphere_ground_color() {
        let sky = Color::new_hex(0xffffbb);
        let ground = Color::new_hex(0x080820);
        let light = HemisphereLight::new_with(sky, ground, 1.0);

        // The sky color is the inherited `color` property.
        assert_eq!(light.color, sky);
        assert_eq!(light.ground_color, ground);
        assert_eq!(light.intensity, 1.0);
        assert!(!light.cast_shadow);
        assert!(light.visible);
    }

    #[test]
    fn hemisphere_ground_color_is_independent() {
        // Mutating the ground color must not touch the sky color.
        let mut light = HemisphereLight::new();
        light.ground_color = Color::new_hex(0x000000);
        assert_eq!(light.ground_color, Color::BLACK);
        assert_eq!(light.color, Color::WHITE);
    }

    #[test]
    fn hemisphere_copy_from() {
        let mut source =
            HemisphereLight::new_with(Color::new_hex(0xff0000), Color::new_hex(0x0000ff), 0.75);
        source.cast_shadow = true;
        source.visible = false;

        let mut target = HemisphereLight::new();
        target.copy_from(&source);
        assert_eq!(target, source);

        source.ground_color = Color::WHITE;
        assert_eq!(source.ground_color, Color::WHITE);
        assert_eq!(target.ground_color, Color::new_hex(0x0000ff));
    }

    #[test]
    fn hemisphere_light_trait() {
        let sky = Color::new_hex(0xffffbb);
        let light = HemisphereLight::new_with(sky, Color::BLACK, 0.5);
        assert_eq!(light.color(), sky);
        assert_eq!(light.intensity(), 0.5);
        assert!(!light.cast_shadow());
        assert!(light.is_visible());
    }

    #[test]
    fn hemisphere_trait_object_downcast() {
        let light: &dyn Light = &HemisphereLight::new();
        assert!(light.downcast_ref::<HemisphereLight>().is_some());
    }
}
