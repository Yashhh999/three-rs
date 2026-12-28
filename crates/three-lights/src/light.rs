//! Light trait and shared light machinery.
//!
//! 1:1 port of Three.js r188's
//! [`src/lights/Light.js`](https://github.com/mrdoob/three.js/blob/dev/src/lights/Light.js).
//!
//! # Design
//!
//! Upstream `Light` is an abstract class extending `Object3D`; every concrete
//! light (`AmbientLight`, `HemisphereLight`, `DirectionalLight`, `PointLight`,
//! `SpotLight`, `RectAreaLight`, `LightProbe`) inherits `color`, `intensity`
//! and the `Object3D` transform / visibility / shadow flags. `three-rs` stores
//! the scene graph in arenas (`World::objects` + `World::lights`), so the
//! concrete light types in this crate are **plain data structs** — no
//! `Rc<RefCell<T>>`, no inheritance, no interior mutability:
//!
//! * The [`Light`] trait is the frozen, type-erased interface every light
//!   implements. It mirrors the upstream `Light` base class: `color()`,
//!   `intensity()`, `cast_shadow()`, `is_visible()` plus `as_any()` /
//!   `as_any_mut()` for downcasting. Downcasting replaces the JS `isLight` /
//!   `isAmbientLight` / ... type-test flags.
//! * Every concrete light struct exposes the upstream JS properties as public
//!   fields. The four fields common to every light are:
//!   * `color: Color` — inherited `Light.color` (default white).
//!   * `intensity: f32` — inherited `Light.intensity` (default `1`).
//!   * `cast_shadow: bool` — `Object3D.castShadow` (default `false`).
//!   * `visible: bool` — `Object3D.visible` (default `true`).
//! * The `Object3D`-level transform (`position`, `quaternion`, `scale`, ...)
//!   lives on the arena `Object3D` node that references the light payload,
//!   exactly like the rest of the scene graph. Upstream lights that position
//!   themselves in their constructor (`HemisphereLight` and `DirectionalLight`
//!   default to `(0, 1, 0)`) document the equivalent `Object3D` setup.
//!
//! # Scene-graph integration
//!
//! Lights are registered in a [`World`](three_core::World) as the flat
//! `three_core::Light` payload (`kind`, `color`, `intensity`, `cast_shadow`,
//! `shadow`). The typed structs in this crate are the ergonomic constructors:
//!
//! ```rust
//! # use three_lights::AmbientLight;
//! # use three_math::Color;
//! let light = AmbientLight::new_with(Color::new_hex(0x404040), 1.0);
//! // ... then copy the fields into the arena payload:
//! // let handle = scene.create_light();
//! // let payload = scene.light_mut(handle);
//! // payload.kind = three_core::LightKind::Ambient;
//! // payload.color = light.color;
//! // payload.intensity = light.intensity;
//! ```
//!
//! # Numerical parity
//!
//! All defaults are bit-exact copies of the upstream constructor defaults
//! (`color = 0xffffff`, `intensity = 1`, `castShadow = false`,
//! `visible = true`). Floating point values are `f32`, matching the GPU.

#![allow(clippy::missing_const_for_fn)] // const-ness depends on dependency crates
#![allow(clippy::float_cmp)] // exact f32 equality is intentional (JS parity)
#![allow(clippy::unreadable_literal)] // hex color triplets (0xff0000) are the domain language

use std::any::Any;

use three_math::Color;

/// The default light intensity, matching `Light(intensity = 1)`.
pub const DEFAULT_INTENSITY: f32 = 1.0;

/// Abstract base trait for all lights.
///
/// Port of the upstream `Light` class (which extends `Object3D`). Every
/// concrete light type in this crate implements this trait; the renderer
/// accepts `&dyn Light` / `Box<dyn Light>` and downcasts through
/// [`Light::as_any`] when it needs type-specific data.
///
/// ```rust
/// # use three_lights::{AmbientLight, Light};
/// let light = AmbientLight::new();
/// assert_eq!(light.color(), three_math::Color::WHITE);
/// assert_eq!(light.intensity(), 1.0);
/// assert!(!light.cast_shadow());
/// assert!(light.is_visible());
/// ```
pub trait Light: Send + Sync {
    /// Returns this light as a type-erased `&dyn Any`, enabling downcasting
    /// to the concrete light type.
    fn as_any(&self) -> &dyn Any;

    /// Returns this light as a type-erased `&mut dyn Any`, enabling downcasting
    /// to the concrete light type.
    fn as_any_mut(&mut self) -> &mut dyn Any;

    /// Returns the light's color.
    fn color(&self) -> Color;

    /// Returns the light's intensity.
    fn intensity(&self) -> f32;

    /// Returns whether the light casts shadows.
    fn cast_shadow(&self) -> bool;

    /// Returns whether the light is visible.
    fn is_visible(&self) -> bool;
}

impl dyn Light {
    /// Downcasts this trait object to a concrete light type, returning `None`
    /// when the types do not match.
    ///
    /// ```rust
    /// # use three_lights::{AmbientLight, Light};
    /// let light: &dyn Light = &AmbientLight::new();
    /// assert!(light.downcast_ref::<AmbientLight>().is_some());
    /// ```
    #[must_use]
    pub fn downcast_ref<T: Light + 'static>(&self) -> Option<&T> {
        self.as_any().downcast_ref::<T>()
    }

    /// Downcasts this trait object to a concrete light type, returning `None`
    /// when the types do not match.
    #[must_use]
    pub fn downcast_mut<T: Light + 'static>(&mut self) -> Option<&mut T> {
        self.as_any_mut().downcast_mut::<T>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AmbientLight, DirectionalLight, HemisphereLight};
    use three_math::Color;

    /// Asserts the four common trait accessors against expected values.
    fn assert_light(light: &dyn Light, color: Color, intensity: f32) {
        assert_eq!(light.color(), color);
        assert_eq!(light.intensity(), intensity);
        assert!(!light.cast_shadow());
        assert!(light.is_visible());
    }

    #[test]
    fn light_trait_color_intensity() {
        let red = Color::new_hex(0xff0000);
        assert_light(&AmbientLight::new_with(red, 2.0), red, 2.0);
        assert_light(&HemisphereLight::new_with(red, Color::WHITE, 0.5), red, 0.5);
        assert_light(&DirectionalLight::new_with(red, 3.0), red, 3.0);
    }

    #[test]
    fn light_trait_defaults() {
        assert_light(&AmbientLight::new(), Color::WHITE, 1.0);
        assert_light(&HemisphereLight::new(), Color::WHITE, 1.0);
        assert_light(&DirectionalLight::new(), Color::WHITE, 1.0);
    }

    #[test]
    fn light_trait_downcast() {
        let ambient = AmbientLight::new();
        let light: &dyn Light = &ambient;
        assert!(light.downcast_ref::<AmbientLight>().is_some());
        assert!(light.downcast_ref::<DirectionalLight>().is_none());

        let mut directional = DirectionalLight::new();
        let light: &mut dyn Light = &mut directional;
        let downcast = light
            .downcast_mut::<DirectionalLight>()
            .expect("directional");
        downcast.intensity = 4.0;
        assert_eq!(directional.intensity, 4.0);
    }

    #[test]
    fn light_trait_object_safety() {
        // The trait must be usable as a trait object (renderer hot path).
        let ambient = AmbientLight::new();
        let hemisphere = HemisphereLight::new();
        let directional = DirectionalLight::new();
        let lights: Vec<&dyn Light> = vec![&ambient, &hemisphere, &directional];
        assert_eq!(lights.len(), 3);
        for light in lights {
            assert_eq!(light.intensity(), DEFAULT_INTENSITY);
        }
    }
}
