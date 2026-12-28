//! `SpriteMaterial` — 1:1 Rust port of Three.js r188
//! [`SpriteMaterial.js`](https://github.com/mrdoob/three.js/blob/dev/src/materials/SpriteMaterial.js).
//!
//! A material for rendering instances of `Sprite`.
//!
//! ```js
//! const map = new THREE.TextureLoader().load( 'textures/sprite.png' );
//! const material = new THREE.SpriteMaterial( { map: map, color: 0xffffff } );
//!
//! const sprite = new THREE.Sprite( material );
//! sprite.scale.set(200, 200, 1);
//! scene.add( sprite );
//! ```
//!
//! # Rust notes
//!
//! * Upstream `map` / `alphaMap` are nullable `Texture` references; Rust stores
//!   them as [`Option<TextureHandle>`] into the `World` texture arena.
//! * Sprite materials are **transparent by default** (upstream overrides
//!   `this.transparent = true` after the base `Material` constructor).
//! * `rotation` is in radians (upstream `rotation`, default `0`).
//! * `fog` defaults to `true` (upstream `SpriteMaterial` sets it explicitly).
//!
//! # Numerical parity
//!
//! Default values are copied verbatim from the upstream constructor:
//! `color = 0xffffff`, `map = null`, `alphaMap = null`, `rotation = 0`,
//! `sizeAttenuation = true`, `transparent = true`, `fog = true`.

#![allow(clippy::unreadable_literal, clippy::excessive_precision)]
#![allow(clippy::float_cmp, clippy::missing_const_for_fn)]

use std::any::Any;

use serde_json::Value;
use three_core::TextureHandle;
use three_math::{Color, Plane};

use crate::material::{
    copy_accessors, impl_material, ref_accessors, Blending, BlendingEquation, BlendingFactor,
    DepthFunc, Material, Precision, Side, StencilFunc, StencilOp, Uuid,
};
use crate::points_material::{base_material_defaults, base_material_fields};

/// Parameters for [`SpriteMaterial`].
///
/// Mirrors the upstream `SpriteMaterial` constructor plus every inherited
/// [`Material`](crate::material::Material) property, because upstream
/// `setValues( parameters )` accepts inherited fields too.
///
/// ```
/// use three_materials::SpriteMaterialParameters;
/// use three_math::Color;
///
/// let params = SpriteMaterialParameters {
///     color: Color::new_hex(0xff_0000),
///     rotation: 0.5,
///     ..Default::default()
/// };
/// assert_eq!(params.rotation, 0.5);
/// ```
#[derive(Clone, Debug)]
#[repr(C)]
pub struct SpriteMaterialParameters {
    /// Color of the material (upstream `color`, default `0xffffff`).
    pub color: Color,
    /// The color map, optionally with an alpha channel (upstream `map`).
    ///
    /// `map` represents color data and the texture must be assigned an sRGB
    /// color space. The texture color is modulated by [`Self::color`].
    pub map: Option<TextureHandle>,
    /// The alpha map, a grayscale texture controlling opacity (upstream
    /// `alphaMap`).
    ///
    /// Only the color of the texture is used, ignoring the alpha channel. The
    /// renderer samples the green channel for extra precision.
    pub alpha_map: Option<TextureHandle>,
    /// The rotation of the sprite in radians (upstream `rotation`, default `0`).
    pub rotation: f32,
    /// Whether sprite size is attenuated by camera depth (upstream
    /// `sizeAttenuation`, default `true`, perspective camera only).
    pub size_attenuation: bool,
    base_material_fields!();
}

impl Default for SpriteMaterialParameters {
    /// Upstream defaults: `color = 0xffffff`, `rotation = 0`,
    /// `sizeAttenuation = true`, `transparent = true`, `fog = true`, plus the
    /// base `Material` defaults.
    ///
    /// `transparent` is a base `Material` field whose upstream default is
    /// `false`; `SpriteMaterial` overrides it to `true` after the base
    /// constructor, so the override is applied after [`base_material_defaults`].
    fn default() -> Self {
        let mut parameters = Self {
            color: Color::new_hex(0xff_ffff),
            map: None,
            alpha_map: None,
            rotation: 0.0,
            size_attenuation: true,
            base_material_defaults!(),
        };
        // Upstream `SpriteMaterial` constructor: `this.transparent = true`.
        parameters.transparent = true;
        parameters
    }
}

/// A material for rendering instances of `Sprite`.
///
/// See the [module documentation](self) for the upstream example.
///
/// ```
/// use three_materials::{SpriteMaterial, SpriteMaterialParameters};
/// use three_math::Color;
///
/// let material = SpriteMaterial::new(SpriteMaterialParameters {
///     color: Color::new_hex(0xff_ffff),
///     ..Default::default()
/// });
/// assert!(material.transparent());
/// assert_eq!(material.rotation(), 0.0);
/// ```
#[derive(Clone, Debug)]
#[repr(C)]
pub struct SpriteMaterial {
    /// Unique identifier (upstream `Material#uuid`).
    pub uuid: Uuid,
    /// Optional name (upstream `Material#name`).
    pub name: String,
    /// Version counter, bumped by [`Material::needs_update`] (upstream `Material#version`).
    pub version: u32,
    /// All material state (upstream constructor fields).
    pub parameters: SpriteMaterialParameters,
}

impl SpriteMaterial {
    /// Creates a material from `parameters` with a fresh UUID, empty name and
    /// version `0`.
    #[must_use]
    pub fn new(parameters: SpriteMaterialParameters) -> Self {
        Self {
            uuid: Uuid::generate(),
            name: String::new(),
            version: 0,
            parameters,
        }
    }

    /// Type-testing flag, upstream `isSpriteMaterial = true`.
    #[must_use]
    pub const fn is_sprite_material(&self) -> bool {
        true
    }

    /// Sets the alpha test threshold, bumping the version when crossing the
    /// zero boundary.
    ///
    /// Mirrors the upstream `alphaTest` setter quirk: the version is
    /// incremented only when `(old > 0) != (new > 0)`.
    pub fn set_alpha_test(&mut self, value: f32) {
        if (self.parameters.alpha_test > 0.0) != (value > 0.0) {
            self.version = self.version.wrapping_add(1);
        }
        self.parameters.alpha_test = value;
    }

    /// Copies every property from `source` except `uuid` and `version`,
    /// mirroring upstream `SpriteMaterial.copy( source )`.
    ///
    /// The `user_data` JSON value is deep-cloned, matching upstream's
    /// `JSON.parse( JSON.stringify( source.userData ) )`.
    pub fn copy_from(&mut self, source: &Self) {
        self.name = source.name.clone();
        self.parameters = source.parameters.clone();
    }

    /// Returns a shared reference to the parameter struct.
    #[must_use]
    pub fn parameters(&self) -> &SpriteMaterialParameters {
        &self.parameters
    }

    /// Returns an exclusive reference to the parameter struct.
    #[must_use]
    pub fn parameters_mut(&mut self) -> &mut SpriteMaterialParameters {
        &mut self.parameters
    }

    copy_accessors!(
        color => set_color: Color,
        map => set_map: Option<TextureHandle>,
        alpha_map => set_alpha_map: Option<TextureHandle>,
        rotation => set_rotation: f32,
        size_attenuation => set_size_attenuation: bool,
        fog => set_fog: bool,
    );

    ref_accessors!(
        wireframe_line_cap => set_wireframe_line_cap: String,
        wireframe_line_join => set_wireframe_line_join: String,
        user_data => set_user_data: Value,
        clipping_planes => set_clipping_planes: Option<Vec<Plane>>,
    );
}

impl Default for SpriteMaterial {
    /// Constructs a default [`SpriteMaterial`] (upstream `new SpriteMaterial()`).
    fn default() -> Self {
        Self::new(SpriteMaterialParameters::default())
    }
}

impl_material!(SpriteMaterial);

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)] // Exact-value parity assertions against upstream defaults.

    use super::*;
    use crate::material::Material;
    use three_core::Handle;

    fn texture(index: u32) -> TextureHandle {
        TextureHandle::from_handle(Handle::new(index, 0))
    }

    #[test]
    fn sprite_default_values_match_upstream() {
        let material = SpriteMaterial::default();

        // Upstream `new SpriteMaterial()` constructor defaults.
        assert_eq!(material.color(), Color::new_hex(0xff_ffff));
        assert_eq!(material.map(), None);
        assert_eq!(material.alpha_map(), None);
        assert_eq!(material.rotation(), 0.0);
        assert!(material.size_attenuation());
        assert!(material.transparent()); // overridden: sprite materials are transparent
        assert!(material.fog());

        // Base Material defaults.
        assert!(!material.uuid.is_nil());
        assert_eq!(material.uuid.to_string().len(), 36);
        assert!(material.name.is_empty());
        assert_eq!(material.version, 0);
        assert_eq!(material.opacity(), 1.0);
        assert_eq!(material.side(), Side::Front);
        assert_eq!(material.blending(), Blending::Normal);
        assert!(!material.wireframe());
        assert!(!material.flat_shading());
    }

    #[test]
    fn sprite_parameters_default_transparent() {
        // The parameters struct itself (not just the material) defaults to
        // transparent, matching upstream `new SpriteMaterial()`.
        let parameters = SpriteMaterialParameters::default();
        assert!(parameters.transparent);
        assert_eq!(parameters.opacity, 1.0);
        assert!(parameters.fog);
    }

    #[test]
    fn sprite_rotation_map() {
        let map = texture(3);
        let alpha_map = texture(4);

        let mut material = SpriteMaterial::new(SpriteMaterialParameters {
            map: Some(map),
            alpha_map: Some(alpha_map),
            rotation: std::f32::consts::FRAC_PI_2,
            size_attenuation: false,
            ..Default::default()
        });

        assert_eq!(material.map(), Some(map));
        assert_eq!(material.alpha_map(), Some(alpha_map));
        assert_eq!(material.rotation(), std::f32::consts::FRAC_PI_2);
        assert!(!material.size_attenuation());
        assert!(material.transparent());

        // Rotation is stored verbatim (radians, no clamping upstream).
        material.set_rotation(-std::f32::consts::PI);
        assert_eq!(material.rotation(), -std::f32::consts::PI);
        material.set_rotation(0.0);
        assert_eq!(material.rotation(), 0.0);

        // Maps can be cleared at runtime.
        material.set_map(None);
        assert_eq!(material.map(), None);
    }

    #[test]
    fn sprite_size_attenuation_and_fog() {
        let mut material = SpriteMaterial::default();
        assert!(material.size_attenuation());
        assert!(material.fog());

        material.set_size_attenuation(false);
        material.set_fog(false);
        assert!(!material.size_attenuation());
        assert!(!material.fog());
    }

    #[test]
    fn sprite_copy_from_and_clone() {
        let mut source = SpriteMaterial::default();
        source.set_name("sprite");
        source.set_rotation(1.0);
        source.set_color(Color::new_hex(0x0000ff));
        source.set_opacity(0.5);
        source.needs_update();

        let mut target = SpriteMaterial::default();
        let target_uuid = target.uuid;
        target.copy_from(&source);

        assert_eq!(target.uuid, target_uuid);
        assert_eq!(target.version, 0);
        assert_eq!(target.name(), "sprite");
        assert_eq!(target.rotation(), 1.0);
        assert_eq!(target.color().get_hex(), 0x0000ff);
        assert_eq!(target.opacity(), 0.5);

        let cloned = source.clone();
        assert_eq!(cloned.uuid, source.uuid);
        assert_eq!(cloned.rotation(), source.rotation());
        assert_eq!(cloned.color(), source.color());
        let boxed = source.clone_box();
        assert!(boxed.as_any().is::<SpriteMaterial>());
    }

    #[test]
    fn sprite_trait_setters_and_alpha_test() {
        let mut material = SpriteMaterial::default();
        material.set_transparent(false);
        material.set_opacity(0.75);
        material.set_side(Side::Double);
        material.set_name("sprite-material");

        assert!(!material.transparent());
        assert_eq!(material.opacity(), 0.75);
        assert_eq!(material.side(), Side::Double);
        assert_eq!(material.name(), "sprite-material");

        // alphaTest setter bumps version only when crossing zero.
        material.set_alpha_test(0.5);
        assert_eq!(material.version, 1);
        material.set_alpha_test(0.25);
        assert_eq!(material.version, 1);
        material.set_alpha_test(0.0);
        assert_eq!(material.version, 2);
    }

    #[test]
    fn sprite_color_hex_parity() {
        // Upstream: `new THREE.Color(0x0000ff).getHex() === 0x0000ff`.
        let color = Color::new_hex(0x0000ff);
        assert_eq!(color.get_hex(), 0x0000ff);
        assert_eq!(color.b, 1.0);
        assert_eq!(color.r, 0.0);
        assert_eq!(color.g, 0.0);

        let material = SpriteMaterial::new(SpriteMaterialParameters {
            color,
            ..Default::default()
        });
        assert_eq!(material.color().get_hex(), 0x0000ff);
    }

    #[test]
    fn sprite_mutable_base_state() {
        let mut material = SpriteMaterial::default();
        material.parameters.depth_func = DepthFunc::Less;
        material.parameters.stencil_func = StencilFunc::Always;
        material.parameters.stencil_fail = StencilOp::Keep;
        material.parameters.clipping_planes = None;
        assert_eq!(material.parameters.depth_func, DepthFunc::Less);
        assert_eq!(material.parameters.stencil_func, StencilFunc::Always);
        assert_eq!(material.parameters.stencil_fail, StencilOp::Keep);
        assert!(material.parameters.clipping_planes.is_none());
    }
}
