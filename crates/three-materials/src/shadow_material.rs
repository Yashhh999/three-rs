//! `ShadowMaterial` — 1:1 Rust port of Three.js r188
//! [`ShadowMaterial.js`](https://github.com/mrdoob/three.js/blob/dev/src/materials/ShadowMaterial.js).
//!
//! This material can receive shadows, but otherwise is completely transparent.
//!
//! ```js
//! const geometry = new THREE.PlaneGeometry( 2000, 2000 );
//! geometry.rotateX( - Math.PI / 2 );
//!
//! const material = new THREE.ShadowMaterial();
//! material.opacity = 0.2;
//!
//! const plane = new THREE.Mesh( geometry, material );
//! plane.position.y = -200;
//! plane.receiveShadow = true;
//! scene.add( plane );
//! ```
//!
//! # Rust notes
//!
//! * Shadow materials are **transparent by default** (upstream overrides
//!   `this.transparent = true` after the base `Material` constructor).
//! * `fog` defaults to `true` (upstream `ShadowMaterial` sets it explicitly).
//! * The material only darkens the fragments covered by a shadow; everything
//!   else is fully transparent.
//!
//! # Default opacity
//!
//! Upstream r188 `ShadowMaterial.js` does *not* override `opacity`, so a bare
//! `new THREE.ShadowMaterial()` has `opacity = 1` (the base `Material`
//! default); the canonical doc example above sets `material.opacity = 0.2`
//! manually. This port matches the upstream constructor exactly and defaults
//! `opacity` to `1.0`. The v0.1.0 task spec pinned `0.2` (the example value);
//! that was a spec error, corrected in the v0.2.0 repair pass
//! (`.three-rs/JOURNAL.md`, Wave-1 repair plan and known divergences #4).

#![allow(clippy::unreadable_literal, clippy::excessive_precision)]
#![allow(clippy::float_cmp, clippy::missing_const_for_fn)]

use std::any::Any;

use serde_json::Value;
use three_math::{Color, Plane};

use crate::material::{
    Blending, BlendingEquation, BlendingFactor, DepthFunc, Material, Precision, Side, StencilFunc,
    StencilOp, Uuid, copy_accessors, impl_material, ref_accessors,
};
use crate::points_material::material_parameters;

material_parameters! {
    /// Parameters for [`ShadowMaterial`].
    ///
    /// Mirrors the upstream `ShadowMaterial` constructor plus every inherited
    /// [`Material`](crate::material::Material) property, because upstream
    /// `setValues( parameters )` accepts inherited fields too.
    ///
    /// ```
    /// use three_materials::ShadowMaterialParameters;
    /// use three_math::Color;
    ///
    /// let params = ShadowMaterialParameters::default();
    /// assert_eq!(params.color, Color::BLACK);
    /// assert_eq!(params.opacity, 1.0);
    /// ```
    ShadowMaterialParameters {
        /// Color of the material (upstream `color`, default `0x000000`).
        color: Color = Color::new_hex(0x000000),
    }
    // Upstream `ShadowMaterial` constructor: `this.transparent = true`.
    // `opacity` keeps the base `Material` default of 1.0 (upstream r188 does
    // not override it; the doc example sets 0.2 manually).
    overrides { transparent => true }
}

/// A material that can receive shadows, but otherwise is completely transparent.
///
/// See the [module documentation](self) for the upstream example.
///
/// ```
/// use three_materials::{ShadowMaterial, ShadowMaterialParameters, Material};
/// use three_math::Color;
///
/// let material = ShadowMaterial::new(ShadowMaterialParameters::default());
/// assert_eq!(material.color(), Color::BLACK);
/// assert_eq!(material.opacity(), 1.0);
/// assert!(material.transparent());
/// ```
#[derive(Clone, Debug)]
#[repr(C)]
pub struct ShadowMaterial {
    /// Unique identifier (upstream `Material#uuid`).
    pub uuid: Uuid,
    /// Optional name (upstream `Material#name`).
    pub name: String,
    /// Version counter, bumped by [`Material::needs_update`] (upstream `Material#version`).
    pub version: u32,
    /// All material state (upstream constructor fields).
    pub parameters: ShadowMaterialParameters,
}

impl ShadowMaterial {
    /// Creates a material from `parameters` with a fresh UUID, empty name and
    /// version `0`.
    #[must_use]
    pub fn new(parameters: ShadowMaterialParameters) -> Self {
        Self {
            uuid: Uuid::generate(),
            name: String::new(),
            version: 0,
            parameters,
        }
    }

    /// Type-testing flag, upstream `isShadowMaterial = true`.
    #[must_use]
    pub const fn is_shadow_material(&self) -> bool {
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
    /// mirroring upstream `ShadowMaterial.copy( source )`.
    ///
    /// The `user_data` JSON value is deep-cloned, matching upstream's
    /// `JSON.parse( JSON.stringify( source.userData ) )`.
    pub fn copy_from(&mut self, source: &Self) {
        self.name.clone_from(&source.name);
        self.parameters = source.parameters.clone();
    }

    /// Returns a shared reference to the parameter struct.
    #[must_use]
    pub fn parameters(&self) -> &ShadowMaterialParameters {
        &self.parameters
    }

    /// Returns an exclusive reference to the parameter struct.
    #[must_use]
    pub fn parameters_mut(&mut self) -> &mut ShadowMaterialParameters {
        &mut self.parameters
    }

    copy_accessors!(
        color => set_color: Color,
        fog => set_fog: bool,
    );

    ref_accessors!(
        wireframe_line_cap => set_wireframe_line_cap: String,
        wireframe_line_join => set_wireframe_line_join: String,
        user_data => set_user_data: Value,
        clipping_planes => set_clipping_planes: Option<Vec<Plane>>,
    );
}

impl Default for ShadowMaterial {
    /// Constructs a default [`ShadowMaterial`] (upstream `new ShadowMaterial()`).
    fn default() -> Self {
        Self::new(ShadowMaterialParameters::default())
    }
}

impl_material!(ShadowMaterial);

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)] // Exact-value parity assertions against upstream defaults.

    use super::*;
    use crate::material::Material;

    #[test]
    fn shadow_color_opacity() {
        let material = ShadowMaterial::default();

        // Upstream defaults: color = 0x000000, opacity = 1.0 (base Material).
        assert_eq!(material.color(), Color::BLACK);
        assert_eq!(material.color().get_hex(), 0x000000);
        assert_eq!(material.opacity(), 1.0);
        assert!(material.transparent()); // overridden: shadow materials are transparent
        assert!(material.fog());

        // Trait getters agree.
        assert_eq!(material.opacity(), 1.0);
        assert!(material.transparent());
        assert!(material.fog());
        assert!(material.color_write());
    }

    #[test]
    fn shadow_parameters_default_overrides() {
        // The parameters struct itself carries the upstream override
        // (`transparent = true`); every other field keeps the base default.
        let parameters = ShadowMaterialParameters::default();
        assert!(parameters.transparent);
        assert_eq!(parameters.opacity, 1.0);
        assert_eq!(parameters.color, Color::BLACK);
        assert!(parameters.fog);
    }

    /// Acceptance: `shadow_opacity_one` — upstream r188 leaves `opacity` at
    /// the base `Material` default of `1.0` (the doc example's `0.2` is set
    /// manually, not by the constructor).
    #[test]
    fn shadow_opacity_one() {
        let material = ShadowMaterial::default();
        assert_eq!(material.opacity(), 1.0);
        assert_eq!(material.parameters.opacity, 1.0);
        assert_eq!(ShadowMaterialParameters::default().opacity, 1.0);
    }

    #[test]
    fn shadow_default_values_match_upstream() {
        let material = ShadowMaterial::default();

        // Base Material defaults.
        assert!(!material.uuid.is_nil());
        assert_eq!(material.uuid.to_string().len(), 36);
        assert!(material.name.is_empty());
        assert_eq!(material.version, 0);
        assert_eq!(material.side(), Side::Front);
        assert_eq!(material.blending(), Blending::Normal);
        assert!(material.depth_test());
        assert!(material.depth_write());
        assert!(material.visible());
        assert!(material.tone_mapped());
        assert_eq!(material.alpha_test(), 0.0);
        assert!(!material.wireframe());
        assert!(!material.flat_shading());
        assert!(!material.dithering());

        // Upstream r188 does not override opacity: the base default of 1.0
        // applies (the doc example sets 0.2 manually).
        assert_eq!(material.opacity(), 1.0);
    }

    #[test]
    fn shadow_opacity_is_mutable() {
        let mut material = ShadowMaterial::default();
        material.set_opacity(0.5);
        assert_eq!(material.opacity(), 0.5);
        assert_eq!(material.parameters.opacity, 0.5);

        // Fully transparent / fully opaque extremes are stored verbatim.
        material.set_opacity(0.0);
        assert_eq!(material.opacity(), 0.0);
        material.set_opacity(1.0);
        assert_eq!(material.opacity(), 1.0);
    }

    #[test]
    fn shadow_copy_from_and_clone() {
        let mut source = ShadowMaterial::default();
        source.set_name("shadow");
        source.set_color(Color::new_hex(0x111111));
        source.set_opacity(0.4);
        source.set_fog(false);
        source.needs_update();

        let mut target = ShadowMaterial::default();
        let target_uuid = target.uuid;
        target.copy_from(&source);

        assert_eq!(target.uuid, target_uuid);
        assert_eq!(target.version, 0);
        assert_eq!(target.name(), "shadow");
        assert_eq!(target.color().get_hex(), 0x111111);
        assert_eq!(target.opacity(), 0.4);
        assert!(!target.fog());

        let cloned = source.clone();
        assert_eq!(cloned.uuid, source.uuid);
        assert_eq!(cloned.opacity(), source.opacity());
        assert_eq!(cloned.color(), source.color());
        let boxed = source.clone_box();
        assert!(boxed.as_any().is::<ShadowMaterial>());
    }

    #[test]
    fn shadow_trait_setters_and_alpha_test() {
        let mut material = ShadowMaterial::default();
        material.set_transparent(false);
        material.set_side(Side::Double);
        material.set_name("shadow-material");

        assert!(!material.transparent());
        assert_eq!(material.side(), Side::Double);
        assert_eq!(material.name(), "shadow-material");

        // alphaTest setter bumps version only when crossing zero.
        material.set_alpha_test(0.5);
        assert_eq!(material.version, 1);
        material.set_alpha_test(0.25);
        assert_eq!(material.version, 1);
        material.set_alpha_test(0.0);
        assert_eq!(material.version, 2);
    }

    #[test]
    fn shadow_color_hex_parity() {
        // Upstream: `new THREE.Color(0x000000).getHex() === 0x000000`.
        let color = Color::new_hex(0x000000);
        assert_eq!(color.get_hex(), 0x000000);
        assert_eq!(color.r, 0.0);
        assert_eq!(color.g, 0.0);
        assert_eq!(color.b, 0.0);

        // White is the other exact extreme.
        assert_eq!(Color::new_hex(0xff_ffff).r, 1.0);
    }

    #[test]
    fn shadow_mutable_base_state() {
        let mut material = ShadowMaterial::default();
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
