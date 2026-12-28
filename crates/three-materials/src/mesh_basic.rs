//! [`MeshBasicMaterial`]: an unlit material for flat or wireframe rendering.
//!
//! 1:1 Rust port of Three.js r188
//! [`MeshBasicMaterial.js`](https://github.com/mrdoob/three.js/blob/dev/src/materials/MeshBasicMaterial.js).
//! The material is **not affected by lights**: the fragment color is the
//! diffuse [`Color`] modulated by the optional `map`, `specularMap`,
//! `alphaMap`, `aoMap`, `lightMap` and environment `envMap`.
//!
//! # Examples
//!
//! ```ignore
//! use three_materials::{MeshBasicMaterial, MeshBasicMaterialParameters, Material};
//! use three_math::Color;
//!
//! let mut material = MeshBasicMaterial::new(MeshBasicMaterialParameters {
//!     color: Color::new_hex(0x00ff00),
//!     wireframe: true,
//!     ..Default::default()
//! });
//! assert!(material.wireframe());
//! material.needs_update();
//! assert_eq!(material.version(), 1);
//! ```

#![allow(clippy::unreadable_literal, clippy::excessive_precision)]
#![allow(clippy::float_cmp, clippy::missing_const_for_fn)]

use std::any::Any;

use serde_json::Value;
use three_core::TextureHandle;
use three_math::{Color, Euler, EulerOrder, Plane};

use crate::material::{
    Blending, BlendingEquation, BlendingFactor, CombineOperation, DepthFunc, Material, Precision,
    Side, StencilFunc, StencilOp, Uuid, copy_accessors, impl_material, material_parameters,
    ref_accessors,
};

material_parameters! {
    /// Parameters for [`MeshBasicMaterial`].
    ///
    /// Field-for-field parity with upstream `MeshBasicMaterial.js`; the base
    /// `Material.js` state is appended automatically with its upstream
    /// defaults.
    MeshBasicMaterialParameters {
        /// Color of the material (upstream `color`, default `0xffffff`).
        color: Color = Color::new_hex(0xff_ffff),
        /// The color map, optionally with an alpha channel (upstream `map`).
        map: Option<TextureHandle> = None,
        /// The light map (upstream `lightMap`).
        light_map: Option<TextureHandle> = None,
        /// Intensity of the baked light (upstream `lightMapIntensity`, default `1`).
        light_map_intensity: f32 = 1.0,
        /// The ambient occlusion map (upstream `aoMap`).
        ao_map: Option<TextureHandle> = None,
        /// Intensity of the ambient occlusion effect (upstream `aoMapIntensity`, default `1`).
        ao_map_intensity: f32 = 1.0,
        /// The specular map (upstream `specularMap`).
        specular_map: Option<TextureHandle> = None,
        /// The alpha map (upstream `alphaMap`).
        alpha_map: Option<TextureHandle> = None,
        /// The environment map (upstream `envMap`).
        env_map: Option<TextureHandle> = None,
        /// The rotation of the environment map in radians (upstream `envMapRotation`).
        env_map_rotation: Euler = Euler::new(0.0, 0.0, 0.0, EulerOrder::XYZ),
        /// How to combine the surface color with the environment map (upstream `combine`).
        combine: CombineOperation = CombineOperation::Multiply,
        /// How much the environment map affects the surface (upstream `reflectivity`, default `1`).
        reflectivity: f32 = 1.0,
        /// The index of refraction ratio (upstream `refractionRatio`, default `0.98`).
        refraction_ratio: f32 = 0.98,
    }
}

/// A material for drawing geometries in a simple shaded (flat or wireframe) way.
///
/// The material is not affected by lights. 1:1 Rust port of Three.js r188
/// `MeshBasicMaterial`.
#[derive(Clone, Debug)]
#[repr(C)]
pub struct MeshBasicMaterial {
    /// Unique identifier (upstream `Material#uuid`).
    pub uuid: Uuid,
    /// Optional name (upstream `Material#name`).
    pub name: String,
    /// Version counter, bumped by [`Material::needs_update`] (upstream `Material#version`).
    pub version: u32,
    /// All material state (upstream constructor fields).
    pub parameters: MeshBasicMaterialParameters,
}

impl MeshBasicMaterial {
    /// Creates a material from `parameters` with a fresh UUID, empty name and
    /// version `0`.
    #[must_use]
    pub fn new(parameters: MeshBasicMaterialParameters) -> Self {
        Self {
            uuid: Uuid::generate(),
            name: String::new(),
            version: 0,
            parameters,
        }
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

    /// Returns a shared reference to the parameter struct.
    #[must_use]
    pub fn parameters(&self) -> &MeshBasicMaterialParameters {
        &self.parameters
    }

    /// Returns an exclusive reference to the parameter struct.
    #[must_use]
    pub fn parameters_mut(&mut self) -> &mut MeshBasicMaterialParameters {
        &mut self.parameters
    }

    copy_accessors!(
        color => set_color: Color,
        map => set_map: Option<TextureHandle>,
        light_map => set_light_map: Option<TextureHandle>,
        light_map_intensity => set_light_map_intensity: f32,
        ao_map => set_ao_map: Option<TextureHandle>,
        ao_map_intensity => set_ao_map_intensity: f32,
        specular_map => set_specular_map: Option<TextureHandle>,
        alpha_map => set_alpha_map: Option<TextureHandle>,
        env_map => set_env_map: Option<TextureHandle>,
        env_map_rotation => set_env_map_rotation: Euler,
        combine => set_combine: CombineOperation,
        reflectivity => set_reflectivity: f32,
        refraction_ratio => set_refraction_ratio: f32,
    );

    ref_accessors!(
        wireframe_line_cap => set_wireframe_line_cap: String,
        wireframe_line_join => set_wireframe_line_join: String,
        user_data => set_user_data: Value,
        clipping_planes => set_clipping_planes: Option<Vec<Plane>>,
    );
}

impl Default for MeshBasicMaterial {
    fn default() -> Self {
        Self::new(MeshBasicMaterialParameters::default())
    }
}

impl_material!(MeshBasicMaterial);

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use three_core::Handle;

    fn texture(index: u32) -> TextureHandle {
        TextureHandle::from_handle(Handle::new(index, 0))
    }

    #[test]
    fn basic_default_color_white() {
        let material = MeshBasicMaterial::default();
        assert_eq!(material.color(), Color::new_hex(0xff_ffff));
        assert_eq!(material.color().r, 1.0);
        assert_eq!(material.color().g, 1.0);
        assert_eq!(material.color().b, 1.0);
        let parameters = MeshBasicMaterialParameters::default();
        assert_eq!(parameters.color, Color::new_hex(0xff_ffff));
    }

    #[test]
    fn basic_map_alpha_map() {
        let mut material = MeshBasicMaterial::default();
        assert_eq!(material.map(), None);
        assert_eq!(material.alpha_map(), None);
        let map = texture(1);
        let alpha = texture(2);
        material.set_map(Some(map));
        material.set_alpha_map(Some(alpha));
        assert_eq!(material.map(), Some(map));
        assert_eq!(material.alpha_map(), Some(alpha));
        assert_eq!(material.map().unwrap().index(), 1);
        assert_eq!(material.alpha_map().unwrap().index(), 2);
        // Mutable access through the public parameters struct.
        material.parameters_mut().map = Some(texture(3));
        assert_eq!(material.map().unwrap().index(), 3);
        // Clearing the map restores the upstream `null` default.
        material.set_map(None);
        assert_eq!(material.map(), None);
    }

    #[test]
    fn basic_defaults_match_upstream() {
        let material = MeshBasicMaterial::default();
        assert_eq!(material.light_map_intensity(), 1.0);
        assert_eq!(material.ao_map_intensity(), 1.0);
        assert_eq!(material.combine(), CombineOperation::Multiply);
        assert_eq!(material.reflectivity(), 1.0);
        assert_eq!(material.refraction_ratio(), 0.98);
        assert_eq!(
            material.env_map_rotation(),
            Euler::new(0.0, 0.0, 0.0, EulerOrder::XYZ)
        );
        assert!(material.fog());
        assert!(!material.wireframe());
        assert_eq!(material.wireframe_line_width(), 1.0);
        assert_eq!(material.wireframe_line_cap(), "round");
        assert_eq!(material.wireframe_line_join(), "round");
        assert_eq!(material.light_map(), None);
        assert_eq!(material.ao_map(), None);
        assert_eq!(material.specular_map(), None);
        assert_eq!(material.env_map(), None);
        assert!(!material.vertex_colors());
        assert!(!material.flat_shading());
    }

    #[test]
    fn basic_new_uuid_name_version() {
        let material = MeshBasicMaterial::new(MeshBasicMaterialParameters::default());
        assert!(!material.uuid.is_nil());
        assert_eq!(material.name, "");
        assert_eq!(material.version, 0);
        let other = MeshBasicMaterial::default();
        assert_ne!(material.uuid, other.uuid);
    }

    #[test]
    fn basic_trait_surface() {
        let mut material = MeshBasicMaterial::default();
        assert!(!material.transparent());
        assert_eq!(material.opacity(), 1.0);
        assert_eq!(material.side(), Side::Front);
        assert_eq!(material.blending(), Blending::Normal);
        assert!(material.depth_test());
        assert!(material.depth_write());
        material.set_transparent(true);
        material.set_opacity(0.5);
        material.set_side(Side::Double);
        assert!(material.transparent());
        assert_eq!(material.opacity(), 0.5);
        assert_eq!(material.side(), Side::Double);
        material.needs_update();
        assert_eq!(material.version(), 1);
        let cloned: Box<dyn Material> = material.clone_box();
        assert_eq!(cloned.opacity(), 0.5);
        assert!(cloned.downcast_ref::<MeshBasicMaterial>().is_some());
        assert!(cloned.is::<MeshBasicMaterial>());
    }

    #[test]
    fn basic_set_alpha_test_version_quirk() {
        let mut material = MeshBasicMaterial::default();
        // 0 -> positive crosses the boundary: version bumps.
        material.set_alpha_test(0.5);
        assert_eq!(material.version, 1);
        assert_eq!(material.alpha_test(), 0.5);
        // positive -> positive: no bump.
        material.set_alpha_test(0.75);
        assert_eq!(material.version, 1);
        // positive -> 0 crosses back: bump.
        material.set_alpha_test(0.0);
        assert_eq!(material.version, 2);
        assert_eq!(material.alpha_test(), 0.0);
    }

    #[test]
    fn basic_parameters_clone_debug() {
        let parameters = MeshBasicMaterialParameters::default();
        let cloned = parameters.clone();
        assert_eq!(cloned.color, parameters.color);
        assert_eq!(cloned.refraction_ratio, parameters.refraction_ratio);
        let debug = format!("{parameters:?}");
        assert!(debug.contains("MeshBasicMaterialParameters"));
        let material_debug = format!("{:?}", MeshBasicMaterial::default());
        assert!(material_debug.contains("MeshBasicMaterial"));
    }

    #[test]
    fn basic_mutable_base_state() {
        let mut material = MeshBasicMaterial::default();
        material.parameters.blending = Blending::Additive;
        material.parameters.blend_src = BlendingFactor::One;
        material.parameters.blend_dst = BlendingFactor::One;
        material.parameters.blend_equation = BlendingEquation::Add;
        assert_eq!(material.blending(), Blending::Additive);
        assert_eq!(material.blend_src(), BlendingFactor::One);
        assert_eq!(material.blend_dst(), BlendingFactor::One);
        assert_eq!(material.blend_equation(), BlendingEquation::Add);
        material.parameters.precision = Some(Precision::High);
        assert_eq!(material.precision(), Some(Precision::High));
        material.parameters.shadow_side = Some(Side::Back);
        assert_eq!(material.shadow_side(), Some(Side::Back));
        material.parameters.polygon_offset = true;
        material.parameters.polygon_offset_factor = 1.0;
        material.parameters.polygon_offset_units = 2.0;
        assert!(material.polygon_offset());
        assert_eq!(material.polygon_offset_factor(), 1.0);
        assert_eq!(material.polygon_offset_units(), 2.0);
        material.parameters.dithering = true;
        material.parameters.clip_shadows = true;
        assert!(material.dithering());
        assert!(material.clip_shadows());
        material.parameters.tone_mapped = false;
        material.parameters.visible = false;
        material.parameters.color_write = false;
        assert!(!material.tone_mapped());
        assert!(!material.visible());
        assert!(!material.color_write());
    }
}
