//! [`MeshPhongMaterial`]: a shiny, Blinn-Phong material with specular highlights.
//!
//! 1:1 Rust port of Three.js r188
//! [`MeshPhongMaterial.js`](https://github.com/mrdoob/three.js/blob/dev/src/materials/MeshPhongMaterial.js).
//! The material uses a non-physically based
//! [Blinn-Phong](https://en.wikipedia.org/wiki/Blinn-Phong_shading_model)
//! reflectance model: unlike [`MeshLambertMaterial`](crate::MeshLambertMaterial)
//! it simulates shiny surfaces with specular highlights.
//!
//! # Examples
//!
//! ```ignore
//! use three_materials::{MeshPhongMaterial, MeshPhongMaterialParameters};
//! use three_math::Color;
//!
//! let material = MeshPhongMaterial::new(MeshPhongMaterialParameters {
//!     specular: Color::new_hex(0xff_ffff),
//!     shininess: 100.0,
//!     ..Default::default()
//! });
//! assert_eq!(material.shininess(), 100.0);
//! ```

#![allow(clippy::unreadable_literal, clippy::excessive_precision)]
#![allow(clippy::float_cmp, clippy::missing_const_for_fn)]

use std::any::Any;

use serde_json::Value;
use three_core::TextureHandle;
use three_math::{Color, Euler, EulerOrder, Plane, Vector2};

use crate::material::{
    copy_accessors, impl_material, material_parameters, ref_accessors, Blending, BlendingEquation,
    BlendingFactor, CombineOperation, DepthFunc, Material, NormalMapType, Precision, Side,
    StencilFunc, StencilOp, Uuid,
};

material_parameters! {
    /// Parameters for [`MeshPhongMaterial`].
    ///
    /// Field-for-field parity with upstream `MeshPhongMaterial.js`; the base
    /// `Material.js` state is appended automatically with its upstream
    /// defaults.
    MeshPhongMaterialParameters {
        /// Color of the material (upstream `color`, default `0xffffff`).
        color: Color = Color::new_hex(0xff_ffff),
        /// Specular color of the material (upstream `specular`, default `0x111111`).
        specular: Color = Color::new_hex(0x11_1111),
        /// How shiny the specular highlight is; higher is sharper (upstream `shininess`, default `30`).
        shininess: f32 = 30.0,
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
        /// Emissive (light) color, unaffected by other lighting (upstream `emissive`, default `0x000000`).
        emissive: Color = Color::new_hex(0x000000),
        /// Intensity of the emissive light, modulating `emissive` (upstream `emissiveIntensity`, default `1`).
        emissive_intensity: f32 = 1.0,
        /// The emissive (glow) map (upstream `emissiveMap`).
        emissive_map: Option<TextureHandle> = None,
        /// The bump map (upstream `bumpMap`).
        bump_map: Option<TextureHandle> = None,
        /// How much the bump map affects the material (upstream `bumpScale`, default `1`).
        bump_scale: f32 = 1.0,
        /// The normal map (upstream `normalMap`).
        normal_map: Option<TextureHandle> = None,
        /// The type of normal map (upstream `normalMapType`, default [`NormalMapType::TangentSpace`]).
        normal_map_type: NormalMapType = NormalMapType::TangentSpace,
        /// How much the normal map affects the material (upstream `normalScale`, default `(1, 1)`).
        normal_scale: Vector2 = Vector2::new(1.0, 1.0),
        /// The displacement map (upstream `displacementMap`).
        displacement_map: Option<TextureHandle> = None,
        /// How much the displacement map affects the mesh (upstream `displacementScale`, default `1`).
        displacement_scale: f32 = 1.0,
        /// The offset of the displacement map's values (upstream `displacementBias`, default `0`).
        displacement_bias: f32 = 0.0,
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
        /// Scales the diffuse image-based lighting of the environment map (upstream `envMapIntensity`, default `1`).
        env_map_intensity: f32 = 1.0,
        /// The index of refraction ratio (upstream `refractionRatio`, default `0.98`).
        refraction_ratio: f32 = 0.98,
    }
}

/// A material for shiny surfaces with specular highlights.
///
/// Uses a Blinn-Phong reflectance model with per-fragment shading. 1:1 Rust
/// port of Three.js r188 `MeshPhongMaterial`.
#[derive(Clone, Debug)]
#[repr(C)]
pub struct MeshPhongMaterial {
    /// Unique identifier (upstream `Material#uuid`).
    pub uuid: Uuid,
    /// Optional name (upstream `Material#name`).
    pub name: String,
    /// Version counter, bumped by [`Material::needs_update`] (upstream `Material#version`).
    pub version: u32,
    /// All material state (upstream constructor fields).
    pub parameters: MeshPhongMaterialParameters,
}

impl MeshPhongMaterial {
    /// Creates a material from `parameters` with a fresh UUID, empty name and
    /// version `0`.
    #[must_use]
    pub fn new(parameters: MeshPhongMaterialParameters) -> Self {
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
    pub fn parameters(&self) -> &MeshPhongMaterialParameters {
        &self.parameters
    }

    /// Returns an exclusive reference to the parameter struct.
    #[must_use]
    pub fn parameters_mut(&mut self) -> &mut MeshPhongMaterialParameters {
        &mut self.parameters
    }

    copy_accessors!(
        color => set_color: Color,
        specular => set_specular: Color,
        shininess => set_shininess: f32,
        map => set_map: Option<TextureHandle>,
        light_map => set_light_map: Option<TextureHandle>,
        light_map_intensity => set_light_map_intensity: f32,
        ao_map => set_ao_map: Option<TextureHandle>,
        ao_map_intensity => set_ao_map_intensity: f32,
        emissive => set_emissive: Color,
        emissive_intensity => set_emissive_intensity: f32,
        emissive_map => set_emissive_map: Option<TextureHandle>,
        bump_map => set_bump_map: Option<TextureHandle>,
        bump_scale => set_bump_scale: f32,
        normal_map => set_normal_map: Option<TextureHandle>,
        normal_map_type => set_normal_map_type: NormalMapType,
        normal_scale => set_normal_scale: Vector2,
        displacement_map => set_displacement_map: Option<TextureHandle>,
        displacement_scale => set_displacement_scale: f32,
        displacement_bias => set_displacement_bias: f32,
        specular_map => set_specular_map: Option<TextureHandle>,
        alpha_map => set_alpha_map: Option<TextureHandle>,
        env_map => set_env_map: Option<TextureHandle>,
        env_map_rotation => set_env_map_rotation: Euler,
        combine => set_combine: CombineOperation,
        reflectivity => set_reflectivity: f32,
        env_map_intensity => set_env_map_intensity: f32,
        refraction_ratio => set_refraction_ratio: f32,
    );

    ref_accessors!(
        wireframe_line_cap => set_wireframe_line_cap: String,
        wireframe_line_join => set_wireframe_line_join: String,
        user_data => set_user_data: Value,
        clipping_planes => set_clipping_planes: Option<Vec<Plane>>,
    );
}

impl Default for MeshPhongMaterial {
    fn default() -> Self {
        Self::new(MeshPhongMaterialParameters::default())
    }
}

impl_material!(MeshPhongMaterial);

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
    fn phong_shininess_specular() {
        let material = MeshPhongMaterial::default();
        assert_eq!(material.shininess(), 30.0);
        assert_eq!(material.specular(), Color::new_hex(0x11_1111));
        assert_eq!(material.color(), Color::new_hex(0xff_ffff));

        let mut material = MeshPhongMaterial::default();
        material.set_shininess(100.0);
        material.set_specular(Color::new_hex(0xff_ffff));
        assert_eq!(material.shininess(), 100.0);
        assert_eq!(material.specular(), Color::new_hex(0xff_ffff));
        // Shininess is a plain f32: negative and zero values are stored as-is.
        material.set_shininess(0.0);
        assert_eq!(material.shininess(), 0.0);
        material.set_shininess(-5.0);
        assert_eq!(material.shininess(), -5.0);
    }

    #[test]
    fn phong_bump_normal_displacement_maps() {
        let mut material = MeshPhongMaterial::default();
        assert_eq!(material.bump_map(), None);
        assert_eq!(material.normal_map(), None);
        assert_eq!(material.displacement_map(), None);

        material.set_bump_map(Some(texture(1)));
        material.set_bump_scale(0.5);
        material.set_normal_map(Some(texture(2)));
        material.set_normal_map_type(NormalMapType::ObjectSpace);
        material.set_normal_scale(Vector2::new(2.0, 3.0));
        material.set_displacement_map(Some(texture(3)));
        material.set_displacement_scale(2.0);
        material.set_displacement_bias(-1.0);

        assert_eq!(material.bump_map().unwrap().index(), 1);
        assert_eq!(material.bump_scale(), 0.5);
        assert_eq!(material.normal_map().unwrap().index(), 2);
        assert_eq!(material.normal_map_type(), NormalMapType::ObjectSpace);
        assert_eq!(material.normal_scale(), Vector2::new(2.0, 3.0));
        assert_eq!(material.displacement_map().unwrap().index(), 3);
        assert_eq!(material.displacement_scale(), 2.0);
        assert_eq!(material.displacement_bias(), -1.0);

        // Mutable access through the public parameters struct.
        material.parameters_mut().normal_scale.x = 4.0;
        assert_eq!(material.normal_scale(), Vector2::new(4.0, 3.0));
        material.parameters_mut().bump_map = Some(texture(9));
        assert_eq!(material.bump_map().unwrap().index(), 9);
    }

    #[test]
    fn phong_defaults_match_upstream() {
        let material = MeshPhongMaterial::default();
        assert_eq!(material.emissive(), Color::new_hex(0x000000));
        assert_eq!(material.emissive_intensity(), 1.0);
        assert_eq!(material.light_map_intensity(), 1.0);
        assert_eq!(material.ao_map_intensity(), 1.0);
        assert_eq!(material.bump_scale(), 1.0);
        assert_eq!(material.normal_scale(), Vector2::new(1.0, 1.0));
        assert_eq!(material.normal_map_type(), NormalMapType::TangentSpace);
        assert_eq!(material.displacement_scale(), 1.0);
        assert_eq!(material.displacement_bias(), 0.0);
        assert_eq!(material.combine(), CombineOperation::Multiply);
        assert_eq!(material.reflectivity(), 1.0);
        assert_eq!(material.env_map_intensity(), 1.0);
        assert_eq!(material.refraction_ratio(), 0.98);
        assert_eq!(
            material.env_map_rotation(),
            Euler::new(0.0, 0.0, 0.0, EulerOrder::XYZ)
        );
        assert!(!material.flat_shading());
        assert!(material.fog());
        assert!(!material.wireframe());
        assert_eq!(material.map(), None);
        assert_eq!(material.specular_map(), None);
        assert_eq!(material.alpha_map(), None);
        assert_eq!(material.env_map(), None);
    }

    #[test]
    fn phong_maps() {
        let mut material = MeshPhongMaterial::default();
        material.set_map(Some(texture(1)));
        material.set_light_map(Some(texture(2)));
        material.set_ao_map(Some(texture(3)));
        material.set_emissive_map(Some(texture(4)));
        material.set_bump_map(Some(texture(5)));
        material.set_normal_map(Some(texture(6)));
        material.set_displacement_map(Some(texture(7)));
        material.set_specular_map(Some(texture(8)));
        material.set_alpha_map(Some(texture(9)));
        material.set_env_map(Some(texture(10)));
        assert_eq!(material.map().unwrap().index(), 1);
        assert_eq!(material.light_map().unwrap().index(), 2);
        assert_eq!(material.ao_map().unwrap().index(), 3);
        assert_eq!(material.emissive_map().unwrap().index(), 4);
        assert_eq!(material.bump_map().unwrap().index(), 5);
        assert_eq!(material.normal_map().unwrap().index(), 6);
        assert_eq!(material.displacement_map().unwrap().index(), 7);
        assert_eq!(material.specular_map().unwrap().index(), 8);
        assert_eq!(material.alpha_map().unwrap().index(), 9);
        assert_eq!(material.env_map().unwrap().index(), 10);
    }

    #[test]
    fn phong_new_uuid_name_version() {
        let material = MeshPhongMaterial::new(MeshPhongMaterialParameters::default());
        assert!(!material.uuid.is_nil());
        assert_eq!(material.name, "");
        assert_eq!(material.version, 0);
        assert_ne!(material.uuid, MeshPhongMaterial::default().uuid);
    }

    #[test]
    fn phong_trait_surface() {
        let mut material = MeshPhongMaterial::default();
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
        assert!(cloned.downcast_ref::<MeshPhongMaterial>().is_some());
    }

    #[test]
    fn phong_set_alpha_test_version_quirk() {
        let mut material = MeshPhongMaterial::default();
        material.set_alpha_test(0.5);
        assert_eq!(material.version, 1);
        material.set_alpha_test(0.75);
        assert_eq!(material.version, 1);
        material.set_alpha_test(0.0);
        assert_eq!(material.version, 2);
    }

    #[test]
    fn phong_mutable_base_state() {
        let mut material = MeshPhongMaterial::default();
        material.parameters.blending = Blending::Additive;
        material.parameters.blend_src = BlendingFactor::SrcAlpha;
        material.parameters.blend_dst = BlendingFactor::One;
        material.parameters.blend_equation = BlendingEquation::Add;
        assert_eq!(material.blending(), Blending::Additive);
        assert_eq!(material.blend_src(), BlendingFactor::SrcAlpha);
        assert_eq!(material.blend_dst(), BlendingFactor::One);
        assert_eq!(material.blend_equation(), BlendingEquation::Add);
        material.parameters.precision = Some(Precision::Low);
        assert_eq!(material.precision(), Some(Precision::Low));
        material.parameters.shadow_side = Some(Side::Front);
        assert_eq!(material.shadow_side(), Some(Side::Front));
        material.parameters.dithering = true;
        material.parameters.clip_shadows = true;
        assert!(material.dithering());
        assert!(material.clip_shadows());
        material.parameters.vertex_colors = true;
        material.parameters.flat_shading = true;
        material.parameters.fog = false;
        assert!(material.vertex_colors());
        assert!(material.flat_shading());
        assert!(!material.fog());
    }
}
