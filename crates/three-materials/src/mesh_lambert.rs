//! [`MeshLambertMaterial`]: a non-shiny, per-fragment Lambertian material.
//!
//! 1:1 Rust port of Three.js r188
//! [`MeshLambertMaterial.js`](https://github.com/mrdoob/three.js/blob/dev/src/materials/MeshLambertMaterial.js).
//! The material uses a non-physically based [Lambertian](https://en.wikipedia.org/wiki/Lambertian_reflectance)
//! reflectance model: diffuse lighting only, no specular highlights. It is
//! cheaper than [`MeshPhongMaterial`](crate::MeshPhongMaterial) at the cost of
//! graphical accuracy.
//!
//! # Examples
//!
//! ```ignore
//! use three_materials::{MeshLambertMaterial, MeshLambertMaterialParameters};
//! use three_math::{Color, Vector2};
//!
//! let material = MeshLambertMaterial::new(MeshLambertMaterialParameters {
//!     emissive: Color::new_hex(0x22_0000),
//!     normal_scale: Vector2::new(2.0, 2.0),
//!     ..Default::default()
//! });
//! assert_eq!(material.emissive(), Color::new_hex(0x22_0000));
//! ```

#![allow(clippy::unreadable_literal, clippy::excessive_precision)]
#![allow(clippy::float_cmp, clippy::missing_const_for_fn)]

use std::any::Any;

use serde_json::Value;
use three_core::TextureHandle;
use three_math::{Color, Euler, EulerOrder, Plane, Vector2};

use crate::material::{
    Blending, BlendingEquation, BlendingFactor, CombineOperation, DepthFunc, Material,
    NormalMapType, Precision, Side, StencilFunc, StencilOp, Uuid, copy_accessors, impl_material,
    material_parameters, ref_accessors,
};

material_parameters! {
    /// Parameters for [`MeshLambertMaterial`].
    ///
    /// Field-for-field parity with upstream `MeshLambertMaterial.js`; the
    /// base `Material.js` state is appended automatically with its upstream
    /// defaults.
    MeshLambertMaterialParameters {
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

/// A material for non-shiny surfaces, without specular highlights.
///
/// Uses a Lambertian reflectance model with per-fragment shading. 1:1 Rust
/// port of Three.js r188 `MeshLambertMaterial`.
#[derive(Clone, Debug)]
#[repr(C)]
pub struct MeshLambertMaterial {
    /// Unique identifier (upstream `Material#uuid`).
    pub uuid: Uuid,
    /// Optional name (upstream `Material#name`).
    pub name: String,
    /// Version counter, bumped by [`Material::needs_update`] (upstream `Material#version`).
    pub version: u32,
    /// All material state (upstream constructor fields).
    pub parameters: MeshLambertMaterialParameters,
}

impl MeshLambertMaterial {
    /// Creates a material from `parameters` with a fresh UUID, empty name and
    /// version `0`.
    #[must_use]
    pub fn new(parameters: MeshLambertMaterialParameters) -> Self {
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
    pub fn parameters(&self) -> &MeshLambertMaterialParameters {
        &self.parameters
    }

    /// Returns an exclusive reference to the parameter struct.
    #[must_use]
    pub fn parameters_mut(&mut self) -> &mut MeshLambertMaterialParameters {
        &mut self.parameters
    }

    copy_accessors!(
        color => set_color: Color,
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

impl Default for MeshLambertMaterial {
    fn default() -> Self {
        Self::new(MeshLambertMaterialParameters::default())
    }
}

impl_material!(MeshLambertMaterial);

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
    fn lambert_emissive() {
        let material = MeshLambertMaterial::default();
        assert_eq!(material.emissive(), Color::new_hex(0x000000));
        assert_eq!(material.emissive_intensity(), 1.0);
        assert_eq!(material.emissive_map(), None);

        let mut material = MeshLambertMaterial::default();
        let emissive = Color::new_hex(0xff_0000);
        material.set_emissive(emissive);
        assert_eq!(material.emissive(), emissive);
        material.set_emissive_intensity(2.0);
        assert_eq!(material.emissive_intensity(), 2.0);
        material.set_emissive_map(Some(texture(1)));
        assert_eq!(material.emissive_map().unwrap().index(), 1);
        // The emissive color is a plain Copy value: mutating a copy does not
        // alias the material.
        let mut copy = material.emissive();
        copy.r = 0.0;
        assert_eq!(copy.r, 0.0);
        assert_eq!(material.emissive(), emissive);
    }

    #[test]
    fn lambert_defaults_match_upstream() {
        let material = MeshLambertMaterial::default();
        assert_eq!(material.color(), Color::new_hex(0xff_ffff));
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
        assert_eq!(material.bump_map(), None);
        assert_eq!(material.normal_map(), None);
        assert_eq!(material.displacement_map(), None);
    }

    #[test]
    fn lambert_maps() {
        let mut material = MeshLambertMaterial::default();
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
    fn lambert_normal_scale_mutable() {
        let mut material = MeshLambertMaterial::default();
        material.parameters_mut().normal_scale.x = 2.0;
        material.parameters_mut().normal_scale.y = 3.0;
        assert_eq!(material.normal_scale(), Vector2::new(2.0, 3.0));
        material.set_normal_map_type(NormalMapType::ObjectSpace);
        assert_eq!(material.normal_map_type(), NormalMapType::ObjectSpace);
        material.set_displacement_scale(0.5);
        material.set_displacement_bias(-1.0);
        assert_eq!(material.displacement_scale(), 0.5);
        assert_eq!(material.displacement_bias(), -1.0);
    }

    #[test]
    fn lambert_new_uuid_name_version() {
        let material = MeshLambertMaterial::new(MeshLambertMaterialParameters::default());
        assert!(!material.uuid.is_nil());
        assert_eq!(material.name, "");
        assert_eq!(material.version, 0);
        assert_ne!(material.uuid, MeshLambertMaterial::default().uuid);
    }

    #[test]
    fn lambert_trait_surface() {
        let mut material = MeshLambertMaterial::default();
        assert!(!material.transparent());
        assert_eq!(material.opacity(), 1.0);
        assert_eq!(material.side(), Side::Front);
        assert_eq!(material.blending(), Blending::Normal);
        assert!(material.depth_test());
        assert!(material.depth_write());
        material.set_transparent(true);
        material.set_opacity(0.25);
        material.set_side(Side::Back);
        assert!(material.transparent());
        assert_eq!(material.opacity(), 0.25);
        assert_eq!(material.side(), Side::Back);
        material.needs_update();
        assert_eq!(material.version(), 1);
        let cloned: Box<dyn Material> = material.clone_box();
        assert_eq!(cloned.opacity(), 0.25);
        assert!(cloned.downcast_ref::<MeshLambertMaterial>().is_some());
    }

    #[test]
    fn lambert_set_alpha_test_version_quirk() {
        let mut material = MeshLambertMaterial::default();
        material.set_alpha_test(0.5);
        assert_eq!(material.version, 1);
        material.set_alpha_test(0.75);
        assert_eq!(material.version, 1);
        material.set_alpha_test(0.0);
        assert_eq!(material.version, 2);
    }

    #[test]
    fn lambert_mutable_base_state() {
        let mut material = MeshLambertMaterial::default();
        material.parameters.blending = Blending::Custom;
        material.parameters.blend_src = BlendingFactor::One;
        material.parameters.blend_dst = BlendingFactor::OneMinusSrcAlpha;
        material.parameters.blend_equation = BlendingEquation::Add;
        assert_eq!(material.blending(), Blending::Custom);
        assert_eq!(material.blend_src(), BlendingFactor::One);
        assert_eq!(material.blend_dst(), BlendingFactor::OneMinusSrcAlpha);
        assert_eq!(material.blend_equation(), BlendingEquation::Add);
        material.parameters.precision = Some(Precision::Medium);
        assert_eq!(material.precision(), Some(Precision::Medium));
        material.parameters.shadow_side = Some(Side::Double);
        assert_eq!(material.shadow_side(), Some(Side::Double));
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
