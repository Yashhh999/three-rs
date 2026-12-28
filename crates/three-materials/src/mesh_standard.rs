//! `MeshStandardMaterial` — 1:1 Rust port of three.js r188
//! [`MeshStandardMaterial.js`](https://github.com/mrdoob/three.js/blob/dev/src/materials/MeshStandardMaterial.js).
//!
//! A standard physically based material using the **metallic-roughness**
//! workflow. Every writable property of the upstream class is represented as a
//! field of [`MeshStandardMaterialParameters`]; the material itself is a
//! `#[repr(C)]` wrapper around those parameters plus the base [`Material`]
//! bookkeeping (`uuid`, `name`, `version`).
//!
//! # Numerical / behavioural parity
//!
//! * `roughness` defaults to `1.0`, `metalness` to `0.0`.
//! * `normal_scale` defaults to `Vector2(1, 1)`.
//! * `normal_map_type` is the [`NormalMapType`] enum, defaulting to
//!   [`NormalMapType::TangentSpace`] (upstream `TangentSpaceNormalMap`, `0`).
//! * Every texture slot is `Option<TextureHandle>` (`null` in JavaScript).
//! * `alpha_test` bumps `version` when it crosses the `0` boundary, exactly like
//!   the upstream setter.
//! * [`MeshStandardMaterial::copy`] copies `name` and the parameters but **not**
//!   `uuid` or `version`, matching `Material.copy` + `MeshStandardMaterial.copy`.
//!
//! ```
//! use three_materials::{MeshStandardMaterial, MeshStandardMaterialParameters};
//! use three_math::Color;
//!
//! let mat = MeshStandardMaterial::new(MeshStandardMaterialParameters {
//!     color: Color::new_hex(0x888888),
//!     roughness: 0.5,
//!     metalness: 0.0,
//!     ..Default::default()
//! });
//! assert_eq!(mat.color(), Color::new_hex(0x888888));
//! ```

#![allow(clippy::float_cmp)] // 1:1 parity with the JS `> 0` version-bump tests.
#![allow(clippy::missing_const_for_fn)] // Accessors could be `const`; parity first.
#![allow(clippy::trivially_copy_pass_by_ref)] // JS-style `&Color` / `&Vector2` params.
#![allow(clippy::unreadable_literal, clippy::excessive_precision)] // hex color literals

use std::any::Any;

use serde_json::Value;

use three_core::TextureHandle;
use three_math::{Color, Euler, Plane, Vector2};

use crate::material::{
    Blending, BlendingEquation, BlendingFactor, DepthFunc, Material, NormalMapType, Precision,
    Side, StencilFunc, StencilOp, Uuid, copy_accessors, impl_material, material_parameters,
    ref_accessors,
};

material_parameters! {
    /// Parameters for [`MeshStandardMaterial`]. Field-for-field parity with upstream `MeshStandardMaterial.js`; the base `Material.js` state is appended automatically with its upstream defaults.
    MeshStandardMaterialParameters {
        /// Diffuse color. Default white (`0xffffff`).
        color: Color = Color::WHITE,
        /// How rough the material appears: `0.0` is a smooth mirror, `1.0` fully diffuse. Default `1.0`.
        roughness: f32 = 1.0,
        /// How much the material is like a metal: `0.0` non-metal, `1.0` metal. Default `0.0`.
        metalness: f32 = 0.0,
        /// The color map. May optionally include an alpha channel. Default `null`.
        map: Option<TextureHandle> = None,
        /// The light map (pre-baked illuminance). Default `null`.
        light_map: Option<TextureHandle> = None,
        /// Intensity of the baked light. Default `1.0`.
        light_map_intensity: f32 = 1.0,
        /// Ambient occlusion map (red channel). Default `null`.
        ao_map: Option<TextureHandle> = None,
        /// Intensity of the ambient occlusion effect, in `[0, 1]`. Default `1.0`.
        ao_map_intensity: f32 = 1.0,
        /// Emissive (light) color, unaffected by other lighting. Default black.
        emissive: Color = Color::BLACK,
        /// Emissive map, modulated by `emissive` and `emissive_intensity`. Default `null`.
        emissive_map: Option<TextureHandle> = None,
        /// Intensity of the emissive light. Default `1.0`.
        emissive_intensity: f32 = 1.0,
        /// Bump map (grayscale height). Ignored when `normal_map` is set. Default `null`.
        bump_map: Option<TextureHandle> = None,
        /// How much the bump map affects the material. Default `1.0`.
        bump_scale: f32 = 1.0,
        /// Normal map (tangent or object space). Default `null`.
        normal_map: Option<TextureHandle> = None,
        /// The type of normal map (upstream `normalMapType`): [`NormalMapType::TangentSpace`] or [`NormalMapType::ObjectSpace`]. Default [`NormalMapType::TangentSpace`].
        normal_map_type: NormalMapType = NormalMapType::TangentSpace,
        /// How much the normal map affects the material. Default `Vector2(1, 1)`.
        normal_scale: Vector2 = Vector2::new(1.0, 1.0),
        /// Displacement map (repositions vertices). Default `null`.
        displacement_map: Option<TextureHandle> = None,
        /// How much the displacement map affects the mesh. Default `1.0`.
        displacement_scale: f32 = 1.0,
        /// Offset added to the scaled displacement sample. Default `0.0`.
        displacement_bias: f32 = 0.0,
        /// Roughness map (green channel). Multiplied with `roughness`. Default `null`.
        roughness_map: Option<TextureHandle> = None,
        /// Metalness map (blue channel). Multiplied with `metalness`. Default `null`.
        metalness_map: Option<TextureHandle> = None,
        /// Alpha map (grayscale opacity). Default `null`.
        alpha_map: Option<TextureHandle> = None,
        /// Environment map (pre-processed with PMREM). Default `null`.
        env_map: Option<TextureHandle> = None,
        /// Rotation of the environment map, in radians. Default `(0, 0, 0)`.
        env_map_rotation: Euler = Euler::default(),
        /// Scales the effect of the environment map. Default `1.0`.
        env_map_intensity: f32 = 1.0,
    }
}

/// A standard physically based material (metallic-roughness workflow).
///
/// The struct is `#[repr(C)]` so the parameter block can be uploaded to the GPU
/// without an intermediate copy. See [`MeshStandardMaterialParameters`] for the
/// individual fields.
#[derive(Clone, Debug)]
#[repr(C)]
pub struct MeshStandardMaterial {
    /// Universally unique identifier (fresh for every construction).
    pub uuid: Uuid,
    /// Optional display name. Empty by default.
    pub name: String,
    /// Incremented by [`Material::needs_update`] and feature toggles. Starts at
    /// `0`.
    pub version: u32,
    /// The material parameters.
    pub parameters: MeshStandardMaterialParameters,
}

impl MeshStandardMaterial {
    /// The shader `defines` emitted for this material: `STANDARD`.
    pub const DEFINES: &'static [(&'static str, &'static str)] = &[("STANDARD", "")];

    /// The three.js type string: `"MeshStandardMaterial"`.
    pub const TYPE: &'static str = "MeshStandardMaterial";

    /// Constructs a material from `parameters`, assigning a fresh UUID and a
    /// zero `version`.
    #[must_use]
    pub fn new(parameters: MeshStandardMaterialParameters) -> Self {
        Self {
            uuid: Uuid::generate(),
            name: String::new(),
            version: 0,
            parameters,
        }
    }

    /// Returns a reference to the parameter block.
    #[must_use]
    #[inline]
    pub fn parameters(&self) -> &MeshStandardMaterialParameters {
        &self.parameters
    }

    /// Returns a mutable reference to the parameter block.
    #[inline]
    pub fn parameters_mut(&mut self) -> &mut MeshStandardMaterialParameters {
        &mut self.parameters
    }

    /// Returns `true` — the three.js `isMeshStandardMaterial` type flag.
    #[must_use]
    #[inline]
    pub fn is_mesh_standard_material(&self) -> bool {
        true
    }

    /// Returns the shader `defines` for this material.
    #[must_use]
    #[inline]
    pub fn defines(&self) -> &'static [(&'static str, &'static str)] {
        Self::DEFINES
    }

    /// Returns the three.js type string.
    #[must_use]
    #[inline]
    pub fn material_type(&self) -> &'static str {
        Self::TYPE
    }

    /// Sets the alpha test threshold.
    ///
    /// Mirrors the upstream setter: crossing the `0` boundary increments
    /// `version` so the shader is recompiled.
    #[inline]
    pub fn set_alpha_test(&mut self, value: f32) {
        if (self.parameters.alpha_test > 0.0) != (value > 0.0) {
            self.version = self.version.wrapping_add(1);
        }
        self.parameters.alpha_test = value;
    }

    /// Returns the wireframe line cap style.
    #[must_use]
    #[inline]
    pub fn wireframe_line_cap(&self) -> &str {
        &self.parameters.wireframe_line_cap
    }

    /// Sets the wireframe line cap style (`"round"`, `"bevel"`, `"miter"`).
    #[inline]
    pub fn set_wireframe_line_cap(&mut self, value: impl Into<String>) {
        self.parameters.wireframe_line_cap = value.into();
    }

    /// Returns the wireframe line join style.
    #[must_use]
    #[inline]
    pub fn wireframe_line_join(&self) -> &str {
        &self.parameters.wireframe_line_join
    }

    /// Sets the wireframe line join style (`"round"`, `"bevel"`, `"miter"`).
    #[inline]
    pub fn set_wireframe_line_join(&mut self, value: impl Into<String>) {
        self.parameters.wireframe_line_join = value.into();
    }

    copy_accessors!(
        color => set_color: Color,
        roughness => set_roughness: f32,
        metalness => set_metalness: f32,
        map => set_map: Option<TextureHandle>,
        light_map => set_light_map: Option<TextureHandle>,
        light_map_intensity => set_light_map_intensity: f32,
        ao_map => set_ao_map: Option<TextureHandle>,
        ao_map_intensity => set_ao_map_intensity: f32,
        emissive => set_emissive: Color,
        emissive_map => set_emissive_map: Option<TextureHandle>,
        emissive_intensity => set_emissive_intensity: f32,
        bump_map => set_bump_map: Option<TextureHandle>,
        bump_scale => set_bump_scale: f32,
        normal_map => set_normal_map: Option<TextureHandle>,
        normal_map_type => set_normal_map_type: NormalMapType,
        normal_scale => set_normal_scale: Vector2,
        displacement_map => set_displacement_map: Option<TextureHandle>,
        displacement_scale => set_displacement_scale: f32,
        displacement_bias => set_displacement_bias: f32,
        roughness_map => set_roughness_map: Option<TextureHandle>,
        metalness_map => set_metalness_map: Option<TextureHandle>,
        alpha_map => set_alpha_map: Option<TextureHandle>,
        env_map => set_env_map: Option<TextureHandle>,
        env_map_rotation => set_env_map_rotation: Euler,
        env_map_intensity => set_env_map_intensity: f32,
        transparent => set_transparent: bool,
        opacity => set_opacity: f32,
        side => set_side: Side,
        blending => set_blending: Blending,
        blend_src => set_blend_src: BlendingFactor,
        blend_dst => set_blend_dst: BlendingFactor,
        blend_equation => set_blend_equation: BlendingEquation,
        blend_src_alpha => set_blend_src_alpha: Option<BlendingFactor>,
        blend_dst_alpha => set_blend_dst_alpha: Option<BlendingFactor>,
        blend_equation_alpha => set_blend_equation_alpha: Option<BlendingEquation>,
        blend_color => set_blend_color: Color,
        blend_alpha => set_blend_alpha: f32,
        depth_func => set_depth_func: DepthFunc,
        depth_test => set_depth_test: bool,
        depth_write => set_depth_write: bool,
        stencil_write_mask => set_stencil_write_mask: u32,
        stencil_func => set_stencil_func: StencilFunc,
        stencil_ref => set_stencil_ref: u32,
        stencil_func_mask => set_stencil_func_mask: u32,
        stencil_fail => set_stencil_fail: StencilOp,
        stencil_z_fail => set_stencil_z_fail: StencilOp,
        stencil_z_pass => set_stencil_z_pass: StencilOp,
        stencil_write => set_stencil_write: bool,
        clip_intersection => set_clip_intersection: bool,
        clip_shadows => set_clip_shadows: bool,
        shadow_side => set_shadow_side: Option<Side>,
        color_write => set_color_write: bool,
        precision => set_precision: Option<Precision>,
        polygon_offset => set_polygon_offset: bool,
        polygon_offset_factor => set_polygon_offset_factor: f32,
        polygon_offset_units => set_polygon_offset_units: f32,
        dithering => set_dithering: bool,
        alpha_hash => set_alpha_hash: bool,
        alpha_to_coverage => set_alpha_to_coverage: bool,
        premultiplied_alpha => set_premultiplied_alpha: bool,
        force_single_pass => set_force_single_pass: bool,
        allow_override => set_allow_override: bool,
        visible => set_visible: bool,
        tone_mapped => set_tone_mapped: bool,
        wireframe => set_wireframe: bool,
        wireframe_line_width => set_wireframe_line_width: f32,
        vertex_colors => set_vertex_colors: bool,
        flat_shading => set_flat_shading: bool,
        fog => set_fog: bool,
    );

    ref_accessors!(
        clipping_planes => set_clipping_planes: Option<Vec<Plane>>,
        user_data => set_user_data: Value,
    );

    /// Copies `name` and the parameter block from `source`.
    ///
    /// `uuid` and `version` are deliberately **not** copied, matching
    /// `Material.copy` + `MeshStandardMaterial.copy`.
    #[must_use]
    pub fn copy(&mut self, source: &Self) -> &mut Self {
        self.name.clone_from(&source.name);
        self.parameters = source.parameters.clone();
        self
    }
}

impl Default for MeshStandardMaterial {
    /// Returns a material with all upstream defaults.
    fn default() -> Self {
        Self::new(MeshStandardMaterialParameters::default())
    }
}

impl From<MeshStandardMaterialParameters> for MeshStandardMaterial {
    /// Converts a parameter block into a material with a fresh UUID.
    fn from(parameters: MeshStandardMaterialParameters) -> Self {
        Self::new(parameters)
    }
}

impl_material!(MeshStandardMaterial);

#[cfg(test)]
mod tests {
    #![allow(clippy::unnecessary_wraps, clippy::field_reassign_with_default)]

    use super::*;
    use three_core::{Handle, ObjectSpaceNormalMap, TangentSpaceNormalMap};

    /// Builds a texture handle with a known dense index.
    fn texture(index: u32) -> Option<TextureHandle> {
        Some(TextureHandle::new(Handle::new(index, 0)))
    }

    #[test]
    fn standard_default_roughness_metalness() {
        let m = MeshStandardMaterial::default();
        assert_eq!(m.roughness(), 1.0);
        assert_eq!(m.metalness(), 0.0);
    }

    #[test]
    fn standard_default_color_white() {
        let m = MeshStandardMaterial::default();
        assert_eq!(m.color(), Color::WHITE);
        assert_eq!(m.emissive(), Color::BLACK);
    }

    #[test]
    fn standard_parameters_default_matches_upstream() {
        let p = MeshStandardMaterialParameters::default();
        assert_eq!(p.color, Color::WHITE);
        assert_eq!(p.roughness, 1.0);
        assert_eq!(p.metalness, 0.0);
        assert_eq!(p.light_map_intensity, 1.0);
        assert_eq!(p.ao_map_intensity, 1.0);
        assert_eq!(p.emissive_intensity, 1.0);
        assert_eq!(p.bump_scale, 1.0);
        assert_eq!(p.normal_scale, Vector2::new(1.0, 1.0));
        assert_eq!(p.displacement_scale, 1.0);
        assert_eq!(p.displacement_bias, 0.0);
        assert_eq!(p.env_map_intensity, 1.0);
        assert_eq!(p.wireframe_line_width, 1.0);
        assert_eq!(p.wireframe_line_cap, "round");
        assert_eq!(p.wireframe_line_join, "round");
        assert!(p.fog);
        assert!(!p.wireframe);
        assert!(!p.flat_shading);
        assert_eq!(p.opacity, 1.0);
        assert!(!p.transparent);
        assert_eq!(p.side, Side::Front);
        assert_eq!(p.blending, Blending::Normal);
        assert!(p.depth_test);
        assert!(p.depth_write);
        assert!(p.tone_mapped);
        assert!(p.visible);
        assert!(p.color_write);
        assert!(!p.dithering);
        assert!(!p.polygon_offset);
        assert_eq!(p.polygon_offset_factor, 0.0);
        assert_eq!(p.polygon_offset_units, 0.0);
        assert!(!p.clip_shadows);
        assert!(p.shadow_side.is_none());
        assert!(p.precision.is_none());
        assert_eq!(p.alpha_test, 0.0);
        assert!(!p.vertex_colors);
        assert!(p.user_data.is_object());
        assert_eq!(p.normal_map_type, NormalMapType::TangentSpace);
        assert_eq!(p.depth_func, DepthFunc::LessEqual);
        assert_eq!(p.stencil_func, StencilFunc::Always);
        assert_eq!(p.stencil_write_mask, 0xff);
        assert_eq!(p.stencil_fail, StencilOp::Keep);
        assert_eq!(p.blend_color, Color::BLACK);
        assert!(p.allow_override);
        assert!(p.clipping_planes.is_none());
    }

    #[test]
    fn standard_normal_map_type_scale() {
        let mut m = MeshStandardMaterial::default();
        assert_eq!(NormalMapType::TangentSpace.as_u32(), TangentSpaceNormalMap);
        assert_eq!(NormalMapType::ObjectSpace.as_u32(), ObjectSpaceNormalMap);
        assert_eq!(m.normal_map_type(), NormalMapType::TangentSpace);
        m.set_normal_map_type(NormalMapType::ObjectSpace);
        assert_eq!(m.normal_map_type(), NormalMapType::ObjectSpace);
        m.set_normal_scale(Vector2::new(0.5, 2.0));
        assert_eq!(m.normal_scale(), Vector2::new(0.5, 2.0));
        m.set_normal_scale(Vector2::new(1.0, -1.0));
        assert_eq!(m.normal_scale(), Vector2::new(1.0, -1.0));
    }

    /// Acceptance: `normal_map_type_enum` — `normal_map_type` is the
    /// [`NormalMapType`] enum (not a raw `u32`), consistent with the Lambert /
    /// Phong / Normal / Toon / Matcap materials.
    #[test]
    fn normal_map_type_enum() {
        // Compile-time proof that the parameter field is exactly `NormalMapType`.
        let parameters = MeshStandardMaterialParameters::default();
        let map_type: NormalMapType = parameters.normal_map_type;
        assert_eq!(map_type, NormalMapType::TangentSpace);
        assert_eq!(map_type.as_u32(), TangentSpaceNormalMap);

        // Getter / setter roundtrip through the enum.
        let mut material = MeshStandardMaterial::default();
        material.set_normal_map_type(NormalMapType::ObjectSpace);
        let got: NormalMapType = material.normal_map_type();
        assert_eq!(got, NormalMapType::ObjectSpace);
        assert_eq!(got.as_u32(), ObjectSpaceNormalMap);

        // Numeric interop with the upstream `constants.js` values.
        assert_eq!(
            NormalMapType::from_u32(TangentSpaceNormalMap),
            NormalMapType::TangentSpace
        );
        assert_eq!(
            NormalMapType::from_u32(ObjectSpaceNormalMap),
            NormalMapType::ObjectSpace
        );
        assert_eq!(
            NormalMapType::from_u32(2),
            NormalMapType::TangentSpace,
            "unknown values fall back to the default variant"
        );
        assert_eq!(u32::from(NormalMapType::TangentSpace), TangentSpaceNormalMap);
        assert_eq!(u32::from(NormalMapType::ObjectSpace), ObjectSpaceNormalMap);

        // Cross-material consistency: Lambert / Phong / Normal already store
        // the enum and must agree on the default.
        let lambert = crate::mesh_lambert::MeshLambertMaterial::default();
        assert_eq!(lambert.normal_map_type(), NormalMapType::TangentSpace);
        let phong = crate::mesh_phong::MeshPhongMaterial::default();
        assert_eq!(phong.normal_map_type(), NormalMapType::TangentSpace);
        let normal = crate::mesh_normal::MeshNormalMaterial::default();
        assert_eq!(
            normal.parameters.normal_map_type,
            NormalMapType::TangentSpace
        );
    }

    #[test]
    fn standard_env_map_intensity() {
        let mut m = MeshStandardMaterial::default();
        assert_eq!(m.env_map_intensity(), 1.0);
        m.set_env_map_intensity(2.5);
        assert_eq!(m.env_map_intensity(), 2.5);
        m.set_env_map(texture(3));
        assert_eq!(m.env_map(), texture(3));
        assert_eq!(m.env_map().unwrap().index(), 3);
        m.set_env_map_rotation(Euler::new(0.0, 1.0, 0.0, "XYZ"));
        assert_eq!(m.env_map_rotation().y, 1.0);
    }

    #[test]
    fn standard_displacement() {
        let mut m = MeshStandardMaterial::default();
        assert_eq!(m.displacement_scale(), 1.0);
        assert_eq!(m.displacement_bias(), 0.0);
        assert!(m.displacement_map().is_none());
        m.set_displacement_scale(0.25);
        m.set_displacement_bias(-0.5);
        m.set_displacement_map(texture(4));
        assert_eq!(m.displacement_scale(), 0.25);
        assert_eq!(m.displacement_bias(), -0.5);
        assert_eq!(m.displacement_map().unwrap().index(), 4);
    }

    #[test]
    fn standard_roughness_metalness_maps() {
        let mut m = MeshStandardMaterial::default();
        assert!(m.roughness_map().is_none());
        assert!(m.metalness_map().is_none());
        m.set_roughness_map(texture(5));
        m.set_metalness_map(texture(6));
        assert_eq!(m.roughness_map().unwrap().index(), 5);
        assert_eq!(m.metalness_map().unwrap().index(), 6);
    }

    #[test]
    fn standard_emissive() {
        let mut m = MeshStandardMaterial::default();
        assert_eq!(m.emissive(), Color::BLACK);
        assert_eq!(m.emissive_intensity(), 1.0);
        assert!(m.emissive_map().is_none());
        m.set_emissive(Color::new_hex(0xff0000));
        m.set_emissive_intensity(2.0);
        m.set_emissive_map(texture(7));
        assert_eq!(m.emissive(), Color::new_hex(0xff0000));
        assert_eq!(m.emissive_intensity(), 2.0);
        assert_eq!(m.emissive_map().unwrap().index(), 7);
    }

    #[test]
    fn standard_material_trait_defaults_and_setters() {
        let mut m = MeshStandardMaterial::default();
        assert!(!m.transparent());
        assert_eq!(m.opacity(), 1.0);
        assert_eq!(m.side(), Side::Front);
        assert_eq!(m.name(), "");
        assert_eq!(m.version(), 0);
        assert!(m.depth_test());
        assert!(m.depth_write());
        assert_eq!(m.blending(), Blending::Normal);
        assert!(!m.wireframe());
        assert!(!m.flat_shading());
        assert!(m.fog());
        assert!(m.tone_mapped());
        assert!(m.visible());
        assert!(m.color_write());
        assert!(!m.dithering());
        assert!(!m.polygon_offset());
        assert!(!m.clip_shadows());
        assert!(m.shadow_side().is_none());
        assert!(m.precision().is_none());

        m.set_transparent(true);
        m.set_opacity(0.5);
        m.set_side(Side::Double);
        m.set_name("pbr");
        assert!(m.transparent());
        assert_eq!(m.opacity(), 0.5);
        assert_eq!(m.side(), Side::Double);
        assert_eq!(m.name(), "pbr");
        m.needs_update();
        assert_eq!(m.version(), 1);
    }

    #[test]
    fn standard_alpha_test_version_bump() {
        let mut m = MeshStandardMaterial::default();
        m.set_alpha_test(0.5);
        assert_eq!(m.alpha_test(), 0.5);
        assert_eq!(m.version(), 1);
        m.set_alpha_test(0.75);
        assert_eq!(m.version(), 1, "staying above zero must not bump");
        m.set_alpha_test(0.0);
        assert_eq!(m.version(), 2, "crossing back to zero must bump");
    }

    #[test]
    fn standard_clone_box_and_copy() {
        let mut a = MeshStandardMaterial::default();
        a.set_name("a");
        a.set_roughness(0.3);
        a.set_color(Color::new_hex(0x123456));

        let mut b = MeshStandardMaterial::default();
        let _ = b.copy(&a);
        assert_eq!(b.name(), "a");
        assert_eq!(b.roughness(), 0.3);
        assert_eq!(b.color(), Color::new_hex(0x123456));
        assert_ne!(a.uuid(), b.uuid(), "copy must not duplicate the uuid");
        assert_eq!(b.version(), 0, "copy must not duplicate the version");

        let boxed: Box<dyn Material> = a.clone_box();
        let downcast = boxed
            .as_any()
            .downcast_ref::<MeshStandardMaterial>()
            .expect("clone_box must downcast to MeshStandardMaterial");
        assert_eq!(downcast.name(), "a");
        assert_eq!(downcast.roughness(), 0.3);

        let cloned = a.clone();
        assert_eq!(cloned.roughness(), 0.3);
        assert_eq!(cloned.color(), Color::new_hex(0x123456));
    }

    #[test]
    fn standard_from_parameters() {
        let p = MeshStandardMaterialParameters {
            roughness: 0.7,
            metalness: 0.2,
            ..Default::default()
        };
        let m = MeshStandardMaterial::from(p);
        assert_eq!(m.roughness(), 0.7);
        assert_eq!(m.metalness(), 0.2);
        assert_eq!(m.defines(), &[("STANDARD", "")]);
        assert_eq!(m.material_type(), "MeshStandardMaterial");
        assert!(m.is_mesh_standard_material());
    }

    #[test]
    fn standard_wireframe_fields() {
        let mut m = MeshStandardMaterial::default();
        assert!(!m.wireframe());
        assert_eq!(m.wireframe_line_cap(), "round");
        assert_eq!(m.wireframe_line_join(), "round");
        m.set_wireframe(true);
        m.set_wireframe_line_width(2.0);
        m.set_wireframe_line_cap("bevel");
        m.set_wireframe_line_join("miter");
        assert!(m.wireframe());
        assert_eq!(m.wireframe_line_width(), 2.0);
        assert_eq!(m.wireframe_line_cap(), "bevel");
        assert_eq!(m.wireframe_line_join(), "miter");
    }

    #[test]
    fn standard_user_data() {
        let mut m = MeshStandardMaterial::default();
        assert!(m.user_data().is_object());
        let data = serde_json::json!({ "k": 1, "nested": [true, false] });
        m.set_user_data(data.clone());
        assert_eq!(m.user_data(), &data);
        assert_eq!(Material::user_data(&m), &data);
    }

    #[test]
    fn standard_optional_fields() {
        let mut m = MeshStandardMaterial::default();
        assert!(m.precision().is_none());
        assert!(m.shadow_side().is_none());
        m.set_shadow_side(Some(Side::Back));
        assert_eq!(m.shadow_side(), Some(Side::Back));
        m.set_precision(Some(Precision::High));
        assert!(m.precision().is_some());
    }

    #[test]
    fn standard_parameters_mut_and_copy_roundtrip() {
        let mut m = MeshStandardMaterial::default();
        {
            let p = m.parameters_mut();
            p.roughness = 0.4;
            p.metalness = 0.6;
        }
        assert_eq!(m.roughness(), 0.4);
        assert_eq!(m.metalness(), 0.6);
        let snapshot = m.parameters().clone();
        let mut n = MeshStandardMaterial::default();
        n.parameters = snapshot;
        assert_eq!(n.roughness(), 0.4);
        assert_eq!(n.metalness(), 0.6);
    }

    #[test]
    fn standard_texture_handles_are_null_by_default() {
        let m = MeshStandardMaterial::default();
        assert!(m.map().is_none());
        assert!(m.light_map().is_none());
        assert!(m.ao_map().is_none());
        assert!(m.emissive_map().is_none());
        assert!(m.bump_map().is_none());
        assert!(m.normal_map().is_none());
        assert!(m.displacement_map().is_none());
        assert!(m.roughness_map().is_none());
        assert!(m.metalness_map().is_none());
        assert!(m.alpha_map().is_none());
        assert!(m.env_map().is_none());
    }

    #[test]
    fn standard_uuid_is_fresh() {
        let a = MeshStandardMaterial::default();
        let b = MeshStandardMaterial::default();
        assert!(!a.uuid().is_nil());
        assert_ne!(a.uuid(), b.uuid());
        assert_eq!(a.name, "");
        assert_eq!(a.version, 0);
    }
}
