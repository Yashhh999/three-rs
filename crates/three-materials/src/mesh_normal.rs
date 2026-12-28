//! `MeshNormalMaterial` — 1:1 Rust port of Three.js r188
//! `src/materials/MeshNormalMaterial.js`.
//!
//! A material that maps view-space normal vectors to RGB colors.
//!
//! ## Storage
//!
//! Every texture reference (`bumpMap`, `normalMap`, `displacementMap`) is
//! stored as an [`Option<TextureHandle>`]. `normalMapType` is the
//! [`NormalMapType`] enum (`TangentSpace` / `ObjectSpace`, 1:1 with the
//! JavaScript numbers). All base
//! [`Material`] state lives in [`MeshNormalMaterialParameters`] and is exposed
//! through the [`Material`] trait. `MeshNormalMaterial` has no `fog` property
//! upstream; the trait still requires the accessor, so it is stored with the
//! neutral default `false`.

#![allow(clippy::struct_excessive_bools)] // Parameters mirror the JS Material base state (many bools by design).

use std::any::Any;

use serde_json::Value;

use three_core::TextureHandle;
use three_math::Vector2;

use crate::material::{
    Blending, BlendingEquation, BlendingFactor, Material, NormalMapType, Precision, Side, Uuid,
};

/// Parameters for [`MeshNormalMaterial`].
///
/// Field names and defaults mirror `MeshNormalMaterial.js` (plus the inherited
/// [`Material`] state required by the [`Material`] trait).
#[derive(Clone, Debug)]
pub struct MeshNormalMaterialParameters {
    /// Texture used to perturb normals via a height field.
    pub bump_map: Option<TextureHandle>,
    /// How much the bump map affects the material. Default `1`.
    pub bump_scale: f32,
    /// Texture whose RGB values encode a perturbed normal.
    pub normal_map: Option<TextureHandle>,
    /// The type of normal map ([`NormalMapType::TangentSpace`] or
    /// [`NormalMapType::ObjectSpace`]). Default [`NormalMapType::TangentSpace`].
    pub normal_map_type: NormalMapType,
    /// How much the normal map affects the material. Default `(1, 1)`.
    pub normal_scale: Vector2,
    /// Texture that displaces vertex positions along their normals.
    pub displacement_map: Option<TextureHandle>,
    /// How much the displacement map affects the mesh. Default `1`.
    pub displacement_scale: f32,
    /// Offset added to the scaled displacement sample. Default `0`.
    pub displacement_bias: f32,
    /// Whether to render as a wireframe. Default `false`.
    pub wireframe: bool,
    /// Wireframe line width. Default `1`.
    pub wireframe_line_width: f32,
    /// Whether flat shading is used. Default `false`.
    pub flat_shading: bool,
    // --- Base Material state (Material.js constructor defaults) ---
    /// Whether the material is transparent.
    pub transparent: bool,
    /// Opacity in `[0, 1]`. Default `1`.
    pub opacity: f32,
    /// Which faces are rendered.
    pub side: Side,
    /// Blending mode.
    pub blending: Blending,
    /// Blending source factor.
    pub blend_src: BlendingFactor,
    /// Blending destination factor.
    pub blend_dst: BlendingFactor,
    /// Blending equation.
    pub blend_equation: BlendingEquation,
    /// Whether the depth test is enabled. Default `true`.
    pub depth_test: bool,
    /// Whether the depth buffer is written. Default `true`.
    pub depth_write: bool,
    /// Alpha-test threshold. Default `0`.
    pub alpha_test: f32,
    /// Whether vertex colors are used.
    pub vertex_colors: bool,
    /// Whether the material is affected by fog. (`MeshNormalMaterial` has no
    /// `fog` property upstream; default `false`.)
    pub fog: bool,
    /// Whether the material is tone mapped. Default `true`.
    pub tone_mapped: bool,
    /// Whether the material is visible. Default `true`.
    pub visible: bool,
    /// Whether color writes are enabled. Default `true`.
    pub color_write: bool,
    /// Precision override (`highp` / `mediump` / `lowp`).
    pub precision: Option<Precision>,
    /// Whether polygon offset is enabled.
    pub polygon_offset: bool,
    /// Polygon offset factor.
    pub polygon_offset_factor: f32,
    /// Polygon offset units.
    pub polygon_offset_units: f32,
    /// Whether to clip shadows against the clipping planes.
    pub clip_shadows: bool,
    /// Shadow-side override (`None` = derive from `side`).
    pub shadow_side: Option<Side>,
    /// Whether dithering is enabled.
    pub dithering: bool,
    /// User-defined data (mirrors `Material.userData = {}`).
    pub user_data: Value,
}

impl Default for MeshNormalMaterialParameters {
    /// Returns the JavaScript constructor defaults for `MeshNormalMaterial`.
    fn default() -> Self {
        Self {
            bump_map: None,
            bump_scale: 1.0,
            normal_map: None,
            normal_map_type: NormalMapType::TangentSpace,
            normal_scale: Vector2::ONE,
            displacement_map: None,
            displacement_scale: 1.0,
            displacement_bias: 0.0,
            wireframe: false,
            wireframe_line_width: 1.0,
            flat_shading: false,
            transparent: false,
            opacity: 1.0,
            side: Side::Front,
            blending: Blending::Normal,
            blend_src: BlendingFactor::SrcAlpha,
            blend_dst: BlendingFactor::OneMinusSrcAlpha,
            blend_equation: BlendingEquation::Add,
            depth_test: true,
            depth_write: true,
            alpha_test: 0.0,
            vertex_colors: false,
            fog: false,
            tone_mapped: true,
            visible: true,
            color_write: true,
            precision: None,
            polygon_offset: false,
            polygon_offset_factor: 0.0,
            polygon_offset_units: 0.0,
            clip_shadows: false,
            shadow_side: None,
            dithering: false,
            user_data: Value::Object(Default::default()),
        }
    }
}

/// A material that maps view-space normals to RGB colors.
///
/// 1:1 port of `THREE.MeshNormalMaterial`. The struct is `#[repr(C)]` with a
/// [`parameters`](MeshNormalMaterialParameters) field plus `uuid`, `name` and
/// `version`, matching the frozen materials contract.
#[repr(C)]
#[derive(Clone, Debug)]
pub struct MeshNormalMaterial {
    /// Material-specific and base-`Material` parameters.
    pub parameters: MeshNormalMaterialParameters,
    /// Unique identifier (mirrors `Material.uuid`).
    pub uuid: Uuid,
    /// Optional name (mirrors `Material.name`).
    pub name: String,
    /// Bumped by [`Material::needs_update`] (mirrors `Material.version`).
    pub version: u32,
}

impl MeshNormalMaterial {
    /// The JavaScript `type` string, `"MeshNormalMaterial"`.
    pub const TYPE: &'static str = "MeshNormalMaterial";

    /// Constructs a `MeshNormalMaterial` from `parameters`.
    ///
    /// A fresh UUID is generated and `version` starts at `0`, matching
    /// `new THREE.MeshNormalMaterial(parameters)`.
    #[must_use]
    pub fn new(parameters: MeshNormalMaterialParameters) -> Self {
        Self {
            parameters,
            uuid: Uuid::generate(),
            name: String::new(),
            version: 0,
        }
    }

    /// Returns the `type` string (`"MeshNormalMaterial"`).
    #[must_use]
    pub fn type_name(&self) -> &'static str {
        Self::TYPE
    }

    /// Sets the alpha-test threshold.
    ///
    /// Mirrors the `Material.alphaTest` setter: `version` is bumped only when
    /// the value crosses zero (the shader `USE_ALPHATEST` define changes).
    pub fn set_alpha_test(&mut self, value: f32) {
        if (self.parameters.alpha_test > 0.0) != (value > 0.0) {
            self.version = self.version.wrapping_add(1);
        }
        self.parameters.alpha_test = value;
    }

    /// Copies `source` into `self`, mirroring `Material.copy` +
    /// `MeshNormalMaterial.copy`.
    ///
    /// `uuid` and `version` are intentionally **not** copied so the target
    /// keeps its own identity.
    pub fn copy(&mut self, source: &Self) -> &mut Self {
        self.name.clone_from(&source.name);
        self.parameters.clone_from(&source.parameters);
        self
    }

    /// Returns a shared reference to the parameter struct.
    #[must_use]
    pub fn parameters(&self) -> &MeshNormalMaterialParameters {
        &self.parameters
    }

    /// Returns an exclusive reference to the parameter struct.
    #[must_use]
    pub fn parameters_mut(&mut self) -> &mut MeshNormalMaterialParameters {
        &mut self.parameters
    }
}

impl Default for MeshNormalMaterial {
    /// Constructs a default `MeshNormalMaterial` (all JS constructor defaults).
    fn default() -> Self {
        Self::new(MeshNormalMaterialParameters::default())
    }
}

impl Material for MeshNormalMaterial {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn uuid(&self) -> Uuid {
        self.uuid
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn set_name(&mut self, name: &str) {
        self.name.clear();
        self.name.push_str(name);
    }

    fn transparent(&self) -> bool {
        self.parameters.transparent
    }

    fn set_transparent(&mut self, t: bool) {
        self.parameters.transparent = t;
    }

    fn opacity(&self) -> f32 {
        self.parameters.opacity
    }

    fn set_opacity(&mut self, o: f32) {
        self.parameters.opacity = o;
    }

    fn side(&self) -> Side {
        self.parameters.side
    }

    fn set_side(&mut self, s: Side) {
        self.parameters.side = s;
    }

    fn depth_test(&self) -> bool {
        self.parameters.depth_test
    }

    fn depth_write(&self) -> bool {
        self.parameters.depth_write
    }

    fn blending(&self) -> Blending {
        self.parameters.blending
    }

    fn blend_src(&self) -> BlendingFactor {
        self.parameters.blend_src
    }

    fn blend_dst(&self) -> BlendingFactor {
        self.parameters.blend_dst
    }

    fn blend_equation(&self) -> BlendingEquation {
        self.parameters.blend_equation
    }

    fn alpha_test(&self) -> f32 {
        self.parameters.alpha_test
    }

    fn wireframe(&self) -> bool {
        self.parameters.wireframe
    }

    fn wireframe_line_width(&self) -> f32 {
        self.parameters.wireframe_line_width
    }

    fn vertex_colors(&self) -> bool {
        self.parameters.vertex_colors
    }

    fn flat_shading(&self) -> bool {
        self.parameters.flat_shading
    }

    fn fog(&self) -> bool {
        self.parameters.fog
    }

    fn tone_mapped(&self) -> bool {
        self.parameters.tone_mapped
    }

    fn visible(&self) -> bool {
        self.parameters.visible
    }

    fn color_write(&self) -> bool {
        self.parameters.color_write
    }

    fn precision(&self) -> Option<Precision> {
        self.parameters.precision
    }

    fn polygon_offset(&self) -> bool {
        self.parameters.polygon_offset
    }

    fn polygon_offset_factor(&self) -> f32 {
        self.parameters.polygon_offset_factor
    }

    fn polygon_offset_units(&self) -> f32 {
        self.parameters.polygon_offset_units
    }

    fn clip_shadows(&self) -> bool {
        self.parameters.clip_shadows
    }

    fn shadow_side(&self) -> Option<Side> {
        self.parameters.shadow_side
    }

    fn dithering(&self) -> bool {
        self.parameters.dithering
    }

    fn user_data(&self) -> &Value {
        &self.parameters.user_data
    }

    fn version(&self) -> u32 {
        self.version
    }

    fn needs_update(&mut self) {
        self.version = self.version.wrapping_add(1);
    }

    fn clone_box(&self) -> Box<dyn Material> {
        Box::new(self.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use three_core::{ObjectSpaceNormalMap, TangentSpaceNormalMap};

    fn handle(index: u32) -> TextureHandle {
        TextureHandle::from_handle(three_core::Handle::new(index, 0))
    }

    #[test]
    fn normal_flat_shading_defaults_false() {
        let m = MeshNormalMaterial::default();
        assert!(!m.flat_shading());
        assert!(!m.parameters.flat_shading);

        let m = MeshNormalMaterial::new(MeshNormalMaterialParameters {
            flat_shading: true,
            ..Default::default()
        });
        assert!(m.flat_shading());
        assert!(m.parameters.flat_shading);
    }

    #[test]
    fn normal_normal_map_type_defaults_tangent_space() {
        let m = MeshNormalMaterial::default();
        assert_eq!(m.parameters.normal_map_type, NormalMapType::TangentSpace);
        assert_eq!(NormalMapType::TangentSpace.as_u32(), TangentSpaceNormalMap);
        assert_eq!(NormalMapType::ObjectSpace.as_u32(), ObjectSpaceNormalMap);
        assert_eq!(TangentSpaceNormalMap, 0);
        assert_eq!(ObjectSpaceNormalMap, 1);

        let mut m = MeshNormalMaterial::default();
        m.parameters.normal_map_type = NormalMapType::ObjectSpace;
        assert_eq!(m.parameters.normal_map_type, NormalMapType::ObjectSpace);
        m.parameters.normal_map_type = NormalMapType::TangentSpace;
        assert_eq!(m.parameters.normal_map_type, NormalMapType::TangentSpace);
    }

    #[test]
    fn normal_normal_scale_defaults_one_one() {
        let m = MeshNormalMaterial::default();
        assert_eq!(m.parameters.normal_scale, Vector2::ONE);
        assert_eq!(m.parameters.normal_scale.x, 1.0);
        assert_eq!(m.parameters.normal_scale.y, 1.0);

        let m = MeshNormalMaterial::new(MeshNormalMaterialParameters {
            normal_scale: Vector2::new(2.0, -1.0),
            ..Default::default()
        });
        assert_eq!(m.parameters.normal_scale, Vector2::new(2.0, -1.0));
    }

    #[test]
    fn normal_maps_default_none_and_settable() {
        let mut m = MeshNormalMaterial::default();
        assert!(m.parameters.bump_map.is_none());
        assert!(m.parameters.normal_map.is_none());
        assert!(m.parameters.displacement_map.is_none());

        let tex = handle(11);
        m.parameters.bump_map = Some(tex);
        m.parameters.normal_map = Some(tex);
        m.parameters.displacement_map = Some(tex);
        assert_eq!(m.parameters.bump_map, Some(tex));
        assert_eq!(m.parameters.normal_map, Some(tex));
        assert_eq!(m.parameters.displacement_map, Some(tex));
    }

    #[test]
    fn normal_bump_and_displacement_defaults() {
        let m = MeshNormalMaterial::default();
        assert_eq!(m.parameters.bump_scale, 1.0);
        assert_eq!(m.parameters.displacement_scale, 1.0);
        assert_eq!(m.parameters.displacement_bias, 0.0);
    }

    #[test]
    fn normal_wireframe_defaults() {
        let m = MeshNormalMaterial::default();
        assert!(!m.wireframe());
        assert_eq!(m.wireframe_line_width(), 1.0);

        let m = MeshNormalMaterial::new(MeshNormalMaterialParameters {
            wireframe: true,
            wireframe_line_width: 2.0,
            ..Default::default()
        });
        assert!(m.wireframe());
        assert_eq!(m.wireframe_line_width(), 2.0);
    }

    #[test]
    fn normal_base_material_defaults() {
        let m = MeshNormalMaterial::default();
        assert!(!m.transparent());
        assert_eq!(m.opacity(), 1.0);
        assert_eq!(m.side(), Side::Front);
        assert_eq!(m.blending(), Blending::Normal);
        assert_eq!(m.blend_src(), BlendingFactor::SrcAlpha);
        assert_eq!(m.blend_dst(), BlendingFactor::OneMinusSrcAlpha);
        assert_eq!(m.blend_equation(), BlendingEquation::Add);
        assert!(m.depth_test());
        assert!(m.depth_write());
        assert_eq!(m.alpha_test(), 0.0);
        assert!(!m.vertex_colors());
        assert!(!m.fog());
        assert!(m.tone_mapped());
        assert!(m.visible());
        assert!(m.color_write());
        assert_eq!(m.precision(), None);
        assert!(!m.polygon_offset());
        assert!(!m.clip_shadows());
        assert_eq!(m.shadow_side(), None);
        assert!(!m.dithering());
        assert_eq!(m.version(), 0);
        assert_eq!(m.name(), "");
        assert!(!m.uuid().is_nil());
        assert_eq!(m.type_name(), "MeshNormalMaterial");
    }

    #[test]
    fn normal_uuid_unique_clone_and_copy() {
        let a = MeshNormalMaterial::default();
        let b = MeshNormalMaterial::default();
        assert_ne!(a.uuid(), b.uuid());

        let boxed: Box<dyn Material> = a.clone_box();
        assert_eq!(boxed.uuid(), a.uuid());
        assert_eq!(boxed.flat_shading(), a.flat_shading());

        let mut src = MeshNormalMaterial::default();
        src.set_name("src");
        src.parameters.normal_map_type = NormalMapType::ObjectSpace;
        let mut dst = MeshNormalMaterial::default();
        let original_uuid = dst.uuid;
        let _ = dst.copy(&src);
        assert_eq!(dst.name(), "src");
        assert_eq!(dst.parameters.normal_map_type, NormalMapType::ObjectSpace);
        assert_eq!(dst.uuid, original_uuid);
        assert_eq!(dst.version, 0);
    }

    #[test]
    fn normal_trait_setters() {
        let mut m = MeshNormalMaterial::default();
        m.set_transparent(true);
        assert!(m.transparent());
        m.set_opacity(0.4);
        assert_eq!(m.opacity(), 0.4);
        m.set_side(Side::Double);
        assert_eq!(m.side(), Side::Double);
        m.set_name("normal");
        assert_eq!(m.name(), "normal");
        m.needs_update();
        assert_eq!(m.version(), 1);
    }

    #[test]
    fn normal_alpha_test_setter() {
        let mut m = MeshNormalMaterial::default();
        assert_eq!(m.alpha_test(), 0.0);
        m.set_alpha_test(0.5);
        assert_eq!(m.alpha_test(), 0.5);
        assert_eq!(m.version(), 1);
    }

    #[test]
    fn normal_user_data_and_downcast() {
        let m = MeshNormalMaterial::default();
        assert!(m.user_data().is_object());
        assert!(m.as_any().is::<MeshNormalMaterial>());
    }

    /// Acceptance: `normal_flat_shading` — flat shading defaults to `false`
    /// (upstream `MeshNormalMaterial.flatShading = false`) and is settable.
    #[test]
    fn normal_flat_shading() {
        let m = MeshNormalMaterial::default();
        assert!(!m.flat_shading());
        let m = MeshNormalMaterial::new(MeshNormalMaterialParameters {
            flat_shading: true,
            ..Default::default()
        });
        assert!(m.flat_shading());
    }

    /// Acceptance: `normal_normal_map_type` — defaults to tangent space and
    /// maps onto the upstream numeric constants (0 / 1).
    #[test]
    fn normal_normal_map_type() {
        let m = MeshNormalMaterial::default();
        assert_eq!(m.parameters.normal_map_type, NormalMapType::TangentSpace);
        assert_eq!(m.parameters.normal_map_type.as_u32(), 0);
        let m = MeshNormalMaterial::new(MeshNormalMaterialParameters {
            normal_map_type: NormalMapType::ObjectSpace,
            ..Default::default()
        });
        assert_eq!(m.parameters.normal_map_type, NormalMapType::ObjectSpace);
        assert_eq!(m.parameters.normal_map_type.as_u32(), 1);
    }
}
