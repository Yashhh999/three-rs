//! `MeshMatcapMaterial` — 1:1 Rust port of Three.js r188
//! `src/materials/MeshMatcapMaterial.js`.
//!
//! A material defined by a MatCap (or Lit Sphere) texture, which encodes the
//! material color and shading.
//!
//! ## Unlit
//!
//! `MeshMatcapMaterial` **does not respond to lights** since the matcap image
//! encodes baked lighting. It will cast a shadow onto an object that receives
//! shadows (and shadow clipping works), but it will not self-shadow or receive
//! shadows. There is no `emissive` / light-map / ambient-occlusion state on
//! this material.
//!
//! ## Storage
//!
//! Every texture reference (`matcap`, `map`, `bumpMap`, `normalMap`,
//! `displacementMap`, `alphaMap`) is stored as an [`Option<TextureHandle>`].
//! `normalMapType` is the [`NormalMapType`] enum (`TangentSpace` /
//! `ObjectSpace`). All base [`Material`] state lives in
//! [`MeshMatcapMaterialParameters`] and is exposed through the [`Material`]
//! trait.

#![allow(clippy::struct_excessive_bools)] // Parameters mirror the JS Material base state (many bools by design).

use std::any::Any;

use serde_json::Value;

use three_core::TextureHandle;
use three_math::{Color, Vector2};

use crate::material::{
    Blending, BlendingEquation, BlendingFactor, Material, NormalMapType, Precision, Side, Uuid,
};

/// Parameters for [`MeshMatcapMaterial`].
///
/// Field names and defaults mirror `MeshMatcapMaterial.js` (plus the inherited
/// [`Material`] state required by the [`Material`] trait).
#[derive(Clone, Debug)]
pub struct MeshMatcapMaterialParameters {
    /// Color of the material. Default white (`0xffffff`).
    pub color: Color,
    /// The matcap (lit-sphere) texture encoding baked color and shading.
    pub matcap: Option<TextureHandle>,
    /// The color map (may carry an alpha channel for `alphaTest`).
    pub map: Option<TextureHandle>,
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
    /// Grayscale texture controlling opacity across the surface.
    pub alpha_map: Option<TextureHandle>,
    /// Whether to render as a wireframe. Default `false`.
    pub wireframe: bool,
    /// Wireframe line width. Default `1`.
    pub wireframe_line_width: f32,
    /// Whether flat shading is used. Default `false`.
    pub flat_shading: bool,
    /// Whether the material is affected by fog. Default `true`.
    pub fog: bool,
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

impl Default for MeshMatcapMaterialParameters {
    /// Returns the JavaScript constructor defaults for `MeshMatcapMaterial`.
    fn default() -> Self {
        Self {
            color: Color::WHITE,
            matcap: None,
            map: None,
            bump_map: None,
            bump_scale: 1.0,
            normal_map: None,
            normal_map_type: NormalMapType::TangentSpace,
            normal_scale: Vector2::ONE,
            displacement_map: None,
            displacement_scale: 1.0,
            displacement_bias: 0.0,
            alpha_map: None,
            wireframe: false,
            wireframe_line_width: 1.0,
            flat_shading: false,
            fog: true,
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

/// A material defined by a MatCap (lit-sphere) texture.
///
/// 1:1 port of `THREE.MeshMatcapMaterial`. **Unlit**: it does not respond to
/// lights. The struct is `#[repr(C)]` with a
/// [`parameters`](MeshMatcapMaterialParameters) field plus `uuid`, `name` and
/// `version`, matching the frozen materials contract.
#[repr(C)]
#[derive(Clone, Debug)]
pub struct MeshMatcapMaterial {
    /// Material-specific and base-`Material` parameters.
    pub parameters: MeshMatcapMaterialParameters,
    /// Unique identifier (mirrors `Material.uuid`).
    pub uuid: Uuid,
    /// Optional name (mirrors `Material.name`).
    pub name: String,
    /// Bumped by [`Material::needs_update`] (mirrors `Material.version`).
    pub version: u32,
}

impl MeshMatcapMaterial {
    /// The JavaScript `type` string, `"MeshMatcapMaterial"`.
    pub const TYPE: &'static str = "MeshMatcapMaterial";

    /// Constructs a `MeshMatcapMaterial` from `parameters`.
    ///
    /// A fresh UUID is generated and `version` starts at `0`, matching
    /// `new THREE.MeshMatcapMaterial(parameters)`.
    #[must_use]
    pub fn new(parameters: MeshMatcapMaterialParameters) -> Self {
        Self {
            parameters,
            uuid: Uuid::generate(),
            name: String::new(),
            version: 0,
        }
    }

    /// Returns the `type` string (`"MeshMatcapMaterial"`).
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
    /// `MeshMatcapMaterial.copy`.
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
    pub fn parameters(&self) -> &MeshMatcapMaterialParameters {
        &self.parameters
    }

    /// Returns an exclusive reference to the parameter struct.
    #[must_use]
    pub fn parameters_mut(&mut self) -> &mut MeshMatcapMaterialParameters {
        &mut self.parameters
    }
}

impl Default for MeshMatcapMaterial {
    /// Constructs a default `MeshMatcapMaterial` (all JS constructor defaults).
    fn default() -> Self {
        Self::new(MeshMatcapMaterialParameters::default())
    }
}

impl Material for MeshMatcapMaterial {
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
    fn matcap_matcap_map_defaults_none_and_settable() {
        let mut m = MeshMatcapMaterial::default();
        assert!(m.parameters.matcap.is_none());

        let tex = handle(5);
        m.parameters.matcap = Some(tex);
        assert_eq!(m.parameters.matcap, Some(tex));

        // Replacing the matcap map is a plain assignment.
        let other = handle(6);
        m.parameters.matcap = Some(other);
        assert_eq!(m.parameters.matcap, Some(other));
        assert_ne!(m.parameters.matcap, Some(tex));
    }

    #[test]
    fn matcap_color_defaults_white() {
        let m = MeshMatcapMaterial::default();
        assert_eq!(m.parameters.color, Color::WHITE);
        assert_eq!(m.parameters.color.r, 1.0);
        assert_eq!(m.parameters.color.g, 1.0);
        assert_eq!(m.parameters.color.b, 1.0);

        let m = MeshMatcapMaterial::new(MeshMatcapMaterialParameters {
            color: Color::RED,
            ..Default::default()
        });
        assert_eq!(m.parameters.color, Color::RED);
    }

    #[test]
    fn matcap_is_unlit_no_emissive_or_light_fields() {
        // MeshMatcapMaterial has no emissive / lightMap / aoMap state.
        let m = MeshMatcapMaterial::default();
        // The only color is `color`; there is no emissive color field.
        assert_eq!(m.parameters.color, Color::WHITE);
        // fog defaults to true (upstream sets this.fog = true).
        assert!(m.fog());
    }

    #[test]
    fn matcap_maps_default_none() {
        let m = MeshMatcapMaterial::default();
        assert!(m.parameters.map.is_none());
        assert!(m.parameters.bump_map.is_none());
        assert!(m.parameters.normal_map.is_none());
        assert!(m.parameters.displacement_map.is_none());
        assert!(m.parameters.alpha_map.is_none());
    }

    #[test]
    fn matcap_normal_map_type_and_scale() {
        let m = MeshMatcapMaterial::default();
        assert_eq!(m.parameters.normal_map_type, NormalMapType::TangentSpace);
        assert_eq!(m.parameters.normal_scale, Vector2::ONE);
        assert_eq!(NormalMapType::TangentSpace.as_u32(), TangentSpaceNormalMap);
        assert_eq!(NormalMapType::ObjectSpace.as_u32(), ObjectSpaceNormalMap);
        assert_eq!(TangentSpaceNormalMap, 0);
        assert_eq!(ObjectSpaceNormalMap, 1);

        let m = MeshMatcapMaterial::new(MeshMatcapMaterialParameters {
            normal_map_type: NormalMapType::ObjectSpace,
            normal_scale: Vector2::new(1.0, -1.0),
            ..Default::default()
        });
        assert_eq!(m.parameters.normal_map_type, NormalMapType::ObjectSpace);
        assert_eq!(m.parameters.normal_scale, Vector2::new(1.0, -1.0));
    }

    #[test]
    fn matcap_bump_displacement_defaults() {
        let m = MeshMatcapMaterial::default();
        assert_eq!(m.parameters.bump_scale, 1.0);
        assert_eq!(m.parameters.displacement_scale, 1.0);
        assert_eq!(m.parameters.displacement_bias, 0.0);
    }

    #[test]
    fn matcap_wireframe_and_flat_shading_defaults() {
        let m = MeshMatcapMaterial::default();
        assert!(!m.wireframe());
        assert_eq!(m.wireframe_line_width(), 1.0);
        assert!(!m.flat_shading());

        let m = MeshMatcapMaterial::new(MeshMatcapMaterialParameters {
            wireframe: true,
            flat_shading: true,
            ..Default::default()
        });
        assert!(m.wireframe());
        assert!(m.flat_shading());
    }

    #[test]
    fn matcap_base_material_defaults() {
        let m = MeshMatcapMaterial::default();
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
        assert_eq!(m.type_name(), "MeshMatcapMaterial");
    }

    #[test]
    fn matcap_uuid_unique_clone_copy() {
        let a = MeshMatcapMaterial::default();
        let b = MeshMatcapMaterial::default();
        assert_ne!(a.uuid(), b.uuid());

        let boxed: Box<dyn Material> = a.clone_box();
        assert_eq!(boxed.uuid(), a.uuid());
        assert!(boxed.fog());

        let mut src = MeshMatcapMaterial::default();
        src.set_name("src");
        src.parameters.matcap = Some(handle(9));
        let mut dst = MeshMatcapMaterial::default();
        let original_uuid = dst.uuid;
        let _ = dst.copy(&src);
        assert_eq!(dst.name(), "src");
        assert_eq!(dst.parameters.matcap, Some(handle(9)));
        assert_eq!(dst.uuid, original_uuid);
        assert_eq!(dst.version, 0);
    }

    #[test]
    fn matcap_trait_setters_and_alpha_test() {
        let mut m = MeshMatcapMaterial::default();
        m.set_transparent(true);
        assert!(m.transparent());
        m.set_opacity(0.6);
        assert_eq!(m.opacity(), 0.6);
        m.set_side(Side::Back);
        assert_eq!(m.side(), Side::Back);
        m.set_name("matcap");
        assert_eq!(m.name(), "matcap");
        m.needs_update();
        assert_eq!(m.version(), 1);

        m.set_alpha_test(0.5);
        assert_eq!(m.alpha_test(), 0.5);
        assert_eq!(m.version(), 2);
    }

    #[test]
    fn matcap_user_data_and_downcast() {
        let m = MeshMatcapMaterial::default();
        assert!(m.user_data().is_object());
        assert!(m.as_any().is::<MeshMatcapMaterial>());
    }

    /// Acceptance: `matcap_matcap_map` — the matcap (lit-sphere) texture is
    /// optional and replaceable; the material stays unlit.
    #[test]
    fn matcap_matcap_map() {
        let mut m = MeshMatcapMaterial::default();
        assert_eq!(m.parameters.matcap, None);
        let cap = handle(21);
        m.parameters.matcap = Some(cap);
        assert_eq!(m.parameters.matcap, Some(cap));
        m.parameters.matcap = Some(handle(22));
        assert_eq!(m.parameters.matcap, Some(handle(22)));
        assert_eq!(m.parameters.map, None);
    }
}
