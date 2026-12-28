//! `MeshToonMaterial` — 1:1 Rust port of Three.js r188
//! `src/materials/MeshToonMaterial.js`.
//!
//! A material implementing toon shading.
//!
//! ## Gradient map
//!
//! The [`gradient_map`](MeshToonMaterialParameters::gradient_map) texture drives
//! the stepped toon ramp. Upstream requires its `minFilter` / `magFilter` to be
//! `NearestFilter` and its `colorSpace` to be `NoColorSpace` (the default).
//!
//! ## Storage
//!
//! Every texture reference is stored as an [`Option<TextureHandle>`].
//! `normalMapType` is the [`NormalMapType`] enum (`TangentSpace` /
//! `ObjectSpace`). All base [`Material`] state lives in
//! [`MeshToonMaterialParameters`] and is exposed through the [`Material`]
//! trait.

#![allow(clippy::struct_excessive_bools)] // Parameters mirror the JS Material base state (many bools by design).

use std::any::Any;

use serde_json::Value;

use three_core::TextureHandle;
use three_math::{Color, Vector2};

use crate::material::{
    Blending, BlendingEquation, BlendingFactor, Material, NormalMapType, Precision, Side, Uuid,
};

/// Parameters for [`MeshToonMaterial`].
///
/// Field names and defaults mirror `MeshToonMaterial.js` (plus the inherited
/// [`Material`] state required by the [`Material`] trait).
#[derive(Clone, Debug)]
pub struct MeshToonMaterialParameters {
    /// Color of the material. Default white (`0xffffff`).
    pub color: Color,
    /// The color map (may carry an alpha channel for `alphaTest`).
    pub map: Option<TextureHandle>,
    /// Gradient map for toon shading. Should use `NearestFilter` and
    /// `NoColorSpace`.
    pub gradient_map: Option<TextureHandle>,
    /// The light map (pre-baked illuminance).
    pub light_map: Option<TextureHandle>,
    /// Intensity of the baked light. Default `1`.
    pub light_map_intensity: f32,
    /// Ambient-occlusion map (red channel).
    pub ao_map: Option<TextureHandle>,
    /// Intensity of the ambient-occlusion effect in `[0, 1]`. Default `1`.
    pub ao_map_intensity: f32,
    /// Emissive (light) color, unaffected by other lighting. Default black.
    pub emissive: Color,
    /// Emissive glow map, modulated by `emissive` and `emissive_intensity`.
    pub emissive_map: Option<TextureHandle>,
    /// Intensity of the emissive light. Default `1`.
    pub emissive_intensity: f32,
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
    /// Wireframe end cap style (`"round"`, `"bevel"` or `"miter"`).
    /// SVG-renderer only; WebGPU ignores it. Default `"round"`.
    pub wireframe_line_cap: String,
    /// Wireframe joint style (`"round"`, `"bevel"` or `"miter"`).
    /// SVG-renderer only; WebGPU ignores it. Default `"round"`.
    pub wireframe_line_join: String,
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
    /// Whether flat shading is used. (`MeshToonMaterial` has no `flatShading`
    /// property upstream; default `false`.)
    pub flat_shading: bool,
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

impl Default for MeshToonMaterialParameters {
    /// Returns the JavaScript constructor defaults for `MeshToonMaterial`.
    fn default() -> Self {
        Self {
            color: Color::WHITE,
            map: None,
            gradient_map: None,
            light_map: None,
            light_map_intensity: 1.0,
            ao_map: None,
            ao_map_intensity: 1.0,
            emissive: Color::BLACK,
            emissive_map: None,
            emissive_intensity: 1.0,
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
            wireframe_line_cap: "round".to_string(),
            wireframe_line_join: "round".to_string(),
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
            flat_shading: false,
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

/// A material implementing toon shading.
///
/// 1:1 port of `THREE.MeshToonMaterial`. The struct is `#[repr(C)]` with a
/// [`parameters`](MeshToonMaterialParameters) field plus `uuid`, `name` and
/// `version`, matching the frozen materials contract.
#[repr(C)]
#[derive(Clone, Debug)]
pub struct MeshToonMaterial {
    /// Material-specific and base-`Material` parameters.
    pub parameters: MeshToonMaterialParameters,
    /// Unique identifier (mirrors `Material.uuid`).
    pub uuid: Uuid,
    /// Optional name (mirrors `Material.name`).
    pub name: String,
    /// Bumped by [`Material::needs_update`] (mirrors `Material.version`).
    pub version: u32,
}

impl MeshToonMaterial {
    /// The JavaScript `type` string, `"MeshToonMaterial"`.
    pub const TYPE: &'static str = "MeshToonMaterial";

    /// The `defines` object upstream (`{ 'TOON': '' }`), exposed as a static
    /// slice of `(name, value)` pairs for the shader compiler.
    pub const DEFINES: &'static [(&'static str, &'static str)] = &[("TOON", "")];

    /// Constructs a `MeshToonMaterial` from `parameters`.
    ///
    /// A fresh UUID is generated and `version` starts at `0`, matching
    /// `new THREE.MeshToonMaterial(parameters)`.
    #[must_use]
    pub fn new(parameters: MeshToonMaterialParameters) -> Self {
        Self {
            parameters,
            uuid: Uuid::generate(),
            name: String::new(),
            version: 0,
        }
    }

    /// Returns the `type` string (`"MeshToonMaterial"`).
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
    /// `MeshToonMaterial.copy`.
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
    pub fn parameters(&self) -> &MeshToonMaterialParameters {
        &self.parameters
    }

    /// Returns an exclusive reference to the parameter struct.
    #[must_use]
    pub fn parameters_mut(&mut self) -> &mut MeshToonMaterialParameters {
        &mut self.parameters
    }
}

impl Default for MeshToonMaterial {
    /// Constructs a default `MeshToonMaterial` (all JS constructor defaults).
    fn default() -> Self {
        Self::new(MeshToonMaterialParameters::default())
    }
}

impl Material for MeshToonMaterial {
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
    fn toon_gradient_map_defaults_none_and_settable() {
        let mut m = MeshToonMaterial::default();
        assert!(m.parameters.gradient_map.is_none());

        let grad = handle(1);
        m.parameters.gradient_map = Some(grad);
        assert_eq!(m.parameters.gradient_map, Some(grad));

        // A gradient map is independent from the color map.
        let color = handle(2);
        m.parameters.map = Some(color);
        assert_eq!(m.parameters.map, Some(color));
        assert_eq!(m.parameters.gradient_map, Some(grad));
    }

    #[test]
    fn toon_color_and_emissive_defaults() {
        let m = MeshToonMaterial::default();
        assert_eq!(m.parameters.color, Color::WHITE);
        assert_eq!(m.parameters.emissive, Color::BLACK);
        assert_eq!(m.parameters.emissive_intensity, 1.0);

        let m = MeshToonMaterial::new(MeshToonMaterialParameters {
            color: Color::GREEN,
            emissive: Color::RED,
            emissive_intensity: 0.5,
            ..Default::default()
        });
        assert_eq!(m.parameters.color, Color::GREEN);
        assert_eq!(m.parameters.emissive, Color::RED);
        assert_eq!(m.parameters.emissive_intensity, 0.5);
    }

    #[test]
    fn toon_light_and_ao_maps() {
        let mut m = MeshToonMaterial::default();
        assert!(m.parameters.light_map.is_none());
        assert!(m.parameters.ao_map.is_none());
        assert!(m.parameters.emissive_map.is_none());
        assert_eq!(m.parameters.light_map_intensity, 1.0);
        assert_eq!(m.parameters.ao_map_intensity, 1.0);

        let tex = handle(3);
        m.parameters.light_map = Some(tex);
        m.parameters.ao_map = Some(tex);
        m.parameters.emissive_map = Some(tex);
        m.parameters.light_map_intensity = 2.0;
        m.parameters.ao_map_intensity = 0.5;
        assert_eq!(m.parameters.light_map, Some(tex));
        assert_eq!(m.parameters.ao_map, Some(tex));
        assert_eq!(m.parameters.emissive_map, Some(tex));
        assert_eq!(m.parameters.light_map_intensity, 2.0);
        assert_eq!(m.parameters.ao_map_intensity, 0.5);
    }

    #[test]
    fn toon_bump_normal_displacement() {
        let m = MeshToonMaterial::default();
        assert!(m.parameters.bump_map.is_none());
        assert!(m.parameters.normal_map.is_none());
        assert!(m.parameters.displacement_map.is_none());
        assert!(m.parameters.alpha_map.is_none());
        assert_eq!(m.parameters.bump_scale, 1.0);
        assert_eq!(m.parameters.displacement_scale, 1.0);
        assert_eq!(m.parameters.displacement_bias, 0.0);
        assert_eq!(m.parameters.normal_map_type, NormalMapType::TangentSpace);
        assert_eq!(m.parameters.normal_scale, Vector2::ONE);

        let mut m = MeshToonMaterial::default();
        let tex = handle(4);
        m.parameters.bump_map = Some(tex);
        m.parameters.normal_map = Some(tex);
        m.parameters.displacement_map = Some(tex);
        m.parameters.alpha_map = Some(tex);
        m.parameters.normal_map_type = NormalMapType::ObjectSpace;
        m.parameters.normal_scale = Vector2::new(2.0, 2.0);
        m.parameters.displacement_scale = 3.0;
        m.parameters.displacement_bias = -1.0;
        assert_eq!(m.parameters.normal_map_type, NormalMapType::ObjectSpace);
        assert_eq!(m.parameters.normal_scale, Vector2::new(2.0, 2.0));
        assert_eq!(m.parameters.displacement_scale, 3.0);
        assert_eq!(m.parameters.displacement_bias, -1.0);
        // NormalMapType maps onto the upstream numeric constants.
        assert_eq!(NormalMapType::TangentSpace.as_u32(), TangentSpaceNormalMap);
        assert_eq!(NormalMapType::ObjectSpace.as_u32(), ObjectSpaceNormalMap);
        assert_eq!(TangentSpaceNormalMap, 0);
        assert_eq!(ObjectSpaceNormalMap, 1);
    }

    #[test]
    fn toon_wireframe_cap_join_and_fog() {
        let m = MeshToonMaterial::default();
        assert!(!m.wireframe());
        assert_eq!(m.wireframe_line_width(), 1.0);
        assert_eq!(m.parameters.wireframe_line_cap, "round");
        assert_eq!(m.parameters.wireframe_line_join, "round");
        assert!(m.fog());

        let m = MeshToonMaterial::new(MeshToonMaterialParameters {
            wireframe: true,
            wireframe_line_cap: "bevel".to_string(),
            wireframe_line_join: "miter".to_string(),
            fog: false,
            ..Default::default()
        });
        assert!(m.wireframe());
        assert_eq!(m.parameters.wireframe_line_cap, "bevel");
        assert_eq!(m.parameters.wireframe_line_join, "miter");
        assert!(!m.fog());
    }

    #[test]
    fn toon_base_material_defaults() {
        let m = MeshToonMaterial::default();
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
        assert!(!m.flat_shading());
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
        assert_eq!(m.type_name(), "MeshToonMaterial");
        assert_eq!(MeshToonMaterial::DEFINES, &[("TOON", "")]);
    }

    #[test]
    fn toon_uuid_unique_clone_copy() {
        let a = MeshToonMaterial::default();
        let b = MeshToonMaterial::default();
        assert_ne!(a.uuid(), b.uuid());

        let boxed: Box<dyn Material> = a.clone_box();
        assert_eq!(boxed.uuid(), a.uuid());
        assert!(boxed.fog());

        let mut src = MeshToonMaterial::default();
        src.set_name("src");
        src.parameters.gradient_map = Some(handle(8));
        let mut dst = MeshToonMaterial::default();
        let original_uuid = dst.uuid;
        let _ = dst.copy(&src);
        assert_eq!(dst.name(), "src");
        assert_eq!(dst.parameters.gradient_map, Some(handle(8)));
        assert_eq!(dst.uuid, original_uuid);
        assert_eq!(dst.version, 0);
    }

    #[test]
    fn toon_trait_setters_and_alpha_test() {
        let mut m = MeshToonMaterial::default();
        m.set_transparent(true);
        assert!(m.transparent());
        m.set_opacity(0.8);
        assert_eq!(m.opacity(), 0.8);
        m.set_side(Side::Double);
        assert_eq!(m.side(), Side::Double);
        m.set_name("toon");
        assert_eq!(m.name(), "toon");
        m.needs_update();
        assert_eq!(m.version(), 1);

        m.set_alpha_test(0.5);
        assert_eq!(m.alpha_test(), 0.5);
        assert_eq!(m.version(), 2);
        m.set_alpha_test(0.0);
        assert_eq!(m.version(), 3);
    }

    #[test]
    fn toon_user_data_and_downcast() {
        let m = MeshToonMaterial::default();
        assert!(m.user_data().is_object());
        assert!(m.as_any().is::<MeshToonMaterial>());
    }

    /// Acceptance: `toon_gradient_map` — the toon ramp texture is optional and
    /// independent of the color map.
    #[test]
    fn toon_gradient_map() {
        let mut m = MeshToonMaterial::default();
        assert_eq!(m.parameters.gradient_map, None);
        let grad = handle(21);
        m.parameters.gradient_map = Some(grad);
        assert_eq!(m.parameters.gradient_map, Some(grad));
        // Independent from the color map.
        assert_eq!(m.parameters.map, None);
        m.parameters.map = Some(handle(22));
        assert_eq!(m.parameters.map, Some(handle(22)));
        assert_eq!(m.parameters.gradient_map, Some(grad));
    }
}
