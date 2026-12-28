//! `MeshDistanceMaterial` — 1:1 Rust port of Three.js r188
//! `src/materials/MeshDistanceMaterial.js`.
//!
//! A material used internally for implementing shadow mapping with point
//! lights. It can also be assigned to `Object3D.customDistanceMaterial` to
//! customize shadow casting (e.g. so transparent parts of an object do not
//! cast shadows).
//!
//! ## Storage
//!
//! Every texture reference (`map`, `alphaMap`, `displacementMap`) is stored as
//! an [`Option<TextureHandle>`]. All base [`Material`] state lives in
//! [`MeshDistanceMaterialParameters`] and is exposed through the [`Material`]
//! trait. `MeshDistanceMaterial` has no `wireframe`, `fog` or `flatShading`
//! property upstream; the trait still requires those accessors, so they are
//! stored with the neutral defaults (`false`).

#![allow(clippy::struct_excessive_bools)] // Parameters mirror the JS Material base state (many bools by design).

use std::any::Any;

use serde_json::Value;

use three_core::TextureHandle;

use crate::material::{
    Blending, BlendingEquation, BlendingFactor, Material, Precision, Side, Uuid,
};

/// Parameters for [`MeshDistanceMaterial`].
///
/// Field names and defaults mirror `MeshDistanceMaterial.js` (plus the
/// inherited [`Material`] state required by the [`Material`] trait).
#[derive(Clone, Debug)]
pub struct MeshDistanceMaterialParameters {
    /// The color map (may carry an alpha channel for `alphaTest`).
    pub map: Option<TextureHandle>,
    /// Grayscale texture controlling opacity across the surface.
    pub alpha_map: Option<TextureHandle>,
    /// Texture that displaces vertex positions along their normals.
    pub displacement_map: Option<TextureHandle>,
    /// How much the displacement map affects the mesh. Default `1`.
    pub displacement_scale: f32,
    /// Offset added to the scaled displacement sample. Default `0`.
    pub displacement_bias: f32,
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
    /// Whether to render as a wireframe. (`MeshDistanceMaterial` has no
    /// `wireframe` property upstream; default `false`.)
    pub wireframe: bool,
    /// Wireframe line width. Default `1`.
    pub wireframe_line_width: f32,
    /// Whether vertex colors are used.
    pub vertex_colors: bool,
    /// Whether flat shading is used. (`MeshDistanceMaterial` has no
    /// `flatShading` property upstream; default `false`.)
    pub flat_shading: bool,
    /// Whether the material is affected by fog. (`MeshDistanceMaterial` has no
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

impl Default for MeshDistanceMaterialParameters {
    /// Returns the JavaScript constructor defaults for `MeshDistanceMaterial`.
    fn default() -> Self {
        Self {
            map: None,
            alpha_map: None,
            displacement_map: None,
            displacement_scale: 1.0,
            displacement_bias: 0.0,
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
            wireframe: false,
            wireframe_line_width: 1.0,
            vertex_colors: false,
            flat_shading: false,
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

/// A material used internally for point-light shadow mapping.
///
/// 1:1 port of `THREE.MeshDistanceMaterial`. The struct is `#[repr(C)]` with a
/// [`parameters`](MeshDistanceMaterialParameters) field plus `uuid`, `name`
/// and `version`, matching the frozen materials contract.
#[repr(C)]
#[derive(Clone, Debug)]
pub struct MeshDistanceMaterial {
    /// Material-specific and base-`Material` parameters.
    pub parameters: MeshDistanceMaterialParameters,
    /// Unique identifier (mirrors `Material.uuid`).
    pub uuid: Uuid,
    /// Optional name (mirrors `Material.name`).
    pub name: String,
    /// Bumped by [`Material::needs_update`] (mirrors `Material.version`).
    pub version: u32,
}

impl MeshDistanceMaterial {
    /// The JavaScript `type` string, `"MeshDistanceMaterial"`.
    pub const TYPE: &'static str = "MeshDistanceMaterial";

    /// Constructs a `MeshDistanceMaterial` from `parameters`.
    ///
    /// A fresh UUID is generated and `version` starts at `0`, matching
    /// `new THREE.MeshDistanceMaterial(parameters)`.
    #[must_use]
    pub fn new(parameters: MeshDistanceMaterialParameters) -> Self {
        Self {
            parameters,
            uuid: Uuid::generate(),
            name: String::new(),
            version: 0,
        }
    }

    /// Returns the `type` string (`"MeshDistanceMaterial"`).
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
    /// `MeshDistanceMaterial.copy`.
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
    pub fn parameters(&self) -> &MeshDistanceMaterialParameters {
        &self.parameters
    }

    /// Returns an exclusive reference to the parameter struct.
    #[must_use]
    pub fn parameters_mut(&mut self) -> &mut MeshDistanceMaterialParameters {
        &mut self.parameters
    }
}

impl Default for MeshDistanceMaterial {
    /// Constructs a default `MeshDistanceMaterial` (all JS constructor defaults).
    fn default() -> Self {
        Self::new(MeshDistanceMaterialParameters::default())
    }
}

impl Material for MeshDistanceMaterial {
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

    fn handle(index: u32) -> TextureHandle {
        TextureHandle::from_handle(three_core::Handle::new(index, 0))
    }

    #[test]
    fn distance_maps_default_none_and_settable() {
        let mut m = MeshDistanceMaterial::default();
        assert!(m.parameters.map.is_none());
        assert!(m.parameters.alpha_map.is_none());
        assert!(m.parameters.displacement_map.is_none());

        let tex = handle(3);
        m.parameters.map = Some(tex);
        m.parameters.alpha_map = Some(tex);
        m.parameters.displacement_map = Some(tex);
        assert_eq!(m.parameters.map, Some(tex));
        assert_eq!(m.parameters.alpha_map, Some(tex));
        assert_eq!(m.parameters.displacement_map, Some(tex));
    }

    #[test]
    fn distance_displacement_defaults() {
        let m = MeshDistanceMaterial::default();
        assert_eq!(m.parameters.displacement_scale, 1.0);
        assert_eq!(m.parameters.displacement_bias, 0.0);

        let m = MeshDistanceMaterial::new(MeshDistanceMaterialParameters {
            displacement_scale: 4.0,
            displacement_bias: 0.25,
            ..Default::default()
        });
        assert_eq!(m.parameters.displacement_scale, 4.0);
        assert_eq!(m.parameters.displacement_bias, 0.25);
    }

    #[test]
    fn distance_base_material_defaults() {
        let m = MeshDistanceMaterial::default();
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
        assert!(!m.wireframe());
        assert_eq!(m.wireframe_line_width(), 1.0);
        assert!(!m.vertex_colors());
        assert!(!m.flat_shading());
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
        assert_eq!(m.type_name(), "MeshDistanceMaterial");
    }

    #[test]
    fn distance_alpha_test_setter_bumps_version_on_zero_crossing() {
        let mut m = MeshDistanceMaterial::default();
        m.set_alpha_test(0.5);
        assert_eq!(m.alpha_test(), 0.5);
        assert_eq!(m.version(), 1);
        m.set_alpha_test(0.5);
        assert_eq!(m.version(), 1);
        m.set_alpha_test(0.0);
        assert_eq!(m.version(), 2);
    }

    #[test]
    fn distance_uuid_unique_and_clone_box() {
        let a = MeshDistanceMaterial::default();
        let b = MeshDistanceMaterial::default();
        assert_ne!(a.uuid(), b.uuid());

        let boxed: Box<dyn Material> = a.clone_box();
        assert_eq!(boxed.uuid(), a.uuid());
        assert!(!boxed.fog());
    }

    #[test]
    fn distance_copy_keeps_identity() {
        let mut src = MeshDistanceMaterial::default();
        src.set_name("src");
        src.parameters.displacement_scale = 2.0;

        let mut dst = MeshDistanceMaterial::default();
        let original_uuid = dst.uuid;
        let _ = dst.copy(&src);

        assert_eq!(dst.name(), "src");
        assert_eq!(dst.parameters.displacement_scale, 2.0);
        assert_eq!(dst.uuid, original_uuid);
        assert_eq!(dst.version, 0);
    }

    #[test]
    fn distance_trait_setters_and_needs_update() {
        let mut m = MeshDistanceMaterial::default();
        m.set_transparent(true);
        assert!(m.transparent());
        m.set_opacity(0.75);
        assert_eq!(m.opacity(), 0.75);
        m.set_side(Side::Back);
        assert_eq!(m.side(), Side::Back);
        m.set_name("distance");
        assert_eq!(m.name(), "distance");
        m.needs_update();
        assert_eq!(m.version(), 1);
    }

    #[test]
    fn distance_user_data_default_is_empty_object() {
        let m = MeshDistanceMaterial::default();
        assert!(m.user_data().is_object());
    }

    #[test]
    fn distance_as_any_downcast() {
        let m = MeshDistanceMaterial::default();
        assert!(m.as_any().is::<MeshDistanceMaterial>());
    }

    /// Acceptance: `distance_distance_field` — the point-light shadow distance
    /// material carries its map / alpha / displacement state and implements
    /// the base [`Material`] trait (usable as `customDistanceMaterial`).
    #[test]
    fn distance_distance_field() {
        let mut m = MeshDistanceMaterial::default();
        assert_eq!(m.parameters.map, None);
        assert_eq!(m.parameters.alpha_map, None);
        assert_eq!(m.parameters.displacement_map, None);
        assert_eq!(m.parameters.displacement_scale, 1.0);
        assert_eq!(m.parameters.displacement_bias, 0.0);

        let tex = handle(31);
        m.parameters.map = Some(tex);
        m.parameters.alpha_map = Some(tex);
        m.parameters.displacement_map = Some(tex);
        assert_eq!(m.parameters.map, Some(tex));
        assert_eq!(m.parameters.alpha_map, Some(tex));
        assert_eq!(m.parameters.displacement_map, Some(tex));

        // It is a full Material (assignable to Object3D.customDistanceMaterial).
        let boxed: Box<dyn Material> = m.clone_box();
        assert_eq!(boxed.uuid(), m.uuid());
        assert!(boxed.depth_test());
        assert_eq!(boxed.alpha_test(), 0.0);
    }
}
