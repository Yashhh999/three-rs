//! `MeshDepthMaterial` — 1:1 Rust port of Three.js r188
//! `src/materials/MeshDepthMaterial.js`.
//!
//! A material for drawing geometry by depth. Depth is based off of the camera
//! near and far plane. White is nearest, black is farthest.
//!
//! ## `depth_packing` default
//!
//! Upstream r188 initialises `this.depthPacking = BasicDepthPacking` in the
//! constructor, and this port matches it exactly: [`MeshDepthMaterial`]
//! defaults to [`BasicDepthPacking`] (3200). The v0.1.0 task spec pinned
//! `RGBADepthPacking` (3201); that was a spec error, corrected in the v0.2.0
//! repair pass (`.three-rs/JOURNAL.md`, Wave-1 repair plan item 2 and known
//! divergences #3).
//!
//! ## Storage
//!
//! Every texture reference (`map`, `alphaMap`, `displacementMap`) is stored as
//! an [`Option<TextureHandle>`] so the material stays a plain `#[repr(C)]`
//! value with no heap-allocated texture. All base [`Material`] state lives in
//! [`MeshDepthMaterialParameters`] and is exposed through the [`Material`]
//! trait.

#![allow(clippy::struct_excessive_bools)] // Parameters mirror the JS Material base state (many bools by design).

use std::any::Any;

use serde_json::Value;

use three_core::{BasicDepthPacking, TextureHandle};

use crate::material::{
    Blending, BlendingEquation, BlendingFactor, Material, Precision, Side, Uuid,
};

/// Parameters for [`MeshDepthMaterial`].
///
/// Field names and defaults mirror `MeshDepthMaterial.js` (plus the inherited
/// [`Material`] state required by the [`Material`] trait). Derive-free manual
/// [`Default`] so every field matches the JavaScript constructor defaults.
#[derive(Clone, Debug)]
pub struct MeshDepthMaterialParameters {
    /// Type for depth packing (`BasicDepthPacking`, `RGBADepthPacking`,
    /// `RGBDepthPacking` or `RGDepthPacking`).
    ///
    /// Defaults to [`BasicDepthPacking`], matching the upstream r188
    /// constructor (`this.depthPacking = BasicDepthPacking`).
    pub depth_packing: u32,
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
    /// Whether to render as a wireframe.
    pub wireframe: bool,
    /// Wireframe line width. Default `1`.
    pub wireframe_line_width: f32,
    /// Whether vertex colors are used.
    pub vertex_colors: bool,
    /// Whether flat shading is used.
    pub flat_shading: bool,
    /// Whether the material is affected by fog. (`MeshDepthMaterial` has no
    /// `fog` property upstream; the trait requires one, default `false`.)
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

impl Default for MeshDepthMaterialParameters {
    /// Returns the JavaScript constructor defaults for `MeshDepthMaterial`.
    fn default() -> Self {
        Self {
            depth_packing: BasicDepthPacking,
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

/// A material for drawing geometry by depth.
///
/// 1:1 port of `THREE.MeshDepthMaterial`. The struct is `#[repr(C)]` with a
/// [`parameters`](MeshDepthMaterialParameters) field plus `uuid`, `name` and
/// `version`, matching the frozen materials contract.
#[repr(C)]
#[derive(Clone, Debug)]
pub struct MeshDepthMaterial {
    /// Material-specific and base-`Material` parameters.
    pub parameters: MeshDepthMaterialParameters,
    /// Unique identifier (mirrors `Material.uuid`).
    pub uuid: Uuid,
    /// Optional name (mirrors `Material.name`).
    pub name: String,
    /// Bumped by [`Material::needs_update`] (mirrors `Material.version`).
    pub version: u32,
}

impl MeshDepthMaterial {
    /// The JavaScript `type` string, `"MeshDepthMaterial"`.
    pub const TYPE: &'static str = "MeshDepthMaterial";

    /// Constructs a `MeshDepthMaterial` from `parameters`.
    ///
    /// A fresh UUID is generated and `version` starts at `0`, matching
    /// `new THREE.MeshDepthMaterial(parameters)`.
    #[must_use]
    pub fn new(parameters: MeshDepthMaterialParameters) -> Self {
        Self {
            parameters,
            uuid: Uuid::generate(),
            name: String::new(),
            version: 0,
        }
    }

    /// Returns the `type` string (`"MeshDepthMaterial"`).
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
    /// `MeshDepthMaterial.copy`.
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
    pub fn parameters(&self) -> &MeshDepthMaterialParameters {
        &self.parameters
    }

    /// Returns an exclusive reference to the parameter struct.
    #[must_use]
    pub fn parameters_mut(&mut self) -> &mut MeshDepthMaterialParameters {
        &mut self.parameters
    }
}

impl Default for MeshDepthMaterial {
    /// Constructs a default `MeshDepthMaterial` (all JS constructor defaults).
    fn default() -> Self {
        Self::new(MeshDepthMaterialParameters::default())
    }
}

impl Material for MeshDepthMaterial {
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
    use three_core::{BasicDepthPacking, RGBADepthPacking, RGBDepthPacking, RGDepthPacking};

    fn handle(index: u32) -> TextureHandle {
        TextureHandle::from_handle(three_core::Handle::new(index, 0))
    }

    /// Acceptance: `depth_packing_basic` — upstream r188 defaults to
    /// `BasicDepthPacking` (3200); the four packing constants keep their
    /// upstream values.
    #[test]
    fn depth_packing_basic() {
        let m = MeshDepthMaterial::default();
        assert_eq!(m.parameters.depth_packing, BasicDepthPacking);
        // Upstream constant values (src/constants.js).
        assert_eq!(BasicDepthPacking, 3200);
        assert_eq!(RGBADepthPacking, 3201);
        assert_eq!(RGBDepthPacking, 3202);
        assert_eq!(RGDepthPacking, 3203);
    }

    #[test]
    fn depth_packing_is_settable() {
        let mut m = MeshDepthMaterial::default();
        m.parameters.depth_packing = BasicDepthPacking;
        assert_eq!(m.parameters.depth_packing, BasicDepthPacking);
        m.parameters.depth_packing = RGBDepthPacking;
        assert_eq!(m.parameters.depth_packing, RGBDepthPacking);
        m.parameters.depth_packing = RGDepthPacking;
        assert_eq!(m.parameters.depth_packing, RGDepthPacking);
        m.parameters.depth_packing = RGBADepthPacking;
        assert_eq!(m.parameters.depth_packing, RGBADepthPacking);
    }

    #[test]
    fn depth_depth_test_and_write_default_true() {
        let m = MeshDepthMaterial::default();
        assert!(m.depth_test());
        assert!(m.depth_write());

        let mut m = MeshDepthMaterial::new(MeshDepthMaterialParameters {
            depth_test: false,
            depth_write: false,
            ..Default::default()
        });
        assert!(!m.depth_test());
        assert!(!m.depth_write());
        // Toggle back through construction.
        m = MeshDepthMaterial::new(MeshDepthMaterialParameters {
            depth_test: true,
            depth_write: true,
            ..Default::default()
        });
        assert!(m.depth_test());
        assert!(m.depth_write());
    }

    #[test]
    fn depth_alpha_test_default_and_setter() {
        let mut m = MeshDepthMaterial::default();
        assert_eq!(m.alpha_test(), 0.0);
        assert_eq!(m.version(), 0);

        // Crossing zero bumps the version (USE_ALPHATEST define toggles).
        m.set_alpha_test(0.5);
        assert_eq!(m.alpha_test(), 0.5);
        assert_eq!(m.version(), 1);

        // Staying above zero does not bump.
        m.set_alpha_test(0.25);
        assert_eq!(m.alpha_test(), 0.25);
        assert_eq!(m.version(), 1);

        // Crossing back to zero bumps again.
        m.set_alpha_test(0.0);
        assert_eq!(m.alpha_test(), 0.0);
        assert_eq!(m.version(), 2);
    }

    #[test]
    fn depth_maps_default_none_and_settable() {
        let mut m = MeshDepthMaterial::default();
        assert!(m.parameters.map.is_none());
        assert!(m.parameters.alpha_map.is_none());
        assert!(m.parameters.displacement_map.is_none());

        let tex = handle(7);
        m.parameters.map = Some(tex);
        m.parameters.alpha_map = Some(tex);
        m.parameters.displacement_map = Some(tex);
        assert_eq!(m.parameters.map, Some(tex));
        assert_eq!(m.parameters.alpha_map, Some(tex));
        assert_eq!(m.parameters.displacement_map, Some(tex));
    }

    #[test]
    fn depth_displacement_defaults() {
        let m = MeshDepthMaterial::default();
        assert_eq!(m.parameters.displacement_scale, 1.0);
        assert_eq!(m.parameters.displacement_bias, 0.0);

        let m = MeshDepthMaterial::new(MeshDepthMaterialParameters {
            displacement_scale: 2.5,
            displacement_bias: -0.5,
            ..Default::default()
        });
        assert_eq!(m.parameters.displacement_scale, 2.5);
        assert_eq!(m.parameters.displacement_bias, -0.5);
    }

    #[test]
    fn depth_base_material_defaults() {
        let m = MeshDepthMaterial::default();
        assert!(!m.transparent());
        assert_eq!(m.opacity(), 1.0);
        assert_eq!(m.side(), Side::Front);
        assert_eq!(m.blending(), Blending::Normal);
        assert_eq!(m.blend_src(), BlendingFactor::SrcAlpha);
        assert_eq!(m.blend_dst(), BlendingFactor::OneMinusSrcAlpha);
        assert_eq!(m.blend_equation(), BlendingEquation::Add);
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
        assert_eq!(m.polygon_offset_factor(), 0.0);
        assert_eq!(m.polygon_offset_units(), 0.0);
        assert!(!m.clip_shadows());
        assert_eq!(m.shadow_side(), None);
        assert!(!m.dithering());
        assert_eq!(m.version(), 0);
        assert_eq!(m.name(), "");
        assert!(!m.uuid().is_nil());
        assert_eq!(m.type_name(), "MeshDepthMaterial");
    }

    #[test]
    fn depth_uuid_is_unique() {
        let a = MeshDepthMaterial::default();
        let b = MeshDepthMaterial::default();
        assert_ne!(a.uuid(), b.uuid());
        assert_eq!(a.uuid().to_string().len(), 36); // canonical 8-4-4-4-12 UUID string
    }

    #[test]
    fn depth_trait_setters() {
        let mut m = MeshDepthMaterial::default();
        m.set_transparent(true);
        assert!(m.transparent());
        m.set_opacity(0.5);
        assert_eq!(m.opacity(), 0.5);
        m.set_side(Side::Double);
        assert_eq!(m.side(), Side::Double);
        m.set_name("depth");
        assert_eq!(m.name(), "depth");
        m.needs_update();
        assert_eq!(m.version(), 1);
    }

    #[test]
    fn depth_clone_box_and_clone() {
        let m = MeshDepthMaterial::default();
        let boxed: Box<dyn Material> = m.clone_box();
        assert_eq!(boxed.uuid(), m.uuid());
        assert_eq!(boxed.depth_test(), m.depth_test());

        let c = m.clone();
        assert_eq!(c.uuid(), m.uuid());
        assert_eq!(c.parameters.depth_packing, m.parameters.depth_packing);
    }

    #[test]
    fn depth_copy_mirrors_js() {
        let mut src = MeshDepthMaterial::default();
        src.set_name("src");
        src.parameters.depth_packing = BasicDepthPacking;
        src.parameters.opacity = 0.3;
        src.needs_update();

        let mut dst = MeshDepthMaterial::default();
        let original_uuid = dst.uuid;
        let _ = dst.copy(&src);

        assert_eq!(dst.name(), "src");
        assert_eq!(dst.parameters.depth_packing, BasicDepthPacking);
        assert_eq!(dst.parameters.opacity, 0.3);
        // uuid is never copied.
        assert_eq!(dst.uuid, original_uuid);
        // version is never copied.
        assert_eq!(dst.version, 0);
    }

    #[test]
    fn depth_as_any_downcast() {
        let m = MeshDepthMaterial::default();
        let any = m.as_any();
        assert!(any.is::<MeshDepthMaterial>());
        let _downcast: &MeshDepthMaterial = any.downcast_ref::<MeshDepthMaterial>().unwrap();
    }

    #[test]
    fn depth_user_data_default_is_empty_object() {
        let m = MeshDepthMaterial::default();
        assert!(m.user_data().is_object());
    }

    #[test]
    fn depth_parameters_debug_and_clone() {
        let p = MeshDepthMaterialParameters::default();
        let dbg = format!("{p:?}");
        assert!(dbg.contains("depth_packing"));
        let c = p.clone();
        assert_eq!(c.depth_packing, p.depth_packing);
    }

    /// Acceptance: `depth_packing` — the default is `BasicDepthPacking` and
    /// all four upstream packing modes are settable.
    #[test]
    fn depth_packing() {
        let m = MeshDepthMaterial::default();
        assert_eq!(m.parameters.depth_packing, BasicDepthPacking);
        for packing in [
            BasicDepthPacking,
            RGBADepthPacking,
            RGBDepthPacking,
            RGDepthPacking,
        ] {
            let m = MeshDepthMaterial::new(MeshDepthMaterialParameters {
                depth_packing: packing,
                ..Default::default()
            });
            assert_eq!(m.parameters.depth_packing, packing);
        }
    }

    /// Acceptance: `depth_depth_test` — depth test and depth write default to
    /// `true` and can be disabled.
    #[test]
    fn depth_depth_test() {
        let m = MeshDepthMaterial::default();
        assert!(m.depth_test());
        assert!(m.depth_write());
        let m = MeshDepthMaterial::new(MeshDepthMaterialParameters {
            depth_test: false,
            depth_write: false,
            ..Default::default()
        });
        assert!(!m.depth_test());
        assert!(!m.depth_write());
    }

    /// Acceptance: `depth_alpha_test` — alpha test defaults to `0`; the setter
    /// bumps `version` only when crossing the zero boundary.
    #[test]
    fn depth_alpha_test() {
        let mut m = MeshDepthMaterial::default();
        assert_eq!(m.alpha_test(), 0.0);
        m.set_alpha_test(0.5);
        assert_eq!(m.alpha_test(), 0.5);
        assert_eq!(m.version(), 1);
        m.set_alpha_test(0.0);
        assert_eq!(m.version(), 2);
    }
}
