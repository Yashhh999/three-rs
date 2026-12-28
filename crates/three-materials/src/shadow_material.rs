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
//! # Contract note — default opacity
//!
//! The frozen contract ([`CONTRACTS.md`](../../../../.three-rs/CONTRACTS.md)
//! §6.2) and the task specification both pin `ShadowMaterialParameters` to
//! `color = 0x000000`, **`opacity = 0.2`**. Upstream r188 `ShadowMaterial.js`
//! does *not* override `opacity`, so a bare `new THREE.ShadowMaterial()` has
//! `opacity = 1` (the base `Material` default) and the canonical example sets
//! `material.opacity = 0.2` manually. `three-rs` follows the frozen contract
//! and defaults `opacity` to `0.2` directly. This is the only intentional
//! divergence from the upstream constructor.

#![allow(clippy::missing_const_for_fn)] // JS-style accessor API mirrors the reference.

use std::any::Any;

use serde_json::Value;
use three_math::{generate_uuid, Color};

use crate::material::{
    Blending, BlendingEquation, BlendingFactor, Material, Precision, Side,
};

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
/// assert_eq!(params.opacity, 0.2);
/// ```
#[repr(C)]
#[derive(Clone, Debug, PartialEq)]
pub struct ShadowMaterialParameters {
    /// Color of the material (upstream `color`, default `0x000000`).
    pub color: Color,
    /// Whether the material is transparent (upstream `transparent`, default
    /// `true` — shadow materials are transparent by default).
    pub transparent: bool,
    /// Opacity: `0.0` is fully transparent, `1.0` fully opaque (upstream
    /// `opacity`).
    ///
    /// **Contract default is `0.2`** (see the [module documentation](self));
    /// upstream r188 leaves this at the base `Material` default of `1` and
    /// sets `0.2` manually in examples.
    pub opacity: f32,
    /// Whether the material is affected by fog (upstream `fog`, default `true`).
    pub fog: bool,
    /// Defines the blending type (upstream `blending`, default `NormalBlending`).
    pub blending: Blending,
    /// Defines which side of faces will be rendered (upstream `side`, default `FrontSide`).
    pub side: Side,
    /// Whether vertex colors should be used (upstream `vertexColors`, default `false`).
    pub vertex_colors: bool,
    /// Enables alpha-hashed transparency (upstream `alphaHash`, default `false`).
    pub alpha_hash: bool,
    /// Blending source factor (upstream `blendSrc`, default `SrcAlphaFactor`).
    pub blend_src: BlendingFactor,
    /// Blending destination factor (upstream `blendDst`, default `OneMinusSrcAlphaFactor`).
    pub blend_dst: BlendingFactor,
    /// Blending equation (upstream `blendEquation`, default `AddEquation`).
    pub blend_equation: BlendingEquation,
    /// Blending source alpha factor (upstream `blendSrcAlpha`, default `null`).
    pub blend_src_alpha: Option<BlendingFactor>,
    /// Blending destination alpha factor (upstream `blendDstAlpha`, default `null`).
    pub blend_dst_alpha: Option<BlendingFactor>,
    /// Blending equation of the alpha channel (upstream `blendEquationAlpha`,
    /// default `null`).
    pub blend_equation_alpha: Option<BlendingEquation>,
    /// Constant blend color, RGB (upstream `blendColor`, default `(0,0,0)`).
    pub blend_color: Color,
    /// Constant blend alpha (upstream `blendAlpha`, default `0`).
    pub blend_alpha: f32,
    /// Whether depth test is enabled (upstream `depthTest`, default `true`).
    pub depth_test: bool,
    /// Whether the material writes to the depth buffer (upstream `depthWrite`,
    /// default `true`).
    pub depth_write: bool,
    /// Whether to clip shadows according to clipping planes (upstream `clipShadows`,
    /// default `false`).
    pub clip_shadows: bool,
    /// Whether only the intersection of clipping planes is clipped (upstream
    /// `clipIntersection`, default `false`).
    pub clip_intersection: bool,
    /// Which side of faces casts shadows; `None` means "opposite of
    /// [`Self::side`]" (upstream `shadowSide`, default `null`).
    pub shadow_side: Option<Side>,
    /// Whether to render the material's color (upstream `colorWrite`, default `true`).
    pub color_write: bool,
    /// Override the renderer's default precision (upstream `precision`,
    /// default `null`).
    pub precision: Option<Precision>,
    /// Whether polygon offset is enabled (upstream `polygonOffset`, default `false`).
    pub polygon_offset: bool,
    /// Scale factor for the variable depth offset (upstream `polygonOffsetFactor`,
    /// default `0`).
    pub polygon_offset_factor: f32,
    /// Multiplier for the implementation-specific constant depth offset
    /// (upstream `polygonOffsetUnits`, default `0`).
    pub polygon_offset_units: f32,
    /// Whether to apply dithering to remove banding (upstream `dithering`,
    /// default `false`).
    pub dithering: bool,
    /// Whether alpha-to-coverage is enabled (MSAA only) (upstream
    /// `alphaToCoverage`, default `false`).
    pub alpha_to_coverage: bool,
    /// Whether to premultiply the alpha value (upstream `premultipliedAlpha`,
    /// default `false`).
    pub premultiplied_alpha: bool,
    /// Whether double-sided transparent objects render in a single pass
    /// (upstream `forceSinglePass`, default `false`).
    pub force_single_pass: bool,
    /// Whether the material can be overridden by `Scene::override_material`
    /// (upstream `allowOverride`, default `true`).
    pub allow_override: bool,
    /// Whether objects using this material are visible (upstream `visible`,
    /// default `true`).
    pub visible: bool,
    /// Whether the material is tone mapped (upstream `toneMapped`, default `true`).
    pub tone_mapped: bool,
    /// Alpha-test threshold: fragments with opacity below this are discarded
    /// (upstream `alphaTest`, default `0`).
    pub alpha_test: f32,
    /// User-defined data (upstream `userData`, default `{}`).
    pub user_data: Value,
}

impl Default for ShadowMaterialParameters {
    /// Upstream defaults: `color = 0x000000`, `transparent = true`,
    /// `fog = true`, plus the base `Material` defaults — except `opacity`,
    /// which the frozen contract pins to `0.2` (upstream leaves it at `1` and
    /// sets `0.2` manually in examples).
    fn default() -> Self {
        Self {
            color: Color::new_hex(0x000000),
            transparent: true,
            opacity: 0.2,
            fog: true,
            blending: Blending::Normal,
            side: Side::Front,
            vertex_colors: false,
            alpha_hash: false,
            blend_src: BlendingFactor::SrcAlpha,
            blend_dst: BlendingFactor::OneMinusSrcAlpha,
            blend_equation: BlendingEquation::Add,
            blend_src_alpha: None,
            blend_dst_alpha: None,
            blend_equation_alpha: None,
            blend_color: Color::BLACK,
            blend_alpha: 0.0,
            depth_test: true,
            depth_write: true,
            clip_shadows: false,
            clip_intersection: false,
            shadow_side: None,
            color_write: true,
            precision: None,
            polygon_offset: false,
            polygon_offset_factor: 0.0,
            polygon_offset_units: 0.0,
            dithering: false,
            alpha_to_coverage: false,
            premultiplied_alpha: false,
            force_single_pass: false,
            allow_override: true,
            visible: true,
            tone_mapped: true,
            alpha_test: 0.0,
            user_data: Value::Object(serde_json::Map::new()),
        }
    }
}

/// A material that can receive shadows, but otherwise is completely transparent.
///
/// See the [module documentation](self) for the upstream example.
///
/// ```
/// use three_materials::{ShadowMaterial, ShadowMaterialParameters};
/// use three_math::Color;
///
/// let material = ShadowMaterial::new(ShadowMaterialParameters::default());
/// assert_eq!(material.parameters.color, Color::BLACK);
/// assert_eq!(material.opacity(), 0.2);
/// assert!(material.transparent());
/// ```
#[repr(C)]
#[derive(Clone, Debug, PartialEq)]
pub struct ShadowMaterial {
    /// The UUID of the material (upstream `uuid`, generated on construction).
    pub uuid: String,
    /// The name of the material (upstream `name`, default `""`).
    pub name: String,
    /// Counts how many times `needsUpdate` was set to `true` (upstream
    /// `version`, default `0`).
    pub version: u32,
    /// The material parameters (upstream instance properties).
    pub parameters: ShadowMaterialParameters,
}

impl ShadowMaterial {
    /// Constructs a new [`ShadowMaterial`] with a fresh UUID.
    ///
    /// # Examples
    ///
    /// ```
    /// use three_materials::{ShadowMaterial, ShadowMaterialParameters};
    /// let material = ShadowMaterial::new(ShadowMaterialParameters::default());
    /// assert_eq!(material.opacity(), 0.2);
    /// ```
    #[must_use]
    pub fn new(parameters: ShadowMaterialParameters) -> Self {
        Self {
            uuid: generate_uuid(),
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

    /// Copies every property from `source` except `uuid` and `version`,
    /// mirroring upstream `ShadowMaterial.copy( source )`.
    ///
    /// The `user_data` JSON value is deep-cloned, matching upstream's
    /// `JSON.parse( JSON.stringify( source.userData ) )`.
    pub fn copy_from(&mut self, source: &Self) {
        self.name = source.name.clone();
        self.parameters = source.parameters.clone();
    }

    /// Sets [`ShadowMaterialParameters::alpha_test`], bumping [`Self::version`]
    /// when the value crosses zero, exactly like upstream's `alphaTest` setter.
    pub fn set_alpha_test(&mut self, value: f32) {
        if (self.parameters.alpha_test > 0.0) != (value > 0.0) {
            self.version += 1;
        }
        self.parameters.alpha_test = value;
    }
}

impl Default for ShadowMaterial {
    /// Constructs a default [`ShadowMaterial`] (upstream `new ShadowMaterial()`).
    fn default() -> Self {
        Self::new(ShadowMaterialParameters::default())
    }
}

impl Material for ShadowMaterial {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn uuid(&self) -> String {
        self.uuid.clone()
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn set_name(&mut self, name: &str) {
        self.name = name.to_owned();
    }

    fn transparent(&self) -> bool {
        self.parameters.transparent
    }

    fn set_transparent(&mut self, transparent: bool) {
        self.parameters.transparent = transparent;
    }

    fn opacity(&self) -> f32 {
        self.parameters.opacity
    }

    fn set_opacity(&mut self, opacity: f32) {
        self.parameters.opacity = opacity;
    }

    fn side(&self) -> Side {
        self.parameters.side
    }

    fn set_side(&mut self, side: Side) {
        self.parameters.side = side;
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
        false
    }

    fn wireframe_line_width(&self) -> f32 {
        1.0
    }

    fn vertex_colors(&self) -> bool {
        self.parameters.vertex_colors
    }

    fn flat_shading(&self) -> bool {
        false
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
        self.version += 1;
    }

    fn clone_box(&self) -> Box<dyn Material> {
        Box::new(self.clone())
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)] // Exact-value parity assertions against upstream defaults.

    use super::*;
    use crate::material::Material;

    #[test]
    fn shadow_color_opacity() {
        let material = ShadowMaterial::default();
        let p = &material.parameters;

        // Contract defaults: color = 0x000000, opacity = 0.2.
        assert_eq!(p.color, Color::BLACK);
        assert_eq!(p.color.get_hex(), 0x000000);
        assert_eq!(p.opacity, 0.2);
        assert!(p.transparent); // overridden: shadow materials are transparent
        assert!(p.fog);

        // Trait getters agree.
        assert_eq!(material.opacity(), 0.2);
        assert!(material.transparent());
        assert!(material.fog());
        assert_eq!(material.color_write(), true);
    }

    #[test]
    fn shadow_default_values_match_upstream_except_opacity() {
        let material = ShadowMaterial::default();

        // Base Material defaults.
        assert_eq!(material.uuid().len(), 36);
        assert!(material.name().is_empty());
        assert_eq!(material.version(), 0);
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

        // Upstream r188 leaves opacity at the base default of 1; the frozen
        // contract pins it to 0.2 (documented divergence).
        assert_eq!(material.opacity(), 0.2);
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
        source.parameters.color = Color::new_hex(0x111111);
        source.parameters.opacity = 0.4;
        source.parameters.fog = false;
        source.needs_update();

        let mut target = ShadowMaterial::default();
        let target_uuid = target.uuid.clone();
        target.copy_from(&source);

        assert_eq!(target.uuid, target_uuid);
        assert_eq!(target.version(), 0);
        assert_eq!(target.name(), "shadow");
        assert_eq!(target.parameters.color.get_hex(), 0x111111);
        assert_eq!(target.opacity(), 0.4);
        assert!(!target.fog());

        let cloned = source.clone();
        assert_eq!(cloned.uuid, source.uuid);
        assert_eq!(cloned.parameters, source.parameters);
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
        assert_eq!(material.version(), 1);
        material.set_alpha_test(0.25);
        assert_eq!(material.version(), 1);
        material.set_alpha_test(0.0);
        assert_eq!(material.version(), 2);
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
        assert_eq!(Color::new_hex(0xffffff).r, 1.0);
    }
}
