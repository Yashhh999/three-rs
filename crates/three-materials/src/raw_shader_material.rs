//! `RawShaderMaterial` — 1:1 Rust port of Three.js r188
//! [`RawShaderMaterial.js`](https://github.com/mrdoob/three.js/blob/dev/src/materials/RawShaderMaterial.js).
//!
//! This class works just like [`ShaderMaterial`](crate::ShaderMaterial), except
//! that definitions of built-in uniforms and attributes are **not**
//! automatically prepended to the shader code.
//!
//! ```js
//! const material = new THREE.RawShaderMaterial( {
//!   uniforms: { time: { value: 1.0 } },
//!   vertexShader: vertexShaderSource,
//!   fragmentShader: fragmentShaderSource
//! } );
//! ```
//!
//! # Rust notes
//!
//! Upstream `RawShaderMaterial` extends `ShaderMaterial` and adds no new
//! fields — the only difference is the renderer-side suppression of the
//! built-in uniform/attribute prefix. Rust has no inheritance, so:
//!
//! * [`RawShaderMaterialParameters`] is a type alias for
//!   [`ShaderMaterialParameters`] (the raw material carries the exact same
//!   parameter set, and struct literals / `Default` work transparently).
//! * [`RawShaderMaterial`] is a distinct `#[repr(C)]` struct so the renderer
//!   can downcast `dyn Material` to it and check
//!   [`RawShaderMaterial::prepend_builtins`] (which returns `false`, vs `true`
//!   for [`ShaderMaterial`](crate::ShaderMaterial)).
//!
//! # Numerical parity
//!
//! Every default is inherited from [`ShaderMaterialParameters::default`]:
//! `linewidth = 1`, `wireframe = false`, `wireframeLinewidth = 1`, `fog = false`,
//! `lights = false`, `clipping = false`, `forceSinglePass = true`,
//! `glslVersion = null`, and the WGSL default shaders.

#![allow(clippy::missing_const_for_fn)] // JS-style accessor API mirrors the reference.

use std::any::Any;

use serde_json::Value;
use three_math::generate_uuid;

use crate::material::{
    Blending, BlendingEquation, BlendingFactor, Material, Precision, Side,
};
use crate::shader_material::ShaderMaterialParameters;

/// Parameters for [`RawShaderMaterial`].
///
/// Upstream `RawShaderMaterial` extends `ShaderMaterial` and adds no new
/// fields, so this is a transparent type alias for
/// [`ShaderMaterialParameters`]: struct literals, `Default`, `Clone` and field
/// access all work exactly as they do for [`ShaderMaterial`](crate::ShaderMaterial).
///
/// ```
/// use three_materials::{RawShaderMaterialParameters, Uniform};
///
/// let params = RawShaderMaterialParameters {
///     uniforms: vec![Uniform::float("time", 1.0)],
///     ..Default::default()
/// };
/// assert_eq!(params.uniforms.len(), 1);
/// ```
pub type RawShaderMaterialParameters = ShaderMaterialParameters;

/// A material rendered with custom shaders, without automatic built-in
/// uniform/attribute prefixing.
///
/// See the [module documentation](self) for the upstream example.
///
/// ```
/// use three_materials::{RawShaderMaterial, RawShaderMaterialParameters};
///
/// let material = RawShaderMaterial::new(RawShaderMaterialParameters::default());
/// assert!(!material.prepend_builtins());
/// ```
#[repr(C)]
#[derive(Clone, Debug, PartialEq)]
pub struct RawShaderMaterial {
    /// The UUID of the material (upstream `uuid`, generated on construction).
    pub uuid: String,
    /// The name of the material (upstream `name`, default `""`).
    pub name: String,
    /// Counts how many times `needsUpdate` was set to `true` (upstream
    /// `version`, default `0`).
    pub version: u32,
    /// The material parameters (upstream instance properties).
    pub parameters: RawShaderMaterialParameters,
}

impl RawShaderMaterial {
    /// Constructs a new [`RawShaderMaterial`] with a fresh UUID.
    ///
    /// # Examples
    ///
    /// ```
    /// use three_materials::{RawShaderMaterial, RawShaderMaterialParameters};
    /// let material = RawShaderMaterial::new(RawShaderMaterialParameters::default());
    /// assert_eq!(material.version, 0);
    /// ```
    #[must_use]
    pub fn new(parameters: RawShaderMaterialParameters) -> Self {
        Self {
            uuid: generate_uuid(),
            name: String::new(),
            version: 0,
            parameters,
        }
    }

    /// Type-testing flag, upstream `isRawShaderMaterial = true`.
    #[must_use]
    pub const fn is_raw_shader_material(&self) -> bool {
        true
    }

    /// Returns `false`: [`RawShaderMaterial`] does **not** prepend built-in
    /// uniform and attribute declarations to the shader source. The user must
    /// declare every uniform, attribute and precision qualifier themselves.
    ///
    /// [`ShaderMaterial`](crate::ShaderMaterial) returns `true`.
    #[must_use]
    pub const fn prepend_builtins(&self) -> bool {
        false
    }

    /// Returns the vertex shader WGSL source (upstream `vertexShader`).
    #[must_use]
    pub fn vertex_shader(&self) -> &str {
        &self.parameters.vertex_shader
    }

    /// Returns the fragment shader WGSL source (upstream `fragmentShader`).
    #[must_use]
    pub fn fragment_shader(&self) -> &str {
        &self.parameters.fragment_shader
    }

    /// Copies every property from `source` except `uuid` and `version`,
    /// mirroring upstream `RawShaderMaterial.copy( source )` (inherited from
    /// `ShaderMaterial.copy`).
    pub fn copy_from(&mut self, source: &Self) {
        self.name = source.name.clone();
        self.parameters = source.parameters.clone();
    }

    /// Sets [`RawShaderMaterialParameters::alpha_test`], bumping
    /// [`Self::version`] when the value crosses zero, exactly like upstream's
    /// `alphaTest` setter.
    pub fn set_alpha_test(&mut self, value: f32) {
        if (self.parameters.alpha_test > 0.0) != (value > 0.0) {
            self.version += 1;
        }
        self.parameters.alpha_test = value;
    }
}

impl Default for RawShaderMaterial {
    /// Constructs a default [`RawShaderMaterial`] (upstream `new RawShaderMaterial()`).
    fn default() -> Self {
        Self::new(RawShaderMaterialParameters::default())
    }
}

impl From<ShaderMaterialParameters> for RawShaderMaterial {
    /// Wraps raw shader parameters into a [`RawShaderMaterial`] with a fresh
    /// UUID.
    fn from(parameters: ShaderMaterialParameters) -> Self {
        Self::new(parameters)
    }
}

impl From<crate::ShaderMaterial> for RawShaderMaterial {
    /// Converts a [`ShaderMaterial`](crate::ShaderMaterial) into a
    /// [`RawShaderMaterial`], preserving the parameters but giving the raw
    /// material its own identity (upstream `new RawShaderMaterial().copy(source)`).
    fn from(material: crate::ShaderMaterial) -> Self {
        Self {
            uuid: generate_uuid(),
            name: material.name,
            version: 0,
            parameters: material.parameters,
        }
    }
}

impl Material for RawShaderMaterial {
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
        self.parameters.wireframe
    }

    fn wireframe_line_width(&self) -> f32 {
        self.parameters.wireframe_linewidth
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
    use crate::shader_material::{ShaderMaterial, Uniform};
    use three_math::Vector3;

    #[test]
    fn raw_shader_default_values_match_upstream() {
        let material = RawShaderMaterial::default();
        let p = &material.parameters;

        // Inherited ShaderMaterial defaults.
        assert!(p.defines.is_empty());
        assert!(p.uniforms.is_empty());
        assert_eq!(p.vertex_shader, crate::shader_material::DEFAULT_VERTEX_SHADER);
        assert_eq!(
            p.fragment_shader,
            crate::shader_material::DEFAULT_FRAGMENT_SHADER
        );
        assert_eq!(p.linewidth, 1.0);
        assert!(!p.wireframe);
        assert_eq!(p.wireframe_linewidth, 1.0);
        assert!(!p.fog);
        assert!(!p.lights);
        assert!(!p.clipping);
        assert!(p.force_single_pass);
        assert_eq!(p.glsl_version, None);

        // Base Material defaults.
        assert_eq!(material.uuid().len(), 36);
        assert!(material.name().is_empty());
        assert_eq!(material.version(), 0);
        assert_eq!(material.opacity(), 1.0);
        assert!(!material.transparent());
        assert_eq!(material.side(), Side::Front);
    }

    #[test]
    fn raw_shader_no_prefix() {
        // The defining difference vs ShaderMaterial: no built-in prefix.
        let raw = RawShaderMaterial::default();
        assert!(!raw.prepend_builtins());
        assert!(raw.is_raw_shader_material());

        let shader = ShaderMaterial::default();
        assert!(shader.prepend_builtins());

        // Downcast discrimination via `as_any`.
        let boxed: Box<dyn Material> = Box::new(raw);
        assert!(boxed.as_any().is::<RawShaderMaterial>());
        assert!(!boxed.as_any().is::<ShaderMaterial>());
    }

    #[test]
    fn raw_shader_parameters_alias_is_transparent() {
        // The alias accepts struct literals and Default exactly like
        // ShaderMaterialParameters.
        let params = RawShaderMaterialParameters {
            vertex_shader: "@vertex fn main() {}".to_owned(),
            uniforms: vec![Uniform::float("time", 1.0)],
            ..Default::default()
        };
        let material = RawShaderMaterial::new(params);
        assert_eq!(material.vertex_shader(), "@vertex fn main() {}");
        assert_eq!(material.parameters.uniforms.len(), 1);

        // From<ShaderMaterialParameters> wraps with a fresh UUID.
        let from_params = RawShaderMaterial::from(RawShaderMaterialParameters::default());
        assert_eq!(from_params.version, 0);

        // From<ShaderMaterial> preserves name/parameters but resets version.
        let mut shader = ShaderMaterial::default();
        shader.set_name("shader");
        shader.parameters.uniforms = vec![Uniform::float("time", 2.0)];
        shader.needs_update();
        let raw = RawShaderMaterial::from(shader);
        assert_eq!(raw.name(), "shader");
        assert_eq!(raw.parameters.uniforms.len(), 1);
        assert_eq!(raw.version, 0);
    }

    #[test]
    fn raw_shader_copy_from_and_clone() {
        let mut source = RawShaderMaterial::new(RawShaderMaterialParameters {
            vertex_shader: "@vertex fn main() {}".to_owned(),
            fragment_shader: "@fragment fn main() {}".to_owned(),
            uniforms: vec![Uniform::vec3("offset", Vector3::new(1.0, 2.0, 3.0))],
            fog: true,
            ..Default::default()
        });
        source.set_name("raw");
        source.needs_update();

        let mut target = RawShaderMaterial::default();
        let target_uuid = target.uuid.clone();
        target.copy_from(&source);

        assert_eq!(target.uuid, target_uuid);
        assert_eq!(target.version(), 0);
        assert_eq!(target.name(), "raw");
        assert_eq!(target.vertex_shader(), "@vertex fn main() {}");
        assert!(target.fog());
        assert_eq!(target.parameters.uniforms.len(), 1);

        let cloned = source.clone();
        assert_eq!(cloned.uuid, source.uuid);
        assert_eq!(cloned.parameters, source.parameters);
        let boxed = source.clone_box();
        assert!(boxed.as_any().is::<RawShaderMaterial>());
    }

    #[test]
    fn raw_shader_trait_setters() {
        let mut material = RawShaderMaterial::default();
        material.set_transparent(true);
        material.set_opacity(0.4);
        material.set_side(Side::Back);
        material.set_name("raw-shader");

        assert!(material.transparent());
        assert_eq!(material.opacity(), 0.4);
        assert_eq!(material.side(), Side::Back);
        assert_eq!(material.name(), "raw-shader");

        // Wireframe is inherited from ShaderMaterialParameters.
        assert!(!material.wireframe());
        material.parameters.wireframe = true;
        assert!(material.wireframe());
        assert!(!material.flat_shading());
    }

    #[test]
    fn raw_shader_alpha_test_version_bump() {
        let mut material = RawShaderMaterial::default();
        material.set_alpha_test(0.5);
        assert_eq!(material.version(), 1);
        material.set_alpha_test(0.25);
        assert_eq!(material.version(), 1);
        material.set_alpha_test(0.0);
        assert_eq!(material.version(), 2);
    }
}
