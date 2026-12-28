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
//!   parameter set, including the `fog = false` / `forceSinglePass = true`
//!   defaults, and struct literals / `Default` work transparently).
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

#![allow(clippy::unreadable_literal, clippy::excessive_precision)]
#![allow(clippy::float_cmp, clippy::missing_const_for_fn)]

use std::any::Any;

use serde_json::Value;
use three_math::Plane;

use crate::material::{
    Blending, BlendingEquation, BlendingFactor, Material, Precision, Side, Uuid, copy_accessors,
    impl_material, ref_accessors,
};
use crate::shader_material::{
    ShaderMaterialExtensions, ShaderMaterialParameters, Uniform, UniformsGroup,
};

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
#[derive(Clone, Debug)]
#[repr(C)]
pub struct RawShaderMaterial {
    /// Unique identifier (upstream `Material#uuid`).
    pub uuid: Uuid,
    /// Optional name (upstream `Material#name`).
    pub name: String,
    /// Version counter, bumped by [`Material::needs_update`] (upstream `Material#version`).
    pub version: u32,
    /// All material state (upstream constructor fields).
    pub parameters: RawShaderMaterialParameters,
}

impl RawShaderMaterial {
    /// Creates a material from `parameters` with a fresh UUID, empty name and
    /// version `0`.
    #[must_use]
    pub fn new(parameters: RawShaderMaterialParameters) -> Self {
        Self {
            uuid: Uuid::generate(),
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

    /// Copies every property from `source` except `uuid` and `version`,
    /// mirroring upstream `RawShaderMaterial.copy( source )` (inherited from
    /// `ShaderMaterial.copy`).
    pub fn copy_from(&mut self, source: &Self) {
        self.name.clone_from(&source.name);
        self.parameters = source.parameters.clone();
    }

    /// Returns a shared reference to the parameter struct.
    #[must_use]
    pub fn parameters(&self) -> &RawShaderMaterialParameters {
        &self.parameters
    }

    /// Returns an exclusive reference to the parameter struct.
    #[must_use]
    pub fn parameters_mut(&mut self) -> &mut RawShaderMaterialParameters {
        &mut self.parameters
    }

    /// Returns a mutable slice of the uniforms (upstream `uniforms`).
    pub fn uniforms_mut(&mut self) -> &mut [Uniform] {
        &mut self.parameters.uniforms
    }

    copy_accessors!(
        linewidth => set_linewidth: f32,
        lights => set_lights: bool,
        clipping => set_clipping: bool,
        uniforms_need_update => set_uniforms_need_update: bool,
        glsl_version => set_glsl_version: Option<crate::shader_material::GLSLVersion>,
        fog => set_fog: bool,
        wireframe => set_wireframe: bool,
        wireframe_line_width => set_wireframe_line_width: f32,
        force_single_pass => set_force_single_pass: bool,
    );

    ref_accessors!(
        vertex_shader => set_vertex_shader: String,
        fragment_shader => set_fragment_shader: String,
        defines => set_defines: Vec<(String, String)>,
        uniforms => set_uniforms: Vec<Uniform>,
        uniforms_groups => set_uniforms_groups: Vec<UniformsGroup>,
        default_attribute_values => set_default_attribute_values: Vec<(String, Vec<f32>)>,
        index0_attribute_name => set_index0_attribute_name: Option<String>,
        extensions => set_extensions: ShaderMaterialExtensions,
        wireframe_line_cap => set_wireframe_line_cap: String,
        wireframe_line_join => set_wireframe_line_join: String,
        user_data => set_user_data: Value,
        clipping_planes => set_clipping_planes: Option<Vec<Plane>>,
    );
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
            uuid: Uuid::generate(),
            name: material.name,
            version: 0,
            parameters: material.parameters,
        }
    }
}

impl_material!(RawShaderMaterial);

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)] // Exact-value parity assertions against upstream defaults.

    use super::*;
    use crate::material::{DepthFunc, Material, StencilFunc, StencilOp};
    use crate::shader_material::ShaderMaterial;
    use three_math::Vector3;

    #[test]
    fn raw_shader_default_values_match_upstream() {
        let material = RawShaderMaterial::default();
        let p = &material.parameters;

        // Inherited ShaderMaterial defaults.
        assert!(p.defines.is_empty());
        assert!(p.uniforms.is_empty());
        assert_eq!(
            p.vertex_shader,
            crate::shader_material::DEFAULT_VERTEX_SHADER
        );
        assert_eq!(
            p.fragment_shader,
            crate::shader_material::DEFAULT_FRAGMENT_SHADER
        );
        assert_eq!(material.linewidth(), 1.0);
        assert!(!material.wireframe());
        assert_eq!(material.wireframe_line_width(), 1.0);
        assert!(!material.fog());
        assert!(!material.lights());
        assert!(!material.clipping());
        assert!(material.force_single_pass());
        assert_eq!(material.glsl_version(), None);

        // Base Material defaults.
        assert!(!material.uuid.is_nil());
        assert_eq!(material.uuid.to_string().len(), 36);
        assert!(material.name.is_empty());
        assert_eq!(material.version, 0);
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
        assert_eq!(material.uniforms().len(), 1);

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
        let target_uuid = target.uuid;
        target.copy_from(&source);

        assert_eq!(target.uuid, target_uuid);
        assert_eq!(target.version, 0);
        assert_eq!(target.name(), "raw");
        assert_eq!(target.vertex_shader(), "@vertex fn main() {}");
        assert!(target.fog());
        assert_eq!(target.uniforms().len(), 1);

        let cloned = source.clone();
        assert_eq!(cloned.uuid, source.uuid);
        assert_eq!(cloned.uniforms().len(), source.uniforms().len());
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

        // Wireframe is inherited from the base Material state.
        assert!(!material.wireframe());
        material.set_wireframe(true);
        assert!(material.wireframe());
        assert!(!material.flat_shading());
    }

    #[test]
    fn raw_shader_alpha_test_version_bump() {
        let mut material = RawShaderMaterial::default();
        material.set_alpha_test(0.5);
        assert_eq!(material.version, 1);
        material.set_alpha_test(0.25);
        assert_eq!(material.version, 1);
        material.set_alpha_test(0.0);
        assert_eq!(material.version, 2);
    }

    #[test]
    fn raw_shader_mutable_base_state() {
        let mut material = RawShaderMaterial::default();
        material.parameters.depth_func = DepthFunc::Less;
        material.parameters.stencil_func = StencilFunc::Always;
        material.parameters.stencil_fail = StencilOp::Keep;
        material.parameters.clipping_planes = None;
        assert_eq!(material.parameters.depth_func, DepthFunc::Less);
        assert_eq!(material.parameters.stencil_func, StencilFunc::Always);
        assert_eq!(material.parameters.stencil_fail, StencilOp::Keep);
        assert!(material.parameters.clipping_planes.is_none());
    }
}
