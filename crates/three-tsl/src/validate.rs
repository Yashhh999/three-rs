//! naga-backed WGSL validation harness (CONTRACTS.md §9.4).
//!
//! Every WGSL string emitted by `three-tsl` must pass through
//! [`validate_wgsl`] before it is handed to `wgpu`. This module is a thin
//! wrapper around the two naga phases:
//!
//! 1. [`naga::front::wgsl::parse_str`] — WGSL source → [`naga::Module`].
//! 2. [`naga::valid::Validator`] — [`naga::Module`] → [`naga::valid::ModuleInfo`].
//!
//! ```rust
//! use three_tsl::validate::validate_wgsl;
//!
//! let source = r"
//! @vertex
//! fn main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
//!     return vec4<f32>(f32(i), 0.0, 0.0, 1.0);
//! }
//! ";
//!
//! let shader = validate_wgsl(source).expect("shader must validate");
//! assert_eq!(shader.entry_point_count(), 1);
//! assert!(shader.entry_point_names().any(|name| name == "main"));
//! ```
//!
//! ## naga 31 API note
//!
//! CONTRACTS.md §9.4 spells the validator constructor as
//! `Validator::new(ValidatorFlags::all())`. In naga 31 the flag type is named
//! [`naga::valid::ValidationFlags`] and the constructor also takes a
//! [`naga::valid::Capabilities`] argument, so the frozen call is expressed as
//! `Validator::new(ValidationFlags::all(), Capabilities::all())`. The
//! behaviour is identical: every validation flag and every GPU capability is
//! enabled, which is the most permissive (and therefore the most
//! forward-compatible) configuration.

use naga::valid::{Capabilities, ValidationFlags, Validator};

/// Error type returned by the WGSL validation harness.
///
/// Mirrors the two naga phases: [`NagaError::Parse`] wraps a front-end
/// [`naga::front::wgsl::ParseError`] (syntax), while [`NagaError::Validation`]
/// wraps a [`naga::valid::ValidationError`] (semantics) together with its
/// source span.
#[derive(Debug, thiserror::Error)]
pub enum NagaError {
    /// The WGSL source could not be parsed by the naga front end.
    #[error("WGSL parse error: {0}")]
    Parse(#[from] naga::front::wgsl::ParseError),

    /// The parsed module failed naga's semantic validation.
    #[error("WGSL validation error: {0}")]
    Validation(#[from] Box<naga::WithSpan<naga::valid::ValidationError>>),
}

impl NagaError {
    /// Returns `true` when the error originated in the WGSL front end (syntax).
    #[must_use]
    pub fn is_parse(&self) -> bool {
        matches!(self, Self::Parse(_))
    }

    /// Returns `true` when the error originated in the naga validator (semantics).
    #[must_use]
    pub fn is_validation(&self) -> bool {
        matches!(self, Self::Validation(_))
    }

    /// Returns the source spans naga attached to this error, as
    /// `(span, description)` pairs.
    ///
    /// Validation errors carry one or more spans pointing at the offending
    /// construct; parse errors usually carry none. Useful for diagnostics:
    ///
    /// ```rust
    /// use three_tsl::validate::validate_wgsl;
    ///
    /// let err = validate_wgsl("this is not wgsl").expect_err("must fail");
    /// // Parse errors have no span context in naga 31.
    /// let _ = err.span_context();
    /// ```
    #[must_use]
    pub fn span_context(&self) -> Vec<(naga::Span, String)> {
        match self {
            Self::Parse(_) => Vec::new(),
            Self::Validation(validation) => validation
                .spans()
                .map(|(span, description)| (*span, description.clone()))
                .collect(),
        }
    }

    /// Returns the inner validation error, if this is a [`NagaError::Validation`].
    #[must_use]
    pub fn as_validation(&self) -> Option<&naga::valid::ValidationError> {
        match self {
            Self::Validation(validation) => Some(validation.as_inner()),
            Self::Parse(_) => None,
        }
    }
}

/// A WGSL shader that has been successfully parsed and validated by naga.
///
/// Returned by [`validate_wgsl`] and [`ValidatedShader::new`]. Owns the parsed
/// [`naga::Module`] together with the [`naga::valid::ModuleInfo`] metadata
/// (type flags, function info, entry-point info) produced by the validator.
#[derive(Debug)]
pub struct ValidatedShader {
    /// The WGSL source that was validated, kept for diagnostics and re-validation.
    pub source: String,
    /// The parsed naga module.
    pub module: naga::Module,
    /// Validation metadata produced by [`naga::valid::Validator`].
    pub info: naga::valid::ModuleInfo,
}

impl ValidatedShader {
    /// Parses and validates `source`, returning the validated shader.
    ///
    /// This is the convenience constructor equivalent to [`validate_wgsl`].
    ///
    /// # Errors
    ///
    /// Returns [`NagaError::Parse`] when the source is not syntactically valid
    /// WGSL, and [`NagaError::Validation`] when the parsed module fails naga's
    /// semantic validation.
    pub fn new(source: &str) -> Result<Self, NagaError> {
        let module = naga::front::wgsl::parse_str(source)?;
        let info = validate_module(&module)?;
        Ok(Self {
            source: source.to_owned(),
            module,
            info,
        })
    }

    /// Re-validates the stored module, refreshing [`ValidatedShader::info`].
    ///
    /// Useful after mutating [`ValidatedShader::module`] in place.
    ///
    /// # Errors
    ///
    /// Returns [`NagaError::Validation`] when the module no longer validates.
    pub fn revalidate(&mut self) -> Result<(), NagaError> {
        self.info = validate_module(&self.module)?;
        Ok(())
    }

    /// Returns the `(name, stage)` pairs of every entry point in the module.
    pub fn entry_points(&self) -> impl Iterator<Item = (&str, naga::ShaderStage)> + '_ {
        self.module
            .entry_points
            .iter()
            .map(|entry_point| (entry_point.name.as_str(), entry_point.stage))
    }

    /// Returns the names of every entry point in the module.
    pub fn entry_point_names(&self) -> impl Iterator<Item = &str> + '_ {
        self.module
            .entry_points
            .iter()
            .map(|entry_point| entry_point.name.as_str())
    }

    /// Returns `true` when the module contains an entry point named `name`
    /// with shader `stage`.
    #[must_use]
    pub fn has_entry_point(&self, name: &str, stage: naga::ShaderStage) -> bool {
        self.module
            .entry_points
            .iter()
            .any(|entry_point| entry_point.name == name && entry_point.stage == stage)
    }

    /// Returns the number of entry points in the module.
    #[must_use]
    pub fn entry_point_count(&self) -> usize {
        self.module.entry_points.len()
    }

    /// Returns the number of functions in the module, including entry points.
    ///
    /// naga 31 stores entry-point functions in [`naga::Module::entry_points`]
    /// rather than [`naga::Module::functions`], so both arenas are counted.
    #[must_use]
    pub fn function_count(&self) -> usize {
        self.module.functions.len() + self.module.entry_points.len()
    }

    /// Returns the number of global variables in the module.
    ///
    /// Globals include uniforms, textures, samplers, storage buffers and
    /// module-scope `var<private>` declarations.
    #[must_use]
    pub fn global_variable_count(&self) -> usize {
        self.module.global_variables.len()
    }

    /// Returns the number of distinct types in the module's type arena.
    #[must_use]
    pub fn type_count(&self) -> usize {
        self.module.types.len()
    }

    /// Returns the `(group, binding)` pairs of every global resource binding,
    /// sorted ascending and deduplicated.
    ///
    /// This is the machine-readable form of the CONTRACTS.md §9.4 bind-group
    /// layout: group 0 holds the uniform bindings, group 1 the textures and
    /// samplers, and group 2 the storage buffers. Empty when the module has no
    /// resource bindings (for example a pure compute-free literal shader).
    #[must_use]
    pub fn binding_keys(&self) -> Vec<(u32, u32)> {
        let mut keys: Vec<(u32, u32)> = self
            .module
            .global_variables
            .iter()
            .filter_map(|(_, variable)| {
                variable
                    .binding
                    .map(|binding| (binding.group, binding.binding))
            })
            .collect();
        keys.sort_unstable();
        keys.dedup();
        keys
    }

    /// Returns `true` when every `(group, binding)` pair in the module is
    /// unique.
    ///
    /// naga's validator already rejects duplicate bindings, so a successfully
    /// validated module always returns `true`; this accessor exists so tests
    /// can assert the invariant directly against the parsed IR without
    /// re-walking the module.
    #[must_use]
    pub fn has_no_duplicate_bindings(&self) -> bool {
        let mut seen = std::collections::HashSet::new();
        self.module
            .global_variables
            .iter()
            .filter_map(|(_, variable)| {
                variable
                    .binding
                    .map(|binding| (binding.group, binding.binding))
            })
            .all(|key| seen.insert(key))
    }

    /// Returns the stage of the entry point named `name`, if present.
    #[must_use]
    pub fn entry_point_stage(&self, name: &str) -> Option<naga::ShaderStage> {
        self.module
            .entry_points
            .iter()
            .find(|entry_point| entry_point.name == name)
            .map(|entry_point| entry_point.stage)
    }
}

/// Parses and validates a WGSL source string.
///
/// This is the single entry point used by every `three-tsl` code path that
/// emits WGSL (CONTRACTS.md §9.4). It runs the naga front end
/// ([`naga::front::wgsl::parse_str`]) followed by the naga validator
/// ([`naga::valid::Validator`] with all flags and capabilities enabled).
///
/// # Errors
///
/// Returns [`NagaError::Parse`] when `source` is not syntactically valid WGSL,
/// and [`NagaError::Validation`] when the parsed module is semantically
/// invalid.
pub fn validate_wgsl(source: &str) -> Result<ValidatedShader, NagaError> {
    ValidatedShader::new(source)
}

/// Validates an already-parsed [`naga::Module`].
///
/// This is the second half of [`validate_wgsl`]: the caller is responsible for
/// obtaining the module (typically via [`naga::front::wgsl::parse_str`]).
///
/// # Errors
///
/// Returns [`NagaError::Validation`] when the module fails naga's semantic
/// validation (type errors, binding conflicts, invalid control flow, ...).
pub fn validate_wgsl_module(module: &naga::Module) -> Result<(), NagaError> {
    validate_module(module).map(drop)
}

/// Returns `true` when `source` parses and validates as WGSL.
///
/// Convenience wrapper around [`validate_wgsl`] for ad-hoc checks.
#[must_use]
pub fn is_valid_wgsl(source: &str) -> bool {
    validate_wgsl(source).is_ok()
}

/// Validates every WGSL string of a [`crate::wgsl::CompiledShader`].
///
/// A compiled shader carries three independent strings — the standalone
/// vertex module, the standalone fragment module, and the combined module —
/// and CONTRACTS.md §0.4 requires *all three* to validate. This helper runs
/// [`validate_wgsl`] over each of them, returning the first failure.
///
/// # Errors
///
/// Returns the first [`NagaError`] produced by the vertex, fragment or combined
/// module, in that order.
pub fn validate_compiled_shader(shader: &crate::wgsl::CompiledShader) -> Result<(), NagaError> {
    validate_wgsl(&shader.vertex)?;
    validate_wgsl(&shader.fragment)?;
    validate_wgsl(&shader.module)?;
    Ok(())
}

/// Parses nothing; runs the naga validator over `module` and returns its
/// metadata.
///
/// The validator is created with every [`ValidationFlags`] and every
/// [`Capabilities`] flag set, matching the frozen CONTRACTS.md §9.4 requirement
/// (`ValidatorFlags::all()`) as closely as naga 31 allows.
fn validate_module(module: &naga::Module) -> Result<naga::valid::ModuleInfo, NagaError> {
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
    let info = validator.validate(module)?;
    Ok(info)
}

#[cfg(test)]
mod tests {
    use super::*;
    // The acceptance-test name `validate_wgsl_module` shadows the free
    // function of the same name inside this module; alias the function.
    use super::validate_wgsl_module as validate_module_fn;

    const MINIMAL_VERTEX: &str = r"
@vertex
fn main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(i), 0.0, 0.0, 1.0);
}
";

    const MINIMAL_FRAGMENT: &str = r"
@fragment
fn main() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 0.0, 0.0, 1.0);
}
";

    const MINIMAL_COMPUTE: &str = r"
@compute @workgroup_size(1)
fn main() {
}
";

    /// The frozen CONTRACTS.md §9.4 bind-group layout, exercised end to end.
    ///
    /// Struct sizes follow the amended contract (WGSL rounds a struct's size up
    /// to its 16-byte alignment): CameraUniform 224, ObjectUniform 224,
    /// MaterialUniform 64.
    const FROZEN_LAYOUT: &str = r"
@binding(0) @group(0) var<uniform> camera: CameraUniform;
@binding(1) @group(0) var<uniform> object: ObjectUniform;
@binding(2) @group(0) var<uniform> material: MaterialUniform;
@binding(3) @group(0) var<uniform> lights: LightsUniform;
@binding(4) @group(0) var<uniform> fog: FogUniform;
@binding(5) @group(0) var<uniform> shadow: ShadowUniform;
@binding(0) @group(1) var base_color: texture_2d<f32>;
@binding(1) @group(1) var base_color_sampler: sampler;
@binding(2) @group(1) var normal_map: texture_2d<f32>;
@binding(3) @group(1) var normal_sampler: sampler;
@binding(10) @group(1) var shadow_map: texture_depth_2d_array;
@binding(0) @group(2) var<storage, read> vertices: array<vec4<f32>>;
@binding(1) @group(2) var<storage, read> indices: array<u32>;
@binding(2) @group(2) var<storage, read> instances: array<mat4x4<f32>>;
@binding(3) @group(2) var<storage, read> bone_matrices: array<mat4x4<f32>>;
@binding(4) @group(2) var<storage, read> morph_targets: array<vec4<f32>>;

struct CameraUniform {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    position: vec4<f32>,
    near_far: vec2<f32>,
    _pad: vec2<f32>,
}
struct ObjectUniform {
    model: mat4x4<f32>,
    model_view: mat4x4<f32>,
    normal: mat4x4<f32>,
    color: vec4<f32>,
    _pad: vec2<f32>,
    pad2: vec2<f32>,
}
struct MaterialUniform {
    color: vec4<f32>,
    emissive: vec4<f32>,
    roughness_metalness: vec2<f32>,
    opacity_alpha_test: vec2<f32>,
    _pad: vec2<f32>,
    pad2: vec2<f32>,
}
struct LightsUniform {
    intensity: f32,
}
struct FogUniform {
    density: f32,
}
struct ShadowUniform {
    bias: f32,
}

@vertex
fn main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let v = vertices[i];
    let m = bone_matrices[i];
    let t = morph_targets[i];
    let inst = instances[i];
    return camera.view_proj * (object.model * v + m[3] + t + inst[3]);
}
";

    #[test]
    fn validate_wgsl_parse() {
        let shader = validate_wgsl(MINIMAL_VERTEX).expect("minimal vertex shader must validate");
        assert_eq!(shader.entry_point_count(), 1);
        assert_eq!(shader.entry_point_names().next(), Some("main"));
        assert!(shader.has_entry_point("main", naga::ShaderStage::Vertex));
        assert!(!shader.has_entry_point("main", naga::ShaderStage::Fragment));
        assert_eq!(shader.function_count(), 1);
        assert_eq!(shader.source, MINIMAL_VERTEX);
        assert_eq!(shader.entry_points().count(), 1);
        assert_eq!(
            shader.entry_points().next(),
            Some(("main", naga::ShaderStage::Vertex))
        );
    }

    #[test]
    fn validate_wgsl_module() {
        let module = naga::front::wgsl::parse_str(MINIMAL_VERTEX).expect("parse_str must succeed");
        assert!(validate_module_fn(&module).is_ok());

        // The owned wrapper re-validates the same module.
        let mut shader = ValidatedShader::new(MINIMAL_VERTEX).expect("ValidatedShader::new");
        assert!(shader.revalidate().is_ok());
        assert_eq!(shader.entry_point_count(), 1);
    }

    #[test]
    fn validate_rejects_invalid_wgsl() {
        // Syntax error -> Parse variant.
        let err = validate_wgsl("this is not wgsl").expect_err("must fail to parse");
        assert!(err.is_parse());
        assert!(!err.is_validation());
        assert!(err.to_string().contains("parse"), "{}", err);

        // Semantic error -> Validation variant (parses, fails validation).
        // Two vertex outputs sharing @location(0) is a validator (not parser)
        // error in naga 31.
        let semantic = r"
struct Out {
    @builtin(position) p: vec4<f32>,
    @location(0) a: vec3<f32>,
    @location(0) b: vec3<f32>,
};
@vertex
fn main() -> Out {
    var o: Out;
    o.p = vec4<f32>(0.0);
    o.a = vec3<f32>(0.0);
    o.b = vec3<f32>(0.0);
    return o;
}
";
        let module = naga::front::wgsl::parse_str(semantic).expect("syntax is valid");
        let err = validate_module_fn(&module).expect_err("must fail validation");
        assert!(err.is_validation());
        assert!(!err.is_parse());
        assert!(err.to_string().contains("validation"), "{}", err);

        // The same semantic error through the source-level entry point.
        let err = validate_wgsl(semantic).expect_err("must fail validation");
        assert!(err.is_validation());
    }

    #[test]
    fn validate_wgsl_empty_source() {
        // An empty WGSL module is valid (it simply has no entry points).
        let shader = validate_wgsl("").expect("empty module must validate");
        assert_eq!(shader.entry_point_count(), 0);
        assert_eq!(shader.function_count(), 0);
        assert!(!is_valid_wgsl("this is not wgsl"));
    }

    #[test]
    fn validate_wgsl_fragment_and_compute() {
        let frag = validate_wgsl(MINIMAL_FRAGMENT).expect("fragment shader must validate");
        assert!(frag.has_entry_point("main", naga::ShaderStage::Fragment));
        assert_eq!(frag.function_count(), 1);

        let comp = validate_wgsl(MINIMAL_COMPUTE).expect("compute shader must validate");
        assert!(comp.has_entry_point("main", naga::ShaderStage::Compute));
        assert_eq!(comp.function_count(), 1);
    }

    #[test]
    fn validate_wgsl_frozen_bind_group_layout() {
        let shader = validate_wgsl(FROZEN_LAYOUT).expect("frozen §9.4 layout must validate");
        assert!(shader.has_entry_point("main", naga::ShaderStage::Vertex));
        // The module must actually contain the storage bindings.
        let names: Vec<&str> = shader
            .module
            .global_variables
            .iter()
            .map(|(_, variable)| variable.name.as_deref().unwrap_or("<unnamed>"))
            .collect();
        assert!(names.contains(&"bone_matrices"), "{names:?}");
        assert!(names.contains(&"morph_targets"), "{names:?}");
        assert!(names.contains(&"instances"), "{names:?}");
    }

    #[test]
    fn validate_rejects_duplicate_bindings() {
        let source = r"
@binding(0) @group(0) var<uniform> a: A;
@binding(0) @group(0) var<uniform> b: B;
struct A { x: f32 }
struct B { y: f32 }
@vertex
fn main() -> @builtin(position) vec4<f32> {
    return vec4<f32>(a.x + b.y, 0.0, 0.0, 1.0);
}
";
        let err = validate_wgsl(source).expect_err("duplicate bindings must fail");
        assert!(err.is_validation(), "{}", err);
    }

    #[test]
    fn validate_rejects_undefined_symbol() {
        let source = r"
@vertex
fn main() -> @builtin(position) vec4<f32> {
    return vec4<f32>(missing, 0.0, 0.0, 1.0);
}
";
        let err = validate_wgsl(source).expect_err("undefined symbol must fail");
        // Undefined identifiers are a front-end (parse) error in naga.
        assert!(err.is_parse(), "{}", err);
    }

    #[test]
    fn validate_wgsl_deterministic() {
        for _ in 0..3 {
            let shader = validate_wgsl(MINIMAL_VERTEX).expect("must validate");
            assert_eq!(shader.entry_point_count(), 1);
        }
    }

    #[test]
    fn naga_error_is_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<NagaError>();
        assert_send_sync::<ValidatedShader>();
    }

    #[test]
    fn validate_wgsl_accepts_storage_dynamic_indexing() {
        // Mirrors the skinning/morph/instanced access pattern: a vertex shader
        // dynamically indexing a read-only storage buffer.
        // NOTE: naga 31 implements WGSL 2.0 — integer vectors are `vec4<u32>`
        // (or the `vec4u` alias); the legacy `uvec4` spelling is not recognised.
        let source = r"
@binding(3) @group(2) var<storage, read> bone_matrices: array<mat4x4<f32>>;
@vertex
fn main(@builtin(vertex_index) i: u32, @location(0) skin_index: vec4<u32>) -> @builtin(position) vec4<f32> {
    let m = bone_matrices[skin_index.x];
    return m * vec4<f32>(f32(i), 0.0, 0.0, 1.0);
}
";
        assert!(validate_wgsl(source).is_ok());
    }

    #[test]
    fn validated_shader_accessors() {
        let shader = validate_wgsl(FROZEN_LAYOUT).expect("frozen layout must validate");

        // Global / type counts are non-zero and consistent with the IR.
        assert_eq!(shader.global_variable_count(), shader.module.global_variables.len());
        assert!(shader.global_variable_count() > 0);
        assert_eq!(shader.type_count(), shader.module.types.len());
        assert!(shader.type_count() > 0);

        // Entry-point stage lookup.
        assert_eq!(
            shader.entry_point_stage("main"),
            Some(naga::ShaderStage::Vertex)
        );
        assert_eq!(shader.entry_point_stage("missing"), None);

        // Binding keys are sorted, deduplicated, and match the frozen layout.
        let keys = shader.binding_keys();
        assert!(keys.windows(2).all(|pair| pair[0] < pair[1]), "{keys:?}");
        assert!(keys.contains(&(0, 0)), "{keys:?}");
        assert!(keys.contains(&(0, 5)), "{keys:?}");
        assert!(keys.contains(&(1, 0)), "{keys:?}");
        assert!(keys.contains(&(1, 10)), "{keys:?}");
        assert!(keys.contains(&(2, 0)), "{keys:?}");
        assert!(keys.contains(&(2, 4)), "{keys:?}");
        assert!(shader.has_no_duplicate_bindings());

        // A module without resource bindings has an empty key list.
        let plain = validate_wgsl(MINIMAL_VERTEX).expect("minimal must validate");
        assert!(plain.binding_keys().is_empty());
        assert!(plain.has_no_duplicate_bindings());
        assert_eq!(plain.global_variable_count(), 0);
    }

    #[test]
    fn naga_error_span_context_and_as_validation() {
        // Parse errors carry no span context.
        let err = validate_wgsl("this is not wgsl").expect_err("must fail");
        assert!(err.span_context().is_empty());
        assert!(err.as_validation().is_none());

        // Validation errors expose the inner error and (optionally) spans.
        let semantic = r"
struct Out {
    @builtin(position) p: vec4<f32>,
    @location(0) a: vec3<f32>,
    @location(0) b: vec3<f32>,
};
@vertex
fn main() -> Out {
    var o: Out;
    o.p = vec4<f32>(0.0);
    o.a = vec3<f32>(0.0);
    o.b = vec3<f32>(0.0);
    return o;
}
";
        let err = validate_wgsl(semantic).expect_err("must fail validation");
        assert!(err.as_validation().is_some());
        let _ = err.span_context();
    }

    #[test]
    fn validate_compiled_shader_checks_all_three_strings() {
        use crate::context::{NodeBuilder, Shader};
        use crate::node::{Node, NodeArena};

        let mut arena = NodeArena::new();
        let root = arena.insert(Node::Vec3([1.0, 2.0, 3.0]));
        let shader = Shader::new("compiled".to_string(), root, root, arena);
        let mut builder = NodeBuilder::new(&shader.arena);
        let compiled = builder.build(&shader).expect("build must succeed");

        // All three strings (vertex, fragment, combined) validate.
        assert!(validate_compiled_shader(&compiled).is_ok());
        assert!(validate_wgsl(&compiled.vertex).is_ok());
        assert!(validate_wgsl(&compiled.fragment).is_ok());
        assert!(validate_wgsl(&compiled.module).is_ok());

        // A deliberately broken combined module is rejected.
        let mut broken = compiled.clone();
        broken.module = "this is not wgsl".to_string();
        let err = validate_compiled_shader(&broken).expect_err("broken module must fail");
        assert!(err.is_parse());

        // A broken vertex module is rejected before the fragment is inspected.
        let mut broken = compiled.clone();
        broken.vertex = "this is not wgsl".to_string();
        assert!(validate_compiled_shader(&broken).is_err());

        // A broken fragment module is rejected.
        let mut broken = compiled;
        broken.fragment = "this is not wgsl".to_string();
        assert!(validate_compiled_shader(&broken).is_err());
    }
}
