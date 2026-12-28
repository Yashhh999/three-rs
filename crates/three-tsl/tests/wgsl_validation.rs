//! WGSL validation integration tests for `three-tsl`.
//!
//! CONTRACTS.md §0.4 / §9.4: *every* WGSL string emitted by `three-tsl` is
//! parsed with `naga::front::wgsl::parse_str` and validated with
//! `naga::valid::Validator` (all flags, all capabilities). This suite is the
//! gate that enforces it across the whole shader surface.
//!
//! # Coverage
//!
//! Every node category of the frozen AST (CONTRACTS.md §9.1) and every public
//! builder is exercised. Each test compiles one or more shaders and asserts
//! that the emitted WGSL parses, validates, and carries no duplicate
//! `@group`/`@binding` or `@location` pairs.
//!
//! | Category | Tests |
//! | --- | --- |
//! | acceptance | [`all_shaders_validate`], [`no_duplicate_bindings`] |
//! | literals | `all_literals_validate`, `literal_edge_cases_validate` |
//! | accessors | `all_accessors_validate`, `accessor_matrix_validate`, `accessor_vertex_stage_validate`, `uv_channel_accessor_validate` |
//! | swizzle | `all_swizzle_masks_validate`, `swizzle_parse_roundtrip` |
//! | constructors | `all_constructors_validate` |
//! | arithmetic | `all_binary_arithmetic_validate`, `all_unary_arithmetic_validate`, `smoothstep_node_validate`, `integer_arithmetic_validate`, `type_promotion_validate` |
//! | matrices | `all_matrix_nodes_validate` |
//! | conversions | `all_conversions_validate` |
//! | control flow | `select_node_validate`, `if_node_validate` |
//! | textures | `all_texture_nodes_validate`, `texture_with_explicit_sampler_validate`, `texture_cube_and_3d_validate`, `texture_load_validate` |
//! | compound nodes | `lighting_node_models_validate`, `pbr_node_variants_validate`, `fog_node_variants_validate`, `tone_mapping_node_modes_validate`, `skinning_node_variant_validate`, `morph_node_variant_validate` |
//! | functions / vars | `function_call_validate`, `var_validate` |
//! | composed math | `composed_math_functions_validate`, `transform_functions_validate`, `curve_functions_validate`, `noise_functions_validate`, `node_math_trait_validate` |
//! | pbr node_math | `pbr_node_math_helpers_validate` |
//! | blend / color space | `blend_nodes_validate`, `color_space_nodes_validate` |
//! | builders | `pbr_builder_validate`, `lighting_builder_validate`, `fog_builder_validate`, `tone_mapping_builder_validate`, `skinning_builder_validate`, `morph_builder_validate`, `batched_mesh_builder_validate`, `instanced_mesh_builder_validate` |
//! | lighting | `lights_node_all_kinds_validate` |
//! | uniforms / layout | `all_uniform_types_validate`, `vertex_layout_validate`, `interpolation_validate`, `context_options_validate`, `struct_uniform_validate`, `defines_validate`, `render_target_format_validate`, `directives_validate` |
//! | graph | `node_arena_graph_validate`, `type_inference_validate`, `global_arena_validate` |
//! | stability | `wgsl_validation_deterministic*`, `all_categories_deterministic` |
//! | errors | `wgsl_validation_rejects_invalid_wgsl`, `compile_errors_are_reported` |
//! | v0.2.1 emitter edge cases | `literal_edge_cases_validate` (∞ clamp), `all_uniform_types_validate` (WGSL 2.0 `vecN<i32>`/`vecN<u32>`, `bool`→`u32`), `curve_functions_validate` (`gain` `to_bool`), `noise_functions_validate` / `snoise_dag_structure_validate` (CSE `let`-hoisting), `struct_uniform_validate` (struct-root flattening), `defines_validate` (comment emission), `directives_validate` (`subgroups` downgrade) |
//!
//! Run with:
//!
//! ```text
//! cargo test -p three-tsl --test wgsl_validation
//! ```

#![allow(
    clippy::unreadable_literal,
    clippy::float_cmp,
    clippy::items_after_statements,
    clippy::too_many_lines,
    unused_results,
    unused_qualifications
)]

use std::collections::HashSet;

use smallvec::SmallVec;
use three_math::{Color, ColorSpace, Matrix4, SphericalHarmonics3, Vector3};
use three_tsl::prelude::*;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Compiles a two-stage shader.
fn compile(name: &str, vertex: NodeId, fragment: NodeId, arena: NodeArena) -> String {
    let shader = Shader::new(name.to_owned(), vertex, fragment, arena);
    shader
        .compile_to_wgsl()
        .unwrap_or_else(|error| panic!("{name}: {error}"))
}

/// Parses `wgsl` with naga, panicking with the source on failure.
fn parse_module(wgsl: &str) -> naga::Module {
    naga::front::wgsl::parse_str(wgsl)
        .unwrap_or_else(|error| panic!("parse failed: {error}\n--- source ---\n{wgsl}"))
}

/// Asserts that no two globals share a `@group`/`@binding` pair and that no
/// entry point has duplicate input `@location`s.
///
/// Both checks run against the parsed naga IR. Fragment *input* locations and
/// the fragment *output* location are separate namespaces in WGSL (an input
/// `@location(0)` and an output `@location(0)` are both legal), so only the
/// entry point arguments are checked; the single output result cannot collide
/// with itself.
fn assert_no_duplicate_bindings(wgsl: &str) {
    let module = parse_module(wgsl);

    // --- resource bindings (uniforms, textures, samplers, storage) ---
    let mut globals: HashSet<(u32, u32)> = HashSet::new();
    for (_, variable) in module.global_variables.iter() {
        if let Some(binding) = variable.binding {
            let key = (binding.group, binding.binding);
            assert!(
                globals.insert(key),
                "duplicate @group({})/@binding({}) in:\n{wgsl}",
                key.0,
                key.1
            );
        }
    }

    // --- varying locations, per entry point ---
    for entry_point in &module.entry_points {
        let mut seen: HashSet<u32> = HashSet::new();
        for argument in &entry_point.function.arguments {
            if let Some(naga::ir::Binding::Location { location, .. }) = argument.binding {
                assert!(
                    seen.insert(location),
                    "duplicate @location({location}) in entry point `{}`:\n{wgsl}",
                    entry_point.name
                );
            }
        }
    }
}

/// Asserts that `wgsl` parses, validates, and carries no duplicate bindings.
fn assert_valid(wgsl: &str) {
    let validated = validate_wgsl(wgsl).unwrap_or_else(|error| {
        // naga's `Display` is generic ("Entry point ... is invalid"); the
        // `Debug` form carries the inner error and source spans.
        panic!(
            "validation failed: {error}\n--- debug ---\n{error:?}\n--- source ---\n{wgsl}"
        )
    });
    assert!(
        validated.entry_point_count() >= 1,
        "shader has no entry points:\n{wgsl}"
    );
    assert!(
        validated.has_no_duplicate_bindings(),
        "duplicate bindings:\n{wgsl}"
    );
    assert_no_duplicate_bindings(wgsl);
}

/// Compiles a two-stage shader and asserts the result is valid WGSL.
fn compile_valid(name: &str, vertex: NodeId, fragment: NodeId, arena: NodeArena) -> String {
    let wgsl = compile(name, vertex, fragment, arena);
    assert_valid(&wgsl);
    wgsl
}

/// Compiles `root` as the fragment root with a trivial vertex stage.
fn fragment_shader(name: &str, root: NodeId, mut arena: NodeArena) -> String {
    let vertex = vec3(&mut arena, 1.0, 1.0, 1.0);
    compile_valid(name, vertex, root, arena)
}

/// Compiles `root` as the vertex root with a trivial fragment stage.
fn vertex_shader(name: &str, root: NodeId, mut arena: NodeArena) -> String {
    let fragment = vec4(&mut arena, 1.0, 1.0, 1.0, 1.0);
    compile_valid(name, root, fragment, arena)
}

/// Folds `nodes` into a single expression with a balanced tree.
///
/// A balanced tree keeps the emitter's recursion depth at `O(log n)`; a
/// left-deep chain of `add` calls overflows the stack on very large graphs.
fn fold(arena: &mut NodeArena, nodes: &[NodeId]) -> NodeId {
    let mut level: Vec<NodeId> = nodes.to_vec();
    while level.len() > 1 {
        let mut next = Vec::with_capacity((level.len() + 1) / 2);
        for pair in level.chunks(2) {
            next.push(if pair.len() == 2 {
                add(arena, pair[0], pair[1])
            } else {
                pair[0]
            });
        }
        level = next;
    }
    level[0]
}

/// A full PBR shader (vertex + fragment).
fn pbr_shader() -> String {
    let mut arena = NodeArena::new();
    let position = position(&mut arena);
    let model_view = model_view_matrix(&mut arena);
    let projection = projection_matrix(&mut arena);
    let one = float(&mut arena, 1.0);
    let position4 = vec4_from_vec3(&mut arena, position, one);
    let view_position = mat4_mul_vec4(&mut arena, model_view, position4);
    let clip = mat4_mul_vec4(&mut arena, projection, view_position);

    let pbr = pbr()
        .diffuse_color(color(&mut arena))
        .metalness(float(&mut arena, 0.0))
        .roughness(float(&mut arena, 0.5))
        .normal(normal_view(&mut arena))
        .view_direction(view_direction(&mut arena))
        .into_node(&mut arena);

    compile("pbr", clip, pbr, arena)
}

/// A fog + tone-mapping shader.
///
/// The ACES step uses the `Node::ToneMapping` polyfill (`tsl_tone_mapping`)
/// rather than the `tone_mapping()` builder. The builder inlines the ACES
/// RRT/ODT fit, and the emitter performs no common-subexpression elimination,
/// so chaining `tone_mapping(fog(x))` duplicates the fog DAG across the fit's
/// fan-out and emits a ~768 KB expression that naga's validator cannot finish
/// (it spins). The polyfill is a single function call, so the shader stays
/// small. The builder's own inlined output is validated by
/// `parity_fog_tonemapping_compiles` in `tests/parity.rs`.
fn fog_tonemapping_shader() -> String {
    let mut arena = NodeArena::new();
    // The fog / tone-mapping builders take a **vec4** context color.
    let input = vec4(&mut arena, 0.5, 0.5, 0.5, 1.0);
    let fogged = fog()
        .color(vec3(&mut arena, 0.5, 0.5, 0.5))
        .near(float(&mut arena, 1.0))
        .far(float(&mut arena, 100.0))
        .build(&mut arena, input)
        .expect("fog");
    let exposure = float(&mut arena, 1.0);
    let tone_mapped = arena.insert(Node::ToneMapping {
        mode: ToneMappingMode::AcesFilmic.to_three_js(),
        color: fogged,
        exposure,
    });
    compile("fog_tonemapping", position(&mut arena), tone_mapped, arena)
}

/// A skinning shader (high-level builder).
fn skinning_shader() -> String {
    skinning()
        .bone_matrices(vec![Matrix4::IDENTITY, Matrix4::IDENTITY])
        .build()
        .emit_wgsl()
}

/// A morph shader (high-level builder).
fn morph_shader() -> String {
    morph()
        .position([0.0, 0.0, 0.0])
        .morph_positions(vec![[1.0, 0.0, 0.0]])
        .influences(vec![1.0])
        .build()
        .emit_wgsl()
}

/// A shader that uses every uniform bind group and a texture.
fn texture_shader() -> String {
    let mut arena = NodeArena::new();
    let uv = uv(&mut arena);
    // Textures are registered as uniforms; the node is a placeholder handle.
    let texture = arena.insert(Node::Vec4([0.0; 4]));
    let sample = arena.insert(Node::TextureSample {
        texture,
        uv,
        sampler: None,
    });
    let shader = Shader::new("texture".to_owned(), position(&mut arena), sample, arena);
    let mut builder = NodeBuilder::new(&shader.arena);
    builder
        .context
        .uniform_from_node(texture, UniformType::Texture2D, Some("base_color"))
        .expect("register texture");
    builder.build(&shader).expect("build").module
}

/// A shader with several pre-declared uniforms (exercises bind-group allocation).
fn multi_uniform_shader() -> String {
    let mut arena = NodeArena::new();
    let root = vec3(&mut arena, 1.0, 1.0, 1.0);
    let shader = Shader::new("multi_uniform".to_owned(), root, root, arena)
        .with_uniform(UniformDecl::new("camera", UniformType::Mat4, 0))
        .with_uniform(UniformDecl::new("object", UniformType::Mat4, 1))
        .with_uniform(UniformDecl::new("material", UniformType::Vec4, 2));
    shader.compile_to_wgsl().expect("multi uniform")
}

/// Every shader family used by the acceptance tests.
fn all_shader_families() -> Vec<(&'static str, String)> {
    vec![
        ("pbr", pbr_shader()),
        ("fog_tonemapping", fog_tonemapping_shader()),
        ("skinning", skinning_shader()),
        ("morph", morph_shader()),
        ("texture", texture_shader()),
        ("multi_uniform", multi_uniform_shader()),
    ]
}

// ---------------------------------------------------------------------------
// Acceptance: all_shaders_validate
// ---------------------------------------------------------------------------

/// Acceptance test `all_shaders_validate` (`.three-rs/TASKS/v2_agent_18.json`).
///
/// Every shader family — PBR, fog + tone mapping, skinning, morph, texture
/// sampling, and multi-uniform — must parse and validate with naga.
#[test]
fn all_shaders_validate() {
    for (name, wgsl) in all_shader_families() {
        let validated = validate_wgsl(&wgsl)
            .unwrap_or_else(|error| panic!("{name}: {error}\n--- source ---\n{wgsl}"));
        assert!(
            validated.entry_point_count() >= 1,
            "{name}: no entry points"
        );
        assert_eq!(validated.source, wgsl, "{name}: source must be preserved");

        // Phase 2: module-level validate (the second half of the contract).
        let module = parse_module(&wgsl);
        validate_wgsl_module(&module).unwrap_or_else(|error| panic!("{name}: {error}"));
    }
}

/// Acceptance test `no_duplicate_bindings` (`.three-rs/TASKS/v2_agent_18.json`).
///
/// No emitted module may contain two globals sharing a `@group`/`@binding`
/// pair, nor an entry point with two inputs sharing an `@location`.
#[test]
fn no_duplicate_bindings() {
    for (name, wgsl) in all_shader_families() {
        assert_no_duplicate_bindings(&wgsl);
        // Sanity: the module must actually contain globals to check.
        let module = parse_module(&wgsl);
        let global_count = module.global_variables.len();
        assert!(
            global_count > 0,
            "{name}: expected at least one global"
        );
    }
}

// ---------------------------------------------------------------------------
// Acceptance: wgsl_validation_all_shaders (legacy name, kept for CI)
// ---------------------------------------------------------------------------

#[test]
fn wgsl_validation_all_shaders() {
    for (name, wgsl) in all_shader_families() {
        // Phase 1: source-level parse + validate.
        let validated = validate_wgsl(&wgsl)
            .unwrap_or_else(|error| panic!("{name}: {error}\n--- source ---\n{wgsl}"));
        assert!(
            validated.entry_point_count() >= 1,
            "{name}: no entry points"
        );
        assert_eq!(validated.source, wgsl, "{name}: source must be preserved");

        // Phase 2: module-level validate (the second half of the contract).
        let module = parse_module(&wgsl);
        validate_wgsl_module(&module).unwrap_or_else(|error| panic!("{name}: {error}"));

        // Phase 3: no duplicate bindings / locations.
        assert_no_duplicate_bindings(&wgsl);
    }
}

#[test]
fn wgsl_validation_rejects_invalid_wgsl() {
    // Syntax error.
    let err = validate_wgsl("this is not wgsl").expect_err("must fail to parse");
    assert!(err.is_parse());
    assert!(!err.is_validation());

    // Semantic error: two vertex outputs sharing @location(0).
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
    assert!(err.is_validation());
    assert!(!err.is_parse());

    // `is_valid_wgsl` convenience wrapper.
    assert!(!is_valid_wgsl("garbage"));
    assert!(is_valid_wgsl(
        "@vertex fn main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }"
    ));
}

#[test]
fn wgsl_validation_empty_module() {
    // An empty WGSL module is valid (it simply has no entry points).
    let validated = validate_wgsl("").expect("empty module must validate");
    assert_eq!(validated.entry_point_count(), 0);
    assert_eq!(validated.function_count(), 0);
}

// ---------------------------------------------------------------------------
// Acceptance: wgsl_validation_deterministic
// ---------------------------------------------------------------------------

#[test]
fn wgsl_validation_deterministic() {
    // Compiling the same shader twice must produce byte-identical output.
    let first = pbr_shader();
    for iteration in 0..5 {
        let again = pbr_shader();
        assert_eq!(
            first, again,
            "iteration {iteration}: PBR output must be deterministic"
        );
    }

    let fog = fog_tonemapping_shader();
    for iteration in 0..5 {
        let again = fog_tonemapping_shader();
        assert_eq!(
            fog, again,
            "iteration {iteration}: fog output must be deterministic"
        );
    }

    let skin = skinning_shader();
    for iteration in 0..5 {
        let again = skinning_shader();
        assert_eq!(
            skin, again,
            "iteration {iteration}: skinning output must be deterministic"
        );
    }

    let texture = texture_shader();
    for iteration in 0..5 {
        let again = texture_shader();
        assert_eq!(
            texture, again,
            "iteration {iteration}: texture output must be deterministic"
        );
    }
}

#[test]
fn wgsl_validation_deterministic_across_uniform_order() {
    // Uniforms registered in different orders must still emit in binding order
    // (the emitter must never depend on HashMap iteration order).
    let mut arena_a = NodeArena::new();
    let root_a = vec3(&mut arena_a, 1.0, 1.0, 1.0);
    let shader_a = Shader::new("order".to_owned(), root_a, root_a, arena_a)
        .with_uniform(UniformDecl::new("a", UniformType::F32, 0))
        .with_uniform(UniformDecl::new("b", UniformType::F32, 1))
        .with_uniform(UniformDecl::new("c", UniformType::F32, 2));

    let mut arena_b = NodeArena::new();
    let root_b = vec3(&mut arena_b, 1.0, 1.0, 1.0);
    let shader_b = Shader::new("order".to_owned(), root_b, root_b, arena_b)
        .with_uniform(UniformDecl::new("c", UniformType::F32, 2))
        .with_uniform(UniformDecl::new("b", UniformType::F32, 1))
        .with_uniform(UniformDecl::new("a", UniformType::F32, 0));

    let out_a = shader_a.compile_to_wgsl().expect("a");
    let out_b = shader_b.compile_to_wgsl().expect("b");
    assert_eq!(
        out_a, out_b,
        "uniform insertion order must not affect output"
    );
}

#[test]
fn wgsl_validation_deterministic_across_arena_insertion_order() {
    // Building the same expression with different (but equivalent) node
    // insertion orders must produce the same WGSL once the root is fixed.
    let build = |reverse: bool| {
        let mut arena = NodeArena::new();
        let a = float(&mut arena, 1.0);
        let b = float(&mut arena, 2.0);
        let c = float(&mut arena, 3.0);
        let (ab, abc) = if reverse {
            let bc = add(&mut arena, b, c);
            let ab = add(&mut arena, a, b);
            (ab, add(&mut arena, ab, bc))
        } else {
            let ab = add(&mut arena, a, b);
            let abc = add(&mut arena, ab, c);
            (ab, abc)
        };
        let _ = ab;
        compile("insertion_order", abc, abc, arena)
    };

    // The two graphs are not structurally identical, so only assert that each
    // is individually deterministic (the CSE/dedup must not depend on order).
    let first = build(false);
    for iteration in 0..5 {
        assert_eq!(first, build(false), "iteration {iteration}");
    }
    let reverse = build(true);
    for iteration in 0..5 {
        assert_eq!(reverse, build(true), "iteration {iteration}");
    }
}

// ---------------------------------------------------------------------------
// Acceptance: wgsl_no_duplicate_bindings (legacy name, kept for CI)
// ---------------------------------------------------------------------------

#[test]
fn wgsl_no_duplicate_bindings() {
    for (name, wgsl) in all_shader_families() {
        assert_no_duplicate_bindings(&wgsl);
        // Sanity: the module must actually contain globals to check.
        let module = parse_module(&wgsl);
        let global_count = module.global_variables.len();
        assert!(global_count > 0, "{name}: expected at least one global");
    }
}

#[test]
fn wgsl_no_duplicate_bindings_rejects_duplicate_source() {
    // The helper must catch a genuinely duplicated binding.
    let duplicate = r"
@binding(0) @group(0) var<uniform> a: A;
@binding(0) @group(0) var<uniform> b: B;
struct A { x: f32 }
struct B { y: f32 }
@vertex
fn main() -> @builtin(position) vec4<f32> {
    return vec4<f32>(a.x + b.y, 0.0, 0.0, 1.0);
}
";
    // naga itself rejects duplicate bindings, so the helper panics; assert the
    // panic message mentions the duplicate.
    let result = std::panic::catch_unwind(|| assert_no_duplicate_bindings(duplicate));
    assert!(result.is_err(), "duplicate bindings must be detected");
}

#[test]
fn wgsl_frozen_bind_group_layout() {
    // CONTRACTS.md §9.4: the frozen layout uses group 0 bindings 0..=5 for
    // uniforms, group 1 bindings 0..=10 for textures/samplers, and group 2
    // bindings 0..=4 for storage. Emit a module that references each group and
    // verify the bindings are exactly the frozen ones.
    let source = r"
struct CameraUniform { view_proj: mat4x4<f32>, view: mat4x4<f32>, proj: mat4x4<f32>, position: vec4<f32>, near_far: vec2<f32>, _pad: vec2<f32> }
struct ObjectUniform { model: mat4x4<f32>, model_view: mat4x4<f32>, normal: mat4x4<f32>, color: vec4<f32>, _pad: vec2<f32> }
struct MaterialUniform { color: vec4<f32>, emissive: vec4<f32>, roughness_metalness: vec2<f32>, opacity_alpha_test: vec2<f32>, _pad: vec2<f32> }
struct LightsUniform { count: u32 }
struct FogUniform { density: f32 }
struct ShadowUniform { bias: f32 }
@group(0) @binding(0) var<uniform> camera: CameraUniform;
@group(0) @binding(1) var<uniform> object: ObjectUniform;
@group(0) @binding(2) var<uniform> material: MaterialUniform;
@group(0) @binding(3) var<uniform> lights: LightsUniform;
@group(0) @binding(4) var<uniform> fog: FogUniform;
@group(0) @binding(5) var<uniform> shadow: ShadowUniform;
@group(1) @binding(0) var base_color: texture_2d<f32>;
@group(1) @binding(1) var base_color_sampler: sampler;
@group(2) @binding(0) var<storage, read> vertices: array<vec4<f32>>;
@group(2) @binding(1) var<storage, read> indices: array<u32>;
@group(2) @binding(2) var<storage, read> instances: array<mat4x4<f32>>;
@group(2) @binding(3) var<storage, read> bone_matrices: array<mat4x4<f32>>;
@group(2) @binding(4) var<storage, read> morph_targets: array<vec4<f32>>;
@vertex
fn main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let v = vertices[i];
    let m = bone_matrices[i];
    let t = morph_targets[i];
    let inst = instances[i];
    return camera.view_proj * (object.model * v + m[3] + t + inst[3]);
}
";
    // The frozen layout itself must validate (it is the reference).
    validate_wgsl(source).expect("frozen §9.4 layout must validate");
    assert_no_duplicate_bindings(source);

    // And the emitter's own output must not introduce any binding outside the
    // frozen groups.
    let emitted = pbr_shader();
    let module = parse_module(&emitted);
    for (_, variable) in module.global_variables.iter() {
        if let Some(binding) = variable.binding {
            assert!(
                binding.group <= 2,
                "unexpected bind group {}",
                binding.group
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Category: literals
// ---------------------------------------------------------------------------

/// Every literal variant of [`Node`] emits valid WGSL.
#[test]
fn all_literals_validate() {
    // Scalar / vector / color literals are valid fragment roots directly.
    let scalars = [
        Node::Float(1.5),
        Node::Int(-2),
        Node::UInt(3),
        Node::Bool(true),
        Node::Vec2([0.25, 0.75]),
        Node::Vec3([0.1, 0.2, 0.3]),
        Node::Vec4([0.1, 0.2, 0.3, 1.0]),
        Node::Color(Color::new_rgb(1.0, 0.5, 0.25)),
    ];
    for (index, node) in scalars.into_iter().enumerate() {
        let mut arena = NodeArena::new();
        let root = arena.insert(node);
        fragment_shader(&format!("literal_{index}"), root, arena);
    }

    // Matrix literals must be reduced to a vector first.
    let mut arena = NodeArena::new();
    let m3 = arena.insert(Node::Mat3(IDENTITY_3X3));
    let v3 = vec3(&mut arena, 1.0, 1.0, 1.0);
    let root = mat3_mul_vec3_node(&mut arena, m3, v3);
    fragment_shader("literal_mat3", root, arena);

    let mut arena = NodeArena::new();
    let m4 = arena.insert(Node::Mat4(IDENTITY_4X4));
    let v4 = vec4(&mut arena, 1.0, 1.0, 1.0, 1.0);
    let root = mat4_mul_vec4(&mut arena, m4, v4);
    fragment_shader("literal_mat4", root, arena);
}

/// Edge-case float literals (-0.0, subnormals, large, tiny, ±∞) emit valid WGSL.
///
/// [`format_float`] clamps ±∞ to ±`f32::MAX` (`3.4028235e38`): the previous
/// `±1.0e39` spelling is outside the `f32` range and naga rejects it with "the
/// concrete type `f32` cannot represent the abstract value `1e39` accurately".
#[test]
fn literal_edge_cases_validate() {
    let values = [
        -0.0,
        f32::MIN_POSITIVE,
        f32::MAX,
        f32::MIN,
        1e-7,
        1e21,
        0.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    for (index, value) in values.into_iter().enumerate() {
        let mut arena = NodeArena::new();
        let root = float(&mut arena, value);
        let wgsl = fragment_shader(&format!("literal_edge_{index}"), root, arena);
        // Non-finite inputs must never leak into the source as `NaN`/`inf`.
        assert!(!wgsl.contains("NaN"), "{wgsl}");
        assert!(!wgsl.contains("inf"), "{wgsl}");
        // ±∞ must be clamped to ±f32::MAX, not the out-of-range ±1.0e39.
        assert!(!wgsl.contains("1.0e39"), "{wgsl}");
        assert!(!wgsl.contains("-1.0e39"), "{wgsl}");
        if value.is_infinite() {
            let expected = if value.is_sign_negative() {
                "-3.4028235e38"
            } else {
                "3.4028235e38"
            };
            assert!(wgsl.contains(expected), "{wgsl}");
        }
    }
}

// ---------------------------------------------------------------------------
// Category: accessors
// ---------------------------------------------------------------------------

/// Every accessor (CONTRACTS.md §9.2) emits valid WGSL as a fragment root.
#[test]
fn all_accessors_validate() {
    let names = [
        "uv", "uv2", "uv3", "uv_channel", "position", "position_world",
        "position_local", "view_position", "normal", "normal_world",
        "normal_local", "normal_view", "view_direction", "camera_position",
        "color", "color_from", "alpha", "vertex_color", "time", "timer",
        "frame_id", "instance_index", "draw_id", "front_facing",
    ];
    for name in names {
        let mut arena = NodeArena::new();
        let root = match name {
            "uv" => uv(&mut arena),
            "uv2" => uv2(&mut arena),
            "uv3" => uv3(&mut arena),
            "uv_channel" => uv_channel(&mut arena, 3),
            "position" => position(&mut arena),
            "position_world" => position_world(&mut arena),
            "position_local" => position_local(&mut arena),
            "view_position" => view_position(&mut arena),
            "normal" => normal(&mut arena),
            "normal_world" => normal_world(&mut arena),
            "normal_local" => normal_local(&mut arena),
            "normal_view" => normal_view(&mut arena),
            "view_direction" => view_direction(&mut arena),
            "camera_position" => camera_position(&mut arena),
            "color" => color(&mut arena),
            "color_from" => {
                let input = float(&mut arena, 0.5);
                color_from(&mut arena, input)
            }
            "alpha" => alpha(&mut arena),
            "vertex_color" => vertex_color(&mut arena),
            "time" => time(&mut arena),
            "timer" => timer(&mut arena),
            "frame_id" => frame_id(&mut arena),
            "instance_index" => instance_index(&mut arena),
            "draw_id" => draw_id(&mut arena),
            _ => front_facing(&mut arena),
        };
        let wgsl = fragment_shader(&format!("accessor_{name}"), root, arena);
        assert!(wgsl.contains("@fragment"), "{name}: {wgsl}");
    }
}

/// Matrix accessors reduce to a scalar/vector and validate in both stages.
#[test]
fn accessor_matrix_validate() {
    let mut arena = NodeArena::new();
    let model_view = model_view_matrix(&mut arena);
    let projection = projection_matrix(&mut arena);
    let normal_matrix = normal_matrix(&mut arena);
    let model = model_matrix(&mut arena);
    let view = view_matrix(&mut arena);

    let det_mv = determinant_mat4(&mut arena, model_view);
    let det_proj = determinant_mat4(&mut arena, projection);
    let det_model = determinant_mat4(&mut arena, model);
    let det_view = determinant_mat4(&mut arena, view);
    let nrm = vec3(&mut arena, 1.0, 1.0, 1.0);
    let nmv = mat3_mul_vec3_node(&mut arena, normal_matrix, nrm);

    let root = fold(
        &mut arena,
        &[det_mv, det_proj, det_model, det_view, nmv],
    );
    fragment_shader("accessor_matrices", root, arena);
}

/// Accessors used as vertex-stage roots (attributes, not varyings).
#[test]
fn accessor_vertex_stage_validate() {
    let names = ["position", "normal", "uv", "vertex_color"];
    for name in names {
        let mut arena = NodeArena::new();
        let root = match name {
            "position" => position(&mut arena),
            "normal" => normal(&mut arena),
            "uv" => uv(&mut arena),
            _ => vertex_color(&mut arena),
        };
        let wgsl = vertex_shader(&format!("vertex_accessor_{name}"), root, arena);
        assert!(wgsl.contains("@vertex"), "{name}: {wgsl}");
        assert!(wgsl.contains("@location( 0 )"), "{name}: {wgsl}");
    }
}

/// `uv_channel(n)` emits the `uv1`/`uv2`/... attribute name.
#[test]
fn uv_channel_accessor_validate() {
    for channel in 0..5u32 {
        let mut arena = NodeArena::new();
        let root = uv_channel(&mut arena, channel);
        let wgsl = fragment_shader(&format!("uv_channel_{channel}"), root, arena);
        let expected = if channel == 0 {
            "uv".to_string()
        } else {
            format!("uv{channel}")
        };
        assert!(
            wgsl.contains(&expected),
            "channel {channel}: missing {expected:?}:\n{wgsl}"
        );
    }
}

// ---------------------------------------------------------------------------
// Category: swizzle
// ---------------------------------------------------------------------------

/// Every canonical [`SwizzleMask`] (and a custom mask) emits valid WGSL.
#[test]
fn all_swizzle_masks_validate() {
    let masks = [
        SwizzleMask::X,
        SwizzleMask::Y,
        SwizzleMask::Z,
        SwizzleMask::W,
        SwizzleMask::XY,
        SwizzleMask::XZ,
        SwizzleMask::XW,
        SwizzleMask::YZ,
        SwizzleMask::YW,
        SwizzleMask::ZW,
        SwizzleMask::XYZ,
        SwizzleMask::XYW,
        SwizzleMask::XZW,
        SwizzleMask::YZW,
        SwizzleMask::XYZW,
        SwizzleMask::R,
        SwizzleMask::G,
        SwizzleMask::B,
        SwizzleMask::A,
        SwizzleMask::RG,
        SwizzleMask::RB,
        SwizzleMask::RA,
        SwizzleMask::GB,
        SwizzleMask::GA,
        SwizzleMask::BA,
        SwizzleMask::RGB,
        SwizzleMask::RGA,
        SwizzleMask::RBA,
        SwizzleMask::GBA,
        SwizzleMask::RGBA,
        // Custom packing: (len << 8) | c0 | (c1 << 2) | (c2 << 4) | (c3 << 6).
        SwizzleMask::Custom(804),    // xyz
        SwizzleMask::Custom(1 << 8 | 3), // w
    ];
    for (index, mask) in masks.into_iter().enumerate() {
        let mut arena = NodeArena::new();
        let v4 = vec4(&mut arena, 1.0, 2.0, 3.0, 4.0);
        let root = swizzle(&mut arena, v4, mask);
        let wgsl = fragment_shader(&format!("swizzle_{index}"), root, arena);
        assert!(wgsl.contains('.'), "mask {mask:?}:\n{wgsl}");
    }
}

/// `SwizzleMask::from_str` round-trips every canonical spelling.
#[test]
fn swizzle_parse_roundtrip() {
    let spellings = [
        "x", "y", "z", "w", "xy", "xz", "xw", "yz", "yw", "zw", "xyz", "xyw",
        "xzw", "yzw", "xyzw", "r", "g", "b", "a", "rg", "rb", "ra", "gb", "ga",
        "ba", "rgb", "rga", "rba", "gba", "rgba",
    ];
    for spelling in spellings {
        let mask: SwizzleMask = spelling
            .parse()
            .unwrap_or_else(|error| panic!("{spelling}: {error}"));
        assert_eq!(
            mask.as_str(),
            Some(spelling),
            "round-trip failed for {spelling}"
        );
    }
    // Invalid spellings are rejected.
    assert!("".parse::<SwizzleMask>().is_err());
    assert!("xyzwv".parse::<SwizzleMask>().is_err());
    // `q` is a valid texture-coordinate alias (q == w); `e` is not.
    assert!("q".parse::<SwizzleMask>().is_ok());
    assert!("e".parse::<SwizzleMask>().is_err());
}

// ---------------------------------------------------------------------------
// Category: constructors
// ---------------------------------------------------------------------------

/// Every vector/matrix constructor emits valid WGSL.
#[test]
fn all_constructors_validate() {
    // Vector constructors.
    let mut arena = NodeArena::new();
    let f0 = float(&mut arena, 0.1);
    let f1 = float(&mut arena, 0.2);
    let f2 = float(&mut arena, 0.3);
    let f3 = float(&mut arena, 1.0);
    let v2 = construct_vec2(&mut arena, f0, f1);
    let v3 = construct_vec3(&mut arena, f0, f1, f2);
    let v4 = construct_vec4(&mut arena, f0, f1, f2, f3);
    let v2_4 = to_vec4(&mut arena, v2);
    let v3_4 = to_vec4(&mut arena, v3);
    let root = fold(&mut arena, &[v2_4, v3_4, v4]);
    fragment_shader("constructors", root, arena);

    // mat3 from columns.
    let mut arena = NodeArena::new();
    let c0 = vec3(&mut arena, 1.0, 0.0, 0.0);
    let c1 = vec3(&mut arena, 0.0, 1.0, 0.0);
    let c2 = vec3(&mut arena, 0.0, 0.0, 1.0);
    let m3 = mat3_cols(&mut arena, c0, c1, c2);
    let v = vec3(&mut arena, 1.0, 1.0, 1.0);
    let root = mat3_mul_vec3_node(&mut arena, m3, v);
    fragment_shader("construct_mat3", root, arena);

    // mat4 from columns.
    let mut arena = NodeArena::new();
    let c3 = vec4(&mut arena, 1.0, 0.0, 0.0, 0.0);
    let c4 = vec4(&mut arena, 0.0, 1.0, 0.0, 0.0);
    let c5 = vec4(&mut arena, 0.0, 0.0, 1.0, 0.0);
    let c6 = vec4(&mut arena, 0.0, 0.0, 0.0, 1.0);
    let m4 = mat4_cols(&mut arena, c3, c4, c5, c6);
    let v = vec4(&mut arena, 1.0, 1.0, 1.0, 1.0);
    let root = mat4_mul_vec4(&mut arena, m4, v);
    fragment_shader("construct_mat4", root, arena);
}

// ---------------------------------------------------------------------------
// Category: arithmetic
// ---------------------------------------------------------------------------

/// Every binary arithmetic node emits valid WGSL.
#[test]
fn all_binary_arithmetic_validate() {
    let names = [
        "add", "sub", "mul", "div", "pow", "min", "max", "step", "atan2",
        "dot", "cross", "distance", "reflect",
    ];
    for name in names {
        let mut arena = NodeArena::new();
        let a = float(&mut arena, 1.5);
        let b = float(&mut arena, 2.5);
        let v3a = vec3(&mut arena, 1.0, 2.0, 3.0);
        let v3b = vec3(&mut arena, 4.0, 5.0, 6.0);
        let root = match name {
            "add" => add(&mut arena, a, b),
            "sub" => sub(&mut arena, a, b),
            "mul" => mul(&mut arena, a, b),
            "div" => div(&mut arena, a, b),
            "pow" => pow(&mut arena, a, b),
            "min" => min(&mut arena, a, b),
            "max" => max(&mut arena, a, b),
            "step" => step(&mut arena, a, b),
            "atan2" => atan2(&mut arena, a, b),
            "dot" => dot(&mut arena, v3a, v3b),
            "cross" => cross(&mut arena, v3a, v3b),
            "distance" => distance(&mut arena, v3a, v3b),
            _ => reflect(&mut arena, v3a, v3b),
        };
        fragment_shader(&format!("binary_{name}"), root, arena);
    }
}

/// Every unary arithmetic node emits valid WGSL.
#[test]
fn all_unary_arithmetic_validate() {
    let names = [
        "abs", "sign", "floor", "ceil", "fract", "round", "sin", "cos", "tan",
        "asin", "acos", "atan", "sinh", "cosh", "tanh", "exp", "exp2", "log",
        "log2", "sqrt", "inversesqrt", "normalize", "length",
    ];
    for name in names {
        let mut arena = NodeArena::new();
        let input = if name == "normalize" || name == "length" {
            vec3(&mut arena, 1.0, 2.0, 3.0)
        } else {
            // `asin` / `acos` constant-fold and reject out-of-range literals.
            float(&mut arena, 0.5)
        };
        let root = match name {
            "abs" => abs(&mut arena, input),
            "sign" => sign(&mut arena, input),
            "floor" => floor(&mut arena, input),
            "ceil" => ceil(&mut arena, input),
            "fract" => fract(&mut arena, input),
            "round" => round(&mut arena, input),
            "sin" => sin(&mut arena, input),
            "cos" => cos(&mut arena, input),
            "tan" => tan(&mut arena, input),
            "asin" => asin(&mut arena, input),
            "acos" => acos(&mut arena, input),
            "atan" => atan(&mut arena, input),
            "sinh" => sinh(&mut arena, input),
            "cosh" => cosh(&mut arena, input),
            "tanh" => tanh(&mut arena, input),
            "exp" => exp(&mut arena, input),
            "exp2" => exp2(&mut arena, input),
            "log" => log(&mut arena, input),
            "log2" => log2(&mut arena, input),
            "sqrt" => sqrt(&mut arena, input),
            "inversesqrt" => inversesqrt(&mut arena, input),
            "normalize" => normalize(&mut arena, input),
            _ => length(&mut arena, input),
        };
        fragment_shader(&format!("unary_{name}"), root, arena);
    }
}

/// The ternary `smoothstep` node emits valid WGSL.
#[test]
fn smoothstep_node_validate() {
    // Scalar form. At least one argument must be concretely typed: naga cannot
    // unify three abstract float literals into a concrete `genType`.
    let mut arena = NodeArena::new();
    let edge0 = float(&mut arena, 0.0);
    let edge1 = float(&mut arena, 1.0);
    let zero = int(&mut arena, 0);
    let concrete = to_float(&mut arena, zero);
    let root = three_tsl::math_nodes::smoothstep(&mut arena, edge0, edge1, concrete);
    fragment_shader("smoothstep", root, arena);

    // Vector form.
    let mut arena = NodeArena::new();
    let edge0 = vec3(&mut arena, 0.0, 0.0, 0.0);
    let edge1 = vec3(&mut arena, 1.0, 1.0, 1.0);
    let x = vec3(&mut arena, 0.5, 0.5, 0.5);
    let root = three_tsl::math_nodes::smoothstep(&mut arena, edge0, edge1, x);
    fragment_shader("smoothstep_vec3", root, arena);
}

/// Integer arithmetic (including integer modulo) emits valid WGSL.
#[test]
fn integer_arithmetic_validate() {
    let mut arena = NodeArena::new();
    let i0 = int(&mut arena, 7);
    let i1 = int(&mut arena, 3);
    let u0 = uint(&mut arena, 7);
    let u1 = uint(&mut arena, 3);

    let int_mod = mod_(&mut arena, i0, i1);
    let uint_mod = mod_(&mut arena, u0, u1);
    let int_add = add(&mut arena, i0, i1);
    let uint_add = add(&mut arena, u0, u1);
    let int_div = div(&mut arena, i0, i1);
    let uint_div = div(&mut arena, u0, u1);

    let int_mod_f = to_float(&mut arena, int_mod);
    let uint_mod_f = to_float(&mut arena, uint_mod);
    let int_add_f = to_float(&mut arena, int_add);
    let uint_add_f = to_float(&mut arena, uint_add);
    let int_div_f = to_float(&mut arena, int_div);
    let uint_div_f = to_float(&mut arena, uint_div);

    let root = fold(
        &mut arena,
        &[int_mod_f, uint_mod_f, int_add_f, uint_add_f, int_div_f, uint_div_f],
    );
    fragment_shader("integer_arithmetic", root, arena);
}

/// Scalar/vector and cross-type promotion emits valid WGSL.
#[test]
fn type_promotion_validate() {
    // scalar + vector
    let mut arena = NodeArena::new();
    let s = float(&mut arena, 1.0);
    let v = vec3(&mut arena, 1.0, 2.0, 3.0);
    let root = add(&mut arena, s, v);
    fragment_shader("promote_scalar_vector", root, arena);

    // int + float
    let mut arena = NodeArena::new();
    let i = int(&mut arena, 2);
    let f = float(&mut arena, 1.5);
    let root = add(&mut arena, i, f);
    fragment_shader("promote_int_float", root, arena);

    // uint + int
    let mut arena = NodeArena::new();
    let u = uint(&mut arena, 2);
    let i = int(&mut arena, 1);
    let root = add(&mut arena, u, i);
    fragment_shader("promote_uint_int", root, arena);

    // bool select with mixed arms
    let mut arena = NodeArena::new();
    let b = bool_node(&mut arena, true);
    let i = int(&mut arena, 2);
    let f = float(&mut arena, 1.5);
    let root = select(&mut arena, b, i, f);
    fragment_shader("promote_select", root, arena);
}

// ---------------------------------------------------------------------------
// Category: matrices
// ---------------------------------------------------------------------------

/// Every matrix node emits valid WGSL.
#[test]
fn all_matrix_nodes_validate() {
    let mut arena = NodeArena::new();
    let m4 = mat4(&mut arena, IDENTITY_4X4);
    let m3 = mat3(&mut arena, IDENTITY_3X3);
    let m3b = mat3(&mut arena, IDENTITY_3X3);
    let m3c = mat4_to_mat3(&mut arena, m4);
    let v3 = vec3(&mut arena, 1.0, 2.0, 3.0);
    let v4 = vec4(&mut arena, 1.0, 2.0, 3.0, 1.0);

    let m3v3 = mat3_mul_vec3_node(&mut arena, m3c, v3);
    let m4v4 = mat4_mul_vec4(&mut arena, m4, v4);
    let m4m4 = mat4_mul_mat4(&mut arena, m4, m4);
    let m4m3 = mat4_mul_mat3(&mut arena, m4, m3);
    let m3m3 = mat3_mul_mat3(&mut arena, m3, m3b);
    let inv = inverse_mat4(&mut arena, m4);
    let tr = transpose_mat4(&mut arena, m4);
    let det = determinant_mat4(&mut arena, m4);
    let m4to3 = mat4_to_mat3(&mut arena, m4);

    // Keep every matrix reachable through a determinant so all are emitted.
    let det2 = determinant_mat4(&mut arena, inv);
    let det3 = determinant_mat4(&mut arena, tr);
    let det4 = determinant_mat4(&mut arena, m4m4);
    let det5 = determinant_mat4(&mut arena, m4m3);
    let det6 = determinant_mat4(&mut arena, m3m3);
    let det7 = determinant_mat4(&mut arena, m4to3);
    let m3v3_4 = to_vec4(&mut arena, m3v3);
    let m4v4_4 = to_vec4(&mut arena, m4v4);
    let root = fold(
        &mut arena,
        &[
            m3v3_4, m4v4_4, det, det2, det3, det4, det5, det6, det7,
        ],
    );
    fragment_shader("matrix_nodes", root, arena);
}

// ---------------------------------------------------------------------------
// Category: conversions
// ---------------------------------------------------------------------------

/// Every conversion node emits valid WGSL.
#[test]
fn all_conversions_validate() {
    let mut arena = NodeArena::new();
    let f = float(&mut arena, 1.5);
    let i = int(&mut arena, 2);
    let u = uint(&mut arena, 3);

    let to_f = to_float(&mut arena, i);
    let to_i = to_int(&mut arena, f);
    let to_u = to_uint(&mut arena, f);
    let to_b = to_bool(&mut arena, f);
    let to_v2 = to_vec2(&mut arena, f);
    let to_v3 = to_vec3(&mut arena, f);
    let to_v4 = to_vec4(&mut arena, f);
    let to_c = to_color(&mut arena, f);

    let to_i_v4 = to_vec4(&mut arena, to_i);
    let to_u_v4 = to_vec4(&mut arena, to_u);
    let to_b_v4 = to_vec4(&mut arena, to_b);
    let to_f_v4 = to_vec4(&mut arena, to_f);
    let to_v2_4 = to_vec4(&mut arena, to_v2);
    let to_v3_4 = to_vec4(&mut arena, to_v3);
    let to_c_4 = to_vec4(&mut arena, to_c);
    let root = fold(
        &mut arena,
        &[
            to_f_v4, to_i_v4, to_u_v4, to_b_v4, to_v2_4, to_v3_4, to_v4, to_c_4,
        ],
    );
    let _ = u;
    fragment_shader("conversions", root, arena);
}

// ---------------------------------------------------------------------------
// Category: control flow
// ---------------------------------------------------------------------------

/// `select` emits valid WGSL for scalar, vector and integer arms.
#[test]
fn select_node_validate() {
    // scalar
    let mut arena = NodeArena::new();
    let cond = bool_node(&mut arena, true);
    let a = float(&mut arena, 1.0);
    let b = float(&mut arena, 2.0);
    let root = select(&mut arena, cond, a, b);
    fragment_shader("select_scalar", root, arena);

    // vector
    let mut arena = NodeArena::new();
    let cond = bool_node(&mut arena, false);
    let a = vec3(&mut arena, 1.0, 0.0, 0.0);
    let b = vec3(&mut arena, 0.0, 1.0, 0.0);
    let root = select(&mut arena, cond, a, b);
    fragment_shader("select_vector", root, arena);

    // int arms promoted to float
    let mut arena = NodeArena::new();
    let cond = bool_node(&mut arena, true);
    let a = int(&mut arena, 1);
    let b = int(&mut arena, 2);
    let root = select(&mut arena, cond, a, b);
    fragment_shader("select_int", root, arena);
}

/// `if` emits valid WGSL as a statement (with and without an else branch).
#[test]
fn if_node_validate() {
    // with else
    let mut arena = NodeArena::new();
    let cond = bool_node(&mut arena, true);
    let then = float(&mut arena, 1.0);
    let else_ = float(&mut arena, 2.0);
    let if_node = if_(&mut arena, cond, then, Some(else_));
    let shader = Shader::new("if_else".to_owned(), if_node, cond, arena);
    let vertex = shader.compile_vertex_to_wgsl().expect("if statement");
    assert_valid(&vertex);
    assert!(vertex.contains("if ( "), "{vertex}");
    assert!(vertex.contains("} else {"), "{vertex}");

    // without else
    let mut arena = NodeArena::new();
    let cond = bool_node(&mut arena, false);
    let then = float(&mut arena, 1.0);
    let if_node = if_(&mut arena, cond, then, None);
    let shader = Shader::new("if_no_else".to_owned(), if_node, cond, arena);
    let vertex = shader.compile_vertex_to_wgsl().expect("if statement");
    assert_valid(&vertex);
    assert!(vertex.contains("if ( "), "{vertex}");
    assert!(!vertex.contains("} else {"), "{vertex}");

    // nested if statements
    let mut arena = NodeArena::new();
    let outer = bool_node(&mut arena, true);
    let inner = bool_node(&mut arena, false);
    let a = float(&mut arena, 1.0);
    let b = float(&mut arena, 2.0);
    let inner_if = if_(&mut arena, inner, a, Some(b));
    let outer_if = if_(&mut arena, outer, inner_if, Some(a));
    let shader = Shader::new("if_nested".to_owned(), outer_if, outer, arena);
    let vertex = shader.compile_vertex_to_wgsl().expect("nested if");
    assert_valid(&vertex);
}

// ---------------------------------------------------------------------------
// Category: textures
// ---------------------------------------------------------------------------

/// Compiles a fragment shader that samples `texture` (registered as a
/// `Texture2D` uniform) with the operation built by `make`.
fn texture2d_shader(
    name: &str,
    make: impl FnOnce(&mut NodeArena, NodeId, NodeId) -> NodeId,
) -> String {
    let mut arena = NodeArena::new();
    let uv = uv(&mut arena);
    let texture = arena.insert(Node::Vec4([0.0; 4]));
    let root = make(&mut arena, texture, uv);
    let shader = Shader::new(name.to_owned(), position(&mut arena), root, arena);
    let mut builder = NodeBuilder::new(&shader.arena);
    builder
        .context
        .uniform_from_node(texture, UniformType::Texture2D, Some("base_color"))
        .expect("register texture");
    let compiled = builder.build(&shader).expect("build");
    assert_valid(&compiled.module);
    compiled.module
}

/// Every texture node variant emits valid WGSL.
#[test]
fn all_texture_nodes_validate() {
    // textureSample
    let wgsl = texture2d_shader("texture_sample", |arena, texture, uv| {
        arena.insert(Node::TextureSample {
            texture,
            uv,
            sampler: None,
        })
    });
    assert!(wgsl.contains("textureSample( "), "{wgsl}");

    // textureSampleLevel (level is emitted as f32 for naga 31)
    let wgsl = texture2d_shader("texture_sample_level", |arena, texture, uv| {
        let level = float(arena, 0.0);
        arena.insert(Node::TextureSampleLevel {
            texture,
            uv,
            level,
        })
    });
    assert!(wgsl.contains("textureSampleLevel( "), "{wgsl}");

    // textureSampleBias
    let wgsl = texture2d_shader("texture_sample_bias", |arena, texture, uv| {
        let bias = float(arena, 0.5);
        arena.insert(Node::TextureSampleBias {
            texture,
            uv,
            bias,
        })
    });
    assert!(wgsl.contains("textureSampleBias( "), "{wgsl}");

    // textureLoad
    let wgsl = texture2d_shader("texture_load", |arena, texture, uv| {
        arena.insert(Node::TextureLoad { texture, coord: uv })
    });
    assert!(wgsl.contains("textureLoad( "), "{wgsl}");
}

/// An explicit sampler uniform is emitted and used.
#[test]
fn texture_with_explicit_sampler_validate() {
    let mut arena = NodeArena::new();
    let uv = uv(&mut arena);
    let texture = arena.insert(Node::Vec4([0.0; 4]));
    let sampler = arena.insert(Node::Vec4([0.0; 4]));
    let root = arena.insert(Node::TextureSample {
        texture,
        uv,
        sampler: Some(sampler),
    });
    let shader = Shader::new("texture_sampler".to_owned(), position(&mut arena), root, arena);
    let mut builder = NodeBuilder::new(&shader.arena);
    builder
        .context
        .uniform_from_node(texture, UniformType::Texture2D, Some("base_color"))
        .expect("register texture");
    builder
        .context
        .uniform_from_node(sampler, UniformType::Sampler, Some("my_sampler"))
        .expect("register sampler");
    let compiled = builder.build(&shader).expect("build");
    assert_valid(&compiled.module);
    assert!(
        compiled.module.contains("my_sampler"),
        "{}",
        compiled.module
    );
    assert!(
        compiled.module.contains("var my_sampler : sampler;"),
        "{}",
        compiled.module
    );
}

/// Cube and 3D textures sample with a vec3 coordinate.
#[test]
fn texture_cube_and_3d_validate() {
    for (name, ty, wgsl_type) in [
        ("cube", UniformType::TextureCube, "texture_cube<f32>"),
        ("3d", UniformType::Texture3D, "texture_3d<f32>"),
    ] {
        let mut arena = NodeArena::new();
        let coord = vec3(&mut arena, 0.5, 0.5, 0.5);
        let texture = arena.insert(Node::Vec4([0.0; 4]));
        let root = arena.insert(Node::TextureSample {
            texture,
            uv: coord,
            sampler: None,
        });
        let shader = Shader::new(name.to_owned(), position(&mut arena), root, arena);
        let mut builder = NodeBuilder::new(&shader.arena);
        builder
            .context
            .uniform_from_node(texture, ty, Some("tex"))
            .expect("register texture");
        let compiled = builder.build(&shader).expect("build");
        assert_valid(&compiled.module);
        assert!(
            compiled.module.contains(wgsl_type),
            "{name}: missing {wgsl_type}:\n{}",
            compiled.module
        );
    }
}

/// `textureLoad` on a 2D texture emits a `vec2u` coordinate.
#[test]
fn texture_load_validate() {
    let wgsl = texture2d_shader("texture_load_exact", |arena, texture, uv| {
        arena.insert(Node::TextureLoad { texture, coord: uv })
    });
    assert!(wgsl.contains("vec2u( "), "{wgsl}");
}

// ---------------------------------------------------------------------------
// Category: compound nodes (Node variants)
// ---------------------------------------------------------------------------

/// `Node::Lighting` with every lighting model and 0..=4 light inputs.
#[test]
fn lighting_node_models_validate() {
    for model in 0..3u32 {
        for light_count in 0..5usize {
            let mut arena = NodeArena::new();
            let diffuse = vec3(&mut arena, 1.0, 1.0, 1.0);
            let specular = vec3(&mut arena, 0.04, 0.04, 0.04);
            let normal = vec3(&mut arena, 0.0, 1.0, 0.0);
            let view = vec3(&mut arena, 0.0, 0.0, 1.0);
            let mut lights: SmallVec<NodeId, 4> = SmallVec::new();
            for _ in 0..light_count {
                let light = vec3(&mut arena, 1.0, 1.0, 1.0);
                lights.push(light);
            }
            let root = arena.insert(Node::Lighting {
                model,
                diffuse,
                specular,
                normal,
                view_direction: view,
                lights,
            });
            let wgsl =
                fragment_shader(&format!("lighting_{model}_{light_count}"), root, arena);
            assert!(wgsl.contains("tsl_lighting( "), "{wgsl}");
        }
    }
}

/// `Node::Pbr` with and without the optional environment / occlusion inputs.
#[test]
fn pbr_node_variants_validate() {
    // Minimal: diffuse + metalness + roughness + normal + view direction.
    let mut arena = NodeArena::new();
    let diffuse = vec3(&mut arena, 1.0, 1.0, 1.0);
    let metalness = float(&mut arena, 0.0);
    let roughness = float(&mut arena, 0.5);
    let normal = vec3(&mut arena, 0.0, 1.0, 0.0);
    let view = vec3(&mut arena, 0.0, 0.0, 1.0);
    let emissive = vec3(&mut arena, 0.0, 0.0, 0.0);
    let root = arena.insert(Node::Pbr {
        diffuse,
        metalness,
        roughness,
        normal,
        view_direction: view,
        emissive,
        environment: None,
        occlusion: None,
    });
    let wgsl = fragment_shader("pbr_minimal", root, arena);
    assert!(wgsl.contains("tsl_pbr( "), "{wgsl}");

    // Full: with environment and occlusion.
    let mut arena = NodeArena::new();
    let diffuse = vec3(&mut arena, 1.0, 1.0, 1.0);
    let metalness = float(&mut arena, 0.0);
    let roughness = float(&mut arena, 0.5);
    let normal = vec3(&mut arena, 0.0, 1.0, 0.0);
    let view = vec3(&mut arena, 0.0, 0.0, 1.0);
    let emissive = vec3(&mut arena, 0.0, 0.0, 0.0);
    let environment = vec3(&mut arena, 0.1, 0.1, 0.1);
    let occlusion = float(&mut arena, 1.0);
    let root = arena.insert(Node::Pbr {
        diffuse,
        metalness,
        roughness,
        normal,
        view_direction: view,
        emissive,
        environment: Some(environment),
        occlusion: Some(occlusion),
    });
    let wgsl = fragment_shader("pbr_full", root, arena);
    assert!(wgsl.contains("tsl_pbr( "), "{wgsl}");
}

/// `Node::Fog` in linear and exponential-squared modes.
#[test]
fn fog_node_variants_validate() {
    for exp2 in [false, true] {
        let mut arena = NodeArena::new();
        let color = vec3(&mut arena, 0.5, 0.5, 0.5);
        let density = float(&mut arena, 0.05);
        let far = float(&mut arena, 100.0);
        let depth = float(&mut arena, 10.0);
        let root = arena.insert(Node::Fog {
            color,
            density,
            far: Some(far),
            depth,
            exp2,
        });
        let wgsl = fragment_shader(&format!("fog_node_{exp2}"), root, arena);
        assert!(wgsl.contains("tsl_fog( "), "{wgsl}");
    }
}

/// `Node::ToneMapping` with every mode (including the `None` pass-through).
#[test]
fn tone_mapping_node_modes_validate() {
    let modes = [
        ToneMappingMode::None,
        ToneMappingMode::Linear,
        ToneMappingMode::Reinhard,
        ToneMappingMode::Cineon,
        ToneMappingMode::AcesFilmic,
        ToneMappingMode::AgX,
        ToneMappingMode::Neutral,
    ];
    for mode in modes {
        let mut arena = NodeArena::new();
        let color = vec3(&mut arena, 0.5, 0.5, 0.5);
        let exposure = float(&mut arena, 1.0);
        let root = arena.insert(Node::ToneMapping {
            mode: mode.to_three_js(),
            color,
            exposure,
        });
        let wgsl = fragment_shader(&format!("tone_mapping_{:?}", mode), root, arena);
        assert!(wgsl.contains("tsl_tone_mapping( "), "{wgsl}");
    }
}

/// `Node::Skinning` (position and normal variants).
#[test]
fn skinning_node_variant_validate() {
    for is_normal in [false, true] {
        let mut arena = NodeArena::new();
        let bind_matrix = mat4(&mut arena, IDENTITY_4X4);
        let bind_matrix_inverse = mat4(&mut arena, IDENTITY_4X4);
        let bone_matrices = mat4(&mut arena, IDENTITY_4X4);
        let skin_weight = vec4(&mut arena, 1.0, 0.0, 0.0, 0.0);
        let skin_index = vec4(&mut arena, 0.0, 0.0, 0.0, 0.0);
        let input = vec3(&mut arena, 1.0, 2.0, 3.0);
        let root = arena.insert(Node::Skinning {
            bind_matrix,
            bind_matrix_inverse,
            bone_matrices,
            skin_weight,
            skin_index,
            input,
            is_normal,
        });
        let wgsl = fragment_shader(&format!("skinning_node_{is_normal}"), root, arena);
        assert!(wgsl.contains("tsl_skinning( "), "{wgsl}");
    }
}

/// `Node::Morph` with 0..=4 morph targets.
#[test]
fn morph_node_variant_validate() {
    for target_count in 0..5usize {
        let mut arena = NodeArena::new();
        let mut targets: SmallVec<NodeId, 4> = SmallVec::new();
        for _ in 0..target_count {
            let target = vec3(&mut arena, 1.0, 0.0, 0.0);
            targets.push(target);
        }
        let input = vec3(&mut arena, 0.0, 0.0, 0.0);
        let influences = vec4(&mut arena, 1.0, 0.0, 0.0, 0.0);
        let root = arena.insert(Node::Morph {
            input,
            targets,
            influences,
        });
        let wgsl = fragment_shader(&format!("morph_node_{target_count}"), root, arena);
        assert!(wgsl.contains("tsl_morph( "), "{wgsl}");
    }
}

// ---------------------------------------------------------------------------
// Category: functions & variables
// ---------------------------------------------------------------------------

/// User function calls (`FunctionBody::Wgsl` and `FunctionBody::Node`).
#[test]
fn function_call_validate() {
    // WGSL body.
    let mut arena = NodeArena::new();
    let arg = float(&mut arena, 2.0);
    let call = arena.insert(Node::Call {
        function: FunctionId(0),
        args: vec![arg],
    });
    let shader = Shader::new("call_wgsl".to_owned(), call, call, arena);
    let mut builder = NodeBuilder::new(&shader.arena);
    builder
        .context
        .function_definition(
            FunctionId(0),
            "double_it",
            vec![FunctionParam::new("x".to_owned(), UniformType::F32, VarId(0))],
            UniformType::F32,
            FunctionBody::Wgsl("return x * 2.0;".to_owned()),
        )
        .expect("define function");
    let compiled = builder.build(&shader).expect("build");
    assert_valid(&compiled.module);
    assert!(
        compiled.module.contains("fn double_it( "),
        "{}",
        compiled.module
    );

    // Node body.
    let mut arena = NodeArena::new();
    let arg = float(&mut arena, 2.0);
    let call = arena.insert(Node::Call {
        function: FunctionId(0),
        args: vec![arg],
    });
    let shader = Shader::new("call_node".to_owned(), call, call, arena);
    let mut builder = NodeBuilder::new(&shader.arena);
    builder
        .context
        .function_definition(
            FunctionId(0),
            "double_it",
            vec![FunctionParam::new("x".to_owned(), UniformType::F32, VarId(0))],
            UniformType::F32,
            FunctionBody::Node(arg),
        )
        .expect("define function");
    let compiled = builder.build(&shader).expect("build");
    assert_valid(&compiled.module);
    assert!(
        compiled.module.contains("return 2.0;"),
        "{}",
        compiled.module
    );

    // Multi-argument function.
    let mut arena = NodeArena::new();
    let a = float(&mut arena, 1.0);
    let b = float(&mut arena, 2.0);
    let call = arena.insert(Node::Call {
        function: FunctionId(0),
        args: vec![a, b],
    });
    let shader = Shader::new("call_multi".to_owned(), call, call, arena);
    let mut builder = NodeBuilder::new(&shader.arena);
    builder
        .context
        .function_definition(
            FunctionId(0),
            "add_scaled",
            vec![
                FunctionParam::new("x".to_owned(), UniformType::F32, VarId(0)),
                FunctionParam::new("y".to_owned(), UniformType::F32, VarId(1)),
            ],
            UniformType::F32,
            FunctionBody::Wgsl("return x + y * 2.0;".to_owned()),
        )
        .expect("define function");
    let compiled = builder.build(&shader).expect("build");
    assert_valid(&compiled.module);
}

/// Variable references (`Node::Var`): local and module-scope.
#[test]
fn var_validate() {
    // Local variable.
    let mut arena = NodeArena::new();
    let init = float(&mut arena, 1.0);
    let var = arena.insert(Node::Var(VarId(0)));
    let root = add(&mut arena, var, init);
    let shader = Shader::new("var_local".to_owned(), root, root, arena);
    let mut builder = NodeBuilder::new(&shader.arena);
    builder
        .context
        .var_from_node(
            VarId(0),
            Some("v"),
            UniformType::F32,
            Some(init),
            false,
            false,
            None,
            None,
        )
        .expect("declare var");
    let compiled = builder.build(&shader).expect("build");
    assert_valid(&compiled.module);
    assert!(
        compiled.module.contains("var v : f32 = 1.0;"),
        "{}",
        compiled.module
    );

    // Module-scope variable.
    let mut arena = NodeArena::new();
    let init = float(&mut arena, 1.0);
    let var = arena.insert(Node::Var(VarId(0)));
    let shader = Shader::new("var_module".to_owned(), var, var, arena);
    let mut builder = NodeBuilder::new(&shader.arena);
    builder
        .context
        .var_from_node(
            VarId(0),
            Some("g"),
            UniformType::F32,
            Some(init),
            false,
            false,
            Some("private"),
            None,
        )
        .expect("declare var");
    let compiled = builder.build(&shader).expect("build");
    assert_valid(&compiled.module);
    assert!(
        compiled.module.contains("var<private> g : f32;"),
        "{}",
        compiled.module
    );
}

// ---------------------------------------------------------------------------
// Category: composed math free functions
// ---------------------------------------------------------------------------

/// Every composed (multi-node) math free function emits valid WGSL.
#[test]
fn composed_math_functions_validate() {
    let names = [
        "length_sq", "negate", "one_minus", "reciprocal", "trunc", "radians",
        "degrees", "saturate", "cbrt", "pow2", "pow3", "pow4", "asinh",
        "acosh", "atanh", "difference", "mix", "clamp", "faceforward",
        "min_many", "max_many", "vec3_from_vec2", "vec4_from_vec3",
        "mat3_cols", "mat4_cols", "color_rgb", "pi", "two_pi", "half_pi",
        "epsilon", "infinity_node",
    ];
    for name in names {
        let mut arena = NodeArena::new();
        let x = float(&mut arena, 0.5);
        let y = float(&mut arena, 0.25);
        let z = float(&mut arena, 0.75);
        let one = float(&mut arena, 1.0);
        // `acosh` requires its argument >= 1 (`sqrt(x^2 - 1)`); naga
        // constant-folds `acosh(0.5)` into `sqrt(-0.75)` and rejects it.
        let acosh_input = add(&mut arena, x, one);
        let v2 = vec2(&mut arena, 1.0, 2.0);
        let v3 = vec3(&mut arena, 1.0, 2.0, 3.0);
        let root = match name {
            "length_sq" => length_sq(&mut arena, v3),
            "negate" => negate(&mut arena, x),
            "one_minus" => one_minus(&mut arena, x),
            "reciprocal" => reciprocal(&mut arena, x),
            "trunc" => trunc(&mut arena, x),
            "radians" => radians(&mut arena, x),
            "degrees" => degrees(&mut arena, x),
            "saturate" => saturate(&mut arena, x),
            "cbrt" => cbrt(&mut arena, x),
            "pow2" => pow2(&mut arena, x),
            "pow3" => pow3(&mut arena, x),
            "pow4" => pow4(&mut arena, x),
            "asinh" => asinh(&mut arena, x),
            "acosh" => acosh(&mut arena, acosh_input),
            "atanh" => atanh(&mut arena, x),
            "difference" => difference(&mut arena, x, y),
            "mix" => mix(&mut arena, x, y, z),
            "clamp" => clamp(&mut arena, x, y, z),
            "faceforward" => faceforward(&mut arena, v3, v3, v3),
            "min_many" => min_many(&mut arena, &[x, y, z]),
            "max_many" => max_many(&mut arena, &[x, y, z]),
            "vec3_from_vec2" => vec3_from_vec2(&mut arena, v2, z),
            "vec4_from_vec3" => vec4_from_vec3(&mut arena, v3, z),
            "mat3_cols" => {
                let m = mat3_cols(&mut arena, v3, v3, v3);
                mat3_mul_vec3_node(&mut arena, m, v3)
            }
            "mat4_cols" => {
                let v4 = vec4(&mut arena, 1.0, 0.0, 0.0, 1.0);
                let m = mat4_cols(&mut arena, v4, v4, v4, v4);
                mat4_mul_vec4(&mut arena, m, v4)
            }
            "color_rgb" => color_rgb(&mut arena, 1.0, 0.5, 0.25),
            "pi" => pi(&mut arena),
            "two_pi" => two_pi(&mut arena),
            "half_pi" => half_pi(&mut arena),
            "epsilon" => epsilon(&mut arena),
            _ => infinity_node(&mut arena),
        };
        fragment_shader(&format!("composed_{name}"), root, arena);
    }
}

/// Transform helpers (direction / normal / orthonormal basis / bitangent).
#[test]
fn transform_functions_validate() {
    let mut arena = NodeArena::new();
    let m4 = mat4(&mut arena, IDENTITY_4X4);
    let m3 = mat3(&mut arena, IDENTITY_3X3);
    let v3 = vec3(&mut arena, 1.0, 2.0, 3.0);
    // Non-parallel tangent with a non-zero handedness: `bitangent` normalizes
    // `cross(normal, tangent.xyz) * tangent.w`, which is a zero vector when the
    // inputs are parallel or `w == 0` (naga constant-folds and rejects it).
    let v4 = vec4(&mut arena, 1.0, 0.0, 0.0, 1.0);

    let td = transform_direction(&mut arena, v3, m4);
    let td3 = transform_direction3(&mut arena, v3, m3);
    let tn = transform_normal(&mut arena, v3, m4);
    let tnv = transform_normal_by_view_matrix(&mut arena, v3, m4);
    let tni = transform_normal_by_inverse_view_matrix(&mut arena, v3, m4);
    let ob = orthonormal_basis(&mut arena, v3);
    let bt = bitangent(&mut arena, v3, v4);
    // `orthonormal_basis` returns a mat3; reduce it to a vec3 so it can be
    // folded with the other vec3 results.
    let ob_v = mat3_mul_vec3_node(&mut arena, ob, v3);

    let root = fold(&mut arena, &[td, td3, tn, tnv, tni, ob_v, bt]);
    fragment_shader("transform_functions", root, arena);
}

/// Curve helpers (parabola, gain, pcurve, sinc).
///
/// `gain` drives `select` with `step(x, 0.5)`, a `f32`; the emitter wraps it in
/// `to_bool` (`!= 0.0`) so naga accepts the `select` condition.
#[test]
fn curve_functions_validate() {
    let mut arena = NodeArena::new();
    let x = float(&mut arena, 0.5);
    let k = float(&mut arena, 0.25);
    let a = float(&mut arena, 0.1);
    let b = float(&mut arena, 0.9);

    let p = parabola(&mut arena, x, k);
    let g = gain(&mut arena, x, k);
    let pc = pcurve(&mut arena, x, a, b);
    let s = sinc(&mut arena, x, k);
    let root = fold(&mut arena, &[p, g, pc, s]);
    let wgsl = fragment_shader("curve_functions", root, arena);
    assert!(wgsl.contains("select( "), "{wgsl}");
    assert!(wgsl.contains("!= 0.0"), "{wgsl}");
}

/// Noise helpers (`rand`, `hash`, `perlin_noise`, `tri_noise_3d`, `snoise`,
/// `snoise_vec3`).
///
/// Each noise function is compiled in its **own** shader. The emitter hoists
/// shared subexpressions into `let` bindings (CSE), so the simplex-noise DAGs
/// (~10 levels of 3-5× sharing) emit linear-sized WGSL instead of inlining to
/// >1 GiB.
#[test]
fn noise_functions_validate() {
    let cases: [(&str, fn(&mut NodeArena) -> NodeId); 6] = [
        ("rand", |arena| {
            let v2 = vec2(arena, 0.5, 0.25);
            rand(arena, v2)
        }),
        ("hash", |arena| {
            let seed = uint(arena, 42);
            hash(arena, seed)
        }),
        ("perlin_noise", |arena| {
            let v3 = vec3(arena, 0.5, 0.25, 0.75);
            perlin_noise(arena, v3)
        }),
        ("tri_noise_3d", |arena| {
            let v3 = vec3(arena, 0.5, 0.25, 0.75);
            let speed = float(arena, 1.0);
            let time = float(arena, 0.5);
            tri_noise_3d(arena, v3, speed, time)
        }),
        ("snoise", |arena| {
            let v3 = vec3(arena, 0.5, 0.25, 0.75);
            snoise(arena, v3)
        }),
        ("snoise_vec3", |arena| {
            let v3 = vec3(arena, 0.5, 0.25, 0.75);
            snoise_vec3(arena, v3)
        }),
    ];
    for (name, build) in cases {
        let mut arena = NodeArena::new();
        let root = build(&mut arena);
        let wgsl = fragment_shader(&format!("noise_{name}"), root, arena);
        assert!(wgsl.contains("@fragment"), "{name}: {wgsl}");
        // The simplex DAGs must be hoisted, not inlined exponentially.
        if name.starts_with("snoise") {
            assert!(
                wgsl.contains("let tsl_tmp_"),
                "{name}: shared subexpressions must be hoisted:\n{wgsl}"
            );
            assert!(
                wgsl.len() < 256 * 1024,
                "{name}: WGSL is {} bytes (expected hoisted, linear-sized output)",
                wgsl.len()
            );
        }
    }
}

/// `snoise` / `snoise_vec3` DAG structure **and** emitted WGSL.
///
/// The simplex-noise DAGs have ~10 levels of 3-5× shared subexpressions. The
/// emitter memoizes snippets and hoists shared nodes into `let` bindings, so
/// the emitted WGSL is linear-sized and naga-valid (previously it inlined to
/// >1 GiB and aborted the allocator).
#[test]
fn snoise_dag_structure_validate() {
    let cases: [(&str, fn(&mut NodeArena) -> NodeId, NodeType); 2] = [
        (
            "snoise",
            |arena| {
                let v3 = vec3(arena, 0.5, 0.25, 0.75);
                snoise(arena, v3)
            },
            NodeType::Float,
        ),
        (
            "snoise_vec3",
            |arena| {
                let v3 = vec3(arena, 0.5, 0.25, 0.75);
                snoise_vec3(arena, v3)
            },
            NodeType::Vec3,
        ),
    ];

    for (name, build, expected) in cases {
        // The DAG is acyclic and fully type-inferable.
        let mut arena = NodeArena::new();
        let root = build(&mut arena);
        assert!(arena.validate().is_ok(), "{name}: DAG must be acyclic");
        assert!(arena.is_dag(), "{name}: DAG must be acyclic");
        assert!(arena.topo_sort().is_ok(), "{name}: topo sort");
        let ty = arena.node_type(root).expect("{name}: type inference");
        assert_eq!(ty, expected, "{name}: result type");

        // Construction is deterministic (same node count, same root type).
        let mut arena2 = NodeArena::new();
        let root2 = build(&mut arena2);
        assert_eq!(
            arena.len(),
            arena2.len(),
            "{name}: deterministic node count"
        );
        assert_eq!(
            arena.node_type(root),
            arena2.node_type(root2),
            "{name}: deterministic type"
        );

        // The emitted WGSL is hoisted (linear-sized) and naga-valid.
        let wgsl = fragment_shader(&format!("snoise_dag_{name}"), root, arena);
        assert!(
            wgsl.contains("let tsl_tmp_"),
            "{name}: shared subexpressions must be hoisted:\n{wgsl}"
        );
        assert!(
            wgsl.len() < 256 * 1024,
            "{name}: WGSL is {} bytes (expected hoisted, linear-sized output)",
            wgsl.len()
        );
    }
}

/// Every [`NodeMath`] trait method emits valid WGSL.
///
/// The trait methods allocate into the thread-local global arena (they cannot
/// take an arena argument), so the expression is built with the trait methods
/// and then compiled from the drained arena. Matrix-producing methods
/// (`transpose`, `determinant`, `inverse`) are applied to a `mat4` and reduced
/// through `determinant` so they can be folded into the vec4 tree.
#[test]
fn node_math_trait_validate() {
    // Build the expression with the trait methods (global arena). The vector
    // operand stays inside [-1, 1] so naga's constant folding of asin/acos
    // does not reject it.
    let v = with_global_arena(|arena| vec3(arena, 0.5, 0.25, 0.75));
    let m = with_global_arena(|arena| mat4(arena, IDENTITY_4X4));
    // `acosh` requires its argument >= 1 (`sqrt(x^2 - 1)`); the asin/acos-safe
    // operand above would constant-fold to `sqrt(-0.75)`.
    let acosh_v = with_global_arena(|arena| vec3(arena, 2.0, 1.5, 1.25));
    let nodes = [
        v.sin(), v.cos(), v.tan(), v.asin(), v.acos(), v.atan(), v.sinh(),
        v.cosh(), v.tanh(), v.exp(), v.exp2(), v.log(), v.log2(), v.sqrt(),
        v.inversesqrt(), v.abs(), v.sign(), v.floor(), v.ceil(), v.fract(),
        v.round(), v.normalize(), v.length(), v.length_sq(), v.negate(),
        v.one_minus(), v.reciprocal(), v.trunc(), v.radians(), v.degrees(),
        v.saturate(), v.cbrt(), v.pow2(), v.pow3(), v.pow4(), v.asinh(),
        acosh_v.acosh(), v.atanh(), v.dot(v), v.cross(v), v.distance(v),
        v.reflect(v), v.pow(v), NodeMath::min(v, v), NodeMath::max(v, v),
        v.step(v), v.mix(v, v), NodeMath::clamp(v, v, v), v.smoothstep(v, v),
        v.add(v), v.sub(v), v.mul(v), v.div(v), v.rem(v),
    ];
    let transposed = m.transpose();
    let inverted = m.inverse();
    let m_det = m.determinant();

    // Drain the global arena and compile the expression locally.
    let mut arena = drain_global_arena();
    let transpose_det = determinant_mat4(&mut arena, transposed);
    let inverse_det = determinant_mat4(&mut arena, inverted);
    let mut level: Vec<NodeId> = nodes
        .iter()
        .map(|node| to_vec4(&mut arena, *node))
        .collect();
    level.push(to_vec4(&mut arena, transpose_det));
    level.push(to_vec4(&mut arena, inverse_det));
    level.push(to_vec4(&mut arena, m_det));
    while level.len() > 1 {
        let mut next = Vec::with_capacity((level.len() + 1) / 2);
        for pair in level.chunks(2) {
            next.push(if pair.len() == 2 {
                add(&mut arena, pair[0], pair[1])
            } else {
                pair[0]
            });
        }
        level = next;
    }
    let wgsl = compile("node_math_trait", level[0], level[0], arena);
    assert_valid(&wgsl);
}

// ---------------------------------------------------------------------------
// Category: pbr node_math helpers
// ---------------------------------------------------------------------------

/// The arena-passing PBR node-math helpers emit valid WGSL.
#[test]
fn pbr_node_math_helpers_validate() {
    use three_tsl::pbr_nodes::node_math;

    let mut arena = NodeArena::new();
    let a = float(&mut arena, 0.5);
    let b = float(&mut arena, 0.25);
    let c = float(&mut arena, 0.75);
    let v3 = vec3(&mut arena, 1.0, 2.0, 3.0);

    let splat3 = node_math::vec3_splat(&mut arena, a);
    let splat2 = node_math::vec2_splat(&mut arena, a);
    let max3 = node_math::max3(&mut arena, a, b, c);
    let sx = node_math::swizzle_x(&mut arena, v3);
    let sy = node_math::swizzle_y(&mut arena, v3);
    let sz = node_math::swizzle_z(&mut arena, v3);
    let gt = node_math::greater_than(&mut arena, a, b);
    let ge = node_math::greater_than_equal(&mut arena, a, b);
    let lt = node_math::less_than(&mut arena, a, b);
    let le = node_math::less_than_equal(&mut arena, a, b);
    let rec709 = node_math::xyz_to_rec709_node(&mut arena);
    let lambert = node_math::brdf_lambert_node(&mut arena, v3);
    let dggx = node_math::d_ggx_node(&mut arena, a, b);
    let vggx = node_math::v_ggx_smith_correlated_node(&mut arena, a, b, c);
    let fschlick = node_math::f_schlick_node(&mut arena, v3, a, b);
    let rec709_v = mat3_mul_vec3_node(&mut arena, rec709, v3);
    let splat2_v4 = to_vec4(&mut arena, splat2);
    let splat3_4 = to_vec4(&mut arena, splat3);
    let max3_4 = to_vec4(&mut arena, max3);
    let sx_4 = to_vec4(&mut arena, sx);
    let sy_4 = to_vec4(&mut arena, sy);
    let sz_4 = to_vec4(&mut arena, sz);
    let gt_4 = to_vec4(&mut arena, gt);
    let ge_4 = to_vec4(&mut arena, ge);
    let lt_4 = to_vec4(&mut arena, lt);
    let le_4 = to_vec4(&mut arena, le);
    let lambert_4 = to_vec4(&mut arena, lambert);
    let dggx_4 = to_vec4(&mut arena, dggx);
    let vggx_4 = to_vec4(&mut arena, vggx);
    let fschlick_4 = to_vec4(&mut arena, fschlick);
    let rec709_v_4 = to_vec4(&mut arena, rec709_v);

    let root = fold(
        &mut arena,
        &[
            splat3_4, splat2_v4, max3_4, sx_4, sy_4, sz_4, gt_4, ge_4, lt_4, le_4,
            lambert_4, dggx_4, vggx_4, fschlick_4, rec709_v_4,
        ],
    );
    fragment_shader("pbr_node_math", root, arena);
}

// ---------------------------------------------------------------------------
// Category: blend modes & color space
// ---------------------------------------------------------------------------

/// Blend-mode node helpers emit valid WGSL.
#[test]
fn blend_nodes_validate() {
    // All components are strictly inside (0, 1): the dodge / burn / color
    // operators divide by `blend` / `1 - blend` / `out_alpha`, and naga
    // constant-folds a zero denominator into an infinite float literal.
    let mut arena = NodeArena::new();
    let base = vec4(&mut arena, 0.5, 0.5, 0.5, 0.5);
    let blend = vec4(&mut arena, 0.25, 0.25, 0.25, 0.25);

    let burn = blend_burn_node(&mut arena, base, blend);
    let dodge = blend_dodge_node(&mut arena, base, blend);
    let screen = blend_screen_node(&mut arena, base, blend);
    let overlay = blend_overlay_node(&mut arena, base, blend);
    let color = blend_color_node(&mut arena, base, blend);

    let burn_4 = to_vec4(&mut arena, burn);
    let dodge_4 = to_vec4(&mut arena, dodge);
    let screen_4 = to_vec4(&mut arena, screen);
    let overlay_4 = to_vec4(&mut arena, overlay);
    let root = fold(&mut arena, &[burn_4, dodge_4, screen_4, overlay_4, color]);
    fragment_shader("blend_nodes", root, arena);
}

/// Color-space conversion nodes emit valid WGSL.
#[test]
fn color_space_nodes_validate() {
    // working -> sRGB
    let mut arena = NodeArena::new();
    let input = vec4(&mut arena, 0.5, 0.5, 0.5, 1.0);
    let root = working_to_color_space(input, ColorSpace::SRGB)
        .build(&mut arena, ColorSpace::SRGB);
    fragment_shader("color_space_working_to_srgb", root, arena);

    // sRGB -> working
    let mut arena = NodeArena::new();
    let input = vec4(&mut arena, 0.5, 0.5, 0.5, 1.0);
    let root = color_space_to_working(input, ColorSpace::SRGB)
        .build(&mut arena, ColorSpace::LINEAR_SRGB);
    fragment_shader("color_space_srgb_to_working", root, arena);

    // explicit source -> target
    let mut arena = NodeArena::new();
    let input = vec4(&mut arena, 0.5, 0.5, 0.5, 1.0);
    let root = convert_color_space_node(input, ColorSpace::SRGB, ColorSpace::LINEAR_SRGB)
        .build(&mut arena, ColorSpace::LINEAR_SRGB);
    fragment_shader("color_space_convert", root, arena);

    // NoColorSpace is a pass-through.
    let mut arena = NodeArena::new();
    let input = vec4(&mut arena, 0.5, 0.5, 0.5, 1.0);
    let root = convert_color_space_node(input, ColorSpace::NO_COLOR_SPACE, ColorSpace::SRGB)
        .build(&mut arena, ColorSpace::SRGB);
    fragment_shader("color_space_passthrough", root, arena);
}

// ---------------------------------------------------------------------------
// Category: builders
// ---------------------------------------------------------------------------

/// The `pbr()` builder with every optional field emits valid WGSL.
#[test]
fn pbr_builder_validate() {
    let mut arena = NodeArena::new();
    let root = pbr()
        .diffuse_color(vec3(&mut arena, 1.0, 1.0, 1.0))
        .metalness(float(&mut arena, 0.0))
        .roughness(float(&mut arena, 0.5))
        .normal(normal_view(&mut arena))
        .view_direction(view_direction(&mut arena))
        .emissive(vec3(&mut arena, 0.0, 0.0, 0.0))
        .environment(vec3(&mut arena, 0.1, 0.1, 0.1))
        .occlusion(float(&mut arena, 1.0))
        .into_node(&mut arena);
    fragment_shader("pbr_builder", root, arena);

    // `build()` returns the description; `to_node` materialises it.
    let mut arena = NodeArena::new();
    let description = pbr()
        .diffuse_color(vec3(&mut arena, 1.0, 1.0, 1.0))
        .metalness(float(&mut arena, 0.0))
        .roughness(float(&mut arena, 0.5))
        .normal(normal_view(&mut arena))
        .view_direction(view_direction(&mut arena))
        .emissive(vec3(&mut arena, 0.0, 0.0, 0.0))
        .build();
    assert!(description.is_complete());
    description.validate().expect("complete PBR description");
    let root = description.to_node(&mut arena);
    fragment_shader("pbr_builder_to_node", root, arena);
}

/// The `lighting()` builder with every lighting model emits valid WGSL.
#[test]
fn lighting_builder_validate() {
    for model in [
        LightingModel::Lambert,
        LightingModel::Phong,
        LightingModel::Physical,
    ] {
        let mut arena = NodeArena::new();
        let root = lighting()
            .model(model)
            .diffuse(vec3(&mut arena, 1.0, 1.0, 1.0))
            .specular(vec3(&mut arena, 0.04, 0.04, 0.04))
            .normal(normal_view(&mut arena))
            .view_direction(view_direction(&mut arena))
            .light(vec3(&mut arena, 1.0, 1.0, 1.0))
            .into_node(&mut arena);
        let wgsl = fragment_shader(&format!("lighting_builder_{model:?}"), root, arena);
        assert!(wgsl.contains("tsl_lighting( "), "{wgsl}");
    }
}

/// The `fog()` builder: linear and exp2 models, plus the node-level
/// `factor` / `build_rgb` / `emit_wgsl` surface and the height-fog factor.
#[test]
fn fog_builder_validate() {
    // Linear fog via the builder.
    let mut arena = NodeArena::new();
    let input = vec4(&mut arena, 0.5, 0.5, 0.5, 1.0);
    let root = fog()
        .color(vec3(&mut arena, 0.5, 0.5, 0.5))
        .near(float(&mut arena, 1.0))
        .far(float(&mut arena, 100.0))
        .build(&mut arena, input)
        .expect("linear fog");
    fragment_shader("fog_builder_linear", root, arena);

    // Exp2 fog via the builder.
    let mut arena = NodeArena::new();
    let input = vec4(&mut arena, 0.5, 0.5, 0.5, 1.0);
    let root = fog()
        .color(vec3(&mut arena, 0.5, 0.5, 0.5))
        .density(float(&mut arena, 0.05))
        .build(&mut arena, input)
        .expect("exp2 fog");
    fragment_shader("fog_builder_exp2", root, arena);

    // `FogNode` surface: factor, build_rgb, emit_wgsl, validate.
    let mut arena = NodeArena::new();
    let color = vec3(&mut arena, 0.5, 0.5, 0.5);
    let near = float(&mut arena, 1.0);
    let far = float(&mut arena, 100.0);
    let node = FogNode::new(color, near, far);
    let input = vec4(&mut arena, 0.5, 0.5, 0.5, 1.0);
    let factor = node.factor(&mut arena);
    let root = node.build_rgb(&mut arena, input);
    let wgsl = node.emit_wgsl(&arena);
    assert_valid(&wgsl);
    node.validate(&arena).expect("fog node validate");
    let root = fold(&mut arena, &[factor, root]);
    fragment_shader("fog_node_factor", root, arena);

    // `FogExp2Node` surface.
    let mut arena = NodeArena::new();
    let color = vec3(&mut arena, 0.5, 0.5, 0.5);
    let density = float(&mut arena, 0.05);
    let node = FogExp2Node::new(color, density);
    let input = vec4(&mut arena, 0.5, 0.5, 0.5, 1.0);
    let factor = node.factor(&mut arena);
    let root = node.build_rgb(&mut arena, input);
    let wgsl = node.emit_wgsl(&arena);
    assert_valid(&wgsl);
    node.validate(&arena).expect("fog exp2 node validate");
    let root = fold(&mut arena, &[factor, root]);
    fragment_shader("fog_exp2_node_factor", root, arena);

    // Height fog factor node.
    let mut arena = NodeArena::new();
    let density = float(&mut arena, 0.05);
    let height = float(&mut arena, 100.0);
    let root = exponential_height_fog_factor_node(&mut arena, density, height);
    fragment_shader("fog_height_factor", root, arena);

    // Node factories: view_z_node, range_fog_factor_node, density_fog_factor_node,
    // fog_mix_node, fog_rgba_node.
    let mut arena = NodeArena::new();
    let view_z = view_z_node(&mut arena);
    let near = float(&mut arena, 1.0);
    let far = float(&mut arena, 100.0);
    let range = range_fog_factor_node(&mut arena, near, far);
    let density = float(&mut arena, 0.05);
    let dens = density_fog_factor_node(&mut arena, density);
    let input = vec4(&mut arena, 0.5, 0.5, 0.5, 1.0);
    let fog_color = vec3(&mut arena, 0.5, 0.5, 0.5);
    let mix = fog_mix_node(&mut arena, input, fog_color, range);
    let rgba = fog_rgba_node(&mut arena, input, fog_color, dens);
    let view_z_4 = to_vec4(&mut arena, view_z);
    let range_4 = to_vec4(&mut arena, range);
    let dens_4 = to_vec4(&mut arena, dens);
    let mix_4 = to_vec4(&mut arena, mix);
    let root = fold(&mut arena, &[view_z_4, range_4, dens_4, mix_4, rgba]);
    fragment_shader("fog_node_factories", root, arena);

    // Convenience wrappers (input comes first).
    let mut arena = NodeArena::new();
    let input = vec4(&mut arena, 0.5, 0.5, 0.5, 1.0);
    let fog_color = vec3(&mut arena, 0.5, 0.5, 0.5);
    let near = float(&mut arena, 1.0);
    let far = float(&mut arena, 100.0);
    let root = fog_linear(&mut arena, input, fog_color, near, far);
    fragment_shader("fog_linear_wrapper", root, arena);

    let mut arena = NodeArena::new();
    let input = vec4(&mut arena, 0.5, 0.5, 0.5, 1.0);
    let fog_color = vec3(&mut arena, 0.5, 0.5, 0.5);
    let density = float(&mut arena, 0.05);
    let root = fog_exp2(&mut arena, input, fog_color, density);
    fragment_shader("fog_exp2_wrapper", root, arena);

    // Standalone WGSL emitters.
    let wgsl = fog_linear_wgsl([0.5, 0.5, 0.5], 1.0, 100.0);
    assert_valid(&wgsl);
    let wgsl = fog_exp2_wgsl([0.5, 0.5, 0.5], 0.05);
    assert_valid(&wgsl);
}

/// The `tone_mapping()` builder emits valid WGSL.
///
/// `AgX` is intentionally absent from the **builder** loop: the builder inlines
/// the operator, and AgX's shared sub-expression DAG expands exponentially
/// without WGSL-level CSE (the emitter memoizes snippets but does not hoist
/// them into `let` bindings). AgX is exercised through the `Node::ToneMapping`
/// polyfill variant in [`tone_mapping_node_modes_validate`] instead.
#[test]
fn tone_mapping_builder_validate() {
    let builder_modes = [
        ToneMappingMode::None,
        ToneMappingMode::Linear,
        ToneMappingMode::Reinhard,
        ToneMappingMode::Cineon,
        ToneMappingMode::AcesFilmic,
        ToneMappingMode::Neutral,
    ];
    for mode in builder_modes {
        let mut arena = NodeArena::new();
        let input = vec4(&mut arena, 0.5, 0.5, 0.5, 1.0);
        let root = tone_mapping()
            .mode(mode)
            .exposure(float(&mut arena, 1.0))
            .build(&mut arena, input)
            .expect("tone mapping");
        fragment_shader(&format!("tone_mapping_builder_{:?}", mode), root, arena);
    }

    // `ToneMappingNode::emit_wgsl` standalone modules (one per mode, incl. AgX).
    let all_modes = [
        ToneMappingMode::None,
        ToneMappingMode::Linear,
        ToneMappingMode::Reinhard,
        ToneMappingMode::Cineon,
        ToneMappingMode::AcesFilmic,
        ToneMappingMode::AgX,
        ToneMappingMode::Neutral,
    ];
    for mode in all_modes {
        let node = ToneMappingNode::new(mode, NodeId(0));
        let wgsl = node.emit_wgsl();
        assert_valid(&wgsl);
        node.validate().expect("standalone tone mapping");
    }

    // The standalone operator library is a valid (entry-point-free) module.
    let library = tone_mapping_wgsl_library();
    let _ = validate_wgsl(&library).expect("tone mapping library must validate");
}

/// The `skinning()` builder with normal / tangent / previous-data flags.
#[test]
fn skinning_builder_validate() {
    let configurations = [
        skinning().bone_matrices(vec![Matrix4::IDENTITY]).build(),
        skinning()
            .bone_matrices(vec![Matrix4::IDENTITY, Matrix4::IDENTITY])
            .bind_matrix(Matrix4::IDENTITY)
            .bind_matrix_inverse(Matrix4::IDENTITY)
            .has_normal(true)
            .build(),
        skinning()
            .bone_matrices(vec![Matrix4::IDENTITY])
            .has_normal(true)
            .has_tangent(true)
            .build(),
        skinning()
            .bone_matrices(vec![Matrix4::IDENTITY])
            .needs_previous_data(true)
            .build(),
    ];
    for (index, node) in configurations.into_iter().enumerate() {
        let wgsl = node.emit_wgsl();
        assert_valid(&wgsl);
        node.validate()
            .unwrap_or_else(|error| panic!("skinning {index}: {error}"));
    }
}

/// The `morph()` builder with normals, relative targets and vertex data count.
#[test]
fn morph_builder_validate() {
    let configurations = [
        morph()
            .position([0.0, 0.0, 0.0])
            .morph_positions(vec![[1.0, 0.0, 0.0]])
            .influences(vec![1.0])
            .build(),
        morph()
            .position([0.0, 0.0, 0.0])
            .normal([0.0, 1.0, 0.0])
            .morph_positions(vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
            .morph_normals(vec![[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
            .influences(vec![0.5, 0.5])
            .build(),
        morph()
            .position([0.0, 0.0, 0.0])
            .morph_positions(vec![[1.0, 0.0, 0.0]])
            .influences(vec![1.0])
            .morph_targets_relative(true)
            .build(),
        morph()
            .position([0.0, 0.0, 0.0])
            .morph_positions(vec![[1.0, 0.0, 0.0]])
            .influences(vec![1.0])
            .vertex_data_count(4)
            .width(2)
            .height(2)
            .build(),
    ];
    for (index, node) in configurations.into_iter().enumerate() {
        let wgsl = node.emit_wgsl();
        assert_valid(&wgsl);
        node.validate()
            .unwrap_or_else(|error| panic!("morph {index}: {error}"));
    }
}

/// The `batched_mesh()` builder emits valid WGSL.
#[test]
fn batched_mesh_builder_validate() {
    let configurations = [
        batched_mesh().build(),
        batched_mesh()
            .matrices(vec![Matrix4::IDENTITY, Matrix4::make_translation(1.0, 2.0, 3.0)])
            .batch_id(1)
            .position([1.0, 2.0, 3.0])
            .normal([0.0, 1.0, 0.0])
            .build(),
        batched_mesh()
            .matrices(vec![Matrix4::IDENTITY])
            .tangent(Some([1.0, 0.0, 0.0]))
            .needs_previous_data(true)
            .build(),
    ];
    for (index, node) in configurations.into_iter().enumerate() {
        let wgsl = node.emit_wgsl();
        assert_valid(&wgsl);
        node.validate()
            .unwrap_or_else(|error| panic!("batched_mesh {index}: {error}"));
    }
}

/// The `instanced_mesh()` / `instance()` builders emit valid WGSL.
#[test]
fn instanced_mesh_builder_validate() {
    let configurations = [
        instanced_mesh().build(),
        instanced_mesh()
            .instance_matrices(vec![Matrix4::IDENTITY, Matrix4::make_translation(1.0, 2.0, 3.0)])
            .instance_index(1)
            .position([1.0, 2.0, 3.0])
            .normal([0.0, 1.0, 0.0])
            .build(),
        instanced_mesh()
            .instance_matrices(vec![Matrix4::IDENTITY])
            .tangent(Some([1.0, 0.0, 0.0]))
            .instance_color(Some([1.0, 0.5, 0.25]))
            .build(),
        instance()
            .instance_matrices(vec![Matrix4::IDENTITY])
            .needs_previous_data(true)
            .build(),
    ];
    for (index, node) in configurations.into_iter().enumerate() {
        let wgsl = node.emit_wgsl();
        assert_valid(&wgsl);
        node.validate()
            .unwrap_or_else(|error| panic!("instanced_mesh {index}: {error}"));
    }
}

// ---------------------------------------------------------------------------
// Category: lighting nodes (CPU-side parity)
// ---------------------------------------------------------------------------

/// Every light kind evaluates through [`LightsNode`] without panicking and
/// produces finite CPU-side colours.
#[test]
fn lights_node_all_kinds_validate() {
    use three_tsl::lighting_nodes::{
        lambert_lighting_model, Light, LightKind, LightsNode, LightingContext,
    };

    let kinds = [
        LightKind::Ambient,
        LightKind::Hemisphere {
            ground_color: Color::new_rgb(0.5, 0.5, 0.5),
        },
        LightKind::Directional,
        LightKind::Point {
            distance: 10.0,
            decay: 2.0,
        },
        LightKind::Spot {
            distance: 10.0,
            angle: std::f32::consts::PI / 3.0,
            penumbra: 0.5,
            decay: 2.0,
        },
        LightKind::RectArea {
            width: 10.0,
            height: 10.0,
        },
        LightKind::LightProbe {
            sh: SphericalHarmonics3::default(),
        },
    ];

    for (index, kind) in kinds.into_iter().enumerate() {
        let light = Light::new(kind)
            .with_id(index as u32)
            .with_color(Color::new_rgb(1.0, 1.0, 1.0))
            .with_intensity(2.0)
            .with_matrix_world(Matrix4::make_translation(1.0, 2.0, 3.0));
        let mut lights_node = LightsNode::new();
        let _ = lights_node.set_lights(vec![light]);
        let mut context = LightingContext::new();
        context.normal_view = Vector3::new(0.0, 1.0, 0.0);
        context.view_direction = Vector3::new(0.0, 0.0, 1.0);
        let model = lambert_lighting_model();
        let outgoing = lights_node.setup(&mut context, &model);
        assert!(outgoing.r.is_finite(), "kind {index}: {outgoing:?}");
        assert!(outgoing.g.is_finite(), "kind {index}: {outgoing:?}");
        assert!(outgoing.b.is_finite(), "kind {index}: {outgoing:?}");
    }
}

// ---------------------------------------------------------------------------
// Category: uniforms & layout
// ---------------------------------------------------------------------------

/// Every numeric [`UniformType`] can be declared as a uniform and referenced
/// from the node graph, producing valid WGSL.
#[test]
fn all_uniform_types_validate() {
    // Scalar / vector / matrix types: reference the uniform node directly.
    //
    // `Ivec*` / `Uvec*` use the WGSL 2.0 spelling (`vec2<i32>` / `vec2<u32>`);
    // the legacy `ivec2` / `uvec2` names were removed from WGSL 2.0 and naga 31
    // rejects them with "no definition in scope".
    //
    // `bool` is not host-shareable, so it is packed into `u32` and referenced
    // as `( u != 0u )`.
    let numeric = [
        ("f32", UniformType::F32),
        ("i32", UniformType::I32),
        ("u32", UniformType::U32),
        ("vec2", UniformType::Vec2),
        ("vec3", UniformType::Vec3),
        ("vec4", UniformType::Vec4),
        ("ivec2", UniformType::Ivec2),
        ("ivec3", UniformType::Ivec3),
        ("ivec4", UniformType::Ivec4),
        ("uvec2", UniformType::Uvec2),
        ("uvec3", UniformType::Uvec3),
        ("uvec4", UniformType::Uvec4),
        ("mat2", UniformType::Mat2),
        ("mat3", UniformType::Mat3),
        ("mat4", UniformType::Mat4),
        ("color", UniformType::Color),
        ("bool", UniformType::Bool),
    ];
    for (name, ty) in numeric {
        let mut arena = NodeArena::new();
        let node = arena.insert(Node::Vec4([1.0, 2.0, 3.0, 1.0]));
        // Reduce matrices / integers to a vec4 colour.
        let root = match ty {
            UniformType::Mat2 => {
                let v = vec2(&mut arena, 1.0, 1.0);
                mul(&mut arena, node, v)
            }
            UniformType::Mat3 => {
                let v = vec3(&mut arena, 1.0, 1.0, 1.0);
                mat3_mul_vec3_node(&mut arena, node, v)
            }
            UniformType::Mat4 => {
                let v = vec4(&mut arena, 1.0, 1.0, 1.0, 1.0);
                mat4_mul_vec4(&mut arena, node, v)
            }
            UniformType::I32
            | UniformType::U32
            | UniformType::Ivec2
            | UniformType::Ivec3
            | UniformType::Ivec4
            | UniformType::Uvec2
            | UniformType::Uvec3
            | UniformType::Uvec4 => to_vec4(&mut arena, node),
            _ => node,
        };
        let shader = Shader::new(name.to_owned(), root, root, arena);
        let mut builder = NodeBuilder::new(&shader.arena);
        builder
            .context
            .uniform_from_node(node, ty, Some("u"))
            .expect("register uniform");
        let compiled = builder.build(&shader).expect("build");
        assert_valid(&compiled.module);
        // `bool` is emitted as `u32` (not host-shareable).
        let decl_ty = if ty == UniformType::Bool {
            "u32".to_string()
        } else {
            ty.wgsl_type()
        };
        assert!(
            compiled
                .module
                .contains(&format!("var<uniform> u : {decl_ty}")),
            "{name}: missing uniform declaration:\n{}",
            compiled.module
        );
        if ty == UniformType::Bool {
            assert!(
                compiled.module.contains("( u != 0u )"),
                "bool uniform must be compared against zero:\n{}",
                compiled.module
            );
        }
        if ty.is_integer() {
            // The legacy WGSL 1.0 spellings must never be emitted.
            assert!(
                !compiled.module.contains("ivec") && !compiled.module.contains("uvec"),
                "{name}: legacy ivec/uvec spelling leaked:\n{}",
                compiled.module
            );
        }
    }

    // Texture uniforms.
    for (name, ty, wgsl_type) in [
        ("texture2d", UniformType::Texture2D, "texture_2d<f32>"),
        ("texturecube", UniformType::TextureCube, "texture_cube<f32>"),
        ("texture3d", UniformType::Texture3D, "texture_3d<f32>"),
    ] {
        let mut arena = NodeArena::new();
        let coord = if ty == UniformType::Texture2D {
            uv(&mut arena)
        } else {
            vec3(&mut arena, 0.5, 0.5, 0.5)
        };
        let texture = arena.insert(Node::Vec4([0.0; 4]));
        let root = arena.insert(Node::TextureSample {
            texture,
            uv: coord,
            sampler: None,
        });
        let shader = Shader::new(name.to_owned(), position(&mut arena), root, arena);
        let mut builder = NodeBuilder::new(&shader.arena);
        builder
            .context
            .uniform_from_node(texture, ty, Some("tex"))
            .expect("register texture");
        let compiled = builder.build(&shader).expect("build");
        assert_valid(&compiled.module);
        assert!(
            compiled.module.contains(wgsl_type),
            "{name}: missing {wgsl_type}:\n{}",
            compiled.module
        );
    }

    // Sampler uniform.
    let mut arena = NodeArena::new();
    let uv = uv(&mut arena);
    let texture = arena.insert(Node::Vec4([0.0; 4]));
    let sampler = arena.insert(Node::Vec4([0.0; 4]));
    let root = arena.insert(Node::TextureSample {
        texture,
        uv,
        sampler: Some(sampler),
    });
    let shader = Shader::new("sampler_uniform".to_owned(), position(&mut arena), root, arena);
    let mut builder = NodeBuilder::new(&shader.arena);
    builder
        .context
        .uniform_from_node(texture, UniformType::Texture2D, Some("tex"))
        .expect("register texture");
    builder
        .context
        .uniform_from_node(sampler, UniformType::Sampler, Some("samp"))
        .expect("register sampler");
    let compiled = builder.build(&shader).expect("build");
    assert_valid(&compiled.module);
    assert!(
        compiled.module.contains("var samp : sampler;"),
        "{}",
        compiled.module
    );
}

/// A multi-attribute vertex layout emits every attribute with its location.
#[test]
fn vertex_layout_validate() {
    let mut arena = NodeArena::new();
    let pos = position(&mut arena);
    let nrm = normal(&mut arena);
    let tex = uv(&mut arena);
    let tex3 = to_vec3(&mut arena, tex);
    let pos_nrm = add(&mut arena, pos, nrm);
    let root = add(&mut arena, pos_nrm, tex3);

    let mut layout = VertexLayout::new();
    layout.add_attribute("position".to_owned(), UniformType::Vec3);
    layout.add_attribute("normal".to_owned(), UniformType::Vec3);
    layout.add_attribute("uv".to_owned(), UniformType::Vec2);
    assert_eq!(layout.len(), 3);
    assert!(!layout.is_empty());
    assert_eq!(layout.location_of("normal"), Some(1));
    assert_eq!(layout.get(1).map(|a| a.name.as_str()), Some("normal"));

    let shader = Shader::new("layout".to_owned(), root, root, arena)
        .with_vertex_layout(layout);
    let wgsl = shader.compile_to_wgsl().expect("layout");
    assert_valid(&wgsl);
    assert!(
        wgsl.contains("@location( 0 ) position : vec3<f32>"),
        "{wgsl}"
    );
    assert!(
        wgsl.contains("@location( 1 ) normal : vec3<f32>"),
        "{wgsl}"
    );
    assert!(wgsl.contains("@location( 2 ) uv : vec2<f32>"), "{wgsl}");
}

/// Every interpolation qualifier emits valid WGSL.
#[test]
fn interpolation_validate() {
    let cases = [
        ("flat", Interpolation::flat()),
        ("perspective", Interpolation::perspective()),
        ("linear", Interpolation::linear()),
    ];
    for (name, interpolation) in cases {
        let mut arena = NodeArena::new();
        let value = vec3(&mut arena, 1.0, 2.0, 3.0);
        let shader = Shader::new(name.to_owned(), value, value, arena);
        let mut builder = NodeBuilder::new(&shader.arena);
        builder
            .context
            .varying_from_node(
                value,
                UniformType::Vec3,
                Some("v_value"),
                Some(interpolation),
                None,
            )
            .expect("varying");
        let compiled = builder.build(&shader).expect("build");
        assert_valid(&compiled.module);
        assert!(
            compiled.module.contains("@interpolate( "),
            "{name}:\n{}",
            compiled.module
        );
    }
}

/// `ContextOptions` (diagnostics, invariant) emit valid WGSL.
#[test]
fn context_options_validate() {
    let mut arena = NodeArena::new();
    let root = vec3(&mut arena, 1.0, 1.0, 1.0);

    let shader = Shader::new("options".to_owned(), root, root, arena);
    let ctx = Context::with_options(
        &shader.arena,
        ContextOptions {
            diagnostics: true,
            invariant: true,
            ..ContextOptions::default()
        },
    );
    let wgsl = shader.compile_to_wgsl_with(&ctx).expect("options");
    assert_valid(&wgsl);
    assert!(
        wgsl.contains("diagnostic( off, derivative_uniformity );"),
        "{wgsl}"
    );
}

/// Struct-typed uniforms emit a `struct` declaration and a uniform binding.
///
/// A struct-uniform node used as the stage root is flattened into a
/// type-correct `vec4<f32>` (there is no member-access node in the frozen AST,
/// so the emitter concatenates the struct's members in declaration order).
#[test]
fn struct_uniform_validate() {
    // The stage root *is* the struct-uniform node, so the emitter marks the
    // struct and the uniform as used and emits their declarations.
    let mut arena = NodeArena::new();
    let node = arena.insert(Node::Vec4([1.0, 1.0, 1.0, 1.0]));
    let shader = Shader::new("struct_uniform".to_owned(), node, node, arena);
    let mut builder = NodeBuilder::new(&shader.arena);
    builder
        .context
        .add_struct(
            "MyStruct",
            vec![
                StructMember::new("a".to_owned(), UniformType::Vec3, None),
                StructMember::new("b".to_owned(), UniformType::F32, None),
            ],
            false,
        )
        .expect("add struct");
    builder
        .context
        .struct_uniform_from_node(node, "MyStruct", "my_uniform", 0)
        .expect("struct uniform");
    let compiled = builder.build(&shader).expect("build");
    assert!(
        compiled.module.contains("struct MyStruct {"),
        "{}",
        compiled.module
    );
    assert!(
        compiled
            .module
            .contains("var<uniform> my_uniform : MyStruct;"),
        "{}",
        compiled.module
    );
    assert!(
        compiled
            .module
            .contains("return vec4<f32>( my_uniform.a.x, my_uniform.a.y, my_uniform.a.z, my_uniform.b );"),
        "{}",
        compiled.module
    );
    assert_valid(&compiled.module);
}

/// Shader defines are emitted as comments (WGSL has no preprocessor).
///
/// [`Shader::defines`] are written to the module header as `// #define NAME VALUE`
/// lines, preserving the intent for debugging and tooling.
#[test]
fn defines_validate() {
    let mut arena = NodeArena::new();
    let root = vec3(&mut arena, 1.0, 1.0, 1.0);
    let shader = Shader::new("defines".to_owned(), root, root, arena)
        .with_define("FOO", "1")
        .with_define("BAR", "2");
    assert_eq!(shader.defines.len(), 2);
    let wgsl = shader.compile_to_wgsl().expect("defines");
    assert!(wgsl.contains("// defines"), "{wgsl}");
    assert!(wgsl.contains("// #define FOO 1"), "{wgsl}");
    assert!(wgsl.contains("// #define BAR 2"), "{wgsl}");
    assert_valid(&wgsl);
}

/// The render-target format is recorded and the shader still validates.
#[test]
fn render_target_format_validate() {
    let mut arena = NodeArena::new();
    let root = vec3(&mut arena, 1.0, 1.0, 1.0);
    let shader = Shader::new("rt".to_owned(), root, root, arena)
        .with_render_target_format("rgba8unorm");
    let compiled = shader.compile().expect("render target");
    assert_eq!(
        compiled.vertex_layout,
        VertexLayout::new(),
        "empty layout must be preserved"
    );
    assert_valid(&compiled.module);
    assert_valid(&compiled.vertex);
    assert_valid(&compiled.fragment);
}

/// Stage directives (`enable dual_source_blending;`) emit valid WGSL.
///
/// `subgroups` is rejected by naga 31 ("the `subgroups` enable-extension is not
/// yet supported" — `UnimplementedEnableExtension::Subgroups`), so the emitter
/// downgrades it to a comment. `dual_source_blending` is a supported extension.
#[test]
fn directives_validate() {
    let mut arena = NodeArena::new();
    let root = vec3(&mut arena, 1.0, 1.0, 1.0);
    let shader = Shader::new("directives".to_owned(), root, root, arena);
    let mut builder = NodeBuilder::new(&shader.arena);
    builder
        .context
        .enable_directive("dual_source_blending", ShaderStage::Compute);
    let compiled = builder.build(&shader).expect("build");
    assert_valid(&compiled.module);
    assert!(
        compiled.module.contains("enable dual_source_blending;"),
        "{}",
        compiled.module
    );

    // `subgroups` must not be emitted as an `enable` directive.
    let mut arena = NodeArena::new();
    let root = vec3(&mut arena, 1.0, 1.0, 1.0);
    let shader = Shader::new("subgroups".to_owned(), root, root, arena);
    let mut builder = NodeBuilder::new(&shader.arena);
    builder
        .context
        .enable_directive("subgroups", ShaderStage::Compute);
    let compiled = builder.build(&shader).expect("build");
    assert!(!compiled
        .module
        .lines()
        .any(|line| line.trim_start().starts_with("enable subgroups;")));
    assert!(
        compiled
            .module
            .contains("// enable subgroups; (unsupported by naga 31)"),
        "{}",
        compiled.module
    );
    assert_valid(&compiled.module);
}

// ---------------------------------------------------------------------------
// Category: graph & arena
// ---------------------------------------------------------------------------

/// The node arena is a DAG: insertion order, topological sort, cycle detection.
#[test]
fn node_arena_graph_validate() {
    let mut arena = NodeArena::new();
    assert!(arena.is_empty());
    assert!(arena.is_dag());

    let a = arena.insert(Node::Float(1.0));
    let b = arena.insert(Node::Float(2.0));
    let shared = arena.insert(Node::Add(a, b));
    let left = arena.insert(Node::Mul(shared, shared));
    let right = arena.insert(Node::Add(left, shared));

    assert_eq!(arena.len(), 5);
    assert!(!arena.has_cycle());
    assert!(arena.validate().is_ok());

    let topo = arena.topo_sort().expect("topo sort");
    assert_eq!(topo.len(), 5);
    // Children must come before parents.
    let position_of = |id: NodeId| topo.iter().position(|node| *node == id).unwrap();
    assert!(position_of(a) < position_of(shared));
    assert!(position_of(b) < position_of(shared));
    assert!(position_of(shared) < position_of(left));
    assert!(position_of(left) < position_of(right));

    // The shared subexpression compiles to valid WGSL.
    let root = arena.insert(Node::Add(right, left));
    let shader = Shader::new("dag".to_owned(), root, root, arena);
    let wgsl = shader.compile_to_wgsl().expect("dag");
    assert_valid(&wgsl);

    // Cycle detection.
    let mut arena = NodeArena::new();
    let node = arena.insert(Node::Float(1.0));
    if let Some(slot) = arena.get_mut(node) {
        *slot = Node::Add(node, node);
    }
    assert!(arena.has_cycle());
    assert!(!arena.is_dag());
    assert!(arena.validate().is_err());
    assert!(arena.topo_sort().is_err());

    // Checked insertion rejects out-of-bounds children.
    let mut arena = NodeArena::new();
    let a = arena.insert(Node::Float(1.0));
    assert!(matches!(
        arena.insert_checked(Node::Add(a, NodeId(99))),
        Err(NodeError::OutOfBounds(99, 1))
    ));
    assert!(arena.insert_checked(Node::Add(a, a)).is_ok());
}

/// Recursive type inference covers every node family.
#[test]
fn type_inference_validate() {
    let mut arena = NodeArena::new();
    let f = float(&mut arena, 1.5);
    let i = int(&mut arena, -2);
    let u = uint(&mut arena, 3);
    let b = bool_node(&mut arena, true);
    let v2 = vec2(&mut arena, 0.25, 0.75);
    let v3 = vec3(&mut arena, 0.1, 0.2, 0.3);
    let v4 = vec4(&mut arena, 0.1, 0.2, 0.3, 1.0);
    let c = arena.insert(Node::Color(Color::new_rgb(1.0, 0.5, 0.25)));
    let m3 = mat3(&mut arena, IDENTITY_3X3);
    let m4 = mat4(&mut arena, IDENTITY_4X4);
    let uv = uv(&mut arena);
    let pos = position(&mut arena);
    let nrm = normal(&mut arena);
    let swz = swizzle(&mut arena, v4, SwizzleMask::XYZ);
    let added = add(&mut arena, f, f);
    let dotted = dot(&mut arena, v3, v3);
    let selected = select(&mut arena, b, f, f);
    let to_f = to_float(&mut arena, i);
    let det = determinant_mat4(&mut arena, m4);
    let m3v3 = mat3_mul_vec3_node(&mut arena, m3, v3);
    let m4v4 = mat4_mul_vec4(&mut arena, m4, v4);
    let refr = refract(&mut arena, v3, v3, f);
    let smooth = three_tsl::math_nodes::smoothstep(&mut arena, f, f, f);

    assert_eq!(arena.node_type(f), Ok(NodeType::Float));
    assert_eq!(arena.node_type(i), Ok(NodeType::Int));
    assert_eq!(arena.node_type(u), Ok(NodeType::UInt));
    assert_eq!(arena.node_type(b), Ok(NodeType::Bool));
    assert_eq!(arena.node_type(v2), Ok(NodeType::Vec2));
    assert_eq!(arena.node_type(v3), Ok(NodeType::Vec3));
    assert_eq!(arena.node_type(v4), Ok(NodeType::Vec4));
    assert_eq!(arena.node_type(c), Ok(NodeType::Color));
    assert_eq!(arena.node_type(m3), Ok(NodeType::Mat3));
    assert_eq!(arena.node_type(m4), Ok(NodeType::Mat4));
    assert_eq!(arena.node_type(uv), Ok(NodeType::Vec2));
    assert_eq!(arena.node_type(pos), Ok(NodeType::Vec3));
    assert_eq!(arena.node_type(nrm), Ok(NodeType::Vec3));
    assert_eq!(arena.node_type(swz), Ok(NodeType::Vec3));
    assert_eq!(arena.node_type(added), Ok(NodeType::Float));
    assert_eq!(arena.node_type(dotted), Ok(NodeType::Float));
    assert_eq!(arena.node_type(selected), Ok(NodeType::Float));
    assert_eq!(arena.node_type(to_f), Ok(NodeType::Float));
    assert_eq!(arena.node_type(det), Ok(NodeType::Float));
    assert_eq!(arena.node_type(m3v3), Ok(NodeType::Vec3));
    assert_eq!(arena.node_type(m4v4), Ok(NodeType::Vec4));
    assert_eq!(arena.node_type(refr), Ok(NodeType::Vec3));
    assert_eq!(arena.node_type(smooth), Ok(NodeType::Float));
    assert!(arena.node_type(NodeId(999)).is_err());
}

/// The thread-local global arena used by operator overloading is drained.
#[test]
fn global_arena_validate() {
    let before = global_arena_len();
    let mut arena = NodeArena::new();
    let a = float(&mut arena, 1.0);
    let b = float(&mut arena, 2.0);
    // Operator overloading allocates the `Add` node into the global arena.
    let sum = a + b;
    assert!(global_arena_len() > before);
    let drained = drain_global_arena();
    assert_eq!(global_arena_len(), 0);
    assert!(!drained.is_empty());
    assert!(drained.get(sum).is_some());
}

// ---------------------------------------------------------------------------
// Category: stability
// ---------------------------------------------------------------------------

/// Every category compiles byte-identically across repeated runs.
#[test]
fn all_categories_deterministic() {
    let build = || {
        let mut arena = NodeArena::new();
        let f = float(&mut arena, 1.5);
        let v3 = vec3(&mut arena, 1.0, 2.0, 3.0);
        let v4 = vec4(&mut arena, 1.0, 2.0, 3.0, 4.0);
        let swz = swizzle(&mut arena, v4, SwizzleMask::XYZ);
        let added = add(&mut arena, f, f);
        let dotted = dot(&mut arena, v3, v3);
        let dotted_f = to_float(&mut arena, dotted);
        let root = add(&mut arena, added, dotted_f);
        let _ = swz;
        compile("deterministic", root, root, arena)
    };
    let first = build();
    for iteration in 0..5 {
        assert_eq!(first, build(), "iteration {iteration}");
    }
}

// ---------------------------------------------------------------------------
// Category: errors
// ---------------------------------------------------------------------------

/// Compile-time errors are reported as `TslError`s (not panics).
#[test]
fn compile_errors_are_reported() {
    // Type mismatch: vec2 + vec3 cannot be promoted.
    let mut arena = NodeArena::new();
    let v2 = vec2(&mut arena, 1.0, 2.0);
    let v3 = vec3(&mut arena, 1.0, 2.0, 3.0);
    let root = add(&mut arena, v2, v3);
    let shader = Shader::new("mismatch".to_owned(), root, root, arena);
    let err = shader.compile_to_wgsl().expect_err("must fail");
    assert!(matches!(err, TslError::TypeMismatch { .. }), "{err:?}");

    // Unknown variable.
    let mut arena = NodeArena::new();
    let var = arena.insert(Node::Var(VarId(0)));
    let shader = Shader::new("unknown_var".to_owned(), var, var, arena);
    let err = shader.compile_to_wgsl().expect_err("must fail");
    assert!(matches!(err, TslError::UnknownVariable(_)), "{err:?}");

    // Unknown function.
    let mut arena = NodeArena::new();
    let arg = float(&mut arena, 1.0);
    let call = arena.insert(Node::Call {
        function: FunctionId(0),
        args: vec![arg],
    });
    let shader = Shader::new("unknown_fn".to_owned(), call, call, arena);
    let err = shader.compile_to_wgsl().expect_err("must fail");
    assert!(matches!(err, TslError::UnknownFunction(_)), "{err:?}");

    // Texture node that is not a uniform.
    let mut arena = NodeArena::new();
    let uv = uv(&mut arena);
    let texture = arena.insert(Node::Vec4([0.0; 4]));
    let sample = arena.insert(Node::TextureSample {
        texture,
        uv,
        sampler: None,
    });
    let shader = Shader::new("unregistered_texture".to_owned(), sample, sample, arena);
    let err = shader.compile_to_wgsl().expect_err("must fail");
    assert!(
        matches!(err, TslError::UnsupportedNode(_)),
        "{err:?}"
    );

    // Void expression used as a value: an `if` statement has no value, so it
    // cannot be the fragment root.
    let mut arena = NodeArena::new();
    let cond = bool_node(&mut arena, true);
    let then = float(&mut arena, 1.0);
    let if_node = if_(&mut arena, cond, then, None);
    let vertex = float(&mut arena, 1.0);
    let shader = Shader::new("void".to_owned(), vertex, if_node, arena);
    let err = shader.compile_to_wgsl().expect_err("must fail");
    assert!(matches!(err, TslError::VoidExpression(_)), "{err:?}");
}

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Identity 4x4 matrix in column-major order.
const IDENTITY_4X4: [f32; 16] = [
    1.0, 0.0, 0.0, 0.0, //
    0.0, 1.0, 0.0, 0.0, //
    0.0, 0.0, 1.0, 0.0, //
    0.0, 0.0, 0.0, 1.0, //
];

/// Identity 3x3 matrix in column-major order.
const IDENTITY_3X3: [f32; 9] = [
    1.0, 0.0, 0.0, //
    0.0, 1.0, 0.0, //
    0.0, 0.0, 1.0, //
];
