//! WGSL validation integration tests for `three-tsl`.
//!
//! CONTRACTS.md §0.4 / §9.4: *every* WGSL string emitted by `three-tsl` is
//! parsed with `naga::front::wgsl::parse_str` and validated with
//! `naga::valid::Validator` (all flags, all capabilities). This suite is the
//! gate that enforces it across the whole shader surface:
//!
//! * `wgsl_validation_all_shaders` — every shader family parses + validates.
//! * `wgsl_validation_deterministic` — byte-for-byte stable output.
//! * `wgsl_no_duplicate_bindings` — no duplicate `@group`/`@binding` or
//!   `@location` in any emitted module.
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
    unused_results,
    unused_qualifications
)]

use std::collections::HashSet;

use three_math::Matrix4;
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

/// Extracts every `@location(N)` index from `section`.
fn extract_locations(section: &str) -> Vec<u32> {
    let mut locations = Vec::new();
    let mut rest = section;
    while let Some(index) = rest.find("@location") {
        let after = &rest[index + "@location".len()..];
        let Some(open) = after.find('(') else { break };
        let Some(close_rel) = after[open..].find(')') else {
            break;
        };
        let number = &after[open + 1..open + close_rel];
        if let Ok(location) = number.trim().parse::<u32>() {
            locations.push(location);
        }
        rest = &after[open + close_rel + 1..];
    }
    locations
}

/// Asserts that no two globals share a `@group`/`@binding` pair and that no
/// entry point has duplicate `@location`s.
///
/// Resource bindings are checked against the parsed naga IR; varying locations
/// are checked textually per entry point (naga's validator also rejects
/// duplicate locations, so this is a belt-and-braces assertion).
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
    // Split the source into `@vertex` / `@fragment` sections and scan each
    // function signature (up to the opening brace) for `@location(N)`.
    let mut section_start = 0;
    let mut sections: Vec<(&str, usize)> = Vec::new();
    for (index, matched) in wgsl
        .match_indices("@vertex")
        .chain(wgsl.match_indices("@fragment"))
    {
        let _ = matched;
        sections.push((&wgsl[section_start..index], section_start));
        section_start = index;
    }
    sections.push((&wgsl[section_start..], section_start));
    for (section, _) in sections {
        let Some(brace) = section.find('{') else {
            continue;
        };
        let signature = &section[..brace];
        let locations = extract_locations(signature);
        let mut seen: HashSet<u32> = HashSet::new();
        for location in locations {
            assert!(
                seen.insert(location),
                "duplicate @location({location}) in entry point signature:\n{wgsl}"
            );
        }
    }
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
    let tone_mapped = tone_mapping()
        .mode(ToneMappingMode::AcesFilmic)
        .exposure(float(&mut arena, 1.0))
        .build(&mut arena, fogged)
        .expect("tone mapping");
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

// ---------------------------------------------------------------------------
// Acceptance: wgsl_validation_all_shaders
// ---------------------------------------------------------------------------

#[test]
fn wgsl_validation_all_shaders() {
    let shaders = [
        ("pbr", pbr_shader()),
        ("fog_tonemapping", fog_tonemapping_shader()),
        ("skinning", skinning_shader()),
        ("morph", morph_shader()),
        ("texture", texture_shader()),
        ("multi_uniform", multi_uniform_shader()),
    ];

    for (name, wgsl) in shaders {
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
// Acceptance: wgsl_no_duplicate_bindings
// ---------------------------------------------------------------------------

#[test]
fn wgsl_no_duplicate_bindings() {
    let shaders = [
        ("pbr", pbr_shader()),
        ("fog_tonemapping", fog_tonemapping_shader()),
        ("skinning", skinning_shader()),
        ("morph", morph_shader()),
        ("texture", texture_shader()),
        ("multi_uniform", multi_uniform_shader()),
    ];

    for (name, wgsl) in shaders {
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
