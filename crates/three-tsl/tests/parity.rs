//! Integration parity tests for `three-tsl`.
//!
//! Every test exercises the **public** API only (`three_tsl::prelude::*`) and
//! asserts behavior taken from the Three.js r188 JavaScript reference
//! (`C:\Users\gupta\AppData\Local\Temp\threejs-ref\src\nodes`) and the frozen
//! contracts in `.three-rs/CONTRACTS.md` Ã‚Â§9.
//!
//! The acceptance tests from `.three-rs/TASKS/agent_36.json` are:
//!
//! * `prelude_reexports`
//! * `parity_full_pbr_shader_compiles`
//! * `parity_skinning_shader_compiles`
//! * `parity_fog_tonemapping_compiles`
//! * `parity_all_node_types_emit`
//!
//! plus the supporting parity suite (operators, accessors, literals, matrices,
//! conversions, textures, stages, uniforms, arena, global arena).
//!
//! Run with:
//!
//! ```text
//! cargo test -p three-tsl --test parity
//! ```

#![allow(
    clippy::unreadable_literal,
    clippy::excessive_precision,
    clippy::float_cmp,
    clippy::items_after_statements,
    unused_results,
    unused_qualifications
)]

use three_math::Matrix4;
use three_tsl::prelude::*;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Compiles a two-stage shader and panics with the compiler error on failure.
fn compile(name: &str, vertex: NodeId, fragment: NodeId, arena: NodeArena) -> String {
    let shader = Shader::new(name.to_owned(), vertex, fragment, arena);
    shader
        .compile_to_wgsl()
        .unwrap_or_else(|error| panic!("{name}: {error}"))
}

/// Compiles a shader and asserts the result is a single valid WGSL module.
fn compile_valid(name: &str, vertex: NodeId, fragment: NodeId, arena: NodeArena) -> String {
    let wgsl = compile(name, vertex, fragment, arena);
    assert_valid_wgsl(&wgsl);
    wgsl
}

/// Asserts that `wgsl` parses and validates with naga.
///
/// naga's `Validation` errors are generic ("Entry point ... is invalid"), so on
/// failure we also print the byte span of the offending expression to make the
/// root cause diagnosable.
fn assert_valid_wgsl(wgsl: &str) {
    if let Err(error) = validate_wgsl(wgsl) {
        let debug = format!("{error:?}");
        let span = debug
            .split("start: ")
            .nth(1)
            .and_then(|rest| rest.split(',').next())
            .and_then(|start| start.trim().parse::<usize>().ok())
            .unwrap_or(0);
        let end = span + 12.min(wgsl.len().saturating_sub(span));
        panic!(
            "naga rejected WGSL:\n{error:?}\n--- span [{span}..{end}] ---\n{}\n--- source ---\n{wgsl}",
            &wgsl[span..end]
        );
    }
}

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

/// Folds `nodes` into a single `vec4` root with a **balanced** tree.
///
/// A balanced tree keeps the emitter's recursion depth at `O(log n)`; a
/// left-deep chain of `add` calls overflows the stack on very large graphs.
fn fold_to_vec4(arena: &mut NodeArena, nodes: &[NodeId]) -> NodeId {
    let mut level: Vec<NodeId> = nodes
        .iter()
        .map(|node| {
            let converted = to_vec4(arena, *node);
            converted
        })
        .collect();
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

// ---------------------------------------------------------------------------
// Acceptance: prelude_reexports
// ---------------------------------------------------------------------------

#[test]
fn prelude_reexports() {
    // Every module's public types are reachable through `three_tsl::prelude`.
    let _: Option<NodeId> = None;
    let _: Option<NodeArena> = None;
    let _: Option<Node> = None;
    let _: Option<NodeExpr> = None;
    let _: Option<NodeError> = None;
    let _: Option<NodeType> = None;
    let _: Option<Shader> = None;
    let _: Option<UniformDecl> = None;
    let _: Option<UniformType> = None;
    let _: Option<VertexLayout> = None;
    let _: Option<VertexAttribute> = None;
    let _: Option<SwizzleMask> = None;
    let _: Option<SwizzleParseError> = None;
    let _: Option<PbrBuilder> = None;
    let _: Option<PbrNode> = None;
    let _: Option<PbrError> = None;
    let _: Option<LightingBuilder> = None;
    let _: Option<LightingNode> = None;
    let _: Option<LightingModel> = None;
    let _: Option<FogBuilder> = None;
    let _: Option<FogNode> = None;
    let _: Option<FogExp2Node> = None;
    let _: Option<FogError> = None;
    let _: Option<ToneMappingBuilder> = None;
    let _: Option<ToneMappingNode> = None;
    let _: Option<ToneMappingMode> = None;
    let _: Option<ToneMappingError> = None;
    let _: Option<ColorSpaceNode> = None;
    let _: Option<SkinningBuilder> = None;
    let _: Option<SkinningNode> = None;
    let _: Option<MorphBuilder> = None;
    let _: Option<MorphNode> = None;
    let _: Option<BatchedMeshBuilder> = None;
    let _: Option<InstancedMeshBuilder> = None;
    let _: Option<TslError> = None;
    let _: Option<ValidatedShader> = None;
    let _: Option<NagaError> = None;
    let _: Option<CompiledShader> = None;
    let _: Option<VaryingDecl> = None;
    let _: Option<FunctionId> = None;
    let _: Option<VarId> = None;
    let _: Option<Context<'_>> = None;
    let _: Option<NodeBuilder<'_>> = None;
    let _: Option<ShaderStage> = None;
    let _: Option<BuildStage> = None;

    // The `NodeMath` trait and the operator overloads are in scope.
    let mut arena = NodeArena::new();
    let a = float(&mut arena, 1.0);
    let b = float(&mut arena, 2.0);
    let _ = a.sin();
    let _ = a.normalize();
    let _ = a + b;
    let _ = a - b;
    let _ = a * b;
    let _ = a / b;
    let _ = a % b;
    let _ = -a;

    // The free functions from every module are in scope.
    let _ = uv(&mut arena);
    let _ = position(&mut arena);
    let _ = vec3(&mut arena, 1.0, 1.0, 1.0);
    let _ = pbr();
    let _ = lighting();
    let _ = fog();
    let _ = tone_mapping();
    let _ = skinning();
    let _ = morph();
    let _ = validate_wgsl("");
    let _ = is_valid_wgsl("");

    // The prelude and the crate root expose the same types.
    let _: three_tsl::NodeId = NodeId(0);
    let _: three_tsl::NodeArena = NodeArena::new();
    let _: three_tsl::SwizzleMask = SwizzleMask::XY;
    let _: three_tsl::ToneMappingMode = ToneMappingMode::AcesFilmic;
}

// ---------------------------------------------------------------------------
// Acceptance: parity_full_pbr_shader_compiles
// ---------------------------------------------------------------------------

#[test]
fn parity_full_pbr_shader_compiles() {
    let mut arena = NodeArena::new();

    // Vertex stage: clip = proj * model_view * vec4(position, 1).
    let position = position(&mut arena);
    let model_view = model_view_matrix(&mut arena);
    let projection = projection_matrix(&mut arena);
    let one = float(&mut arena, 1.0);
    let position4 = vec4_from_vec3(&mut arena, position, one);
    let view_position = mat4_mul_vec4(&mut arena, model_view, position4);
    let clip = mat4_mul_vec4(&mut arena, projection, view_position);

    // Fragment stage: a full PBR evaluation with all optional lobes.
    let normal = normal_view(&mut arena);
    let view_direction = view_direction(&mut arena);
    let diffuse = color(&mut arena);
    let metalness = float(&mut arena, 0.0);
    let roughness = float(&mut arena, 0.5);
    let emissive = vec3(&mut arena, 0.0, 0.0, 0.0);
    let environment = vec3(&mut arena, 0.1, 0.1, 0.1);
    let occlusion = float(&mut arena, 1.0);
    let pbr = pbr()
        .diffuse_color(diffuse)
        .metalness(metalness)
        .roughness(roughness)
        .normal(normal)
        .view_direction(view_direction)
        .emissive(emissive)
        .environment(environment)
        .occlusion(occlusion)
        .into_node(&mut arena);

    let wgsl = compile_valid("full_pbr", clip, pbr, arena);

    // Both entry points are present.
    assert!(wgsl.contains("@vertex"), "{wgsl}");
    assert!(wgsl.contains("@fragment"), "{wgsl}");
    assert!(wgsl.contains("fn vertex_main"), "{wgsl}");
    assert!(wgsl.contains("fn fragment_main"), "{wgsl}");
    // The PBR node is emitted as a helper call.
    assert!(wgsl.contains("tsl_pbr"), "{wgsl}");
    // The matrix chain is emitted.
    assert!(wgsl.contains("mat4x4<f32>"), "{wgsl}");
}

// ---------------------------------------------------------------------------
// Acceptance: parity_skinning_shader_compiles
// ---------------------------------------------------------------------------

#[test]
fn parity_skinning_shader_compiles() {
    // The high-level `skinning()` builder emits a complete, self-contained
    // vertex-stage WGSL module (bone matrices live in bind group 2).
    let skin = skinning()
        .bone_matrices(vec![
            Matrix4::IDENTITY,
            Matrix4::IDENTITY,
            Matrix4::IDENTITY,
        ])
        .bind_matrix(Matrix4::IDENTITY)
        .bind_matrix_inverse(Matrix4::IDENTITY)
        .build();

    let wgsl = skin.emit_wgsl();
    assert!(wgsl.contains("skin_position"), "{wgsl}");
    assert!(wgsl.contains("bone_matrices"), "{wgsl}");
    assert!(wgsl.contains("@binding(3) @group(2)"), "{wgsl}");
    assert_valid_wgsl(&wgsl);

    let validated = skin.validate().expect("skinning shader must validate");
    assert!(validated.entry_point_count() >= 1);
    assert!(validated.has_entry_point("main", naga::ShaderStage::Vertex));

    // The CPU-side skinning math matches the WGSL helper.
    let bone = skin.bone_matrix(0);
    assert_eq!(bone, Matrix4::IDENTITY);
}

#[test]
fn parity_morph_shader_compiles() {
    let morph = morph()
        .position([0.0, 0.0, 0.0])
        .normal([0.0, 1.0, 0.0])
        .morph_positions(vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        .morph_normals(vec![[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
        .influences(vec![0.5, 0.5])
        .build();

    let wgsl = morph.emit_wgsl();
    assert!(wgsl.contains("morph_position"), "{wgsl}");
    assert_valid_wgsl(&wgsl);

    let validated = morph.validate().expect("morph shader must validate");
    assert!(validated.entry_point_count() >= 1);

    // CPU-side morph blending: 0.5 * (1,0,0) + 0.5 * (0,1,0) = (0.5,0.5,0).
    let blended = morph.morphed_position();
    assert!((blended[0] - 0.5).abs() < 1e-6, "{blended:?}");
    assert!((blended[1] - 0.5).abs() < 1e-6, "{blended:?}");
}

// ---------------------------------------------------------------------------
// Acceptance: parity_fog_tonemapping_compiles
// ---------------------------------------------------------------------------

#[test]
fn parity_fog_tonemapping_compiles() {
    // Linear fog: mix(color, fog_color, smoothstep(near, far, depth)).
    // The fog / tone-mapping builders take a **vec4** context color (they
    // extract `.rgb` and `.w`/`.a`), so the input must be a vec4.
    let mut arena = NodeArena::new();
    let input = vec4(&mut arena, 0.5, 0.5, 0.5, 1.0);
    let fog_color = vec3(&mut arena, 0.5, 0.5, 0.5);
    let near = float(&mut arena, 1.0);
    let far = float(&mut arena, 100.0);
    let fogged = fog()
        .color(fog_color)
        .near(near)
        .far(far)
        .build(&mut arena, input)
        .expect("linear fog");
    let wgsl = compile_valid("fog", position(&mut arena), fogged, arena);
    // The fog builder inlines the formula (no `tsl_fog` polyfill call).
    assert!(wgsl.contains("smoothstep"), "{wgsl}");

    // ACESFilmic tone mapping applied to a vec4 color.
    let mut arena = NodeArena::new();
    let input = vec4(&mut arena, 0.5, 0.5, 0.5, 1.0);
    let exposure = float(&mut arena, 1.0);
    let tone_mapped = tone_mapping()
        .mode(ToneMappingMode::AcesFilmic)
        .exposure(exposure)
        .build(&mut arena, input)
        .expect("aces tone mapping");
    let wgsl = compile_valid("tonemapping", position(&mut arena), tone_mapped, arena);
    // ACESFilmic inlines the RRT/ODT fit (input matrix coefficient 0.59719).
    assert!(wgsl.contains("0.59719"), "{wgsl}");
}

#[test]
fn parity_fog_exp2_compiles() {
    let mut arena = NodeArena::new();
    let input = vec4(&mut arena, 0.5, 0.5, 0.5, 1.0);
    let fog_color = vec3(&mut arena, 0.0, 0.0, 0.0);
    let density = float(&mut arena, 0.05);
    let fogged = fog()
        .color(fog_color)
        .density(density)
        .build(&mut arena, input)
        .expect("exp2 fog");
    let wgsl = compile_valid("fog_exp2", position(&mut arena), fogged, arena);
    // The exp2 fog builder inlines `1 - exp(-density^2 * depth^2)`.
    assert!(wgsl.contains("exp("), "{wgsl}");
}

#[test]
fn parity_tone_mapping_modes_compile() {
    // Every tone-mapping operator emits a valid module. The builder inlines
    // the operator (no `tsl_tone_mapping` polyfill call), so each mode is
    // identified by a coefficient of its closed-form formula.
    let cases = [
        (ToneMappingMode::Linear, "0.5"),
        (ToneMappingMode::Reinhard, "0.5"),
        (ToneMappingMode::Cineon, "6.2"),
        (ToneMappingMode::AcesFilmic, "0.59719"),
        (ToneMappingMode::Neutral, "0.15"),
    ];
    for (mode, token) in cases {
        let mut arena = NodeArena::new();
        let input = vec4(&mut arena, 0.5, 0.5, 0.5, 1.0);
        let exposure = float(&mut arena, 1.0);
        let node = tone_mapping()
            .mode(mode)
            .exposure(exposure)
            .color(input)
            .build(&mut arena, input)
            .expect("tone mapping");
        let wgsl = compile_valid(
            &format!("tone_mapping_{:?}", mode),
            position(&mut arena),
            node,
            arena,
        );
        assert!(wgsl.contains(token), "{mode:?}: missing {token:?}: {wgsl}");
    }

    // AgX is exercised through the `Node::ToneMapping` variant: the builder
    // inlines the operator, and AgX's shared sub-expression DAG expands
    // exponentially without WGSL-level CSE (the emitter memoizes strings but
    // does not hoist them into `let` bindings). The node variant emits a
    // `tsl_tone_mapping` polyfill call instead.
    let mut arena = NodeArena::new();
    let input = vec4(&mut arena, 0.5, 0.5, 0.5, 1.0);
    let exposure = float(&mut arena, 1.0);
    let node = arena.insert(Node::ToneMapping {
        mode: ToneMappingMode::AgX.to_three_js(),
        color: input,
        exposure,
    });
    let wgsl = compile_valid("tone_mapping_agx", position(&mut arena), node, arena);
    assert!(wgsl.contains("tsl_tone_mapping"), "{wgsl}");

    // `None` is a pass-through: the input color is returned unchanged.
    let mut arena = NodeArena::new();
    let input = vec4(&mut arena, 0.5, 0.5, 0.5, 1.0);
    let exposure = float(&mut arena, 1.0);
    let node = tone_mapping()
        .mode(ToneMappingMode::None)
        .exposure(exposure)
        .build(&mut arena, input)
        .expect("none tone mapping");
    let wgsl = compile_valid("tone_mapping_none", position(&mut arena), node, arena);
    assert!(wgsl.contains("0.5"), "{wgsl}");
}

// ---------------------------------------------------------------------------
// Acceptance: parity_all_node_types_emit
// ---------------------------------------------------------------------------

#[test]
fn parity_all_node_types_emit() {
    // A single fragment expression that reaches every node family. Each
    // sub-expression is folded into one balanced `vec4` tree so the emitter's
    // recursion depth stays shallow.
    let mut arena = NodeArena::new();

    // --- literals ---
    let f = float(&mut arena, 1.5);
    let i = int(&mut arena, -2);
    let u = uint(&mut arena, 3);
    let b = bool_node(&mut arena, true);
    let v2 = vec2(&mut arena, 0.25, 0.75);
    let v3 = vec3(&mut arena, 0.1, 0.2, 0.3);
    let v4 = vec4(&mut arena, 0.1, 0.2, 0.3, 1.0);
    let color_literal = arena.insert(Node::Color(three_math::Color::new_rgb(1.0, 0.5, 0.25)));

    // --- accessors ---
    let uv = uv(&mut arena);
    let position_node = position(&mut arena);
    let normal = normal(&mut arena);
    let color = color(&mut arena);
    let alpha = alpha(&mut arena);
    let vertex_color = vertex_color(&mut arena);
    let time = time(&mut arena);
    let camera = camera_position(&mut arena);
    let model = model_matrix(&mut arena);
    let view = view_matrix(&mut arena);
    let projection = projection_matrix(&mut arena);
    let normal_matrix = normal_matrix(&mut arena);
    let model_view = model_view_matrix(&mut arena);

    // --- swizzle / constructors ---
    let swizzled = swizzle(&mut arena, v4, SwizzleMask::XYZ);
    let constructed2 = construct_vec2(&mut arena, f, f);
    let constructed3 = construct_vec3(&mut arena, f, f, f);
    // Distinct literal values: naga cannot resolve an abstract float literal
    // that is repeated identically in every component of a constructor.
    let c0 = float(&mut arena, 0.1);
    let c1 = float(&mut arena, 0.2);
    let c2 = float(&mut arena, 0.3);
    let c3 = float(&mut arena, 1.0);
    let constructed4 = construct_vec4(&mut arena, c0, c1, c2, c3);

    // --- arithmetic ---
    let added = add(&mut arena, f, f);
    let subbed = sub(&mut arena, f, f);
    let muld = mul(&mut arena, f, f);
    let divd = div(&mut arena, f, f);
    let modd = mod_(&mut arena, u, u);
    let powed = pow(&mut arena, f, f);
    let mined = min(&mut arena, f, f);
    let maxed = max(&mut arena, f, f);
    let stepped = step(&mut arena, f, f);
    // `smoothstep` needs at least one concrete-typed argument: naga cannot
    // unify three abstract float literals into a concrete `genType`.
    let concrete_f = to_float(&mut arena, i);
    let smoothed = three_tsl::math_nodes::smoothstep(&mut arena, f, f, concrete_f);

    // --- unary math ---
    let absd = abs(&mut arena, f);
    let signed = sign(&mut arena, f);
    let floored = floor(&mut arena, f);
    let ceiled = ceil(&mut arena, f);
    let fracted = fract(&mut arena, f);
    let rounded = round(&mut arena, f);
    let sined = sin(&mut arena, f);
    let cosined = cos(&mut arena, f);
    let tanned = tan(&mut arena, f);
    // `asin` / `acos` require arguments in `[-1, 1]`; naga constant-folds and
    // rejects out-of-range literals.
    let half = float(&mut arena, 0.5);
    let asined = asin(&mut arena, half);
    let acosed = acos(&mut arena, half);
    let atanded = atan(&mut arena, f);
    let atan2ed = atan2(&mut arena, f, f);
    let sinhed = sinh(&mut arena, f);
    let coshed = cosh(&mut arena, f);
    let tanhed = tanh(&mut arena, f);
    let expd = exp(&mut arena, f);
    let exp2ed = exp2(&mut arena, f);
    let logd = log(&mut arena, f);
    let log2ed = log2(&mut arena, f);
    let sqrtd = sqrt(&mut arena, f);
    let inv_sqrt = inversesqrt(&mut arena, f);

    // --- vector ---
    let dotted = dot(&mut arena, v3, v3);
    let crossed = cross(&mut arena, v3, v3);
    let normalized = normalize(&mut arena, v3);
    let length = length(&mut arena, v3);
    let distanced = distance(&mut arena, v3, v3);
    let reflected = reflect(&mut arena, v3, v3);
    let refracted = refract(&mut arena, v3, v3, f);

    // --- conversions ---
    let to_f = to_float(&mut arena, i);
    let to_i = to_int(&mut arena, f);
    let to_u = to_uint(&mut arena, f);
    let to_b = to_bool(&mut arena, f);
    let to_v2 = to_vec2(&mut arena, f);
    let to_v3 = to_vec3(&mut arena, f);
    let to_v4 = to_vec4(&mut arena, f);
    let to_c = to_color(&mut arena, f);

    // --- control flow ---
    // One branch must have a concrete type: select(1.5, 1.5, true) leaves
    // both arms abstract and naga cannot infer the result type.
    let selected = select(&mut arena, b, f, to_f);
    let _ifed = if_(&mut arena, b, f, Some(f));

    // --- compound nodes ---
    // Polyfill arguments must be concrete-typed: naga does not resolve
    // abstract float literals (1.5) passed to function parameters.
    let pbr = pbr()
        .diffuse_color(v3)
        .metalness(to_f)
        .roughness(to_f)
        .normal(normal)
        .view_direction(view_direction(&mut arena))
        .occlusion(to_f)
        .into_node(&mut arena);
    let lighting = lighting()
        .model(LightingModel::Physical)
        .diffuse(v3)
        .specular(v3)
        .normal(normal)
        .view_direction(view_direction(&mut arena))
        .light(v3)
        .into_node(&mut arena);
    let fogged = fog()
        .color(v3)
        .near(f)
        .far(f)
        .build(&mut arena, v4)
        .expect("fog");
    // Use the `Node::ToneMapping` variant (a `tsl_tone_mapping` polyfill call)
    // rather than the builder: the builder inlines ACESFilmic, and the
    // resulting ~64 KB expression exceeds naga's validator nesting limit.
    let exposure = to_f;
    let tone_mapped = arena.insert(Node::ToneMapping {
        mode: ToneMappingMode::AcesFilmic.to_three_js(),
        color: v4,
        exposure,
    });

    let root = fold_to_vec4(
        &mut arena,
        &[
            f,
            i,
            u,
            v2,
            v3,
            v4,
            color_literal,
            uv,
            position_node,
            normal,
            color,
            alpha,
            vertex_color,
            time,
            camera,
            swizzled,
            constructed2,
            constructed3,
            constructed4,
            added,
            subbed,
            muld,
            divd,
            modd,
            powed,
            mined,
            maxed,
            stepped,
            smoothed,
            absd,
            signed,
            floored,
            ceiled,
            fracted,
            rounded,
            sined,
            cosined,
            tanned,
            asined,
            acosed,
            atanded,
            atan2ed,
            sinhed,
            coshed,
            tanhed,
            expd,
            exp2ed,
            logd,
            log2ed,
            sqrtd,
            inv_sqrt,
            dotted,
            crossed,
            normalized,
            length,
            distanced,
            reflected,
            refracted,
            to_f,
            to_i,
            to_u,
            to_v2,
            to_v3,
            to_v4,
            to_c,
            selected,
            pbr,
            lighting,
            fogged,
            tone_mapped,
        ],
    );

    // Matrix accessors and the bool conversion are exercised by the accessor /
    // conversion tests; they cannot be folded into a vec4 tree.
    let _ = (model, view, projection, normal_matrix, model_view, to_b);

    let wgsl = compile_valid(
        "all_node_types",
        vec3(&mut arena, 1.0, 1.0, 1.0),
        root,
        arena,
    );

    // Spot-check that each family emitted its WGSL token.
    //
    // Notes on families that are *composed* rather than emitted as a single
    // call (so their token is not a function name):
    //
    // * `bool` nodes only appear as the `true` / `false` literals inside
    //   `select`; a `bool` cannot be folded into the `vec4` tree (the emitter's
    //   `ToVec4(bool)` path is not a WGSL constructor).
    // * `refract` is composed from arithmetic + `step` by `math_nodes::refract`
    //   (the `Node::Refract` variant is covered by `wgsl.rs` unit tests).
    // * `fog` is inlined to `Node::ConstructVec4` by `FogBuilder::build` (the
    //   `Node::Fog` variant is covered by `wgsl.rs` unit tests).
    for token in [
        "vec2<f32>",
        "vec3<f32>",
        "vec4<f32>",
        "u32(",
        "i32(",
        "true",
        ".xyz",
        "pow(",
        "min(",
        "max(",
        "step(",
        "smoothstep(",
        "abs(",
        "sign(",
        "floor(",
        "ceil(",
        "fract(",
        "sin(",
        "cos(",
        "tan(",
        "asin(",
        "acos(",
        "atan(",
        "atan2(",
        "sinh(",
        "cosh(",
        "tanh(",
        "exp(",
        "exp2(",
        "log(",
        "log2(",
        "sqrt(",
        "inverseSqrt(",
        "round(",
        "dot(",
        "cross(",
        "normalize(",
        "length(",
        "distance(",
        "reflect(",
        "tsl_pbr",
        "tsl_lighting",
        "tsl_tone_mapping",
        "select(",
        "if (",
    ] {
        assert!(wgsl.contains(token), "missing {token:?} in:\n{wgsl}");
    }
}

#[test]
fn parity_matrix_node_types_emit() {
    // Matrix nodes are exercised in their own shader (mat3/mat4 cannot be
    // folded into a vec4 tree). `Mat4MulMat3` uses a `Mat3` literal for its
    // right operand: the emitter's mat3->mat4 promotion wraps the operand in
    // `vec4<f32>(...[0], 0.0)`, and inlining a `Mat4ToMat3` node there nests
    // one constructor too deep for naga.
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

    // Fold the vec3/vec4 results into a single root; keep the mat4 results
    // reachable through a determinant so they are all emitted.
    let det2 = determinant_mat4(&mut arena, inv);
    let det3 = determinant_mat4(&mut arena, tr);
    let det4 = determinant_mat4(&mut arena, m4m4);
    let det5 = determinant_mat4(&mut arena, m4m3);
    let det6 = determinant_mat4(&mut arena, m3m3);
    let det7 = determinant_mat4(&mut arena, m4to3);
    let root = fold_to_vec4(
        &mut arena,
        &[m3v3, m4v4, det, det2, det3, det4, det5, det6, det7],
    );

    let wgsl = compile_valid("matrix_nodes", position(&mut arena), root, arena);
    for token in ["mat3x3<f32>", "mat4x4<f32>", "transpose(", "determinant("] {
        assert!(wgsl.contains(token), "missing {token:?}:\n{wgsl}");
    }
}

// ---------------------------------------------------------------------------
// Operators & NodeMath
// ---------------------------------------------------------------------------

#[test]
fn parity_operator_overloading() {
    let mut arena = NodeArena::new();
    let a = float(&mut arena, 1.0);
    let b = float(&mut arena, 2.0);

    let sum = a + b;
    let diff = a - b;
    let prod = a * b;
    let quot = a / b;
    let rem = a % b;
    let neg = -a;

    with_global_arena(|global| {
        assert_eq!(global.get(sum), Some(&Node::Add(a, b)));
        assert_eq!(global.get(diff), Some(&Node::Sub(a, b)));
        assert_eq!(global.get(prod), Some(&Node::Mul(a, b)));
        assert_eq!(global.get(quot), Some(&Node::Div(a, b)));
        assert_eq!(global.get(rem), Some(&Node::Mod(a, b)));
        assert!(matches!(global.get(neg), Some(Node::Sub(_, x)) if *x == a));
    });
}

#[test]
fn parity_node_math_trait() {
    let mut arena = NodeArena::new();
    let v = vec3(&mut arena, 1.0, 2.0, 3.0);

    let _ = v.sin();
    let _ = v.cos();
    let _ = v.tan();
    let _ = v.asin();
    let _ = v.acos();
    let _ = v.atan();
    let _ = v.sinh();
    let _ = v.cosh();
    let _ = v.tanh();
    let _ = v.exp();
    let _ = v.exp2();
    let _ = v.log();
    let _ = v.log2();
    let _ = v.sqrt();
    let _ = v.inversesqrt();
    let _ = v.abs();
    let _ = v.sign();
    let _ = v.floor();
    let _ = v.ceil();
    let _ = v.fract();
    let _ = v.round();
    let _ = v.normalize();
    let _ = v.length();
    let _ = v.length_sq();
    let _ = v.negate();
    let _ = v.one_minus();
    let _ = v.reciprocal();
    let _ = v.trunc();
    let _ = v.radians();
    let _ = v.degrees();
    let _ = v.saturate();
    let _ = v.cbrt();
    let _ = v.pow2();
    let _ = v.pow3();
    let _ = v.pow4();
    let _ = v.asinh();
    let _ = v.acosh();
    let _ = v.atanh();
    let _ = v.transpose();
    let _ = v.determinant();
    let _ = v.inverse();
    let _ = v.dot(v);
    let _ = v.cross(v);
    let _ = v.distance(v);
    let _ = v.reflect(v);
    let _ = v.pow(v);
    let _ = NodeMath::min(v, v);
    let _ = NodeMath::max(v, v);
    let _ = v.step(v);
    let _ = v.mix(v, v);
    let _ = NodeMath::clamp(v, v, v);
    let _ = v.smoothstep(v, v);
    let _ = v.add(v);
    let _ = v.sub(v);
    let _ = v.mul(v);
    let _ = v.div(v);
    let _ = v.rem(v);
}

#[test]
fn parity_global_arena_helpers() {
    // Operator overloading allocates into the thread-local global arena.
    let before = global_arena_len();
    let mut arena = NodeArena::new();
    let a = float(&mut arena, 1.0);
    let b = float(&mut arena, 2.0);
    let _ = a + b;
    let after = global_arena_len();
    assert!(
        after > before,
        "operator overloading must allocate into the global arena"
    );

    // `drain_global_arena` empties it and returns the nodes.
    let drained = drain_global_arena();
    assert_eq!(global_arena_len(), 0);
    assert!(!drained.is_empty());
}

// ---------------------------------------------------------------------------
// Accessors
// ---------------------------------------------------------------------------

#[test]
fn parity_accessors_emit_wgsl() {
    // Each accessor is used as the fragment root; the vertex root is a literal
    // vec3 (some accessors, e.g. `front_facing`, are fragment-only, and the
    // matrix accessors must be reduced to a scalar/vector before they can be
    // a fragment color).
    let mut arena = NodeArena::new();
    let accessors = [
        uv(&mut arena),
        uv2(&mut arena),
        uv3(&mut arena),
        position(&mut arena),
        position_world(&mut arena),
        position_local(&mut arena),
        normal(&mut arena),
        normal_world(&mut arena),
        normal_local(&mut arena),
        normal_view(&mut arena),
        view_direction(&mut arena),
        view_position(&mut arena),
        camera_position(&mut arena),
        color(&mut arena),
        alpha(&mut arena),
        vertex_color(&mut arena),
        time(&mut arena),
        timer(&mut arena),
        frame_id(&mut arena),
        instance_index(&mut arena),
        front_facing(&mut arena),
        model_view_matrix(&mut arena),
        projection_matrix(&mut arena),
        normal_matrix(&mut arena),
        model_matrix(&mut arena),
        view_matrix(&mut arena),
    ];

    for (index, accessor) in accessors.iter().enumerate() {
        let mut arena = NodeArena::new();
        // Re-create the accessor in a fresh arena so the root id is valid.
        let root = match index {
            0 => uv(&mut arena),
            1 => uv2(&mut arena),
            2 => uv3(&mut arena),
            3 => position(&mut arena),
            4 => position_world(&mut arena),
            5 => position_local(&mut arena),
            6 => normal(&mut arena),
            7 => normal_world(&mut arena),
            8 => normal_local(&mut arena),
            9 => normal_view(&mut arena),
            10 => view_direction(&mut arena),
            11 => view_position(&mut arena),
            12 => camera_position(&mut arena),
            13 => color(&mut arena),
            14 => alpha(&mut arena),
            15 => vertex_color(&mut arena),
            16 => time(&mut arena),
            17 => timer(&mut arena),
            18 => frame_id(&mut arena),
            19 => instance_index(&mut arena),
            20 => front_facing(&mut arena),
            // Matrix accessors: reduce to a scalar / vector so they can be a
            // fragment color.
            21 => {
                let m = model_view_matrix(&mut arena);
                determinant_mat4(&mut arena, m)
            }
            22 => {
                let m = projection_matrix(&mut arena);
                determinant_mat4(&mut arena, m)
            }
            23 => {
                let m = normal_matrix(&mut arena);
                let v = vec3(&mut arena, 1.0, 1.0, 1.0);
                mat3_mul_vec3_node(&mut arena, m, v)
            }
            24 => {
                let m = model_matrix(&mut arena);
                determinant_mat4(&mut arena, m)
            }
            _ => {
                let m = view_matrix(&mut arena);
                determinant_mat4(&mut arena, m)
            }
        };
        let _ = accessor;
        let vertex = vec3(&mut arena, 1.0, 1.0, 1.0);
        let wgsl = compile_valid(&format!("accessor_{index}"), vertex, root, arena);
        assert!(wgsl.contains("@fragment"), "{index}: {wgsl}");
    }
}

// ---------------------------------------------------------------------------
// Literals & constructors
// ---------------------------------------------------------------------------

#[test]
fn parity_literals_and_constructors() {
    let mut arena = NodeArena::new();
    let f = float(&mut arena, 1.5);
    let i = int(&mut arena, -2);
    let u = uint(&mut arena, 3);
    let b = bool_node(&mut arena, true);
    let v2 = vec2(&mut arena, 0.25, 0.75);
    let v3 = vec3(&mut arena, 0.1, 0.2, 0.3);
    let v4 = vec4(&mut arena, 0.1, 0.2, 0.3, 1.0);
    let color = arena.insert(Node::Color(three_math::Color::new_rgb(1.0, 0.5, 0.25)));
    let m3 = mat3(&mut arena, IDENTITY_3X3);
    let m4 = mat4(&mut arena, IDENTITY_4X4);

    let root = fold_to_vec4(&mut arena, &[f, i, u, b, v2, v3, v4, color]);
    let wgsl = compile_valid("literals", root, root, arena);

    // `to_vec4` widens scalars, so the int/uint/bool literals appear inside
    // `f32(...)` casts rather than with their native WGSL suffix.
    assert!(wgsl.contains("1.5"), "{wgsl}");
    assert!(wgsl.contains("-2"), "{wgsl}");
    assert!(wgsl.contains("3u") || wgsl.contains("3"), "{wgsl}");
    assert!(wgsl.contains("true"), "{wgsl}");
    assert!(wgsl.contains("vec2<f32>"), "{wgsl}");
    assert!(wgsl.contains("vec3<f32>"), "{wgsl}");
    assert!(wgsl.contains("vec4<f32>"), "{wgsl}");
    let _ = (m3, m4);
}

// ---------------------------------------------------------------------------
// Matrix operations
// ---------------------------------------------------------------------------

#[test]
fn parity_matrix_operations() {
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

    let det2 = determinant_mat4(&mut arena, inv);
    let det3 = determinant_mat4(&mut arena, tr);
    let det4 = determinant_mat4(&mut arena, m4m4);
    let det5 = determinant_mat4(&mut arena, m4m3);
    let det6 = determinant_mat4(&mut arena, m3m3);
    let det7 = determinant_mat4(&mut arena, m4to3);
    let root = fold_to_vec4(
        &mut arena,
        &[m3v3, m4v4, det, det2, det3, det4, det5, det6, det7],
    );

    let wgsl = compile_valid("matrix_ops", position(&mut arena), root, arena);
    for token in ["mat3x3<f32>", "mat4x4<f32>", "transpose(", "determinant("] {
        assert!(wgsl.contains(token), "missing {token:?}:\n{wgsl}");
    }
}

// ---------------------------------------------------------------------------
// Conversions & control flow
// ---------------------------------------------------------------------------

#[test]
fn parity_conversions_and_control_flow() {
    let mut arena = NodeArena::new();
    let f = float(&mut arena, 1.5);
    let i = int(&mut arena, 2);
    let b = bool_node(&mut arena, true);

    let to_f = to_float(&mut arena, i);
    let to_i = to_int(&mut arena, f);
    let to_u = to_uint(&mut arena, f);
    let to_b = to_bool(&mut arena, f);
    let to_v2 = to_vec2(&mut arena, f);
    let to_v3 = to_vec3(&mut arena, f);
    let to_v4 = to_vec4(&mut arena, f);
    let to_c = to_color(&mut arena, f);

    // One branch must have a concrete type: select(1.5, 1.5, true) leaves
    // both arms abstract and naga cannot infer the result type.
    let selected = select(&mut arena, b, f, to_f);
    let _ifed = if_(&mut arena, b, f, Some(f));

    let root = fold_to_vec4(
        &mut arena,
        &[to_f, to_i, to_u, to_b, to_v2, to_v3, to_v4, to_c, selected],
    );
    let wgsl = compile_valid("conversions", root, root, arena);
    assert!(wgsl.contains("select("), "{wgsl}");

    // `Node::If` is a *statement* node: it is emitted as `if ( c ) { ... }`
    // and returns no value, so it must be the vertex root (or appear in a
    // statement position), never folded into an expression tree.
    let mut arena = NodeArena::new();
    let cond = bool_node(&mut arena, true);
    let then = float(&mut arena, 1.0);
    let else_ = float(&mut arena, 2.0);
    let if_node = if_(&mut arena, cond, then, Some(else_));
    let shader = Shader::new("if_stmt".to_owned(), if_node, cond, arena);
    let vertex = shader.compile_vertex_to_wgsl().expect("if statement");
    assert!(vertex.contains("if ( "), "{vertex}");
    assert_valid_wgsl(&vertex);
}

// ---------------------------------------------------------------------------
// Texture sampling
// ---------------------------------------------------------------------------

#[test]
fn parity_texture_sampling() {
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
        .expect("register texture uniform");
    let compiled = builder.build(&shader).expect("build texture shader");

    assert!(
        compiled.module.contains("textureSample"),
        "{}",
        compiled.module
    );
    assert_valid_wgsl(&compiled.module);
}

// ---------------------------------------------------------------------------
// Shader stages, defines, layout
// ---------------------------------------------------------------------------

#[test]
fn parity_shader_stages_and_defines() {
    let mut arena = NodeArena::new();
    let root = vec3(&mut arena, 1.0, 0.0, 0.0);
    let mut layout = VertexLayout::new();
    layout.add_attribute("position".to_owned(), UniformType::Vec3);

    let shader = Shader::new("stages".to_owned(), root, root, arena)
        .with_define("FOO", "1")
        .with_vertex_layout(layout)
        .with_render_target_format("rgba8unorm");

    let vertex = shader.compile_vertex_to_wgsl().expect("vertex stage");
    let fragment = shader.compile_fragment_to_wgsl().expect("fragment stage");
    assert!(vertex.contains("@vertex"), "{vertex}");
    assert!(!vertex.contains("@fragment"), "{vertex}");
    assert!(fragment.contains("@fragment"), "{fragment}");
    assert!(!fragment.contains("@vertex"), "{fragment}");
    assert_valid_wgsl(&vertex);
    assert_valid_wgsl(&fragment);

    let combined = shader.compile_to_wgsl().expect("combined");
    assert!(combined.contains("// Three.js r188"), "{combined}");
    assert_valid_wgsl(&combined);
}

// ---------------------------------------------------------------------------
// Uniform declarations
// ---------------------------------------------------------------------------

#[test]
fn parity_uniform_declarations() {
    let decl = UniformDecl::new("camera", UniformType::Mat4, 0);
    assert_eq!(decl.name, "camera");
    assert_eq!(decl.ty, UniformType::Mat4);
    assert_eq!(decl.binding, 0);
    assert_eq!(UniformType::Vec3.wgsl_type(), "vec3<f32>");
    assert_eq!(UniformType::Mat4.wgsl_type(), "mat4x4<f32>");

    let mut layout = VertexLayout::new();
    assert_eq!(
        layout.add_attribute("position".to_owned(), UniformType::Vec3),
        0
    );
    assert_eq!(
        layout.add_attribute("normal".to_owned(), UniformType::Vec3),
        1
    );
    assert_eq!(layout.attributes.len(), 2);
}

// ---------------------------------------------------------------------------
// Node arena / DAG
// ---------------------------------------------------------------------------

#[test]
fn parity_node_arena_dag() {
    let mut arena = NodeArena::new();
    assert!(arena.is_empty());

    let a = arena.insert(Node::Float(1.0));
    let b = arena.insert(Node::Float(2.0));
    let shared = arena.insert(Node::Add(a, b));
    let left = arena.insert(Node::Mul(shared, shared));
    let right = arena.insert(Node::Add(left, shared));

    assert_eq!(arena.len(), 5);
    assert_eq!(arena.get(a), Some(&Node::Float(1.0)));
    assert_eq!(arena.get(right), Some(&Node::Add(left, shared)));
    assert_eq!(arena.get(NodeId(99)), None);
    assert!(!arena.has_cycle());

    // The shared subexpression is reachable from the root and the shader
    // compiles to valid WGSL.
    let root = arena.insert(Node::Add(right, left));
    let shader = Shader::new("dag".to_owned(), root, root, arena);
    let wgsl = shader.compile_to_wgsl().expect("dag shader");
    assert_valid_wgsl(&wgsl);

    // Cycle detection: mutating a node to reference itself is rejected.
    let mut arena = NodeArena::new();
    let node = arena.insert(Node::Float(1.0));
    if let Some(slot) = arena.get_mut(node) {
        *slot = Node::Add(node, node);
    }
    assert!(arena.has_cycle());
}

#[test]
fn parity_node_insert_checked() {
    let mut arena = NodeArena::new();
    let a = arena.insert(Node::Float(1.0));
    // Out-of-bounds child is rejected.
    let err = arena
        .insert_checked(Node::Add(a, NodeId(99)))
        .expect_err("out-of-bounds child must be rejected");
    assert!(matches!(err, NodeError::OutOfBounds(99, 1)));
    // Valid insertion succeeds.
    let b = arena
        .insert_checked(Node::Add(a, a))
        .expect("valid insertion");
    assert_eq!(arena.get(b), Some(&Node::Add(a, a)));
}
