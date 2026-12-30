//! The WGSL emitter.
//!
//! This module is a Rust port of Three.js r188's
//! [`WGSLNodeBuilder`](https://github.com/mrdoob/three.js/blob/dev/src/renderers/webgpu/nodes/WGSLNodeBuilder.js).
//! It turns a [`Context`] (populated by [`NodeBuilder`](crate::context::NodeBuilder))
//! into a WGSL module that is accepted by `naga::front::wgsl::parse_str` and
//! `naga::valid::Validator`.
//!
//! # Module layout
//!
//! ```wgsl
//! // Three.js r188 - Node System
//! // directives
//! // structs          (VaryingsStruct + user structs)
//! // uniforms         (@binding(0..N) @group(0))
//! // varyings         (var<private> varyings : VaryingsStruct)
//! // vars             (module-scope var<private>)
//! // codes            (polyfills / helper functions)
//! // functions        (user TSL functions)
//! @vertex   fn vertex_main( ... )   -> VaryingsStruct { ... }
//! @fragment fn fragment_main( ... ) -> @location(0) vec4<f32> { ... }
//! ```
//!
//! # Emission model
//!
//! The emitter is a single-pass recursive descent over the node DAG. Every node
//! is emitted at most once per stage (common-subexpression elimination) and the
//! resulting snippet is cached. Nodes that need statements (`If`, `Var`, user
//! function calls) append to the stage flow and return the name of the value
//! they produced.
//!
//! Shared subexpressions (referenced more than once) whose snippet is at least
//! [`HOIST_MIN_SNIPPET_LEN`] characters are hoisted into a `let` binding at the
//! top level of the current function. This keeps deep DAGs with 3-5× sharing
//! (the simplex-noise graphs) linear-sized instead of exponentially inlined.
//!
//! # Validity guarantees
//!
//! * Every uniform lives in `@group(0)` with bindings `0..N`.
//! * Every varying uses `@location(N)` with an allocation-order layout.
//! * Every node variant has an arm; unknown variants are a compile error unless
//!   they are one of the deliberately-underspecified compound nodes from
//!   CONTRACTS.md §9.1 (`Refract`, `Lighting`, `Pbr`, `Fog`, `ToneMapping`,
//!   `Skinning`, `Morph`, `ConstructMat3`, `ConstructMat4`), which return
//!   [`TslError::UnsupportedNode`] so that downstream agents can register
//!   emitters without breaking this crate.

use std::collections::HashSet as StdHashSet;
use std::fmt;

use hashbrown::{HashMap, HashSet};

use crate::context::{
    Context, FunctionBody, FunctionEntry, Interpolation, Result, Shader, ShaderStage, StructMember,
    TslError, UniformDecl, UniformTypeExt, VertexLayout,
};
use crate::node::{FunctionId, Node, NodeArena, NodeId};
use crate::types::{SwizzleMask, UniformType, VarId};

/// Minimum snippet length (in characters) for a shared subexpression to be
/// hoisted into a `let` binding.
///
/// Hoisting every shared node would bloat the flow with trivial bindings
/// (`let tsl_tmp_0 = 1.0;`), while hoisting none of them lets a deep DAG with
/// 3-5× sharing (the simplex-noise graphs) expand exponentially. A node whose
/// snippet is shorter than this threshold is always cheaper to inline.
const HOIST_MIN_SNIPPET_LEN: usize = 64;

/// The compiled output of a [`Shader`].
#[derive(Clone, Debug)]
pub struct CompiledShader {
    /// The shader name.
    pub name: String,
    /// The standalone vertex WGSL module.
    pub vertex: String,
    /// The standalone fragment WGSL module.
    pub fragment: String,
    /// The combined WGSL module (both entry points).
    pub module: String,
    /// The uniforms used by the shader.
    pub uniforms: Vec<UniformDecl>,
    /// The varyings used by the shader.
    pub varyings: Vec<VaryingDecl>,
    /// The vertex buffer layout.
    pub vertex_layout: VertexLayout,
}

/// A varying declaration emitted by the compiler.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VaryingDecl {
    /// The WGSL identifier.
    pub name: String,
    /// The varying type.
    pub ty: UniformType,
    /// The `@location(N)` index.
    pub location: u32,
    /// The interpolation qualifier.
    pub interpolation: Option<Interpolation>,
}

/// The WGSL emitter.
///
/// Stateless: all mutable state lives in the internal [`Emitter`]. Create one
/// with [`WgslEmitter::new`] or use the associated functions directly.
#[derive(Clone, Copy, Debug, Default)]
pub struct WgslEmitter;

/// The WGSL polyfills emitted on demand.
const POLYFILLS: &[(&str, &str)] = &[
    (
        "tsl_xor",
        "fn tsl_xor( a : bool, b : bool ) -> bool { return ( a || b ) && !( a && b ); }",
    ),
    (
        "tsl_mod_float",
        "fn tsl_mod_float( x : f32, y : f32 ) -> f32 { return x - y * floor( x / y ); }",
    ),
    (
        "tsl_mod_vec2",
        "fn tsl_mod_vec2( x : vec2f, y : vec2f ) -> vec2f { return x - y * floor( x / y ); }",
    ),
    (
        "tsl_mod_vec3",
        "fn tsl_mod_vec3( x : vec3f, y : vec3f ) -> vec3f { return x - y * floor( x / y ); }",
    ),
    (
        "tsl_mod_vec4",
        "fn tsl_mod_vec4( x : vec4f, y : vec4f ) -> vec4f { return x - y * floor( x / y ); }",
    ),
    (
        "tsl_lighting",
        r"fn tsl_lighting( model : u32, diffuse : vec3f, specular : vec3f, normal : vec3f, view_direction : vec3f, l0 : vec3f, l1 : vec3f, l2 : vec3f, l3 : vec3f ) -> vec3f {
	let n = normalize( normal );
	let v = normalize( view_direction );
	let irradiance = l0 + l1 + l2 + l3;
	var result = diffuse * irradiance;
	if ( model >= 1u ) {
		let h = normalize( v + vec3f( 0.0, 1.0, 0.0 ) );
		result = result + specular * pow( max( dot( n, h ), 0.0 ), 32.0 );
	}
	return result;
}",
    ),
    (
        "tsl_pbr",
        r"fn tsl_pbr( diffuse : vec3f, metalness : f32, roughness : f32, normal : vec3f, view_direction : vec3f, emissive : vec3f, environment : vec3f, occlusion : f32 ) -> vec3f {
	let n = normalize( normal );
	let v = normalize( view_direction );
	let f0 = mix( vec3f( 0.04 ), diffuse, metalness );
	let ndv = max( dot( n, v ), 0.0 );
	let fresnel = f0 + ( vec3f( 1.0 ) - f0 ) * pow( 1.0 - ndv, 5.0 );
	let k = roughness * roughness * 0.5;
	let ggx = roughness / ( 3.14159265359 * ndv * ndv * ( k * k ) + 0.0001 );
	let specular = fresnel * ggx * environment;
	let diffuse_term = diffuse * ( vec3f( 1.0 ) - metalness ) * environment * occlusion;
	return diffuse_term + specular + emissive;
}",
    ),
    (
        "tsl_fog",
        r"fn tsl_fog( color : vec3f, density : f32, far : f32, depth : f32, exp2 : bool ) -> vec3f {
	let factor = select( clamp( depth / far, 0.0, 1.0 ), 1.0 - exp( -density * density * depth * depth ), exp2 );
	return mix( color, vec3f( 1.0 ), factor );
}",
    ),
    (
        "tsl_tone_mapping",
        r"fn tsl_tone_mapping( mode : u32, color : vec3f, exposure : f32 ) -> vec3f {
	let c = color * exposure;
	if ( mode == 0u ) { return c; }
	if ( mode == 1u ) { return c / ( vec3f( 1.0 ) + c ); }
	if ( mode == 2u ) { return c * ( 3.0 * c + 0.15 ) / ( c * ( 5.0 * c + 0.5 ) + 0.15 ); }
	let a = 2.51; let b = 0.03; let d = 2.43; let e = 0.59; let f = 0.14;
	return clamp( ( c * ( a * c + b ) ) / ( c * ( d * c + e ) + f ), vec3f( 0.0 ), vec3f( 1.0 ) );
}",
    ),
    (
        "tsl_skinning",
        r"fn tsl_skinning( bind_matrix : mat4x4<f32>, bind_matrix_inverse : mat4x4<f32>, bone_matrix : mat4x4<f32>, skin_weight : vec4f, skin_index : vec4f, input : vec3f, is_normal : bool ) -> vec3f {
	let m = bone_matrix * skin_weight.x;
	let skinned = bind_matrix_inverse * m * bind_matrix * vec4f( input, 1.0 );
	return select( skinned.xyz, normalize( skinned.xyz ), is_normal );
}",
    ),
    (
        "tsl_morph",
        r"fn tsl_morph( input : vec3f, influences : vec4f, t0 : vec3f, t1 : vec3f, t2 : vec3f, t3 : vec3f ) -> vec3f {
	return input + t0 * influences.x + t1 * influences.y + t2 * influences.z + t3 * influences.w;
}",
    ),
    (
        "tsl_mat3",
        r"fn tsl_mat3( m0 : f32, m1 : f32, m2 : f32, m3 : f32, m4 : f32, m5 : f32, m6 : f32, m7 : f32, m8 : f32 ) -> mat3x3<f32> {
	return mat3x3<f32>( m0, m1, m2, m3, m4, m5, m6, m7, m8 );
}",
    ),
    (
        "tsl_mat4",
        r"fn tsl_mat4( m0 : f32, m1 : f32, m2 : f32, m3 : f32, m4 : f32, m5 : f32, m6 : f32, m7 : f32, m8 : f32, m9 : f32, m10 : f32, m11 : f32, m12 : f32, m13 : f32, m14 : f32, m15 : f32 ) -> mat4x4<f32> {
	return mat4x4<f32>( m0, m1, m2, m3, m4, m5, m6, m7, m8, m9, m10, m11, m12, m13, m14, m15 );
}",
    ),
    (
        "tsl_inverse_mat4",
        r"fn tsl_inverse_mat4( m : mat4x4<f32> ) -> mat4x4<f32> {
	let a00 = m[ 0 ][ 0 ]; let a01 = m[ 0 ][ 1 ]; let a02 = m[ 0 ][ 2 ]; let a03 = m[ 0 ][ 3 ];
	let a10 = m[ 1 ][ 0 ]; let a11 = m[ 1 ][ 1 ]; let a12 = m[ 1 ][ 2 ]; let a13 = m[ 1 ][ 3 ];
	let a20 = m[ 2 ][ 0 ]; let a21 = m[ 2 ][ 1 ]; let a22 = m[ 2 ][ 2 ]; let a23 = m[ 2 ][ 3 ];
	let a30 = m[ 3 ][ 0 ]; let a31 = m[ 3 ][ 1 ]; let a32 = m[ 3 ][ 2 ]; let a33 = m[ 3 ][ 3 ];
	let b00 = a00 * a11 - a01 * a10;
	let b01 = a00 * a12 - a02 * a10;
	let b02 = a00 * a13 - a03 * a10;
	let b03 = a01 * a12 - a02 * a11;
	let b04 = a01 * a13 - a03 * a11;
	let b05 = a02 * a13 - a03 * a12;
	let b06 = a20 * a31 - a21 * a30;
	let b07 = a20 * a32 - a22 * a30;
	let b08 = a20 * a33 - a23 * a30;
	let b09 = a21 * a32 - a22 * a31;
	let b10 = a21 * a33 - a23 * a31;
	let b11 = a22 * a33 - a23 * a32;
	let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
	return mat4x4<f32>(
		a11 * b11 - a12 * b10 + a13 * b09,
		a02 * b10 - a01 * b11 - a03 * b09,
		a31 * b05 - a32 * b04 + a33 * b03,
		a22 * b04 - a21 * b05 - a23 * b03,
		a12 * b08 - a10 * b11 - a13 * b07,
		a00 * b11 - a02 * b08 + a03 * b07,
		a32 * b02 - a30 * b05 - a33 * b01,
		a20 * b05 - a22 * b02 + a23 * b01,
		a10 * b10 - a11 * b08 + a13 * b06,
		a01 * b08 - a00 * b10 - a03 * b06,
		a30 * b04 - a31 * b02 + a33 * b00,
		a21 * b02 - a20 * b04 - a23 * b00,
		a11 * b07 - a10 * b09 - a12 * b06,
		a00 * b09 - a01 * b07 + a02 * b06,
		a31 * b01 - a30 * b03 - a32 * b00,
		a20 * b03 - a21 * b01 + a22 * b00
	) * ( 1.0 / det );
}",
    ),
];

impl WgslEmitter {
    /// Creates a new emitter.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Compiles `shader` into a [`CompiledShader`].
    ///
    /// Runs the fragment stage first (so the vertex stage knows which varyings
    /// the fragment reads), then the vertex stage, then assembles the module.
    pub fn compile(ctx: &mut Context<'_>, shader: &Shader) -> Result<CompiledShader> {
        prepare_context(ctx, shader)?;
        let fragment = Self::build_stage(ctx, shader.fragment, ShaderStage::Fragment, None)?;
        let inherited = fragment.used_varyings.clone();
        let vertex = Self::build_stage(ctx, shader.vertex, ShaderStage::Vertex, Some(&inherited))?;
        ctx.validate()?;

        let module = assemble(ctx, Some(&vertex), Some(&fragment), &shader.defines);
        let vertex_wgsl = assemble(ctx, Some(&vertex), None, &shader.defines);
        let fragment_wgsl = assemble(ctx, None, Some(&fragment), &shader.defines);

        let uniforms = ctx
            .uniforms
            .iter()
            .enumerate()
            .filter(|(index, _)| {
                vertex.used_uniforms.get(*index).copied().unwrap_or(false)
                    || fragment.used_uniforms.get(*index).copied().unwrap_or(false)
            })
            .map(|(_, uniform)| uniform.decl.clone())
            .collect();
        let varyings = ctx
            .varyings
            .iter()
            .enumerate()
            .filter(|(index, _)| {
                vertex.used_varyings.get(*index).copied().unwrap_or(false)
                    || fragment.used_varyings.get(*index).copied().unwrap_or(false)
            })
            .map(|(_, varying)| VaryingDecl {
                name: varying.name.clone(),
                ty: varying.ty,
                location: varying.location,
                interpolation: varying.interpolation,
            })
            .collect();

        Ok(CompiledShader {
            name: shader.name.clone(),
            vertex: vertex_wgsl,
            fragment: fragment_wgsl,
            module,
            uniforms,
            varyings,
            vertex_layout: shader.vertex_layout.clone(),
        })
    }

    /// Compiles `shader` and returns the combined WGSL module.
    pub fn compile_to_wgsl(ctx: &mut Context<'_>, shader: &Shader) -> Result<String> {
        Ok(Self::compile(ctx, shader)?.module)
    }

    /// Compiles a single stage of `shader` to a standalone WGSL module.
    pub fn compile_stage_to_wgsl(
        ctx: &mut Context<'_>,
        shader: &Shader,
        stage: ShaderStage,
    ) -> Result<String> {
        prepare_context(ctx, shader)?;
        let root = match stage {
            ShaderStage::Vertex => shader.vertex,
            ShaderStage::Fragment => shader.fragment,
            _ => return Err(TslError::UnsupportedNode("compute stage".to_string())),
        };
        let output = Self::build_stage(ctx, root, stage, None)?;
        ctx.validate()?;
        let vertex = if stage == ShaderStage::Vertex {
            Some(&output)
        } else {
            None
        };
        let fragment = if stage == ShaderStage::Fragment {
            Some(&output)
        } else {
            None
        };
        Ok(assemble(ctx, vertex, fragment, &shader.defines))
    }

    /// Emits a single node as a standalone expression in `stage`.
    ///
    /// The returned string is a WGSL *snippet*, not a module.
    pub fn emit_expression(
        ctx: &mut Context<'_>,
        stage: ShaderStage,
        node: NodeId,
    ) -> Result<String> {
        let mut emitter = Emitter::new(ctx, stage);
        emitter.emit_expression(node)
    }

    /// Builds one stage of a shader.
    fn build_stage(
        ctx: &mut Context<'_>,
        root: NodeId,
        stage: ShaderStage,
        inherited_varyings: Option<&[bool]>,
    ) -> Result<StageOutput> {
        let mut emitter = Emitter::new(ctx, stage);
        emitter.hoist = true;
        if let Some(inherited) = inherited_varyings {
            emitter.inherit_varyings(inherited);
        }
        let result = emitter.emit_root(root)?;
        emitter.finish(root, result)
    }
}

/// Merges the shader's pre-declared uniforms and vertex layout into `ctx`.
fn prepare_context(ctx: &mut Context<'_>, shader: &Shader) -> Result<()> {
    for decl in &shader.uniforms {
        ctx.add_uniform(&decl.name, decl.ty, decl.binding)?;
    }
    for attribute in &shader.vertex_layout.attributes {
        if !ctx
            .attributes
            .iter()
            .any(|existing| existing.name == attribute.name)
        {
            ctx.attributes.push(attribute.clone());
            ctx.next_attribute_location = ctx
                .next_attribute_location
                .max(attribute.location.saturating_add(1));
        }
    }
    Ok(())
}

/// The per-stage output of the emitter.
struct StageOutput {
    /// The generated flow code (already indented).
    flow: String,
    /// The emitted user functions, as `(index, code)` pairs.
    functions: Vec<(usize, String)>,
    /// Which uniforms were used, indexed by `Context::uniforms`.
    used_uniforms: Vec<bool>,
    /// Which varyings were used, indexed by `Context::varyings`.
    used_varyings: Vec<bool>,
    /// Which attributes were used, indexed by `Context::attributes`.
    used_attributes: Vec<bool>,
    /// Which built-ins were used, indexed by `Context::builtins`.
    used_builtins: Vec<bool>,
    /// Which structs were used, indexed by `Context::structs`.
    used_structs: Vec<bool>,
    /// Which module-scope variables were used, indexed by `Context::vars`.
    used_vars: Vec<bool>,
    /// Which polyfill codes were used.
    used_codes: HashSet<String>,
}

/// Counts how many times each node is referenced as a child in `arena`.
///
/// The emitter uses this to decide which shared subexpressions are worth
/// hoisting into `let` bindings (see [`Emitter::emit_expression`]). The count
/// covers the whole arena, so it may over-approximate the reachable subgraph;
/// hoisting one extra node is harmless.
fn compute_use_counts(arena: &NodeArena) -> HashMap<NodeId, u32> {
    let mut counts = HashMap::new();
    for (_, node) in arena.iter() {
        for child in node.children() {
            *counts.entry(child).or_insert(0) += 1;
        }
    }
    counts
}

/// The recursive emitter.
struct Emitter<'a, 'b> {
    /// The build context.
    ctx: &'a mut Context<'b>,
    /// The current stage.
    stage: ShaderStage,
    /// Common-subexpression cache: node -> snippet.
    cache: HashMap<NodeId, String>,
    /// Child-reference count per node (see [`compute_use_counts`]).
    use_counts: HashMap<NodeId, u32>,
    /// The current indentation depth.
    tab: usize,
    /// Function-local variables already declared in the flow.
    declared_vars: HashSet<VarId>,
    /// Module-scope variables already assigned in the flow.
    assigned_vars: HashSet<VarId>,
    /// Function parameters, by variable id.
    param_vars: HashMap<VarId, String>,
    /// Which uniforms were used.
    used_uniforms: Vec<bool>,
    /// Which varyings were used.
    used_varyings: Vec<bool>,
    /// Which attributes were used.
    used_attributes: Vec<bool>,
    /// Which built-ins were used.
    used_builtins: Vec<bool>,
    /// Which structs were used.
    used_structs: Vec<bool>,
    /// Which functions were used.
    used_functions: Vec<bool>,
    /// Which module-scope variables were used.
    used_vars: Vec<bool>,
    /// Which polyfill codes were used.
    used_codes: HashSet<String>,
    /// Whether shared subexpressions may be hoisted into `let` bindings.
    ///
    /// Enabled for full-stage builds (the flow is emitted); disabled for the
    /// standalone [`WgslEmitter::emit_expression`] API, which returns only a
    /// snippet and cannot carry the hoisted bindings.
    hoist: bool,
    /// Counter for generated statement names.
    statement_counter: u32,
}

impl<'a, 'b> Emitter<'a, 'b> {
    /// Creates a new emitter for `stage`.
    fn new(ctx: &'a mut Context<'b>, stage: ShaderStage) -> Self {
        let use_counts = compute_use_counts(ctx.arena);
        let mut emitter = Self {
            ctx,
            stage,
            cache: HashMap::new(),
            use_counts,
            tab: 1,
            declared_vars: HashSet::new(),
            assigned_vars: HashSet::new(),
            param_vars: HashMap::new(),
            used_uniforms: Vec::new(),
            used_varyings: Vec::new(),
            used_attributes: Vec::new(),
            used_builtins: Vec::new(),
            used_structs: Vec::new(),
            used_functions: Vec::new(),
            used_vars: Vec::new(),
            used_codes: HashSet::new(),
            hoist: false,
            statement_counter: 0,
        };
        emitter.resize_used();
        if stage == ShaderStage::Vertex {
            let _ = emitter.ctx.get_builtin(
                "position",
                "builtinClipSpace",
                UniformType::Vec4,
                ShaderStage::Vertex,
            );
            emitter.resize_used();
            emitter.mark_builtin_by_name("position", ShaderStage::Vertex);
        }
        emitter
    }

    /// Resizes the `used_*` vectors to the context's declaration counts.
    fn resize_used(&mut self) {
        self.used_uniforms.resize(self.ctx.uniforms.len(), false);
        self.used_varyings.resize(self.ctx.varyings.len(), false);
        self.used_attributes
            .resize(self.ctx.attributes.len(), false);
        self.used_builtins.resize(self.ctx.builtins.len(), false);
        self.used_structs.resize(self.ctx.structs.len(), false);
        self.used_functions.resize(self.ctx.functions.len(), false);
        self.used_vars.resize(self.ctx.vars.len(), false);
    }

    /// Marks a uniform as used.
    fn mark_uniform(&mut self, index: usize) {
        self.used_uniforms.resize(self.ctx.uniforms.len(), false);
        if let Some(slot) = self.used_uniforms.get_mut(index) {
            *slot = true;
        }
    }

    /// Marks a varying as used.
    fn mark_varying(&mut self, index: usize) {
        self.used_varyings.resize(self.ctx.varyings.len(), false);
        if let Some(slot) = self.used_varyings.get_mut(index) {
            *slot = true;
        }
    }

    /// Marks an attribute as used.
    fn mark_attribute(&mut self, index: usize) {
        self.used_attributes
            .resize(self.ctx.attributes.len(), false);
        if let Some(slot) = self.used_attributes.get_mut(index) {
            *slot = true;
        }
    }

    /// Marks a built-in as used.
    fn mark_builtin(&mut self, index: usize) {
        self.used_builtins.resize(self.ctx.builtins.len(), false);
        if let Some(slot) = self.used_builtins.get_mut(index) {
            *slot = true;
        }
    }

    /// Marks a built-in as used, looking it up by name and stage.
    fn mark_builtin_by_name(&mut self, builtin: &str, stage: ShaderStage) {
        if let Some(index) = self
            .ctx
            .builtins
            .iter()
            .position(|entry| entry.builtin == builtin && entry.stage == stage)
        {
            self.mark_builtin(index);
        }
    }

    /// Marks a struct as used.
    fn mark_struct(&mut self, index: usize) {
        self.used_structs.resize(self.ctx.structs.len(), false);
        if let Some(slot) = self.used_structs.get_mut(index) {
            *slot = true;
        }
    }

    /// Marks a function as used.
    fn mark_function(&mut self, index: usize) {
        self.used_functions.resize(self.ctx.functions.len(), false);
        if let Some(slot) = self.used_functions.get_mut(index) {
            *slot = true;
        }
    }

    /// Marks a module-scope variable as used.
    fn mark_var(&mut self, index: usize) {
        self.used_vars.resize(self.ctx.vars.len(), false);
        if let Some(slot) = self.used_vars.get_mut(index) {
            *slot = true;
        }
    }

    /// Includes a polyfill by name.
    fn include_polyfill(&mut self, name: &str) {
        if let Some((_, code)) = POLYFILLS.iter().find(|(polyfill, _)| *polyfill == name) {
            self.ctx.add_code(code);
            self.used_codes.insert(code.to_string());
        }
    }

    /// Inherits the varyings used by the fragment stage.
    fn inherit_varyings(&mut self, inherited: &[bool]) {
        self.used_varyings = inherited.to_vec();
        self.used_varyings.resize(self.ctx.varyings.len(), false);
    }

    /// Emits the producers of the inherited varyings.
    fn emit_varying_producers(&mut self) -> Result<()> {
        let producers: Vec<(usize, NodeId)> = self
            .ctx
            .varyings
            .iter()
            .enumerate()
            .filter(|(index, _)| self.used_varyings.get(*index).copied().unwrap_or(false))
            .filter_map(|(index, varying)| varying.producer.map(|producer| (index, producer)))
            .collect();
        for (index, producer) in producers {
            let snippet = self.emit_expression(producer)?;
            let name = self.ctx.varyings[index].name.clone();
            self.add_line_flow_code(&format!("varyings.{name} = {snippet}"));
            self.mark_varying(index);
        }
        Ok(())
    }

    /// Emits the root node of the stage.
    fn emit_root(&mut self, root: NodeId) -> Result<String> {
        if self.stage == ShaderStage::Vertex {
            self.emit_varying_producers()?;
        }
        // A struct-typed uniform has no member-access node, so it cannot be
        // emitted as a plain identifier: the stage root must be a `vec4<f32>`.
        // Flatten the struct's members into a `vec4<f32>` instead.
        if let Some((name, members)) = self.struct_uniform_root(root) {
            if let Some(index) = self.ctx.uniform_by_node.get(&root).copied() {
                self.mark_uniform(index);
                if let Some(struct_name) = &self.ctx.uniforms[index].wgsl_type
                    && let Some(struct_index) = self.ctx.struct_index(struct_name)
                {
                    self.mark_struct(struct_index);
                }
            }
            return Ok(flatten_struct_to_vec4(&name, &members));
        }
        self.emit_expression(root)
    }

    /// Returns the uniform name and members when `root` is a struct-typed
    /// uniform, otherwise `None`.
    fn struct_uniform_root(&self, root: NodeId) -> Option<(String, Vec<StructMember>)> {
        let index = *self.ctx.uniform_by_node.get(&root)?;
        let uniform = &self.ctx.uniforms[index];
        let struct_name = uniform.wgsl_type.as_ref()?;
        let struct_index = self.ctx.struct_index(struct_name)?;
        Some((
            uniform.decl.name.clone(),
            self.ctx.structs[struct_index].members.clone(),
        ))
    }

    /// Emits every used user function (transitively).
    fn emit_used_functions(&mut self) -> Result<Vec<(usize, String)>> {
        let mut emitted = StdHashSet::new();
        let mut functions = Vec::new();
        loop {
            let pending: Vec<usize> = self
                .used_functions
                .iter()
                .enumerate()
                .filter(|(index, used)| **used && !emitted.contains(index))
                .map(|(index, _)| index)
                .collect();
            if pending.is_empty() {
                break;
            }
            for index in pending {
                emitted.insert(index);
                let function = self.ctx.functions[index].clone();
                functions.push((index, self.emit_function_body(&function)?));
            }
        }
        functions.sort_by_key(|(index, _)| *index);
        Ok(functions)
    }

    /// Finalizes the stage, appending the return statement.
    fn finish(mut self, root: NodeId, result: String) -> Result<StageOutput> {
        // Struct-uniform roots are already flattened to `vec4<f32>`.
        let is_struct_root = self.struct_uniform_root(root).is_some();
        match self.stage {
            ShaderStage::Vertex => {
                if !result.is_empty() {
                    let ty = self.infer_type(root)?;
                    let formatted = if is_struct_root {
                        result
                    } else {
                        Self::format(&result, ty, UniformType::Vec4)
                    };
                    self.add_line_flow_code(&format!("varyings.builtinClipSpace = {formatted}"));
                }
                self.add_line_flow_code("return varyings");
            }
            ShaderStage::Fragment => {
                if result.is_empty() {
                    return Err(TslError::VoidExpression(root));
                }
                let ty = self.infer_type(root)?;
                let formatted = if is_struct_root {
                    result
                } else {
                    Self::format(&result, ty, UniformType::Vec4)
                };
                self.add_line_flow_code(&format!("return {formatted}"));
            }
            ShaderStage::Compute | ShaderStage::Any => {}
        }
        let functions = self.emit_used_functions()?;
        let flow = self
            .ctx
            .flow_code
            .get(&self.stage)
            .cloned()
            .unwrap_or_default();
        Ok(StageOutput {
            flow,
            functions,
            used_uniforms: self.used_uniforms,
            used_varyings: self.used_varyings,
            used_attributes: self.used_attributes,
            used_builtins: self.used_builtins,
            used_structs: self.used_structs,
            used_vars: self.used_vars,
            used_codes: self.used_codes,
        })
    }

    /// Appends raw code to the flow.
    fn add_flow_code(&mut self, code: &str) {
        let flow = self.ctx.flow_code.entry(self.stage).or_default();
        flow.push_str(code);
        flow.push('\n');
    }

    /// Appends an indented statement to the flow, adding a semicolon if needed.
    fn add_line_flow_code(&mut self, code: &str) {
        let indent = "\t".repeat(self.tab);
        let flow = self.ctx.flow_code.entry(self.stage).or_default();
        flow.push_str(&indent);
        flow.push_str(code);
        if !code.trim_end().ends_with(';') {
            flow.push(';');
        }
        flow.push('\n');
    }

    /// Increases the indentation depth.
    fn add_flow_tab(&mut self) {
        self.tab += 1;
    }

    /// Decreases the indentation depth.
    fn remove_flow_tab(&mut self) {
        self.tab = self.tab.saturating_sub(1);
    }

    /// Emits a child node and rejects void expressions.
    fn child(&mut self, node: NodeId) -> Result<String> {
        let snippet = self.emit_expression(node)?;
        if snippet.is_empty() {
            return Err(TslError::VoidExpression(node));
        }
        Ok(snippet)
    }

    /// Emits a child node and formats it to `to`.
    fn child_formatted(&mut self, node: NodeId, to: UniformType) -> Result<String> {
        let ty = self.infer_type(node)?;
        let snippet = self.child(node)?;
        Ok(Self::format(&snippet, ty, to))
    }

    /// Emits a node, caching the result.
    ///
    /// Shared subexpressions (referenced more than once) whose snippet is at
    /// least [`HOIST_MIN_SNIPPET_LEN`] characters are hoisted into a `let`
    /// binding at the top level of the current function. Without this, a deep
    /// DAG with 3-5× sharing (the simplex-noise graphs) inlines every use and
    /// grows exponentially — measured at >1 GiB for `snoise`.
    fn emit_expression(&mut self, node: NodeId) -> Result<String> {
        if let Some(cached) = self.cache.get(&node) {
            return Ok(cached.clone());
        }
        if let Some(index) = self.ctx.uniform_by_node.get(&node).copied() {
            if let Some(struct_name) = &self.ctx.uniforms[index].wgsl_type
                && let Some(struct_index) = self.ctx.struct_index(struct_name)
            {
                self.mark_struct(struct_index);
            }
            let name = self.ctx.uniforms[index].decl.name.clone();
            self.mark_uniform(index);
            // `bool` is not a host-shareable uniform-buffer type, so the
            // declaration is emitted as `u32` (see `assemble`) and references
            // compare against zero.
            let snippet = if self.ctx.uniforms[index].decl.ty == UniformType::Bool {
                format!("( {name} != 0u )")
            } else {
                name
            };
            self.cache.insert(node, snippet.clone());
            return Ok(snippet);
        }
        if let Some(index) = self.ctx.varying_by_node.get(&node).copied() {
            let name = self.varying_property(index);
            self.mark_varying(index);
            self.cache.insert(node, name.clone());
            return Ok(name);
        }
        let node_ref = self.ctx.node(node)?;
        let snippet = self.emit_node(node, &node_ref)?;
        if snippet.is_empty() {
            self.cache.insert(node, snippet.clone());
            return Ok(snippet);
        }
        let hoist = self.hoist
            && self.tab == 1
            && self.use_counts.get(&node).copied().unwrap_or(0) >= 2
            && snippet.len() >= HOIST_MIN_SNIPPET_LEN;
        let result = if hoist {
            let name = format!("tsl_tmp_{}", self.statement_counter);
            self.statement_counter += 1;
            self.add_line_flow_code(&format!("let {name} = {snippet}"));
            name
        } else {
            snippet
        };
        self.cache.insert(node, result.clone());
        Ok(result)
    }

    /// Returns the property name of a varying in the current stage.
    fn varying_property(&self, index: usize) -> String {
        let name = &self.ctx.varyings[index].name;
        if self.stage == ShaderStage::Vertex {
            format!("varyings.{name}")
        } else {
            name.clone()
        }
    }

    /// Declares a variable (lazily) and returns its name.
    fn declare_var(&mut self, index: usize) -> Result<String> {
        let var = self.ctx.vars[index].clone();
        if var.address_space.is_some() {
            self.mark_var(index);
            if var.init.is_some() && !self.assigned_vars.contains(&var.id) {
                if let Some(init) = var.init {
                    let snippet = self.emit_expression(init)?;
                    self.add_line_flow_code(&format!("{} = {snippet}", var.name));
                }
                self.assigned_vars.insert(var.id);
            }
            return Ok(var.name);
        }
        if self.declared_vars.contains(&var.id) {
            return Ok(var.name);
        }
        self.declared_vars.insert(var.id);
        match var.init {
            Some(init) => {
                let snippet = self.emit_expression(init)?;
                self.add_line_flow_code(&format!(
                    "var {} : {} = {snippet}",
                    var.name,
                    var.ty.wgsl_type()
                ));
            }
            None => {
                self.add_line_flow_code(&format!("var {} : {}", var.name, var.ty.wgsl_type()));
            }
        }
        Ok(var.name)
    }

    /// Emits a statement body (used by `If`).
    fn emit_statement_body(&mut self, node: NodeId) -> Result<()> {
        match self.ctx.node(node)? {
            Node::If { .. } => {
                self.emit_expression(node)?;
                Ok(())
            }
            Node::Call { .. } => {
                let snippet = self.emit_expression(node)?;
                self.add_line_flow_code(&snippet);
                Ok(())
            }
            Node::Var(_) => {
                self.emit_expression(node)?;
                Ok(())
            }
            _ => {
                let snippet = self.emit_expression(node)?;
                if snippet.is_empty() {
                    return Ok(());
                }
                let name = format!("tsl_stmt_{}", self.statement_counter);
                self.statement_counter += 1;
                self.add_line_flow_code(&format!("let {name} = {snippet}"));
                Ok(())
            }
        }
    }

    /// Infers the WGSL type of a node.
    fn infer_type(&self, node: NodeId) -> Result<UniformType> {
        if let Some(index) = self.ctx.uniform_by_node.get(&node) {
            return Ok(self.ctx.uniforms[*index].decl.ty);
        }
        if let Some(index) = self.ctx.varying_by_node.get(&node) {
            return Ok(self.ctx.varyings[*index].ty);
        }
        let n = self.ctx.node(node)?;
        Ok(match &n {
            Node::Float(_) => UniformType::F32,
            Node::Int(_) => UniformType::I32,
            Node::UInt(_) => UniformType::U32,
            Node::Bool(_) => UniformType::Bool,
            Node::Vec2(_) => UniformType::Vec2,
            Node::Vec3(_) => UniformType::Vec3,
            Node::Vec4(_) => UniformType::Vec4,
            Node::Color(_) => UniformType::Color,
            Node::Mat3(_) => UniformType::Mat3,
            Node::Mat4(_) => UniformType::Mat4,
            Node::Uv { .. } | Node::Uv2 | Node::Uv3 => UniformType::Vec2,
            Node::Position
            | Node::PositionWorld
            | Node::PositionLocal
            | Node::Normal
            | Node::NormalWorld
            | Node::NormalLocal
            | Node::NormalView
            | Node::ViewDirection
            | Node::ViewPosition
            | Node::CameraPosition => UniformType::Vec3,
            Node::Alpha => UniformType::F32,
            Node::ColorConvert { .. } => UniformType::Color,
            Node::VertexColor => UniformType::Vec4,
            Node::ModelViewMatrix
            | Node::ProjectionMatrix
            | Node::ModelMatrix
            | Node::ViewMatrix => UniformType::Mat4,
            Node::NormalMatrix => UniformType::Mat3,
            Node::Time | Node::Timer => UniformType::F32,
            Node::FrameId | Node::InstanceIndex | Node::DrawId => UniformType::U32,
            Node::FrontFacing => UniformType::Bool,
            Node::Swizzle { input, mask } => {
                let input_ty = self.infer_type(*input)?;
                let component =
                    input_ty
                        .component_type()
                        .ok_or_else(|| TslError::TypeMismatch {
                            expected: "numeric".to_string(),
                            found: input_ty.wgsl_type(),
                        })?;
                type_from_length(mask.len(), &component)
            }
            Node::ConstructVec2 { .. } => UniformType::Vec2,
            Node::ConstructVec3 { .. } => UniformType::Vec3,
            Node::ConstructVec4 { .. } => UniformType::Vec4,
            Node::ConstructMat3 { .. } => UniformType::Mat3,
            Node::ConstructMat4 { .. } => UniformType::Mat4,
            Node::Add(a, b)
            | Node::Sub(a, b)
            | Node::Mul(a, b)
            | Node::Div(a, b)
            | Node::Mod(a, b)
            | Node::Pow(a, b)
            | Node::Min(a, b)
            | Node::Max(a, b)
            | Node::Step(a, b)
            | Node::Atan2(a, b)
            | Node::Dot(a, b)
            | Node::Cross(a, b)
            | Node::Distance(a, b)
            | Node::Reflect(a, b) => {
                if matches!(&n, Node::Dot(..) | Node::Distance(..)) {
                    UniformType::F32
                } else if matches!(&n, Node::Cross(..) | Node::Reflect(..)) {
                    UniformType::Vec3
                } else {
                    let a_ty = self.infer_type(*a)?;
                    let b_ty = self.infer_type(*b)?;
                    promote(&a_ty, &b_ty)?
                }
            }
            Node::SmoothStep { x, .. } => self.infer_type(*x)?,
            Node::Abs(a)
            | Node::Sign(a)
            | Node::Floor(a)
            | Node::Ceil(a)
            | Node::Fract(a)
            | Node::Round(a)
            | Node::Sin(a)
            | Node::Cos(a)
            | Node::Tan(a)
            | Node::Asin(a)
            | Node::Acos(a)
            | Node::Atan(a)
            | Node::Sinh(a)
            | Node::Cosh(a)
            | Node::Tanh(a)
            | Node::Exp(a)
            | Node::Exp2(a)
            | Node::Log(a)
            | Node::Log2(a)
            | Node::Sqrt(a)
            | Node::Inversesqrt(a)
            | Node::Normalize(a) => self.infer_type(*a)?,
            Node::Length(_) => UniformType::F32,
            Node::Refract { .. } => UniformType::Vec3,
            Node::Mat3MulVec3 { .. } => UniformType::Vec3,
            Node::Mat4MulVec4 { .. } => UniformType::Vec4,
            Node::Mat4MulMat4 { .. } | Node::Mat4MulMat3 { .. } => UniformType::Mat4,
            Node::Mat3MulMat3 { .. } => UniformType::Mat3,
            Node::InverseMat4(_) | Node::TransposeMat4(_) => UniformType::Mat4,
            Node::DeterminantMat4(_) => UniformType::F32,
            Node::Mat4ToMat3(_) => UniformType::Mat3,
            Node::ToFloat(_) => UniformType::F32,
            Node::ToInt(_) => UniformType::I32,
            Node::ToUInt(_) => UniformType::U32,
            Node::ToBool(_) => UniformType::Bool,
            Node::ToVec2(_) => UniformType::Vec2,
            Node::ToVec3(_) => UniformType::Vec3,
            Node::ToVec4(_) => UniformType::Vec4,
            Node::ToColor(_) => UniformType::Color,
            Node::Select {
                if_true, if_false, ..
            } => {
                let true_ty = self.infer_type(*if_true)?;
                let false_ty = self.infer_type(*if_false)?;
                promote(&true_ty, &false_ty)?
            }
            Node::If { .. } => UniformType::F32,
            Node::TextureSample { .. }
            | Node::TextureSampleLevel { .. }
            | Node::TextureSampleBias { .. }
            | Node::TextureLoad { .. } => UniformType::Vec4,
            Node::Lighting { .. }
            | Node::Pbr { .. }
            | Node::Fog { .. }
            | Node::ToneMapping { .. }
            | Node::Skinning { .. }
            | Node::Morph { .. } => UniformType::Vec3,
            Node::Call { function, .. } => {
                let index = self
                    .ctx
                    .function_index(*function)
                    .ok_or(TslError::UnknownFunction(*function))?;
                self.ctx.functions[index].return_type
            }
            Node::Var(id) => {
                let index = self
                    .ctx
                    .var_index(*id)
                    .ok_or(TslError::UnknownVariable(*id))?;
                self.ctx.vars[index].ty
            }
        })
    }

    /// Formats a snippet from one type to another.
    fn format(snippet: &str, from: UniformType, to: UniformType) -> String {
        if from.is_matrix() || to.is_matrix() {
            return snippet.to_string();
        }
        let from = from.vector_type();
        let to = to.vector_type();
        if from == to || to.is_texture() || to.is_sampler() {
            return snippet.to_string();
        }
        let from_len = from.length();
        let to_len = to.length();
        if from_len == 0 || to_len == 0 {
            return snippet.to_string();
        }
        if from_len == to_len {
            return format!("{}( {snippet} )", to.wgsl_type());
        }
        if from_len > to_len {
            let truncated = if to == UniformType::Bool {
                format!("all( {snippet} )")
            } else {
                let swizzle = "xyzw".get(..to_len).unwrap_or("x");
                format!("{snippet}.{swizzle}")
            };
            let component = from.component_type().unwrap_or(UniformType::F32);
            let from_ty = type_from_length(to_len, &component);
            return Self::format(&truncated, from_ty, to);
        }
        if to_len == 4 && from_len > 1 {
            let component = to.component_type().unwrap_or(UniformType::F32);
            let vec3_ty = type_from_length(3, &component);
            let inner = Self::format(snippet, from, vec3_ty);
            let one = if component == UniformType::Bool {
                "true"
            } else {
                "1.0"
            };
            return format!("{}( {inner}, {one} )", to.wgsl_type());
        }
        if from_len == 2 {
            let component = to.component_type().unwrap_or(UniformType::F32);
            let vec2_ty = type_from_length(2, &component);
            let inner = Self::format(snippet, from, vec2_ty);
            let zero = if component == UniformType::Bool {
                "false"
            } else {
                "0.0"
            };
            return format!("{}( {inner}, {zero} )", to.wgsl_type());
        }
        if from_len == 1 && to_len > 1 && from != to.component_type().unwrap_or(UniformType::F32) {
            let component = to.component_type().unwrap_or(UniformType::F32);
            let converted = format!("{}( {snippet} )", component.wgsl_type());
            return format!("{}( {converted} )", to.wgsl_type());
        }
        format!("{}( {snippet} )", to.wgsl_type())
    }

    /// Emits a binary operator node.
    fn emit_binary(
        &mut self,
        a: NodeId,
        b: NodeId,
        op: &str,
        method: Option<&str>,
    ) -> Result<String> {
        let ta = self.infer_type(a)?;
        let tb = self.infer_type(b)?;
        let result_ty = promote(&ta, &tb)?;
        let sa = self.child(a)?;
        let sb = self.child(b)?;
        let sa = Self::format(&sa, ta, result_ty);
        let sb = Self::format(&sb, tb, result_ty);
        Ok(match method {
            Some(method) => format!("{method}( {sa}, {sb} )"),
            None => format!("( {sa} {op} {sb} )"),
        })
    }

    /// Emits a unary method node.
    fn emit_unary(&mut self, a: NodeId, method: &str) -> Result<String> {
        let snippet = self.child(a)?;
        Ok(format!("{method}( {snippet} )"))
    }

    /// Emits a geometry accessor (attribute in vertex, varying in fragment).
    fn geometry_accessor(
        &mut self,
        node: NodeId,
        name: &str,
        ty: UniformType,
        producer: bool,
    ) -> Result<String> {
        match self.stage {
            ShaderStage::Vertex => {
                let location = self.ctx.attribute(name, ty)?;
                if let Some(index) = self
                    .ctx
                    .attributes
                    .iter()
                    .position(|a| a.location == location)
                {
                    self.mark_attribute(index);
                }
                Ok(name.to_string())
            }
            ShaderStage::Fragment => {
                let index = self.ctx.varying_from_node(
                    node,
                    ty,
                    Some(name),
                    None,
                    if producer { Some(node) } else { None },
                )?;
                self.mark_varying(index);
                Ok(self.ctx.varyings[index].name.clone())
            }
            _ => Ok(name.to_string()),
        }
    }

    /// Emits a texture uniform name.
    fn texture_name(&mut self, node: NodeId) -> Result<String> {
        if let Some(index) = self.ctx.uniform_by_node.get(&node).copied() {
            let ty = self.ctx.uniforms[index].decl.ty;
            if !ty.is_texture() {
                return Err(TslError::TypeMismatch {
                    expected: "texture".to_string(),
                    found: ty.wgsl_type(),
                });
            }
            self.mark_uniform(index);
            return Ok(self.ctx.uniforms[index].decl.name.clone());
        }
        if let Ok(Node::Var(id)) = self.ctx.node(node)
            && let Some(index) = self.ctx.var_by_node.get(&id).copied()
        {
            let ty = self.ctx.vars[index].ty;
            if !ty.is_texture() {
                return Err(TslError::TypeMismatch {
                    expected: "texture".to_string(),
                    found: ty.wgsl_type(),
                });
            }
            return self.declare_var(index);
        }
        Err(TslError::UnsupportedNode(
            "texture node is not a uniform or variable".to_string(),
        ))
    }

    /// Emits a sampler uniform name.
    fn sampler_name(&mut self, node: NodeId) -> Result<String> {
        if let Some(index) = self.ctx.uniform_by_node.get(&node).copied() {
            let ty = self.ctx.uniforms[index].decl.ty;
            if !ty.is_sampler() {
                return Err(TslError::TypeMismatch {
                    expected: "sampler".to_string(),
                    found: ty.wgsl_type(),
                });
            }
            self.mark_uniform(index);
            return Ok(self.ctx.uniforms[index].decl.name.clone());
        }
        if let Ok(Node::Var(id)) = self.ctx.node(node)
            && let Some(index) = self.ctx.var_by_node.get(&id).copied()
        {
            let ty = self.ctx.vars[index].ty;
            if !ty.is_sampler() {
                return Err(TslError::TypeMismatch {
                    expected: "sampler".to_string(),
                    found: ty.wgsl_type(),
                });
            }
            return self.declare_var(index);
        }
        Err(TslError::UnsupportedNode(
            "sampler node is not a uniform or variable".to_string(),
        ))
    }

    /// Returns (or allocates) the default sampler for a texture node.
    fn default_sampler(&mut self, texture: NodeId) -> Result<String> {
        let tex_name = self.texture_name(texture)?;
        let name = format!("{tex_name}_sampler");
        let index = self.ctx.auto_uniform(&name, UniformType::Sampler);
        self.mark_uniform(index);
        Ok(self.ctx.uniforms[index].decl.name.clone())
    }

    /// Emits a texture sample with an explicit sampler.
    fn emit_texture_sample(
        &mut self,
        texture: NodeId,
        uv: NodeId,
        sampler: Option<NodeId>,
        method: &str,
        extra: Option<String>,
    ) -> Result<String> {
        let tex = self.texture_name(texture)?;
        let sampler = match sampler {
            Some(sampler) => self.sampler_name(sampler)?,
            None => self.default_sampler(texture)?,
        };
        let uv_snippet = self.child(uv)?;
        let mut args = vec![tex, sampler, uv_snippet];
        if let Some(extra) = extra {
            args.push(extra);
        }
        Ok(format!("{method}( {} )", args.join(", ")))
    }

    /// Emits a user function call.
    fn emit_call(&mut self, function: FunctionId, args: &[NodeId]) -> Result<String> {
        let index = self
            .ctx
            .function_index(function)
            .ok_or(TslError::UnknownFunction(function))?;
        let func = self.ctx.functions[index].clone();
        self.mark_function(index);
        let mut snippets = Vec::with_capacity(args.len());
        for (i, arg) in args.iter().enumerate() {
            let snippet = self.child(*arg)?;
            let arg_ty = self.infer_type(*arg)?;
            let param_ty = func
                .params
                .get(i)
                .map_or(UniformType::F32, |param| param.ty);
            snippets.push(Self::format(&snippet, arg_ty, param_ty));
        }
        Ok(format!("{}( {} )", func.name, snippets.join(", ")))
    }

    /// Emits the body of a user function.
    fn emit_function_body(&mut self, function: &FunctionEntry) -> Result<String> {
        let saved_flow = self.ctx.flow_code.get(&self.stage).cloned();
        self.ctx.flow_code.insert(self.stage, String::new());
        let saved_cache = std::mem::take(&mut self.cache);
        let saved_tab = self.tab;
        let saved_param_vars = std::mem::take(&mut self.param_vars);
        let saved_statement_counter = self.statement_counter;
        self.tab = 1;
        self.param_vars = function
            .params
            .iter()
            .map(|param| (param.var_id, param.name.clone()))
            .collect();

        let result = match &function.body {
            FunctionBody::Wgsl(body) => body.clone(),
            FunctionBody::Node(node) => {
                let snippet = self.emit_expression(*node)?;
                if snippet.is_empty() {
                    String::new()
                } else {
                    format!("return {snippet};")
                }
            }
        };

        let flow = self.ctx.flow_code.remove(&self.stage).unwrap_or_default();
        if let Some(saved) = saved_flow {
            self.ctx.flow_code.insert(self.stage, saved);
        }
        self.cache = saved_cache;
        self.tab = saved_tab;
        self.param_vars = saved_param_vars;
        self.statement_counter = saved_statement_counter;

        let mut params = Vec::with_capacity(function.params.len());
        for param in &function.params {
            params.push(format!("{} : {}", param.name, param.ty.wgsl_type()));
        }
        let mut code = format!(
            "fn {}( {} ) -> {} {{\n",
            function.name,
            params.join(", "),
            function.return_type.wgsl_type()
        );
        if !flow.is_empty() {
            code.push_str(&flow);
        }
        if !result.is_empty() {
            code.push('\t');
            code.push_str(&result);
            code.push('\n');
        }
        code.push_str("}\n");
        Ok(code)
    }

    /// Emits a node.
    fn emit_node(&mut self, node: NodeId, n: &Node) -> Result<String> {
        match n {
            // ---- literals ----
            Node::Float(value) => Ok(format_float(*value)),
            Node::Int(value) => Ok(value.to_string()),
            Node::UInt(value) => Ok(format!("{value}u")),
            Node::Bool(value) => Ok(if *value {
                "true".to_string()
            } else {
                "false".to_string()
            }),
            Node::Vec2(values) => Ok(format!(
                "vec2<f32>( {}, {} )",
                format_float(values[0]),
                format_float(values[1])
            )),
            Node::Vec3(values) => Ok(format!(
                "vec3<f32>( {}, {}, {} )",
                format_float(values[0]),
                format_float(values[1]),
                format_float(values[2])
            )),
            Node::Vec4(values) => Ok(format!(
                "vec4<f32>( {}, {}, {}, {} )",
                format_float(values[0]),
                format_float(values[1]),
                format_float(values[2]),
                format_float(values[3])
            )),
            Node::Color(color) => Ok(format!(
                "vec3<f32>( {}, {}, {} )",
                format_float(color.r),
                format_float(color.g),
                format_float(color.b)
            )),
            // Matrix literals are emitted through helper functions rather than
            // inline constructors: naga 31's constant evaluator mis-reports
            // `Constructor expects 4 components, found 12` when a scalar-built
            // matrix is multiplied by a matrix whose columns are themselves
            // inline constructors. A function call is not a constant
            // expression, so the evaluator leaves it alone.
            Node::Mat3(values) => {
                self.include_polyfill("tsl_mat3");
                let parts: Vec<String> = values.iter().map(|v| format_float(*v)).collect();
                Ok(format!("tsl_mat3( {} )", parts.join(", ")))
            }
            Node::Mat4(values) => {
                self.include_polyfill("tsl_mat4");
                let parts: Vec<String> = values.iter().map(|v| format_float(*v)).collect();
                Ok(format!("tsl_mat4( {} )", parts.join(", ")))
            }

            // ---- accessors ----
            Node::Uv { channel } => {
                let name = if *channel == 0 {
                    "uv".to_string()
                } else {
                    format!("uv{channel}")
                };
                self.geometry_accessor(node, &name, UniformType::Vec2, true)
            }
            Node::Uv2 => self.geometry_accessor(node, "uv1", UniformType::Vec2, true),
            Node::Uv3 => self.geometry_accessor(node, "uv2", UniformType::Vec2, true),
            Node::Position => self.geometry_accessor(node, "position", UniformType::Vec3, true),
            Node::PositionLocal => {
                self.geometry_accessor(node, "position", UniformType::Vec3, true)
            }
            Node::PositionWorld => {
                self.geometry_accessor(node, "positionWorld", UniformType::Vec3, false)
            }
            Node::Normal => self.geometry_accessor(node, "normal", UniformType::Vec3, true),
            Node::NormalLocal => self.geometry_accessor(node, "normal", UniformType::Vec3, true),
            Node::NormalWorld => {
                self.geometry_accessor(node, "normalWorld", UniformType::Vec3, false)
            }
            Node::NormalView => {
                self.geometry_accessor(node, "normalView", UniformType::Vec3, false)
            }
            Node::ViewDirection => {
                self.geometry_accessor(node, "viewDirection", UniformType::Vec3, false)
            }
            Node::ViewPosition => {
                self.geometry_accessor(node, "viewPosition", UniformType::Vec3, false)
            }
            Node::CameraPosition => {
                let index = self.ctx.auto_uniform("cameraPosition", UniformType::Vec3);
                self.mark_uniform(index);
                Ok(self.ctx.uniforms[index].decl.name.clone())
            }
            Node::Alpha => Ok("1.0".to_string()),
            Node::ColorConvert { node } => match node {
                Some(child) => {
                    let child_ty = self.infer_type(*child)?;
                    let snippet = self.child(*child)?;
                    Ok(Self::format(&snippet, child_ty, UniformType::Color))
                }
                None => Ok("vec3<f32>( 1.0 )".to_string()),
            },
            Node::VertexColor => self.geometry_accessor(node, "color", UniformType::Vec4, true),
            Node::ModelViewMatrix => {
                let index = self.ctx.auto_uniform("modelViewMatrix", UniformType::Mat4);
                self.mark_uniform(index);
                Ok(self.ctx.uniforms[index].decl.name.clone())
            }
            Node::ProjectionMatrix => {
                let index = self.ctx.auto_uniform("projectionMatrix", UniformType::Mat4);
                self.mark_uniform(index);
                Ok(self.ctx.uniforms[index].decl.name.clone())
            }
            Node::NormalMatrix => {
                let index = self.ctx.auto_uniform("normalMatrix", UniformType::Mat3);
                self.mark_uniform(index);
                Ok(self.ctx.uniforms[index].decl.name.clone())
            }
            Node::ModelMatrix => {
                let index = self.ctx.auto_uniform("modelMatrix", UniformType::Mat4);
                self.mark_uniform(index);
                Ok(self.ctx.uniforms[index].decl.name.clone())
            }
            Node::ViewMatrix => {
                let index = self.ctx.auto_uniform("viewMatrix", UniformType::Mat4);
                self.mark_uniform(index);
                Ok(self.ctx.uniforms[index].decl.name.clone())
            }
            Node::Time => {
                let index = self.ctx.auto_uniform("time", UniformType::F32);
                self.mark_uniform(index);
                Ok(self.ctx.uniforms[index].decl.name.clone())
            }
            Node::Timer => {
                let index = self.ctx.auto_uniform("timer", UniformType::F32);
                self.mark_uniform(index);
                Ok(self.ctx.uniforms[index].decl.name.clone())
            }
            Node::FrameId => {
                let index = self.ctx.auto_uniform("frameId", UniformType::U32);
                self.mark_uniform(index);
                Ok(self.ctx.uniforms[index].decl.name.clone())
            }
            Node::InstanceIndex => {
                if self.stage == ShaderStage::Vertex {
                    let _ = self.ctx.get_builtin(
                        "instance_index",
                        "instanceIndex",
                        UniformType::U32,
                        ShaderStage::Vertex,
                    );
                    self.mark_builtin_by_name("instance_index", ShaderStage::Vertex);
                    Ok("instanceIndex".to_string())
                } else {
                    let index = self.ctx.auto_uniform("instanceIndex", UniformType::U32);
                    self.mark_uniform(index);
                    Ok(self.ctx.uniforms[index].decl.name.clone())
                }
            }
            Node::DrawId => {
                const CODE: &str = "var<private> drawId : u32;";
                self.ctx.add_code(CODE);
                self.used_codes.insert(CODE.to_string());
                Ok("drawId".to_string())
            }
            Node::FrontFacing => {
                let _ = self.ctx.get_builtin(
                    "front_facing",
                    "isFront",
                    UniformType::Bool,
                    ShaderStage::Fragment,
                );
                self.mark_builtin_by_name("front_facing", ShaderStage::Fragment);
                Ok("isFront".to_string())
            }

            // ---- swizzle / constructors ----
            Node::Swizzle { input, mask } => {
                let input_ty = self.infer_type(*input)?;
                if input_ty.is_scalar() || input_ty.is_matrix() {
                    return Err(TslError::TypeMismatch {
                        expected: "vector".to_string(),
                        found: input_ty.wgsl_type(),
                    });
                }
                let mask_str = swizzle_mask_string(*mask);
                let snippet = self.child(*input)?;
                Ok(format!("{snippet}.{mask_str}"))
            }
            Node::ConstructVec2 { x, y } => {
                let sx = self.child(*x)?;
                let sy = self.child(*y)?;
                let tx = self.infer_type(*x)?;
                let ty = self.infer_type(*y)?;
                let sx = Self::format(&sx, tx, UniformType::F32);
                let sy = Self::format(&sy, ty, UniformType::F32);
                Ok(format!("vec2<f32>( {sx}, {sy} )"))
            }
            Node::ConstructVec3 { x, y, z } => {
                let sx = self.child(*x)?;
                let sy = self.child(*y)?;
                let sz = self.child(*z)?;
                let tx = self.infer_type(*x)?;
                let ty = self.infer_type(*y)?;
                let tz = self.infer_type(*z)?;
                let sx = Self::format(&sx, tx, UniformType::F32);
                let sy = Self::format(&sy, ty, UniformType::F32);
                let sz = Self::format(&sz, tz, UniformType::F32);
                Ok(format!("vec3<f32>( {sx}, {sy}, {sz} )"))
            }
            Node::ConstructVec4 { x, y, z, w } => {
                let sx = self.child(*x)?;
                let sy = self.child(*y)?;
                let sz = self.child(*z)?;
                let sw = self.child(*w)?;
                let tx = self.infer_type(*x)?;
                let ty = self.infer_type(*y)?;
                let tz = self.infer_type(*z)?;
                let tw = self.infer_type(*w)?;
                let sx = Self::format(&sx, tx, UniformType::F32);
                let sy = Self::format(&sy, ty, UniformType::F32);
                let sz = Self::format(&sz, tz, UniformType::F32);
                let sw = Self::format(&sw, tw, UniformType::F32);
                Ok(format!("vec4<f32>( {sx}, {sy}, {sz}, {sw} )"))
            }
            Node::ConstructMat3 { columns } => {
                let mut parts = Vec::with_capacity(columns.len());
                for column in columns {
                    let ty = self.infer_type(*column)?;
                    let snippet = self.child(*column)?;
                    parts.push(Self::format(&snippet, ty, UniformType::Vec3));
                }
                Ok(format!("mat3x3<f32>( {} )", parts.join(", ")))
            }
            Node::ConstructMat4 { columns } => {
                let mut parts = Vec::with_capacity(columns.len());
                for column in columns {
                    let ty = self.infer_type(*column)?;
                    let snippet = self.child(*column)?;
                    parts.push(Self::format(&snippet, ty, UniformType::Vec4));
                }
                Ok(format!("mat4x4<f32>( {} )", parts.join(", ")))
            }

            // ---- arithmetic ----
            Node::Add(a, b) => self.emit_binary(*a, *b, "+", None),
            Node::Sub(a, b) => self.emit_binary(*a, *b, "-", None),
            Node::Mul(a, b) => self.emit_binary(*a, *b, "*", None),
            Node::Div(a, b) => self.emit_binary(*a, *b, "/", None),
            Node::Mod(a, b) => {
                let ta = self.infer_type(*a)?;
                let tb = self.infer_type(*b)?;
                let result_ty = promote(&ta, &tb)?;
                let sa = self.child(*a)?;
                let sb = self.child(*b)?;
                let sa = Self::format(&sa, ta, result_ty);
                let sb = Self::format(&sb, tb, result_ty);
                if result_ty.is_integer() {
                    Ok(format!("( {sa} % {sb} )"))
                } else {
                    let method = match result_ty {
                        UniformType::Vec2 => "tsl_mod_vec2",
                        UniformType::Vec3 => "tsl_mod_vec3",
                        UniformType::Vec4 => "tsl_mod_vec4",
                        _ => "tsl_mod_float",
                    };
                    self.include_polyfill(method);
                    Ok(format!("{method}( {sa}, {sb} )"))
                }
            }
            Node::Pow(a, b) => self.emit_binary(*a, *b, "", Some("pow")),
            Node::Min(a, b) => self.emit_binary(*a, *b, "", Some("min")),
            Node::Max(a, b) => self.emit_binary(*a, *b, "", Some("max")),
            Node::Step(a, b) => self.emit_binary(*a, *b, "", Some("step")),
            Node::SmoothStep { edge0, edge1, x } => {
                let te = self.infer_type(*edge0)?;
                let tx = self.infer_type(*x)?;
                let result_ty = promote(&te, &tx)?;
                let se_child = self.child(*edge0)?;
                let s1_child = self.child(*edge1)?;
                let sx_child = self.child(*x)?;
                let t1 = self.infer_type(*edge1)?;
                let se = Self::format(&se_child, te, result_ty);
                let s1 = Self::format(&s1_child, t1, result_ty);
                let sx = Self::format(&sx_child, tx, result_ty);
                Ok(format!("smoothstep( {se}, {s1}, {sx} )"))
            }
            Node::Abs(a) => self.emit_unary(*a, "abs"),
            Node::Sign(a) => self.emit_unary(*a, "sign"),
            Node::Floor(a) => self.emit_unary(*a, "floor"),
            Node::Ceil(a) => self.emit_unary(*a, "ceil"),
            Node::Fract(a) => self.emit_unary(*a, "fract"),
            Node::Round(a) => self.emit_unary(*a, "round"),
            Node::Sin(a) => self.emit_unary(*a, "sin"),
            Node::Cos(a) => self.emit_unary(*a, "cos"),
            Node::Tan(a) => self.emit_unary(*a, "tan"),
            Node::Asin(a) => self.emit_unary(*a, "asin"),
            Node::Acos(a) => self.emit_unary(*a, "acos"),
            Node::Atan(a) => self.emit_unary(*a, "atan"),
            Node::Atan2(a, b) => self.emit_binary(*a, *b, "", Some("atan2")),
            Node::Sinh(a) => self.emit_unary(*a, "sinh"),
            Node::Cosh(a) => self.emit_unary(*a, "cosh"),
            Node::Tanh(a) => self.emit_unary(*a, "tanh"),
            Node::Exp(a) => self.emit_unary(*a, "exp"),
            Node::Exp2(a) => self.emit_unary(*a, "exp2"),
            Node::Log(a) => self.emit_unary(*a, "log"),
            Node::Log2(a) => self.emit_unary(*a, "log2"),
            Node::Sqrt(a) => self.emit_unary(*a, "sqrt"),
            Node::Inversesqrt(a) => self.emit_unary(*a, "inverseSqrt"),
            Node::Dot(a, b) => self.emit_binary(*a, *b, "", Some("dot")),
            Node::Cross(a, b) => self.emit_binary(*a, *b, "", Some("cross")),
            Node::Normalize(a) => self.emit_unary(*a, "normalize"),
            Node::Length(a) => self.emit_unary(*a, "length"),
            Node::Distance(a, b) => self.emit_binary(*a, *b, "", Some("distance")),
            Node::Reflect(a, b) => self.emit_binary(*a, *b, "", Some("reflect")),
            Node::Refract { input, normal, eta } => {
                let input = self.child_formatted(*input, UniformType::Vec3)?;
                let normal = self.child_formatted(*normal, UniformType::Vec3)?;
                let eta = self.child_formatted(*eta, UniformType::F32)?;
                Ok(format!("refract( {input}, {normal}, {eta} )"))
            }

            // ---- matrices / vectors ----
            Node::Mat3MulVec3 { m, v } => {
                let sm = self.child(*m)?;
                let sv = self.child(*v)?;
                Ok(format!("( {sm} * {sv} )"))
            }
            Node::Mat4MulVec4 { m, v } => {
                let sm = self.child(*m)?;
                let sv = self.child(*v)?;
                Ok(format!("( {sm} * {sv} )"))
            }
            Node::Mat4MulMat4 { a, b } => {
                let sa = self.child(*a)?;
                let sb = self.child(*b)?;
                Ok(format!("( {sa} * {sb} )"))
            }
            Node::Mat4MulMat3 { a, b } => {
                let sa = self.child(*a)?;
                let sb = self.child(*b)?;
                Ok(format!(
                    "( {sa} * mat4x4<f32>( vec4<f32>( {sb}[ 0 ], 0.0 ), vec4<f32>( {sb}[ 1 ], 0.0 ), vec4<f32>( {sb}[ 2 ], 0.0 ), vec4<f32>( 0.0, 0.0, 0.0, 1.0 ) ) )"
                ))
            }
            Node::Mat3MulMat3 { a, b } => {
                let sa = self.child(*a)?;
                let sb = self.child(*b)?;
                Ok(format!("( {sa} * {sb} )"))
            }
            Node::InverseMat4(m) => {
                self.include_polyfill("tsl_inverse_mat4");
                let sm = self.child(*m)?;
                Ok(format!("tsl_inverse_mat4( {sm} )"))
            }
            Node::TransposeMat4(m) => {
                let sm = self.child(*m)?;
                Ok(format!("transpose( {sm} )"))
            }
            Node::DeterminantMat4(m) => {
                let sm = self.child(*m)?;
                Ok(format!("determinant( {sm} )"))
            }
            Node::Mat4ToMat3(m) => {
                let sm = self.child(*m)?;
                Ok(format!(
                    "mat3x3<f32>( {sm}[ 0 ].xyz, {sm}[ 1 ].xyz, {sm}[ 2 ].xyz )"
                ))
            }

            // ---- conversion ----
            Node::ToFloat(a) => {
                let ta = self.infer_type(*a)?;
                let sa = self.child(*a)?;
                Ok(Self::format(&sa, ta, UniformType::F32))
            }
            Node::ToInt(a) => {
                let ta = self.infer_type(*a)?;
                let sa = self.child(*a)?;
                Ok(Self::format(&sa, ta, UniformType::I32))
            }
            Node::ToUInt(a) => {
                let ta = self.infer_type(*a)?;
                let sa = self.child(*a)?;
                Ok(Self::format(&sa, ta, UniformType::U32))
            }
            Node::ToBool(a) => {
                let ta = self.infer_type(*a)?;
                let sa = self.child(*a)?;
                if ta == UniformType::Bool {
                    Ok(sa)
                } else if ta.is_integer() {
                    // v0.2.0: WGSL forbids `vecN != scalar`; integer vectors
                    // must compare against a zero vector of the same type.
                    if ta.is_vector() {
                        Ok(format!("( {sa} != {}( 0 ) )", ta.wgsl_type()))
                    } else {
                        Ok(format!("( {sa} != 0 )"))
                    }
                } else if ta.is_vector() {
                    // v0.2.0: float vectors compare against `vecN<f32>( 0.0 )`.
                    Ok(format!("( {sa} != {}( 0.0 ) )", ta.wgsl_type()))
                } else {
                    Ok(format!("( {sa} != 0.0 )"))
                }
            }
            Node::ToVec2(a) => {
                let ta = self.infer_type(*a)?;
                let sa = self.child(*a)?;
                Ok(Self::format(&sa, ta, UniformType::Vec2))
            }
            Node::ToVec3(a) => {
                let ta = self.infer_type(*a)?;
                let sa = self.child(*a)?;
                Ok(Self::format(&sa, ta, UniformType::Vec3))
            }
            Node::ToVec4(a) => {
                let ta = self.infer_type(*a)?;
                let sa = self.child(*a)?;
                Ok(Self::format(&sa, ta, UniformType::Vec4))
            }
            Node::ToColor(a) => {
                let ta = self.infer_type(*a)?;
                let sa = self.child(*a)?;
                Ok(Self::format(&sa, ta, UniformType::Color))
            }

            // ---- control flow ----
            Node::Select {
                cond,
                if_true,
                if_false,
            } => {
                let tt = self.infer_type(*if_true)?;
                let tf = self.infer_type(*if_false)?;
                let result_ty = promote(&tt, &tf)?;
                let sc = self.child(*cond)?;
                let st_child = self.child(*if_true)?;
                let sf_child = self.child(*if_false)?;
                let st = Self::format(&st_child, tt, result_ty);
                let sf = Self::format(&sf_child, tf, result_ty);
                Ok(format!("select( {sf}, {st}, {sc} )"))
            }
            Node::If { cond, then, else_ } => {
                let sc = self.child(*cond)?;
                self.add_flow_code(&format!("if ( {sc} ) {{"));
                self.add_flow_tab();
                self.emit_statement_body(*then)?;
                self.remove_flow_tab();
                if let Some(else_) = else_ {
                    self.add_flow_code("} else {");
                    self.add_flow_tab();
                    self.emit_statement_body(*else_)?;
                    self.remove_flow_tab();
                }
                self.add_flow_code("}");
                Ok(String::new())
            }

            // ---- texture / sampling ----
            Node::TextureSample {
                texture,
                uv,
                sampler,
            } => self.emit_texture_sample(*texture, *uv, *sampler, "textureSample", None),
            Node::TextureSampleLevel { texture, uv, level } => {
                // naga 31 quirk: for sampled (non-depth) textures it requires
                // the `level` argument of `textureSampleLevel` to be `f32`,
                // not the spec's `u32` (see `front/wgsl/mod.rs`
                // `texture_sample_helper`). Emit `f32` so naga accepts it.
                let level_ty = self.infer_type(*level)?;
                let level_child = self.child(*level)?;
                let level = Self::format(&level_child, level_ty, UniformType::F32);
                self.emit_texture_sample(*texture, *uv, None, "textureSampleLevel", Some(level))
            }
            Node::TextureSampleBias { texture, uv, bias } => {
                let bias = self.child(*bias)?;
                self.emit_texture_sample(*texture, *uv, None, "textureSampleBias", Some(bias))
            }
            Node::TextureLoad { texture, coord } => {
                let tex = self.texture_name(*texture)?;
                let coord = self.child(*coord)?;
                Ok(format!("textureLoad( {tex}, vec2u( {coord} ), 0 )"))
            }

            // ---- lighting / PBR / fog / tonemapping / skinning / morph ----
            Node::Lighting {
                model,
                diffuse,
                specular,
                normal,
                view_direction,
                lights,
            } => {
                let model = format!("{model}u");
                let diffuse = self.child_formatted(*diffuse, UniformType::Vec3)?;
                let specular = self.child_formatted(*specular, UniformType::Vec3)?;
                let normal = self.child_formatted(*normal, UniformType::Vec3)?;
                let view_direction = self.child_formatted(*view_direction, UniformType::Vec3)?;
                let mut light_args: Vec<String> = lights
                    .iter()
                    .map(|light| {
                        let ty = self.infer_type(*light)?;
                        let snippet = self.child(*light)?;
                        Ok(Self::format(&snippet, ty, UniformType::Vec3))
                    })
                    .collect::<Result<Vec<String>>>()?;
                if light_args.len() > 4 {
                    let extra = light_args.split_off(4);
                    light_args.push(format!("( {} )", extra.join(" + ")));
                }
                while light_args.len() < 4 {
                    light_args.push("vec3<f32>( 0.0 )".to_string());
                }
                self.include_polyfill("tsl_lighting");
                Ok(format!(
                    "tsl_lighting( {model}, {diffuse}, {specular}, {normal}, {view_direction}, {} )",
                    light_args.join(", ")
                ))
            }
            Node::Pbr {
                diffuse,
                metalness,
                roughness,
                normal,
                view_direction,
                emissive,
                environment,
                occlusion,
            } => {
                let diffuse = self.child_formatted(*diffuse, UniformType::Vec3)?;
                let metalness = self.child_formatted(*metalness, UniformType::F32)?;
                let roughness = self.child_formatted(*roughness, UniformType::F32)?;
                let normal = self.child_formatted(*normal, UniformType::Vec3)?;
                let view_direction = self.child_formatted(*view_direction, UniformType::Vec3)?;
                let emissive = self.child_formatted(*emissive, UniformType::Vec3)?;
                let environment = match environment {
                    Some(node) => {
                        let ty = self.infer_type(*node)?;
                        let snippet = self.child(*node)?;
                        Self::format(&snippet, ty, UniformType::Vec3)
                    }
                    None => "vec3<f32>( 0.0 )".to_string(),
                };
                let occlusion = match occlusion {
                    Some(node) => {
                        let ty = self.infer_type(*node)?;
                        let snippet = self.child(*node)?;
                        Self::format(&snippet, ty, UniformType::F32)
                    }
                    None => "1.0".to_string(),
                };
                self.include_polyfill("tsl_pbr");
                Ok(format!(
                    "tsl_pbr( {diffuse}, {metalness}, {roughness}, {normal}, {view_direction}, {emissive}, {environment}, {occlusion} )"
                ))
            }
            Node::Fog {
                color,
                density,
                far,
                depth,
                exp2,
            } => {
                let color = self.child_formatted(*color, UniformType::Vec3)?;
                let density = self.child_formatted(*density, UniformType::F32)?;
                let far = match far {
                    Some(node) => {
                        let ty = self.infer_type(*node)?;
                        let snippet = self.child(*node)?;
                        Self::format(&snippet, ty, UniformType::F32)
                    }
                    None => "1.0".to_string(),
                };
                let depth = self.child_formatted(*depth, UniformType::F32)?;
                self.include_polyfill("tsl_fog");
                Ok(format!(
                    "tsl_fog( {color}, {density}, {far}, {depth}, {exp2} )"
                ))
            }
            Node::ToneMapping {
                mode,
                color,
                exposure,
            } => {
                let mode = format!("{mode}u");
                let color = self.child_formatted(*color, UniformType::Vec3)?;
                let exposure = self.child_formatted(*exposure, UniformType::F32)?;
                self.include_polyfill("tsl_tone_mapping");
                Ok(format!("tsl_tone_mapping( {mode}, {color}, {exposure} )"))
            }
            Node::Skinning {
                bind_matrix,
                bind_matrix_inverse,
                bone_matrices,
                skin_weight,
                skin_index,
                input,
                is_normal,
            } => {
                let bind_matrix = self.child_formatted(*bind_matrix, UniformType::Mat4)?;
                let bind_matrix_inverse =
                    self.child_formatted(*bind_matrix_inverse, UniformType::Mat4)?;
                let bone_matrices = self.child_formatted(*bone_matrices, UniformType::Mat4)?;
                let skin_weight = self.child_formatted(*skin_weight, UniformType::Vec4)?;
                let skin_index = self.child_formatted(*skin_index, UniformType::Vec4)?;
                let input = self.child_formatted(*input, UniformType::Vec3)?;
                self.include_polyfill("tsl_skinning");
                Ok(format!(
                    "tsl_skinning( {bind_matrix}, {bind_matrix_inverse}, {bone_matrices}, {skin_weight}, {skin_index}, {input}, {is_normal} )"
                ))
            }
            Node::Morph {
                input,
                targets,
                influences,
            } => {
                let input = self.child_formatted(*input, UniformType::Vec3)?;
                let influences = self.child_formatted(*influences, UniformType::Vec4)?;
                let mut target_args: Vec<String> = targets
                    .iter()
                    .map(|target| {
                        let ty = self.infer_type(*target)?;
                        let snippet = self.child(*target)?;
                        Ok(Self::format(&snippet, ty, UniformType::Vec3))
                    })
                    .collect::<Result<Vec<String>>>()?;
                while target_args.len() < 4 {
                    target_args.push("vec3<f32>( 0.0 )".to_string());
                }
                self.include_polyfill("tsl_morph");
                Ok(format!(
                    "tsl_morph( {input}, {influences}, {} )",
                    target_args[..4].join(", ")
                ))
            }

            // ---- user function call ----
            Node::Call { function, args } => self.emit_call(*function, args),

            // ---- variable reference ----
            Node::Var(id) => {
                if let Some(name) = self.param_vars.get(id) {
                    return Ok(name.clone());
                }
                let index = self
                    .ctx
                    .var_index(*id)
                    .ok_or(TslError::UnknownVariable(*id))?;
                self.declare_var(index)
            }
        }
    }
}

impl fmt::Debug for Emitter<'_, '_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Emitter")
            .field("stage", &self.stage)
            .field("cache_len", &self.cache.len())
            .finish()
    }
}

/// Formats an `f32` as a WGSL float literal.
///
/// Mirrors the upstream `_toFloat` helper: integral values get a `.0` suffix and
/// exponent notation drops the `+` sign.
#[must_use]
pub fn format_float(value: f32) -> String {
    if value.is_nan() {
        return "0.0".to_string();
    }
    if value.is_infinite() {
        // ±∞ is outside the `f32` range; naga rejects `1.0e39` with "the
        // concrete type `f32` cannot represent the abstract value `1e39`
        // accurately". Clamp to ±`f32::MAX` instead.
        let max = format!("{:e}", f32::MAX);
        return if value.is_sign_negative() {
            format!("-{max}")
        } else {
            max
        };
    }
    let abs = value.abs();
    if abs > 0.0 && (abs >= 1e21 || abs < 1e-6) {
        return format!("{value:e}").replace('+', "");
    }
    let text = format!("{value}");
    if (value - value.round()).abs() < f32::EPSILON {
        format!("{text}.0")
    } else {
        text
    }
}

/// Flattens a struct-typed uniform into a `vec4<f32>` expression.
///
/// The AST has no member-access node, so a struct-uniform node used as a stage
/// root cannot be emitted as a plain identifier (the stage root must be a
/// `vec4<f32>`). This helper concatenates the scalar components of the struct's
/// members in declaration order, pads with `0.0` and truncates to four
/// components. For example `{ a: vec3, b: f32 }` becomes
/// `vec4<f32>( u.a, u.b )`.
#[must_use]
fn flatten_struct_to_vec4(name: &str, members: &[StructMember]) -> String {
    const COMPONENTS: [char; 4] = ['x', 'y', 'z', 'w'];
    let mut args: Vec<String> = Vec::new();
    for member in members {
        if args.len() >= 4 {
            break;
        }
        let access = format!("{name}.{}", member.name);
        let ty = member.ty;
        let convert = |expr: String| -> String {
            match ty {
                UniformType::I32 | UniformType::U32 => format!("f32( {expr} )"),
                UniformType::Bool => format!("select( 1.0, 0.0, {expr} )"),
                _ => expr,
            }
        };
        if ty.is_matrix() {
            let (columns, rows) = match ty {
                UniformType::Mat2 => (2, 2),
                UniformType::Mat3 => (3, 3),
                _ => (4, 4),
            };
            'matrix: for column in 0..columns {
                for component in COMPONENTS.iter().take(rows) {
                    if args.len() >= 4 {
                        break 'matrix;
                    }
                    let expr = format!("{access}[ {column} ].{component}");
                    args.push(convert(expr));
                }
            }
        } else if ty.is_vector() {
            for component in COMPONENTS.iter().take(ty.length()) {
                if args.len() >= 4 {
                    break;
                }
                let expr = format!("{access}.{component}");
                args.push(convert(expr));
            }
        } else if ty.is_scalar() {
            args.push(convert(access));
        }
    }
    while args.len() < 4 {
        args.push("0.0".to_string());
    }
    format!("vec4<f32>( {} )", args.join(", "))
}

/// Returns the WGSL swizzle string for a mask.
///
/// Canonical masks use [`SwizzleMask::as_str`]; custom masks are rebuilt from
/// [`SwizzleMask::components`].
#[must_use]
pub fn swizzle_mask_string(mask: SwizzleMask) -> String {
    if let Some(s) = mask.as_str() {
        return s.to_string();
    }
    let components = mask.components();
    let len = mask.len();
    let mut result = String::with_capacity(len);
    for component in components.iter().take(len) {
        result.push(match component {
            0 => 'x',
            1 => 'y',
            2 => 'z',
            3 => 'w',
            _ => 'x',
        });
    }
    result
}

/// Builds a vector type from a component count and component type.
///
/// `three-tsl`'s closed [`UniformType`] has no boolean-vector variants, so a
/// boolean component with `length > 1` degrades to the scalar `Bool` type.
#[must_use]
pub fn type_from_length(length: usize, component: &UniformType) -> UniformType {
    match (length, component) {
        (1, _) => *component,
        (2, UniformType::F32) => UniformType::Vec2,
        (3, UniformType::F32) => UniformType::Vec3,
        (4, UniformType::F32) => UniformType::Vec4,
        (2, UniformType::I32) => UniformType::Ivec2,
        (3, UniformType::I32) => UniformType::Ivec3,
        (4, UniformType::I32) => UniformType::Ivec4,
        (2, UniformType::U32) => UniformType::Uvec2,
        (3, UniformType::U32) => UniformType::Uvec3,
        (4, UniformType::U32) => UniformType::Uvec4,
        _ => *component,
    }
}

/// Promotes two types to a common WGSL type.
///
/// Scalar-vector operations promote to the vector type; scalar-scalar operations
/// use the rank `bool < u32 < i32 < f32`.
pub fn promote(a: &UniformType, b: &UniformType) -> Result<UniformType> {
    let a = a.vector_type();
    let b = b.vector_type();
    if a == b {
        return Ok(a);
    }
    if a.is_scalar() && !b.is_scalar() {
        return Ok(b);
    }
    if b.is_scalar() && !a.is_scalar() {
        return Ok(a);
    }
    if a.is_scalar() && b.is_scalar() {
        fn rank(ty: UniformType) -> u8 {
            match ty {
                UniformType::Bool => 0,
                UniformType::U32 => 1,
                UniformType::I32 => 2,
                UniformType::F32 => 3,
                _ => 0,
            }
        }
        return Ok(if rank(a) >= rank(b) { a } else { b });
    }
    Err(TslError::TypeMismatch {
        expected: a.wgsl_type(),
        found: b.wgsl_type(),
    })
}

/// Assembles a WGSL module from the stage outputs.
///
/// `format_push_string` is allowed: assembly is cold (once per shader) and
/// `write!` would require handling a `fmt::Result` that can never fail for a
/// `String`.
#[allow(clippy::format_push_string)]
fn assemble(
    ctx: &Context<'_>,
    vertex: Option<&StageOutput>,
    fragment: Option<&StageOutput>,
    defines: &[(String, String)],
) -> String {
    let mut out = String::new();
    out.push_str("// Three.js r188 - Node System\n");

    // ---- defines ----
    // WGSL has no preprocessor, so `Shader::defines` are emitted as comments
    // (the field doc promises this). They are still useful for debugging and
    // for tooling that diffs generated modules.
    if !defines.is_empty() {
        out.push_str("\n// defines\n");
        for (name, value) in defines {
            out.push_str(&format!("// #define {name} {value}\n"));
        }
    }

    // ---- directives ----
    out.push_str("// directives\n");
    if ctx.options.diagnostics {
        out.push_str("diagnostic( off, derivative_uniformity );\n");
    }
    for stage in [
        ShaderStage::Vertex,
        ShaderStage::Fragment,
        ShaderStage::Compute,
    ] {
        if let Some(directives) = ctx.directives.get(&stage) {
            for directive in directives {
                // naga 31 models `subgroups` as
                // `UnimplementedEnableExtension::Subgroups`; emitting
                // `enable subgroups;` is a parse error. Preserve the intent as
                // a comment instead.
                if directive == "subgroups" {
                    out.push_str("// enable subgroups; (unsupported by naga 31)\n");
                    continue;
                }
                out.push_str(&format!("enable {directive};\n"));
            }
        }
    }

    // ---- structs ----
    out.push_str("\n// structs\n");
    if let Some(vertex) = vertex {
        out.push_str(&assemble_varyings_struct(ctx, vertex));
    }
    for (index, structure) in ctx.structs.iter().enumerate() {
        let used = vertex
            .and_then(|v| v.used_structs.get(index).copied())
            .unwrap_or(false)
            || fragment
                .and_then(|f| f.used_structs.get(index).copied())
                .unwrap_or(false);
        if !used {
            continue;
        }
        out.push_str(&format!("struct {} {{\n", structure.name));
        for member in &structure.members {
            let location = if structure.is_output {
                format!("@location( {} ) ", member.location.unwrap_or(0))
            } else {
                String::new()
            };
            out.push_str(&format!(
                "\t{location}{} : {},\n",
                member.name,
                member.ty.wgsl_type()
            ));
        }
        out.push_str("};\n");
    }

    // ---- uniforms ----
    out.push_str("\n// uniforms\n");
    for (index, uniform) in ctx.uniforms.iter().enumerate() {
        let used = vertex
            .and_then(|v| v.used_uniforms.get(index).copied())
            .unwrap_or(false)
            || fragment
                .and_then(|f| f.used_uniforms.get(index).copied())
                .unwrap_or(false);
        if !used {
            continue;
        }
        let ty = uniform.wgsl_type.clone().unwrap_or_else(|| {
            if uniform.decl.ty == UniformType::Bool {
                // `bool` is not a host-shareable uniform-buffer type
                // (`MissingTypeFlags { HOST_SHAREABLE }`); pack it into `u32`
                // and compare references against zero (see `emit_expression`).
                UniformType::U32.wgsl_type()
            } else {
                uniform.decl.ty.wgsl_type()
            }
        });
        if uniform.decl.ty.is_texture() || uniform.decl.ty.is_sampler() {
            out.push_str(&format!(
                "@binding( {} ) @group( 0 ) var {} : {};\n",
                uniform.decl.binding, uniform.decl.name, ty
            ));
        } else {
            out.push_str(&format!(
                "@binding( {} ) @group( 0 ) var<uniform> {} : {};\n",
                uniform.decl.binding, uniform.decl.name, ty
            ));
        }
    }

    // ---- varyings ----
    if vertex.is_some() {
        out.push_str("\n// varyings\n");
        out.push_str("var<private> varyings : VaryingsStruct;\n");
    }

    // ---- module-scope vars ----
    out.push_str("\n// vars\n");
    for (index, var) in ctx.vars.iter().enumerate() {
        let used = vertex
            .and_then(|v| v.used_vars.get(index).copied())
            .unwrap_or(false)
            || fragment
                .and_then(|f| f.used_vars.get(index).copied())
                .unwrap_or(false);
        if !used {
            continue;
        }
        if let Some(address_space) = &var.address_space {
            out.push_str(&format!(
                "var<{}> {} : {};\n",
                address_space,
                var.name,
                var.ty.wgsl_type()
            ));
        }
    }

    // ---- codes ----
    out.push_str("\n// codes\n");
    let used_codes: StdHashSet<&str> = vertex
        .into_iter()
        .flat_map(|v| v.used_codes.iter().map(String::as_str))
        .chain(
            fragment
                .into_iter()
                .flat_map(|f| f.used_codes.iter().map(String::as_str)),
        )
        .collect();
    for code in &ctx.codes {
        if used_codes.contains(code.as_str()) {
            out.push_str(code);
            out.push('\n');
        }
    }

    // ---- functions ----
    out.push_str("\n// functions\n");
    let mut functions: Vec<(usize, &str)> = vertex
        .into_iter()
        .flat_map(|v| {
            v.functions
                .iter()
                .map(|(index, code)| (*index, code.as_str()))
        })
        .chain(fragment.into_iter().flat_map(|f| {
            f.functions
                .iter()
                .map(|(index, code)| (*index, code.as_str()))
        }))
        .collect();
    functions.sort_by_key(|(index, _)| *index);
    functions.dedup_by_key(|(index, _)| *index);
    for (_, code) in &functions {
        out.push_str(code);
    }

    // ---- entry points ----
    if let Some(vertex) = vertex {
        out.push('\n');
        out.push_str(&assemble_vertex(ctx, vertex));
    }
    if let Some(fragment) = fragment {
        out.push('\n');
        out.push_str(&assemble_fragment(ctx, fragment));
    }

    out
}

/// Assembles the `VaryingsStruct`.
#[allow(clippy::format_push_string)]
fn assemble_varyings_struct(ctx: &Context<'_>, vertex: &StageOutput) -> String {
    let mut out = String::new();
    out.push_str("struct VaryingsStruct {\n");
    for (index, builtin) in ctx.builtins.iter().enumerate() {
        if builtin.in_varyings
            && builtin.stage == ShaderStage::Vertex
            && vertex.used_builtins.get(index).copied().unwrap_or(false)
        {
            let invariant = if ctx.options.invariant {
                "@invariant "
            } else {
                ""
            };
            out.push_str(&format!(
                "\t{invariant}@builtin( {} ) {} : {},\n",
                builtin.builtin,
                builtin.property,
                builtin.ty.wgsl_type()
            ));
        }
    }
    for (index, varying) in ctx.varyings.iter().enumerate() {
        if !vertex.used_varyings.get(index).copied().unwrap_or(false) {
            continue;
        }
        out.push_str(&format!(
            "\t{} {} : {},\n",
            varying_attribute(varying),
            varying.name,
            varying.ty.wgsl_type()
        ));
    }
    out.push_str("};\n");
    out
}

/// Returns the `@location` / `@interpolate` attribute string of a varying.
#[allow(clippy::format_push_string)]
fn varying_attribute(varying: &crate::context::VaryingEntry) -> String {
    let mut attribute = format!("@location( {} )", varying.location);
    if let Some(interpolation) = varying.interpolation {
        attribute.push_str(&format!(" @interpolate( {} )", interpolation.wgsl_args()));
    } else if varying.ty.is_integer() {
        attribute.push_str(" @interpolate( flat )");
    }
    attribute
}

/// Assembles the vertex entry point.
#[allow(clippy::format_push_string)]
fn assemble_vertex(ctx: &Context<'_>, vertex: &StageOutput) -> String {
    let mut params = Vec::new();
    for (index, attribute) in ctx.attributes.iter().enumerate() {
        if vertex.used_attributes.get(index).copied().unwrap_or(false) {
            params.push(format!(
                "@location( {} ) {} : {}",
                attribute.location,
                attribute.name,
                attribute.ty.wgsl_type()
            ));
        }
    }
    for (index, builtin) in ctx.builtins.iter().enumerate() {
        if builtin.stage == ShaderStage::Vertex
            && !builtin.in_varyings
            && vertex.used_builtins.get(index).copied().unwrap_or(false)
        {
            params.push(format!(
                "@builtin( {} ) {} : {}",
                builtin.builtin,
                builtin.property,
                builtin.ty.wgsl_type()
            ));
        }
    }
    let mut out = String::new();
    out.push_str("@vertex\n");
    out.push_str("fn vertex_main( ");
    out.push_str(&params.join(", "));
    out.push_str(" ) -> VaryingsStruct {\n");
    out.push_str(&vertex.flow);
    out.push_str("}\n");
    out
}

/// Assembles the fragment entry point.
#[allow(clippy::format_push_string)]
fn assemble_fragment(ctx: &Context<'_>, fragment: &StageOutput) -> String {
    let mut params = Vec::new();
    for (index, varying) in ctx.varyings.iter().enumerate() {
        if fragment.used_varyings.get(index).copied().unwrap_or(false) {
            params.push(format!(
                "{} {} : {}",
                varying_attribute(varying),
                varying.name,
                varying.ty.wgsl_type()
            ));
        }
    }
    for (index, builtin) in ctx.builtins.iter().enumerate() {
        if builtin.stage == ShaderStage::Fragment
            && !builtin.in_varyings
            && fragment.used_builtins.get(index).copied().unwrap_or(false)
        {
            params.push(format!(
                "@builtin( {} ) {} : {}",
                builtin.builtin,
                builtin.property,
                builtin.ty.wgsl_type()
            ));
        }
    }
    let mut out = String::new();
    out.push_str("@fragment\n");
    out.push_str("fn fragment_main( ");
    out.push_str(&params.join(", "));
    out.push_str(" ) -> @location( 0 ) vec4<f32> {\n");
    out.push_str(&fragment.flow);
    out.push_str("}\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::{
        ContextOptions, FunctionParam, InterpolationKind, NodeBuilder, StructMember,
    };
    use crate::node::{Node, NodeArena};

    fn arena_with(nodes: Vec<Node>) -> NodeArena {
        let mut arena = NodeArena::new();
        for node in nodes {
            arena.insert(node);
        }
        arena
    }

    /// Compiles `root` as both the vertex and fragment root of a test shader.
    fn compile(
        nodes: Vec<Node>,
        root: NodeId,
        setup: impl FnOnce(&mut Context<'_>) -> Result<()>,
    ) -> Result<CompiledShader> {
        let arena = arena_with(nodes);
        let shader = Shader::new("test".to_string(), root, root, arena);
        let mut builder = NodeBuilder::new(&shader.arena);
        setup(&mut builder.context)?;
        builder.build(&shader)
    }

    /// Compiles `root` as a fragment-only shader.
    fn compile_fragment(
        nodes: Vec<Node>,
        root: NodeId,
        setup: impl FnOnce(&mut Context<'_>) -> Result<()>,
    ) -> Result<String> {
        Ok(compile(nodes, root, setup)?.fragment)
    }

    #[allow(clippy::unnecessary_wraps)]
    fn noop(_ctx: &mut Context<'_>) -> Result<()> {
        Ok(())
    }

    fn validate_wgsl(source: &str) {
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|error| panic!("WGSL parse failed: {error}\n\n{source}"));
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .unwrap_or_else(|error| panic!("WGSL validation failed: {error}\n\n{source}"));
    }

    #[test]
    fn test_format_float() {
        assert_eq!(format_float(1.0), "1.0");
        assert_eq!(format_float(1.5), "1.5");
        assert_eq!(format_float(0.0), "0.0");
        assert_eq!(format_float(-0.0), "-0.0");
        assert_eq!(format_float(2.0), "2.0");
        assert_eq!(format_float(-3.25), "-3.25");
        // ±∞ is clamped to ±f32::MAX (outside f32 range is rejected by naga).
        assert_eq!(format_float(f32::INFINITY), "3.4028235e38");
        assert_eq!(format_float(f32::NEG_INFINITY), "-3.4028235e38");
        assert_eq!(format_float(f32::NAN), "0.0");
    }

    #[test]
    fn test_format_float_infinity_is_f32_range() {
        for value in [f32::INFINITY, f32::NEG_INFINITY] {
            let literal = format_float(value);
            let parsed: f32 = literal.parse().expect("literal parses as f32");
            assert!(parsed.is_finite(), "{literal} must be finite");
            assert_eq!(parsed.abs(), f32::MAX, "{literal} must clamp to f32::MAX");
        }
    }

    #[test]
    fn test_swizzle_mask_string() {
        assert_eq!(swizzle_mask_string(SwizzleMask::X), "x");
        assert_eq!(swizzle_mask_string(SwizzleMask::XYZ), "xyz");
        assert_eq!(swizzle_mask_string(SwizzleMask::XYZW), "xyzw");
        assert_eq!(swizzle_mask_string(SwizzleMask::RGBA), "rgba");
        // Custom packing: (len << 8) | c0 | (c1 << 2) | (c2 << 4) | (c3 << 6).
        assert_eq!(swizzle_mask_string(SwizzleMask::Custom(804)), "xyz");
    }

    #[test]
    fn test_type_from_length() {
        assert_eq!(type_from_length(1, &UniformType::F32), UniformType::F32);
        assert_eq!(type_from_length(2, &UniformType::F32), UniformType::Vec2);
        assert_eq!(type_from_length(3, &UniformType::F32), UniformType::Vec3);
        assert_eq!(type_from_length(4, &UniformType::F32), UniformType::Vec4);
        assert_eq!(type_from_length(3, &UniformType::I32), UniformType::Ivec3);
        assert_eq!(type_from_length(2, &UniformType::U32), UniformType::Uvec2);
        assert_eq!(type_from_length(4, &UniformType::Bool), UniformType::Bool);
    }

    #[test]
    fn test_promote() {
        assert_eq!(
            promote(&UniformType::F32, &UniformType::F32).unwrap(),
            UniformType::F32
        );
        assert_eq!(
            promote(&UniformType::F32, &UniformType::Vec3).unwrap(),
            UniformType::Vec3
        );
        assert_eq!(
            promote(&UniformType::Vec3, &UniformType::F32).unwrap(),
            UniformType::Vec3
        );
        assert_eq!(
            promote(&UniformType::I32, &UniformType::F32).unwrap(),
            UniformType::F32
        );
        assert_eq!(
            promote(&UniformType::U32, &UniformType::I32).unwrap(),
            UniformType::I32
        );
        assert_eq!(
            promote(&UniformType::Bool, &UniformType::U32).unwrap(),
            UniformType::U32
        );
        assert!(promote(&UniformType::Vec2, &UniformType::Vec3).is_err());
    }

    #[test]
    fn wgsl_emit_float_vec() {
        let nodes = vec![
            Node::Float(1.5),
            Node::Int(-2),
            Node::UInt(3),
            Node::Bool(true),
            Node::Vec2([1.0, 2.0]),
            Node::Vec3([1.0, 2.0, 3.0]),
            Node::Vec4([1.0, 2.0, 3.0, 4.0]),
            Node::Color(three_math::Color::new_rgb(0.5, 0.25, 0.125)),
        ];
        for index in 0..nodes.len() {
            let source = compile_fragment(nodes.clone(), NodeId(index as u32), noop).unwrap();
            assert!(source.contains("fn fragment_main"), "{source}");
            validate_wgsl(&source);
        }
    }

    #[test]
    fn wgsl_emit_literals_exact() {
        let source = compile_fragment(vec![Node::Float(1.0)], NodeId(0), noop).unwrap();
        assert!(source.contains("return vec4<f32>( 1.0 );"), "{source}");

        let source = compile_fragment(vec![Node::Vec3([1.0, 2.0, 3.0])], NodeId(0), noop).unwrap();
        assert!(source.contains("vec3<f32>( 1.0, 2.0, 3.0 )"), "{source}");

        let source = compile_fragment(
            vec![Node::Color(three_math::Color::new_rgb(0.5, 0.25, 0.125))],
            NodeId(0),
            noop,
        )
        .unwrap();
        assert!(source.contains("vec3<f32>( 0.5, 0.25, 0.125 )"), "{source}");
    }

    #[test]
    fn wgsl_emit_arithmetic() {
        let a = NodeId(0);
        let b = NodeId(1);
        let nodes = vec![
            Node::Vec3([1.0; 3]),
            Node::Vec3([2.0; 3]),
            Node::Add(a, b),
            Node::Sub(a, b),
            Node::Mul(a, b),
            Node::Div(a, b),
            Node::Mod(a, b),
            Node::Pow(a, b),
            Node::Min(a, b),
            Node::Max(a, b),
            Node::Step(a, b),
            Node::SmoothStep {
                edge0: a,
                edge1: b,
                x: a,
            },
            Node::Abs(a),
            Node::Sign(a),
            Node::Floor(a),
            Node::Ceil(a),
            Node::Fract(a),
            Node::Round(a),
            Node::Sin(a),
            Node::Cos(a),
            Node::Tan(a),
            Node::Asin(a),
            Node::Acos(a),
            Node::Atan(a),
            Node::Atan2(a, b),
            Node::Sinh(a),
            Node::Cosh(a),
            Node::Tanh(a),
            Node::Exp(a),
            Node::Exp2(a),
            Node::Log(a),
            Node::Log2(a),
            Node::Sqrt(a),
            Node::Inversesqrt(a),
            Node::Dot(a, b),
            Node::Cross(a, b),
            Node::Normalize(a),
            Node::Length(a),
            Node::Distance(a, b),
            Node::Reflect(a, b),
        ];
        for index in 2..nodes.len() {
            let source = compile_fragment(nodes.clone(), NodeId(index as u32), noop).unwrap();
            assert!(source.contains("fn fragment_main"), "{source}");
            validate_wgsl(&source);
        }
    }

    #[test]
    fn wgsl_emit_arithmetic_exact() {
        let source = compile_fragment(
            vec![
                Node::Float(1.0),
                Node::Float(2.0),
                Node::Add(NodeId(0), NodeId(1)),
            ],
            NodeId(2),
            noop,
        )
        .unwrap();
        assert!(source.contains("( 1.0 + 2.0 )"), "{source}");

        let source = compile_fragment(
            vec![
                Node::Float(1.0),
                Node::Float(2.0),
                Node::Mod(NodeId(0), NodeId(1)),
            ],
            NodeId(2),
            noop,
        )
        .unwrap();
        assert!(source.contains("tsl_mod_float( 1.0, 2.0 )"), "{source}");
        assert!(source.contains("fn tsl_mod_float"), "{source}");
    }

    #[test]
    fn wgsl_emit_swizzle() {
        let nodes = vec![
            Node::Vec4([1.0, 2.0, 3.0, 4.0]),
            Node::Swizzle {
                input: NodeId(0),
                mask: SwizzleMask::XYZ,
            },
            Node::Swizzle {
                input: NodeId(0),
                mask: SwizzleMask::XY,
            },
            Node::Swizzle {
                input: NodeId(0),
                mask: SwizzleMask::W,
            },
            Node::Swizzle {
                input: NodeId(0),
                mask: SwizzleMask::RGBA,
            },
        ];
        for index in 1..nodes.len() {
            let source = compile_fragment(nodes.clone(), NodeId(index as u32), noop).unwrap();
            assert!(
                source.contains(".xyz")
                    || source.contains(".xy")
                    || source.contains(".w")
                    || source.contains(".rgba"),
                "{source}"
            );
            validate_wgsl(&source);
        }
    }

    #[test]
    fn wgsl_emit_swizzle_exact() {
        let source = compile_fragment(
            vec![
                Node::Vec4([1.0, 2.0, 3.0, 4.0]),
                Node::Swizzle {
                    input: NodeId(0),
                    mask: SwizzleMask::XYZ,
                },
            ],
            NodeId(1),
            noop,
        )
        .unwrap();
        assert!(
            source.contains("vec4<f32>( 1.0, 2.0, 3.0, 4.0 ).xyz"),
            "{source}"
        );
    }

    #[test]
    fn wgsl_emit_matrix() {
        let nodes = vec![
            Node::Mat4([1.0; 16]),
            Node::Mat3([1.0; 9]),
            Node::Vec3([1.0; 3]),
            Node::Vec4([1.0; 4]),
            Node::Mat3MulVec3 {
                m: NodeId(1),
                v: NodeId(2),
            },
            Node::Mat4MulVec4 {
                m: NodeId(0),
                v: NodeId(3),
            },
            Node::DeterminantMat4(NodeId(0)),
            Node::Mat4ToMat3(NodeId(0)),
            Node::Mat3MulVec3 {
                m: NodeId(7),
                v: NodeId(2),
            },
            Node::Mat4MulMat4 {
                a: NodeId(0),
                b: NodeId(0),
            },
            Node::DeterminantMat4(NodeId(9)),
            Node::Mat4MulMat3 {
                a: NodeId(0),
                b: NodeId(1),
            },
            Node::DeterminantMat4(NodeId(11)),
            Node::Mat3MulMat3 {
                a: NodeId(1),
                b: NodeId(1),
            },
            Node::Mat3MulVec3 {
                m: NodeId(13),
                v: NodeId(2),
            },
            Node::InverseMat4(NodeId(0)),
            Node::DeterminantMat4(NodeId(15)),
            Node::TransposeMat4(NodeId(0)),
            Node::DeterminantMat4(NodeId(17)),
        ];
        for index in [4, 5, 6, 8, 10, 12, 14, 16, 18] {
            let source = compile_fragment(nodes.clone(), NodeId(index as u32), noop).unwrap();
            validate_wgsl(&source);
        }
    }

    #[test]
    fn wgsl_emit_matrix_exact() {
        let source = compile_fragment(
            vec![Node::Mat4([1.0; 16]), Node::Mat4ToMat3(NodeId(0))],
            NodeId(1),
            noop,
        )
        .unwrap();
        assert!(source.contains("mat3x3<f32>"), "{source}");
        assert!(source.contains("[ 0 ].xyz"), "{source}");
    }

    #[test]
    fn wgsl_emit_construct_matrix() {
        let nodes = vec![
            Node::Vec3([1.0; 3]),
            Node::ConstructMat3 {
                columns: [NodeId(0), NodeId(0), NodeId(0)],
            },
            Node::Vec4([1.0; 4]),
            Node::ConstructMat4 {
                columns: [NodeId(2), NodeId(2), NodeId(2), NodeId(2)],
            },
            Node::Mat3MulVec3 {
                m: NodeId(1),
                v: NodeId(0),
            },
            Node::Mat4MulVec4 {
                m: NodeId(3),
                v: NodeId(2),
            },
        ];
        for index in [4, 5] {
            let source = compile_fragment(nodes.clone(), NodeId(index as u32), noop).unwrap();
            assert!(
                source.contains("mat3x3<f32>") || source.contains("mat4x4<f32>"),
                "{source}"
            );
            validate_wgsl(&source);
        }
    }

    #[test]
    fn wgsl_emit_refract() {
        let nodes = vec![
            Node::Vec3([1.0; 3]),
            Node::Vec3([0.0, 1.0, 0.0]),
            Node::Float(1.5),
            Node::Refract {
                input: NodeId(0),
                normal: NodeId(1),
                eta: NodeId(2),
            },
        ];
        let source = compile_fragment(nodes, NodeId(3), noop).unwrap();
        assert!(source.contains("refract( "), "{source}");
        validate_wgsl(&source);
    }

    #[test]
    fn wgsl_emit_select_if() {
        let nodes = vec![
            Node::Float(1.0),
            Node::Float(2.0),
            Node::Bool(true),
            Node::Select {
                cond: NodeId(2),
                if_true: NodeId(0),
                if_false: NodeId(1),
            },
        ];
        let source = compile_fragment(nodes.clone(), NodeId(3), noop).unwrap();
        assert!(source.contains("select( 2.0, 1.0, true )"), "{source}");
        validate_wgsl(&source);

        let nodes = vec![
            Node::Bool(true),
            Node::Float(1.0),
            Node::Float(2.0),
            Node::If {
                cond: NodeId(0),
                then: NodeId(1),
                else_: Some(NodeId(2)),
            },
        ];
        let arena = arena_with(nodes);
        let shader = Shader::new("test".to_string(), NodeId(3), NodeId(0), arena);
        let source = shader.compile_vertex_to_wgsl().unwrap();
        assert!(source.contains("if ( true ) {"), "{source}");
        assert!(source.contains("} else {"), "{source}");
        assert!(source.contains("tsl_stmt_0"), "{source}");
        validate_wgsl(&source);
    }

    #[test]
    fn wgsl_emit_texture_sample() {
        let nodes = vec![
            Node::Vec2([0.0, 0.0]),
            Node::Float(0.0),
            Node::Vec4([0.0; 4]),
            Node::TextureSample {
                texture: NodeId(2),
                uv: NodeId(0),
                sampler: None,
            },
            Node::TextureSampleLevel {
                texture: NodeId(2),
                uv: NodeId(0),
                level: NodeId(1),
            },
            Node::TextureSampleBias {
                texture: NodeId(2),
                uv: NodeId(0),
                bias: NodeId(1),
            },
            Node::TextureLoad {
                texture: NodeId(2),
                coord: NodeId(0),
            },
        ];
        let setup = |ctx: &mut Context<'_>| -> Result<()> {
            ctx.uniform_from_node(NodeId(2), UniformType::Texture2D, Some("base_color"))?;
            Ok(())
        };
        for index in 3..nodes.len() {
            let source = compile_fragment(nodes.clone(), NodeId(index as u32), setup).unwrap();
            assert!(
                source.contains("@binding( 0 ) @group( 0 ) var base_color : texture_2d<f32>;"),
                "{source}"
            );
            validate_wgsl(&source);
        }
    }

    #[test]
    fn wgsl_emit_texture_sample_exact() {
        let nodes = vec![
            Node::Vec2([0.0, 0.0]),
            Node::Vec4([0.0; 4]),
            Node::TextureSample {
                texture: NodeId(1),
                uv: NodeId(0),
                sampler: None,
            },
        ];
        let source = compile_fragment(nodes, NodeId(2), |ctx| {
            ctx.uniform_from_node(NodeId(1), UniformType::Texture2D, Some("base_color"))?;
            Ok(())
        })
        .unwrap();
        assert!(
            source
                .contains("textureSample( base_color, base_color_sampler, vec2<f32>( 0.0, 0.0 ) )"),
            "{source}"
        );
        assert!(
            source.contains("var base_color_sampler : sampler;"),
            "{source}"
        );
    }

    #[test]
    fn wgsl_emit_function_call() {
        let nodes = vec![
            Node::Float(2.0),
            Node::Call {
                function: FunctionId(0),
                args: vec![NodeId(0)],
            },
        ];
        let source = compile_fragment(nodes, NodeId(1), |ctx| {
            ctx.function_definition(
                FunctionId(0),
                "double_it",
                vec![FunctionParam::new(
                    "x".to_string(),
                    UniformType::F32,
                    VarId(0),
                )],
                UniformType::F32,
                FunctionBody::Wgsl("return x * 2.0;".to_string()),
            )?;
            Ok(())
        })
        .unwrap();
        assert!(
            source.contains("fn double_it( x : f32 ) -> f32"),
            "{source}"
        );
        assert!(source.contains("double_it( 2.0 )"), "{source}");
        validate_wgsl(&source);
    }

    #[test]
    fn wgsl_emit_function_call_node_body() {
        let nodes = vec![
            Node::Float(2.0),
            Node::Call {
                function: FunctionId(0),
                args: vec![NodeId(0)],
            },
        ];
        let source = compile_fragment(nodes, NodeId(1), |ctx| {
            ctx.function_definition(
                FunctionId(0),
                "double_it",
                vec![FunctionParam::new(
                    "x".to_string(),
                    UniformType::F32,
                    VarId(0),
                )],
                UniformType::F32,
                FunctionBody::Node(NodeId(0)),
            )?;
            Ok(())
        })
        .unwrap();
        assert!(source.contains("return 2.0;"), "{source}");
        validate_wgsl(&source);
    }

    #[test]
    fn shader_compile_to_wgsl() {
        let nodes = vec![Node::Vec3([1.0, 2.0, 3.0]), Node::Normalize(NodeId(0))];
        let arena = arena_with(nodes);
        let shader = Shader::new("test".to_string(), NodeId(1), NodeId(1), arena);
        let source = shader.compile_to_wgsl().unwrap();
        assert!(source.contains("@vertex"), "{source}");
        assert!(source.contains("@fragment"), "{source}");
        assert!(source.contains("fn vertex_main"), "{source}");
        assert!(source.contains("fn fragment_main"), "{source}");
        assert!(source.contains("return varyings;"), "{source}");
        validate_wgsl(&source);
    }

    #[test]
    fn shader_compile_to_wgsl_with() {
        let arena = arena_with(vec![Node::Float(1.0)]);
        let shader = Shader::new("test".to_string(), NodeId(0), NodeId(0), arena);
        let ctx = Context::with_options(&shader.arena, ContextOptions::default());
        let source = shader.compile_to_wgsl_with(&ctx).unwrap();
        assert!(source.contains("@fragment"), "{source}");
        validate_wgsl(&source);
    }

    #[test]
    fn shader_compile_stages() {
        let arena = arena_with(vec![Node::Float(1.0)]);
        let shader = Shader::new("test".to_string(), NodeId(0), NodeId(0), arena);
        let vertex = shader.compile_vertex_to_wgsl().unwrap();
        let fragment = shader.compile_fragment_to_wgsl().unwrap();
        assert!(vertex.contains("@vertex"), "{vertex}");
        assert!(!vertex.contains("@fragment"), "{vertex}");
        assert!(fragment.contains("@fragment"), "{fragment}");
        assert!(!fragment.contains("@vertex"), "{fragment}");
        validate_wgsl(&vertex);
        validate_wgsl(&fragment);
    }

    #[test]
    fn shader_uniform_bindings() -> Result<()> {
        let nodes = vec![
            Node::Float(1.0),
            Node::Float(2.0),
            Node::Float(3.0),
            Node::Add(NodeId(0), NodeId(1)),
            Node::Mul(NodeId(3), NodeId(2)),
        ];
        let arena = arena_with(nodes);
        let shader = Shader::new("test".to_string(), NodeId(4), NodeId(4), arena);
        let mut builder = NodeBuilder::new(&shader.arena);
        builder
            .context
            .uniform_from_node(NodeId(0), UniformType::F32, Some("a"))?;
        builder
            .context
            .uniform_from_node(NodeId(1), UniformType::F32, Some("b"))?;
        builder
            .context
            .uniform_from_node(NodeId(2), UniformType::F32, Some("c"))?;
        let compiled = builder.build(&shader)?;
        let names: Vec<&str> = compiled.uniforms.iter().map(|u| u.name.as_str()).collect();
        assert_eq!(names, vec!["a", "b", "c"]);
        assert_eq!(compiled.uniforms[0].binding, 0);
        assert_eq!(compiled.uniforms[1].binding, 1);
        assert_eq!(compiled.uniforms[2].binding, 2);
        for uniform in &compiled.uniforms {
            assert!(crate::context::uniform_wgsl_binding(uniform).contains("@group( 0 )"));
        }
        validate_wgsl(&compiled.module);
        Ok(())
    }

    #[test]
    fn shader_reserved_uniform_names_compile() -> Result<()> {
        let nodes = vec![
            Node::Float(1.0),
            Node::Float(2.0),
            Node::Float(3.0),
            Node::Add(NodeId(0), NodeId(1)),
            Node::Mul(NodeId(3), NodeId(2)),
        ];
        let arena = arena_with(nodes);
        let shader = Shader::new("test".to_string(), NodeId(4), NodeId(4), arena);
        let mut builder = NodeBuilder::new(&shader.arena);
        // Keywords plus predeclared type names must not be emitted verbatim as
        // WGSL identifiers (`fn`, `array`, `f32`, `vec3`).
        for (node, name) in [(0, "fn"), (1, "array"), (2, "f32")] {
            builder
                .context
                .uniform_from_node(NodeId(node), UniformType::F32, Some(name))?;
        }
        let compiled = builder.build(&shader)?;
        let emitted: Vec<&str> = compiled.uniforms.iter().map(|u| u.name.as_str()).collect();
        assert_eq!(emitted, vec!["fn_1", "array_1", "f32_1"]);
        validate_wgsl(&compiled.module);
        Ok(())
    }

    #[test]
    fn shader_defines_and_layout() {
        let arena = arena_with(vec![Node::Float(1.0)]);
        let mut layout = VertexLayout::new();
        layout.add_attribute("position".to_string(), UniformType::Vec3);
        let shader = Shader::new("test".to_string(), NodeId(0), NodeId(0), arena)
            .with_define("FOO", "1")
            .with_define("BAR", "2")
            .with_vertex_layout(layout)
            .with_render_target_format("rgba8unorm");
        let source = shader.compile_to_wgsl().unwrap();
        assert!(source.contains("// Three.js r188 - Node System"));
        assert!(source.contains("// defines"));
        assert!(source.contains("// #define FOO 1"));
        assert!(source.contains("// #define BAR 2"));
        validate_wgsl(&source);
    }

    #[test]
    fn wgsl_output_is_valid_wgsl() {
        let nodes = vec![
            Node::Vec3([1.0, 2.0, 3.0]),
            Node::Float(0.5),
            Node::Mul(NodeId(0), NodeId(1)),
            Node::Normalize(NodeId(2)),
            Node::Vec3([1.0, 0.0, 0.0]),
            Node::Bool(true),
            Node::Select {
                cond: NodeId(5),
                if_true: NodeId(3),
                if_false: NodeId(4),
            },
        ];
        let source = compile_fragment(nodes, NodeId(6), noop).unwrap();
        validate_wgsl(&source);
    }

    #[test]
    fn wgsl_output_is_deterministic() {
        let nodes = vec![
            Node::Float(1.0),
            Node::Float(2.0),
            Node::Add(NodeId(0), NodeId(1)),
        ];
        let first = compile_fragment(nodes.clone(), NodeId(2), noop).unwrap();
        let second = compile_fragment(nodes, NodeId(2), noop).unwrap();
        assert_eq!(first, second);
    }

    #[test]
    fn wgsl_varying_locations() -> Result<()> {
        let nodes = vec![Node::Vec3([1.0, 2.0, 3.0])];
        let arena = arena_with(nodes);
        let shader = Shader::new("test".to_string(), NodeId(0), NodeId(0), arena);
        let mut builder = NodeBuilder::new(&shader.arena);
        builder.context.varying_from_node(
            NodeId(0),
            UniformType::Vec3,
            Some("v_pos"),
            Some(Interpolation {
                kind: InterpolationKind::Flat,
                sampling: None,
            }),
            None,
        )?;
        let compiled = builder.build(&shader)?;
        assert_eq!(compiled.varyings.len(), 1);
        assert_eq!(compiled.varyings[0].location, 0);
        assert!(
            compiled.fragment.contains("v_pos : vec3<f32>"),
            "{source}",
            source = compiled.fragment
        );
        assert!(
            compiled.fragment.contains("@location( 0 )"),
            "{source}",
            source = compiled.fragment
        );
        assert!(
            compiled.vertex.contains("v_pos : vec3<f32>"),
            "{source}",
            source = compiled.vertex
        );
        assert!(
            compiled.vertex.contains("@location( 0 )"),
            "{source}",
            source = compiled.vertex
        );
        validate_wgsl(&compiled.module);
        Ok(())
    }

    #[test]
    fn wgsl_vertex_attributes() {
        let nodes = vec![Node::Position];
        let arena = arena_with(nodes);
        let mut layout = VertexLayout::new();
        layout.add_attribute("position".to_string(), UniformType::Vec3);
        let shader =
            Shader::new("test".to_string(), NodeId(0), NodeId(0), arena).with_vertex_layout(layout);
        let source = shader.compile_to_wgsl().unwrap();
        assert!(
            source.contains("@location( 0 ) position : vec3<f32>"),
            "{source}"
        );
        validate_wgsl(&source);
    }

    #[test]
    fn wgsl_accessors() {
        let nodes = vec![
            Node::Uv { channel: 0 },
            Node::Position,
            Node::Normal,
            Node::CameraPosition,
        ];
        for index in 0..nodes.len() {
            let source = compile_fragment(nodes.clone(), NodeId(index as u32), noop).unwrap();
            validate_wgsl(&source);
        }
        let source = compile_fragment(vec![Node::Uv { channel: 0 }], NodeId(0), noop).unwrap();
        assert!(source.contains("uv"), "{source}");
    }

    #[test]
    fn wgsl_conversions() {
        let nodes = vec![
            Node::Float(1.0),
            Node::Int(2),
            Node::ToFloat(NodeId(1)),
            Node::ToInt(NodeId(0)),
            Node::ToUInt(NodeId(0)),
            Node::ToBool(NodeId(0)),
            Node::ToVec2(NodeId(0)),
            Node::ToVec3(NodeId(0)),
            Node::ToVec4(NodeId(0)),
            Node::ToColor(NodeId(0)),
        ];
        for index in 2..nodes.len() {
            let source = compile_fragment(nodes.clone(), NodeId(index as u32), noop).unwrap();
            validate_wgsl(&source);
        }
    }

    #[test]
    fn wgsl_constructors() {
        let nodes = vec![
            Node::Float(1.0),
            Node::Float(2.0),
            Node::Float(3.0),
            Node::Float(4.0),
            Node::ConstructVec2 {
                x: NodeId(0),
                y: NodeId(1),
            },
            Node::ConstructVec3 {
                x: NodeId(0),
                y: NodeId(1),
                z: NodeId(2),
            },
            Node::ConstructVec4 {
                x: NodeId(0),
                y: NodeId(1),
                z: NodeId(2),
                w: NodeId(3),
            },
        ];
        for index in 4..nodes.len() {
            let source = compile_fragment(nodes.clone(), NodeId(index as u32), noop).unwrap();
            validate_wgsl(&source);
        }
    }

    #[test]
    fn wgsl_integer_modulo() {
        let source = compile_fragment(
            vec![Node::Int(7), Node::Int(3), Node::Mod(NodeId(0), NodeId(1))],
            NodeId(2),
            noop,
        )
        .unwrap();
        assert!(source.contains("7 % 3"), "{source}");
        validate_wgsl(&source);
    }

    #[test]
    fn wgsl_type_promotion() {
        let source = compile_fragment(
            vec![
                Node::Float(1.0),
                Node::Vec3([1.0; 3]),
                Node::Add(NodeId(0), NodeId(1)),
            ],
            NodeId(2),
            noop,
        )
        .unwrap();
        assert!(source.contains("vec3<f32>( 1.0 )"), "{source}");
        validate_wgsl(&source);
    }

    #[test]
    fn wgsl_var_declaration() {
        let nodes = vec![
            Node::Float(1.0),
            Node::Var(VarId(0)),
            Node::Add(NodeId(1), NodeId(0)),
        ];
        let source = compile_fragment(nodes, NodeId(2), |ctx| {
            ctx.var_from_node(
                VarId(0),
                Some("v"),
                UniformType::F32,
                Some(NodeId(0)),
                false,
                false,
                None,
                None,
            )?;
            Ok(())
        })
        .unwrap();
        assert!(source.contains("var v : f32 = 1.0;"), "{source}");
        validate_wgsl(&source);
    }

    #[test]
    fn wgsl_module_scope_var() {
        let nodes = vec![Node::Float(1.0), Node::Var(VarId(0))];
        let source = compile_fragment(nodes, NodeId(1), |ctx| {
            ctx.var_from_node(
                VarId(0),
                Some("g"),
                UniformType::F32,
                Some(NodeId(0)),
                false,
                false,
                Some("private"),
                None,
            )?;
            Ok(())
        })
        .unwrap();
        assert!(source.contains("var<private> g : f32;"), "{source}");
        assert!(source.contains("g = 1.0;"), "{source}");
        validate_wgsl(&source);
    }

    #[test]
    fn wgsl_texture_load() {
        let nodes = vec![
            Node::Vec2([0.0, 0.0]),
            Node::Vec4([0.0; 4]),
            Node::TextureLoad {
                texture: NodeId(1),
                coord: NodeId(0),
            },
        ];
        let source = compile_fragment(nodes, NodeId(2), |ctx| {
            ctx.uniform_from_node(NodeId(1), UniformType::Texture2D, Some("tex"))?;
            Ok(())
        })
        .unwrap();
        assert!(
            source.contains("textureLoad( tex, vec2u( vec2<f32>( 0.0, 0.0 ) ), 0 )"),
            "{source}"
        );
        validate_wgsl(&source);
    }

    #[test]
    fn wgsl_emitter_debug() {
        let arena = arena_with(vec![Node::Float(1.0)]);
        let mut ctx = Context::new(&arena);
        let emitter = Emitter::new(&mut ctx, ShaderStage::Fragment);
        assert!(format!("{emitter:?}").contains("Emitter"));
    }

    #[test]
    fn wgsl_builtin_uniforms() {
        let nodes = vec![
            Node::ModelMatrix,
            Node::ModelViewMatrix,
            Node::ProjectionMatrix,
            Node::ViewMatrix,
            Node::NormalMatrix,
            Node::Time,
            Node::FrameId,
            Node::Vec4([1.0; 4]),
            Node::Vec3([1.0; 3]),
            Node::Mat4MulVec4 {
                m: NodeId(0),
                v: NodeId(7),
            },
            Node::Mat4MulVec4 {
                m: NodeId(1),
                v: NodeId(7),
            },
            Node::Mat4MulVec4 {
                m: NodeId(2),
                v: NodeId(7),
            },
            Node::Mat4MulVec4 {
                m: NodeId(3),
                v: NodeId(7),
            },
            Node::Mat3MulVec3 {
                m: NodeId(4),
                v: NodeId(8),
            },
            Node::ToVec4(NodeId(5)),
            Node::ToVec4(NodeId(6)),
        ];
        for index in 9..nodes.len() {
            let source = compile_fragment(nodes.clone(), NodeId(index as u32), noop).unwrap();
            validate_wgsl(&source);
        }
    }

    #[test]
    fn wgsl_instance_index_and_front_facing() {
        let source = compile_fragment(vec![Node::InstanceIndex], NodeId(0), noop).unwrap();
        assert!(source.contains("instanceIndex"), "{source}");
        validate_wgsl(&source);
        let source = compile_fragment(vec![Node::FrontFacing], NodeId(0), noop).unwrap();
        assert!(
            source.contains("@builtin( front_facing ) isFront : bool"),
            "{source}"
        );
        validate_wgsl(&source);
    }

    #[test]
    fn wgsl_vertex_position_builtin() {
        let arena = arena_with(vec![Node::Vec4([1.0, 0.0, 0.0, 1.0])]);
        let shader = Shader::new("test".to_string(), NodeId(0), NodeId(0), arena);
        let source = shader.compile_to_wgsl().unwrap();
        assert!(
            source.contains("@builtin( position ) builtinClipSpace : vec4<f32>"),
            "{source}"
        );
        assert!(
            source.contains("varyings.builtinClipSpace = vec4<f32>( 1.0, 0.0, 0.0, 1.0 );"),
            "{source}"
        );
        validate_wgsl(&source);
    }

    #[test]
    fn wgsl_no_duplicate_bindings() -> Result<()> {
        let nodes = vec![
            Node::Float(1.0),
            Node::Float(2.0),
            Node::Add(NodeId(0), NodeId(1)),
        ];
        let arena = arena_with(nodes);
        let shader = Shader::new("test".to_string(), NodeId(2), NodeId(2), arena);
        let mut builder = NodeBuilder::new(&shader.arena);
        builder
            .context
            .uniform_from_node(NodeId(0), UniformType::F32, Some("a"))?;
        builder
            .context
            .uniform_from_node(NodeId(1), UniformType::F32, Some("b"))?;
        let compiled = builder.build(&shader)?;
        let mut bindings = StdHashSet::new();
        for uniform in &compiled.uniforms {
            assert!(
                bindings.insert(uniform.binding),
                "duplicate binding {}",
                uniform.binding
            );
        }
        Ok(())
    }

    #[test]
    fn wgsl_compiled_shader_fields() {
        let arena = arena_with(vec![Node::Float(1.0)]);
        let shader = Shader::new("my_shader".to_string(), NodeId(0), NodeId(0), arena);
        let compiled = shader.compile().unwrap();
        assert_eq!(compiled.name, "my_shader");
        assert_ne!(compiled.vertex, "");
        assert_ne!(compiled.fragment, "");
        assert_ne!(compiled.module, "");
        assert!(compiled.module.contains("fn vertex_main"));
        assert!(compiled.module.contains("fn fragment_main"));
    }

    #[test]
    fn wgsl_draw_id() {
        let source = compile_fragment(vec![Node::DrawId], NodeId(0), noop).unwrap();
        assert!(source.contains("var<private> drawId : u32;"), "{source}");
        validate_wgsl(&source);
    }

    #[test]
    fn wgsl_vertex_color() {
        let source = compile_fragment(vec![Node::VertexColor], NodeId(0), noop).unwrap();
        assert!(source.contains("color"), "{source}");
        validate_wgsl(&source);
    }

    #[test]
    fn wgsl_struct_uniform() -> Result<()> {
        let nodes = vec![Node::Float(1.0)];
        let arena = arena_with(nodes);
        let shader = Shader::new("test".to_string(), NodeId(0), NodeId(0), arena);
        let mut builder = NodeBuilder::new(&shader.arena);
        builder.context.add_struct(
            "CameraUniform",
            vec![StructMember::new(
                "view_proj".to_string(),
                UniformType::Mat4,
                None,
            )],
            false,
        )?;
        builder
            .context
            .struct_uniform_from_node(NodeId(0), "CameraUniform", "camera", 0)?;
        let compiled = builder.build(&shader)?;
        assert!(
            compiled.module.contains("struct CameraUniform"),
            "{source}",
            source = compiled.module
        );
        assert!(
            compiled
                .module
                .contains("var<uniform> camera : CameraUniform;"),
            "{source}",
            source = compiled.module
        );
        // The struct-uniform root is flattened to a vec4<f32> (the stage root
        // must be a vec4; there is no member-access node).
        assert!(
            compiled
                .module
                .contains("return vec4<f32>( camera.view_proj[ 0 ].x, camera.view_proj[ 0 ].y, camera.view_proj[ 0 ].z, camera.view_proj[ 0 ].w );"),
            "{source}",
            source = compiled.module
        );
        validate_wgsl(&compiled.module);
        Ok(())
    }

    #[test]
    fn wgsl_struct_uniform_multi_member() -> Result<()> {
        // `{ a: vec3, b: f32 }` flattens to `vec4<f32>( u.a.x, u.a.y, u.a.z, u.b )`.
        let nodes = vec![Node::Vec4([1.0, 1.0, 1.0, 1.0])];
        let arena = arena_with(nodes);
        let shader = Shader::new("test".to_string(), NodeId(0), NodeId(0), arena);
        let mut builder = NodeBuilder::new(&shader.arena);
        builder.context.add_struct(
            "MyStruct",
            vec![
                StructMember::new("a".to_string(), UniformType::Vec3, None),
                StructMember::new("b".to_string(), UniformType::F32, None),
            ],
            false,
        )?;
        builder
            .context
            .struct_uniform_from_node(NodeId(0), "MyStruct", "u", 0)?;
        let compiled = builder.build(&shader)?;
        assert!(
            compiled
                .module
                .contains("return vec4<f32>( u.a.x, u.a.y, u.a.z, u.b );"),
            "{source}",
            source = compiled.module
        );
        validate_wgsl(&compiled.module);
        Ok(())
    }

    #[test]
    fn wgsl_bool_uniform() -> Result<()> {
        // `bool` is not host-shareable: the declaration is `u32` and the
        // reference is `( u != 0u )`.
        let nodes = vec![Node::Bool(true)];
        let arena = arena_with(nodes);
        let shader = Shader::new("test".to_string(), NodeId(0), NodeId(0), arena);
        let mut builder = NodeBuilder::new(&shader.arena);
        builder
            .context
            .uniform_from_node(NodeId(0), UniformType::Bool, Some("flag"))?;
        let compiled = builder.build(&shader)?;
        assert!(
            compiled
                .module
                .contains("var<uniform> flag : u32;"),
            "{source}",
            source = compiled.module
        );
        assert!(
            compiled.module.contains("( flag != 0u )"),
            "{source}",
            source = compiled.module
        );
        assert!(!compiled.module.contains("var<uniform> flag : bool;"));
        validate_wgsl(&compiled.module);
        Ok(())
    }

    #[test]
    fn wgsl_shared_subexpression_hoisting() -> Result<()> {
        // A deep DAG with 3-5x sharing per level must emit linear-sized WGSL.
        // Build `x_{n+1} = x_n * x_n + x_n` for 12 levels; naive inlining is
        // 3^12 ~ 530k leaves.
        let mut nodes = vec![Node::Float(1.5)];
        let mut current = NodeId(0);
        for _ in 0..12 {
            let squared = Node::Mul(current, current);
            nodes.push(squared);
            let index = nodes.len() - 1;
            let added = Node::Add(NodeId(index as u32), current);
            nodes.push(added);
            current = NodeId(nodes.len() as u32 - 1);
        }
        let source = compile_fragment(nodes, current, noop)?;
        // The hoisted form is a handful of `let` bindings, not 530k leaves.
        assert!(source.len() < 8 * 1024, "WGSL is {} bytes", source.len());
        assert!(source.contains("let tsl_tmp_"), "{source}");
        validate_wgsl(&source);
        Ok(())
    }

    #[test]
    fn wgsl_subgroups_directive_dropped() -> Result<()> {
        let arena = arena_with(vec![Node::Float(1.0)]);
        let shader = Shader::new("test".to_string(), NodeId(0), NodeId(0), arena);
        let mut builder = NodeBuilder::new(&shader.arena);
        builder
            .context
            .enable_directive("subgroups", ShaderStage::Compute);
        let compiled = builder.build(&shader)?;
        assert!(
            !compiled
                .module
                .lines()
                .any(|line| line.trim_start().starts_with("enable subgroups;")),
            "{source}",
            source = compiled.module
        );
        assert!(
            compiled
                .module
                .contains("// enable subgroups; (unsupported by naga 31)"),
            "{source}",
            source = compiled.module
        );
        validate_wgsl(&compiled.module);
        Ok(())
    }

    #[test]
    fn wgsl_lighting_pbr_fog_tonemapping() {
        let nodes = vec![
            Node::Vec3([1.0; 3]),
            Node::Float(0.5),
            Node::Vec3([0.0, 1.0, 0.0]),
            Node::Lighting {
                model: 1,
                diffuse: NodeId(0),
                specular: NodeId(0),
                normal: NodeId(2),
                view_direction: NodeId(2),
                lights: smallvec::SmallVec::from_iter([NodeId(0)]),
            },
            Node::Pbr {
                diffuse: NodeId(0),
                metalness: NodeId(1),
                roughness: NodeId(1),
                normal: NodeId(2),
                view_direction: NodeId(2),
                emissive: NodeId(0),
                environment: None,
                occlusion: None,
            },
            Node::Fog {
                color: NodeId(0),
                density: NodeId(1),
                far: None,
                depth: NodeId(1),
                exp2: true,
            },
            Node::ToneMapping {
                mode: 1,
                color: NodeId(0),
                exposure: NodeId(1),
            },
        ];
        for index in 3..nodes.len() {
            let source = compile_fragment(nodes.clone(), NodeId(index as u32), noop).unwrap();
            validate_wgsl(&source);
        }
    }

    #[test]
    fn wgsl_skinning_morph() {
        let nodes = vec![
            Node::Mat4([1.0; 16]),
            Node::Mat4([1.0; 16]),
            Node::Mat4([1.0; 16]),
            Node::Vec4([1.0; 4]),
            Node::Vec4([0.0; 4]),
            Node::Vec3([1.0; 3]),
            Node::Skinning {
                bind_matrix: NodeId(0),
                bind_matrix_inverse: NodeId(1),
                bone_matrices: NodeId(2),
                skin_weight: NodeId(3),
                skin_index: NodeId(4),
                input: NodeId(5),
                is_normal: false,
            },
            Node::Morph {
                input: NodeId(5),
                targets: smallvec::SmallVec::from_iter([NodeId(5)]),
                influences: NodeId(3),
            },
        ];
        for index in [6, 7] {
            let source = compile_fragment(nodes.clone(), NodeId(index as u32), noop).unwrap();
            validate_wgsl(&source);
        }
    }

    #[test]
    fn wgsl_color_convert() {
        let nodes = vec![
            Node::Float(1.0),
            Node::ColorConvert {
                node: Some(NodeId(0)),
            },
            Node::ColorConvert { node: None },
        ];
        for index in [1, 2] {
            let source = compile_fragment(nodes.clone(), NodeId(index as u32), noop).unwrap();
            validate_wgsl(&source);
        }
    }
}
