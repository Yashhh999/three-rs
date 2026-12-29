//! NodeBuilder code-generation context.
//!
//! This module ports the state that Three.js r188's
//! [`NodeBuilder`](https://github.com/mrdoob/three.js/blob/dev/src/nodes/core/NodeBuilder.js)
//! accumulates while it walks a TSL node graph: uniforms, varyings, variables,
//! user functions, structs, built-ins, vertex attributes and the per-stage code
//! flow. It is the mutable counterpart of the immutable [`crate::node`] AST.
//!
//! ```text
//!   NodeArena (agent 29)        Context (this module)      WgslEmitter (wgsl.rs)
//! ────────────────────────   ─────────────────────────   ────────────────────────
//!   NodeId -> Node            uniforms / varyings /        @vertex / @fragment
//!   (typed DAG)               vars / functions /           WGSL module
//!                              structs / builtins
//! ```
//!
//! A [`Context`] borrows the arena (`&NodeArena`) and owns every declaration the
//! build allocates. [`NodeBuilder`] drives a [`Shader`] through the context and
//! [`crate::wgsl::WgslEmitter`] turns the result into WGSL.
//!
//! # Bind-group convention (FROZEN)
//!
//! Every uniform — including textures and samplers — is emitted into
//! `@group(0)` with bindings `0..N` in allocation order. Varyings use
//! `@location(N)` with a stable, allocation-order layout. This matches the
//! uniform bind-group rule in `.three-rs/CONTRACTS.md` §9.4.
//!
//! # Integration notes
//!
//! * [`UniformType`] and [`UniformDecl`] are owned by `crate::types` (agent 29)
//!   and shared with `three-materials`. This module adds the query surface the
//!   emitter needs through [`UniformTypeExt`].
//! * [`VarId`] and [`FunctionId`] are owned by `crate::types` and re-exported by
//!   `crate::node`.
//! * CONTRACTS.md §9.1 lists **two** `Color` variants (`Color(Color)` and
//!   `Color { node: Option<NodeId> }`). Rust forbids duplicate variant names;
//!   agent 29 resolved this as `Node::Color(Color)` (literal) +
//!   `Node::ColorConvert { node }` (accessor). The emitter matches both.
//! * CONTRACTS.md §9.3 types `Shader::render_target_format` as
//!   `Option<wgpu::TextureFormat>`, but `three-tsl` does not (and must not)
//!   depend on `wgpu`. This module uses `Option<String>` holding the wgpu format
//!   name (e.g. `"rgba8unorm"`).
//! * `UniformDecl` is listed as a required contract of both agent 29 and agent
//!   30. It is defined in `crate::types` (next to `NodeType`), per
//!   CONTRACTS.md §9.3.

use std::fmt;

use hashbrown::HashMap;
use thiserror::Error;

use crate::node::{FunctionId, Node, NodeArena, NodeId};
pub use crate::types::{UniformDecl, UniformType, VarId};

/// A shader stage.
///
/// Mirrors the `'vertex' | 'fragment' | 'compute' | 'any'` strings used by the
/// upstream `NodeBuilder`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ShaderStage {
    /// The vertex stage.
    #[default]
    Vertex,
    /// The fragment stage.
    Fragment,
    /// The compute stage.
    Compute,
    /// Stage-independent data shared by every stage.
    Any,
}

impl ShaderStage {
    /// Returns the WGSL stage name (`"vertex"`, `"fragment"`, `"compute"`, `"any"`).
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Vertex => "vertex",
            Self::Fragment => "fragment",
            Self::Compute => "compute",
            Self::Any => "any",
        }
    }

    /// Parses a WGSL stage name.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "vertex" => Some(Self::Vertex),
            "fragment" => Some(Self::Fragment),
            "compute" => Some(Self::Compute),
            "any" => Some(Self::Any),
            _ => None,
        }
    }

    /// Returns `true` for the three entry-point stages.
    #[must_use]
    pub const fn is_entry_point(self) -> bool {
        matches!(self, Self::Vertex | Self::Fragment | Self::Compute)
    }
}

/// The three build stages, in order.
///
/// Upstream runs `setup()`, `analyze()` and `generate()` for every node. The
/// Rust emitter is single-pass, but the enum is kept so callers can tag work
/// and so the parity suite can assert the stage order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum BuildStage {
    /// Stage 1: create new nodes and/or return an output reference node.
    Setup,
    /// Stage 2: analyze nodes for optimization and validation.
    Analyze,
    /// Stage 3: generate shader code.
    Generate,
}

impl BuildStage {
    /// Returns the stage name (`"setup"`, `"analyze"`, `"generate"`).
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Setup => "setup",
            Self::Analyze => "analyze",
            Self::Generate => "generate",
        }
    }

    /// Parses a stage name.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "setup" => Some(Self::Setup),
            "analyze" => Some(Self::Analyze),
            "generate" => Some(Self::Generate),
            _ => None,
        }
    }

    /// The build stages in execution order.
    pub const ALL: [BuildStage; 3] = [BuildStage::Setup, BuildStage::Analyze, BuildStage::Generate];
}

/// The interpolation kind of a varying.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InterpolationKind {
    /// `@interpolate(flat)` — no interpolation.
    Flat,
    /// `@interpolate(perspective)` — perspective-correct (the default).
    Perspective,
    /// `@interpolate(linear)` — linear, no perspective correction.
    Linear,
}

impl InterpolationKind {
    /// Returns the WGSL identifier (`"flat"`, `"perspective"`, `"linear"`).
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Flat => "flat",
            Self::Perspective => "perspective",
            Self::Linear => "linear",
        }
    }
}

/// The interpolation sampling of a varying.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InterpolationSampling {
    /// `centroid` sampling.
    Centroid,
    /// `sample` sampling.
    Sample,
}

impl InterpolationSampling {
    /// Returns the WGSL identifier (`"centroid"` or `"sample"`).
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Centroid => "centroid",
            Self::Sample => "sample",
        }
    }
}

/// A varying interpolation qualifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Interpolation {
    /// The interpolation kind.
    pub kind: InterpolationKind,
    /// An optional sampling qualifier.
    pub sampling: Option<InterpolationSampling>,
}

impl Interpolation {
    /// Creates a `flat` interpolation.
    #[must_use]
    pub const fn flat() -> Self {
        Self {
            kind: InterpolationKind::Flat,
            sampling: None,
        }
    }

    /// Creates a `perspective` interpolation.
    #[must_use]
    pub const fn perspective() -> Self {
        Self {
            kind: InterpolationKind::Perspective,
            sampling: None,
        }
    }

    /// Creates a `linear` interpolation.
    #[must_use]
    pub const fn linear() -> Self {
        Self {
            kind: InterpolationKind::Linear,
            sampling: None,
        }
    }

    /// Returns the WGSL `@interpolate(...)` argument list.
    #[must_use]
    pub fn wgsl_args(self) -> String {
        let mut args = self.kind.name().to_string();
        if let Some(sampling) = self.sampling {
            args.push_str(", ");
            args.push_str(sampling.name());
        }
        args
    }
}

/// Query surface over [`UniformType`] used by the emitter.
///
/// `crate::types::UniformType` is the frozen, `Copy` enum shared with
/// `three-materials`; it deliberately has no `Struct`/`Custom` variants. The
/// helpers below are the type-system operations the WGSL emitter needs
/// (`NodeBuilder.getComponentType`, `getVectorType`, `getTypeLength`, ...).
pub trait UniformTypeExt {
    /// Returns `true` for texture types.
    #[must_use]
    fn is_texture(&self) -> bool;
    /// Returns `true` for sampler types.
    #[must_use]
    fn is_sampler(&self) -> bool;
    /// Returns `true` for matrix types.
    #[must_use]
    fn is_matrix(&self) -> bool;
    /// Returns `true` for vector types (including [`UniformType::Color`]).
    #[must_use]
    fn is_vector(&self) -> bool;
    /// Returns `true` for scalar types.
    #[must_use]
    fn is_scalar(&self) -> bool;
    /// Returns `true` for integer scalar or vector types.
    #[must_use]
    fn is_integer(&self) -> bool;
    /// Returns the component type of this type, or `None` for reference types.
    #[must_use]
    fn component_type(self) -> Option<UniformType>;
    /// Returns the number of components (1 for scalars, 2/3/4 for vectors,
    /// 4/9/16 for matrices).
    #[must_use]
    fn length(self) -> usize;
    /// Returns the vector type with the same component type as `self`.
    #[must_use]
    fn vector_type(self) -> UniformType;
    /// Returns the byte size of this type when used as a vertex attribute.
    ///
    /// Returns `None` for reference types (textures, samplers).
    #[must_use]
    fn byte_size(self) -> Option<usize>;
    /// Returns the byte alignment of this type when used as a vertex attribute.
    #[must_use]
    fn byte_alignment(self) -> Option<usize>;
}

impl UniformTypeExt for UniformType {
    fn is_texture(&self) -> bool {
        matches!(
            self,
            UniformType::Texture2D
                | UniformType::TextureCube
                | UniformType::Texture3D
                | UniformType::DepthTexture
                | UniformType::StorageTexture
        )
    }

    fn is_sampler(&self) -> bool {
        matches!(self, UniformType::Sampler | UniformType::SamplerComparison)
    }

    fn is_matrix(&self) -> bool {
        matches!(
            self,
            UniformType::Mat2 | UniformType::Mat3 | UniformType::Mat4
        )
    }

    fn is_vector(&self) -> bool {
        matches!(
            self,
            UniformType::Vec2
                | UniformType::Vec3
                | UniformType::Vec4
                | UniformType::Ivec2
                | UniformType::Ivec3
                | UniformType::Ivec4
                | UniformType::Uvec2
                | UniformType::Uvec3
                | UniformType::Uvec4
                | UniformType::Color
        )
    }

    fn is_scalar(&self) -> bool {
        matches!(
            self,
            UniformType::F32 | UniformType::I32 | UniformType::U32 | UniformType::Bool
        )
    }

    fn is_integer(&self) -> bool {
        matches!(
            self,
            UniformType::I32
                | UniformType::U32
                | UniformType::Ivec2
                | UniformType::Ivec3
                | UniformType::Ivec4
                | UniformType::Uvec2
                | UniformType::Uvec3
                | UniformType::Uvec4
        )
    }

    fn component_type(self) -> Option<UniformType> {
        match self {
            UniformType::F32
            | UniformType::Vec2
            | UniformType::Vec3
            | UniformType::Vec4
            | UniformType::Mat2
            | UniformType::Mat3
            | UniformType::Mat4
            | UniformType::Color => Some(UniformType::F32),
            UniformType::I32 | UniformType::Ivec2 | UniformType::Ivec3 | UniformType::Ivec4 => {
                Some(UniformType::I32)
            }
            UniformType::U32 | UniformType::Uvec2 | UniformType::Uvec3 | UniformType::Uvec4 => {
                Some(UniformType::U32)
            }
            UniformType::Bool => Some(UniformType::Bool),
            _ => None,
        }
    }

    fn length(self) -> usize {
        match self {
            UniformType::F32 | UniformType::I32 | UniformType::U32 | UniformType::Bool => 1,
            UniformType::Vec2 | UniformType::Ivec2 | UniformType::Uvec2 | UniformType::Mat2 => 2,
            UniformType::Vec3
            | UniformType::Ivec3
            | UniformType::Uvec3
            | UniformType::Color
            | UniformType::Mat3 => 3,
            UniformType::Vec4 | UniformType::Ivec4 | UniformType::Uvec4 | UniformType::Mat4 => 4,
            _ => 0,
        }
    }

    fn vector_type(self) -> UniformType {
        match self {
            UniformType::Color => UniformType::Vec3,
            UniformType::Mat2 => UniformType::Vec2,
            UniformType::Mat3 => UniformType::Vec3,
            UniformType::Mat4 => UniformType::Vec4,
            other => other,
        }
    }

    fn byte_size(self) -> Option<usize> {
        match self {
            UniformType::F32 | UniformType::I32 | UniformType::U32 | UniformType::Bool => Some(4),
            UniformType::Vec2 | UniformType::Ivec2 | UniformType::Uvec2 => Some(8),
            UniformType::Vec3 | UniformType::Ivec3 | UniformType::Uvec3 | UniformType::Color => {
                Some(12)
            }
            UniformType::Vec4 | UniformType::Ivec4 | UniformType::Uvec4 => Some(16),
            UniformType::Mat2 => Some(16),
            UniformType::Mat3 => Some(36),
            UniformType::Mat4 => Some(64),
            _ => None,
        }
    }

    fn byte_alignment(self) -> Option<usize> {
        match self {
            UniformType::F32 | UniformType::I32 | UniformType::U32 | UniformType::Bool => Some(4),
            UniformType::Vec2 | UniformType::Ivec2 | UniformType::Uvec2 => Some(8),
            UniformType::Vec3 | UniformType::Ivec3 | UniformType::Uvec3 | UniformType::Color => {
                Some(4)
            }
            UniformType::Vec4
            | UniformType::Ivec4
            | UniformType::Uvec4
            | UniformType::Mat2
            | UniformType::Mat4 => Some(16),
            UniformType::Mat3 => Some(4),
            _ => None,
        }
    }
}

/// Returns the WGSL binding declaration of `decl`, e.g.
/// `@binding(0) @group(0) var<uniform> camera : CameraUniform;`.
#[must_use]
pub fn uniform_wgsl_binding(decl: &UniformDecl) -> String {
    let ty = decl.ty.wgsl_type();
    format!(
        "@binding( {} ) @group( 0 ) var<uniform> {} : {};",
        decl.binding, decl.name, ty
    )
}

/// A vertex attribute.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct VertexAttribute {
    /// The WGSL identifier.
    pub name: String,
    /// The `@location(N)` index.
    pub location: u32,
    /// The attribute type.
    pub ty: UniformType,
    /// The byte offset inside the vertex buffer.
    pub offset: u32,
}

impl VertexAttribute {
    /// Creates a new vertex attribute.
    #[must_use]
    pub const fn new(name: String, location: u32, ty: UniformType, offset: u32) -> Self {
        Self {
            name,
            location,
            ty,
            offset,
        }
    }
}

/// The vertex buffer layout.
///
/// Mirrors the `VertexLayout` consumed by the renderer's pipeline cache.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct VertexLayout {
    /// The attributes, ordered by location.
    pub attributes: Vec<VertexAttribute>,
}

impl VertexLayout {
    /// Creates an empty vertex layout.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            attributes: Vec::new(),
        }
    }

    /// Returns the number of attributes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.attributes.len()
    }

    /// Returns `true` if the layout has no attributes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.attributes.is_empty()
    }

    /// Returns the attribute with the given location.
    #[must_use]
    pub fn get(&self, location: u32) -> Option<&VertexAttribute> {
        self.attributes
            .iter()
            .find(|attribute| attribute.location == location)
    }

    /// Returns the location of the named attribute.
    #[must_use]
    pub fn location_of(&self, name: &str) -> Option<u32> {
        self.attributes
            .iter()
            .find(|attribute| attribute.name == name)
            .map(|attribute| attribute.location)
    }

    /// Returns an iterator over the attributes.
    pub fn iter(&self) -> impl Iterator<Item = &VertexAttribute> {
        self.attributes.iter()
    }

    /// Returns the vertex stride in bytes.
    #[must_use]
    pub fn stride(&self) -> u32 {
        self.attributes
            .iter()
            .map(|attribute| {
                attribute.offset
                    + attribute
                        .ty
                        .byte_size()
                        .and_then(|size| u32::try_from(size).ok())
                        .unwrap_or(0)
            })
            .max()
            .unwrap_or(0)
    }

    /// Adds an attribute, computing its byte offset automatically.
    ///
    /// Returns the assigned location.
    pub fn add_attribute(&mut self, name: String, ty: UniformType) -> u32 {
        let location = u32::try_from(self.attributes.len()).unwrap_or(u32::MAX);
        let alignment = ty.byte_alignment().unwrap_or(4);
        let offset = self.stride();
        let alignment = u32::try_from(alignment).unwrap_or(4);
        let aligned = offset.div_ceil(alignment) * alignment;
        self.attributes
            .push(VertexAttribute::new(name, location, ty, aligned));
        location
    }

    /// Builder-style [`Self::add_attribute`].
    #[must_use]
    pub fn with_attribute(mut self, name: impl Into<String>, ty: UniformType) -> Self {
        self.add_attribute(name.into(), ty);
        self
    }
}

/// Errors produced by the TSL compiler.
#[derive(Debug, Error)]
pub enum TslError {
    /// The node id is not present in the arena.
    #[error("node {0:?} not found in arena")]
    NodeNotFound(NodeId),
    /// The node has no emitter (unknown / unsupported node type).
    #[error("unsupported node type: {0}")]
    UnsupportedNode(String),
    /// The node graph contains a cycle.
    #[error("recursive node graph detected at node {0:?}")]
    RecursiveGraph(NodeId),
    /// A type mismatch was detected during code generation.
    #[error("type mismatch: expected {expected}, found {found}")]
    TypeMismatch {
        /// The expected WGSL type.
        expected: String,
        /// The found WGSL type.
        found: String,
    },
    /// A declaration name is already in use and could not be renamed.
    #[error("duplicate declaration: {0}")]
    DuplicateDeclaration(String),
    /// A uniform binding is already occupied.
    #[error("duplicate uniform binding {binding} in group {group}")]
    DuplicateBinding {
        /// The binding index.
        binding: u32,
        /// The bind group.
        group: u32,
    },
    /// A varying location is already occupied.
    #[error("duplicate varying location {0}")]
    DuplicateLocation(u32),
    /// The function id is not registered in the context.
    #[error("unknown function {0:?}")]
    UnknownFunction(FunctionId),
    /// The variable id is not registered in the context.
    #[error("unknown variable {0:?}")]
    UnknownVariable(VarId),
    /// The uniform name is not registered in the context.
    #[error("unknown uniform: {0}")]
    UnknownUniform(String),
    /// The node cannot be used as a value (it is a statement).
    #[error("void expression used as a value at node {0:?}")]
    VoidExpression(NodeId),
    /// A shader has no root node.
    #[error("empty shader: no root node")]
    EmptyShader,
    /// The generated WGSL is invalid.
    #[error("invalid WGSL: {0}")]
    InvalidWgsl(String),
    /// A generic code-generation failure.
    #[error("tsl error: {0}")]
    Other(String),
}

/// The crate-wide `Result` alias.
pub type Result<T> = std::result::Result<T, TslError>;

/// A uniform allocated by the context.
#[derive(Clone, Debug)]
pub struct UniformEntry {
    /// The node that requested the uniform, if any.
    pub node: Option<NodeId>,
    /// The declaration.
    pub decl: UniformDecl,
    /// The bind group (always `0` for uniforms).
    pub group: u32,
    /// The stage that first requested the uniform.
    pub stage: ShaderStage,
    /// An optional WGSL type override (used for struct-typed uniforms).
    ///
    /// `crate::types::UniformType` is a closed enum with no `Struct` variant,
    /// so struct uniforms (CONTRACTS.md §9.4 `CameraUniform`, ...) carry their
    /// struct name here and the emitter uses it instead of `ty.wgsl_type()`.
    pub wgsl_type: Option<String>,
}

/// A varying allocated by the context.
#[derive(Clone, Debug)]
pub struct VaryingEntry {
    /// The node that requested the varying, if any.
    pub node: Option<NodeId>,
    /// The WGSL identifier.
    pub name: String,
    /// The varying type.
    pub ty: UniformType,
    /// The `@location(N)` index.
    pub location: u32,
    /// The interpolation qualifier.
    pub interpolation: Option<Interpolation>,
    /// Whether the varying needs interpolation (vs. a plain variable).
    pub needs_interpolation: bool,
    /// An optional vertex-stage producer node.
    ///
    /// When set, the vertex emitter emits this node so that a varying only
    /// referenced from the fragment stage is still written.
    pub producer: Option<NodeId>,
}

/// A variable allocated by the context.
#[derive(Clone, Debug)]
pub struct VarEntry {
    /// The variable id.
    pub id: VarId,
    /// The WGSL identifier.
    pub name: String,
    /// The variable type.
    pub ty: UniformType,
    /// An optional initializer node.
    pub init: Option<NodeId>,
    /// Whether the variable is read-only.
    pub read_only: bool,
    /// Whether the variable is declared locally in the flow.
    pub local: bool,
    /// An optional address space (`"private"`, `"workgroup"`, ...).
    pub address_space: Option<String>,
    /// An optional array length.
    pub count: Option<u32>,
}

/// A user function parameter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FunctionParam {
    /// The WGSL parameter name.
    pub name: String,
    /// The parameter type.
    pub ty: UniformType,
    /// The variable id used to reference the parameter from the body.
    pub var_id: VarId,
}

impl FunctionParam {
    /// Creates a new function parameter.
    #[must_use]
    pub const fn new(name: String, ty: UniformType, var_id: VarId) -> Self {
        Self { name, ty, var_id }
    }
}

/// The body of a user function.
#[derive(Clone, Debug)]
pub enum FunctionBody {
    /// Raw WGSL statements.
    Wgsl(String),
    /// A node graph that is emitted as the function body.
    Node(NodeId),
}

/// A user-defined function.
#[derive(Clone, Debug)]
pub struct FunctionEntry {
    /// The function id.
    pub id: FunctionId,
    /// The WGSL function name.
    pub name: String,
    /// The parameters.
    pub params: Vec<FunctionParam>,
    /// The return type.
    pub return_type: UniformType,
    /// The body.
    pub body: FunctionBody,
}

/// A struct member.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StructMember {
    /// The member name.
    pub name: String,
    /// The member type.
    pub ty: UniformType,
    /// An optional `@location(N)` for output structs.
    pub location: Option<u32>,
}

impl StructMember {
    /// Creates a new struct member.
    #[must_use]
    pub const fn new(name: String, ty: UniformType, location: Option<u32>) -> Self {
        Self { name, ty, location }
    }
}

/// A user-defined struct.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StructDecl {
    /// The struct name.
    pub name: String,
    /// The members.
    pub members: Vec<StructMember>,
    /// Whether this is an output struct (members get `@location`).
    pub is_output: bool,
}

impl StructDecl {
    /// Creates a new struct declaration.
    #[must_use]
    pub const fn new(name: String, members: Vec<StructMember>, is_output: bool) -> Self {
        Self {
            name,
            members,
            is_output,
        }
    }
}

/// A built-in declaration.
#[derive(Clone, Debug)]
pub struct BuiltinEntry {
    /// The WGSL built-in name (e.g. `"position"`).
    pub builtin: String,
    /// The Rust-side property name (e.g. `"builtinClipSpace"`).
    pub property: String,
    /// The built-in type.
    pub ty: UniformType,
    /// The stage the built-in belongs to.
    pub stage: ShaderStage,
    /// Whether the built-in is a member of `VaryingsStruct` (only `position`).
    pub in_varyings: bool,
}

/// Build options for a [`Context`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContextOptions {
    /// Whether function-scope variables may be hoisted to module scope.
    pub allow_global_variables: bool,
    /// Whether early returns are allowed.
    pub allow_early_returns: bool,
    /// Whether the vertex `position` output is marked `@invariant`.
    pub invariant: bool,
    /// Whether to emit `diagnostic( off, derivative_uniformity );`.
    pub diagnostics: bool,
    /// Whether texture V coordinates are flipped (always `false` for WGSL).
    pub flip_y: bool,
}

impl Default for ContextOptions {
    fn default() -> Self {
        Self {
            allow_global_variables: true,
            allow_early_returns: true,
            invariant: false,
            diagnostics: true,
            flip_y: false,
        }
    }
}

/// The WGSL reserved keywords (see <https://www.w3.org/TR/WGSL/#keyword-summary>).
const WGSL_RESERVED_KEYWORDS: &[&str] = &[
    "alias",
    "break",
    "case",
    "const",
    "const_assert",
    "continue",
    "continuing",
    "default",
    "diagnostic",
    "discard",
    "else",
    "enable",
    "false",
    "fn",
    "for",
    "if",
    "let",
    "loop",
    "override",
    "requires",
    "return",
    "struct",
    "switch",
    "true",
    "var",
    "while",
    "NULL",
    "Self",
    "abstract",
    "active",
    "alignas",
    "alignof",
    "as",
    "asm",
    "asm_fragment",
    "async",
    "attribute",
    "auto",
    "await",
    "become",
    "binding_array",
    "cast",
    "catch",
    "class",
    "co_await",
    "co_return",
    "co_yield",
    "coherent",
    "column_major",
    "common",
    "compile",
    "compile_fragment",
    "concept",
    "const_cast",
    "consteval",
    "constexpr",
    "constinit",
    "crate",
    "debugger",
    "decltype",
    "delete",
    "demote",
    "demote_to_helper",
    "do",
    "dynamic_cast",
    "enum",
    "explicit",
    "export",
    "extends",
    "extern",
    "external",
    "fallthrough",
    "filter",
    "final",
    "finally",
    "friend",
    "from",
    "fxgroup",
    "get",
    "goto",
    "groupshared",
    "highp",
    "impl",
    "implements",
    "import",
    "inline",
    "instanceof",
    "interface",
    "layout",
    "lowp",
    "macro",
    "macro_rules",
    "match",
    "mediump",
    "meta",
    "mod",
    "module",
    "move",
    "mut",
    "mutable",
    "namespace",
    "new",
    "nil",
    "noexcept",
    "noinline",
    "nointerpolation",
    "non_coherent",
    "noncoherent",
    "noperspective",
    "null",
    "nullptr",
    "of",
    "operator",
    "package",
    "packoffset",
    "partition",
    "pass",
    "patch",
    "pixelfragment",
    "precise",
    "precision",
    "premerge",
    "priv",
    "protected",
    "pub",
    "public",
    "readonly",
    "ref",
    "regardless",
    "register",
    "reinterpret_cast",
    "require",
    "resource",
    "restrict",
    "self",
    "set",
    "shared",
    "sizeof",
    "smooth",
    "snorm",
    "static",
    "static_assert",
    "static_cast",
    "std",
    "subroutine",
    "super",
    "target",
    "template",
    "this",
    "thread_local",
    "throw",
    "trait",
    "try",
    "type",
    "typedef",
    "typeid",
    "typename",
    "typeof",
    "union",
    "unless",
    "unorm",
    "unsafe",
    "unsized",
    "use",
    "using",
    "varying",
    "virtual",
    "volatile",
    "wgsl",
    "where",
    "with",
    "writeonly",
    "yield",
    "main",
    // Predeclared WGSL type names are reserved against module-scope
    // redeclaration in the WGSL grammar.
    "array",
    "atomic",
    "bool",
    "f16",
    "f32",
    "f64",
    "i8",
    "i16",
    "i32",
    "i64",
    "u8",
    "u16",
    "u32",
    "u64",
    "vec2",
    "vec3",
    "vec4",
    "mat2x2",
    "mat2x3",
    "mat2x4",
    "mat3x2",
    "mat3x3",
    "mat3x4",
    "mat4x2",
    "mat4x3",
    "mat4x4",
    "ptr",
    "sampler",
    "sampler_comparison",
    "texture_1d",
    "texture_2d",
    "texture_2d_array",
    "texture_3d",
    "texture_cube",
    "texture_cube_array",
    "texture_multisampled_2d",
    "texture_depth_2d",
    "texture_depth_2d_array",
    "texture_depth_cube",
    "texture_depth_cube_array",
    "texture_depth_multisampled_2d",
    "texture_external",
    "texture_storage_1d",
    "texture_storage_2d",
    "texture_storage_2d_array",
    "texture_storage_3d",
];

/// A NodeBuilder code-generation context.
///
/// The context borrows the node arena and owns every declaration the build
/// allocates. It is `Clone`; cloning produces an independent set of
/// declarations (the arena reference is shared).
#[derive(Clone)]
pub struct Context<'a> {
    /// The node arena this context reads from.
    pub arena: &'a NodeArena,
    /// The current shader stage.
    pub stage: ShaderStage,
    /// The current build stage.
    pub build_stage: Option<BuildStage>,
    /// Uniforms allocated so far, in allocation order.
    pub uniforms: Vec<UniformEntry>,
    /// Node -> index into [`Self::uniforms`].
    pub uniform_by_node: HashMap<NodeId, usize>,
    /// Varyings allocated so far, in allocation order.
    pub varyings: Vec<VaryingEntry>,
    /// Node -> index into [`Self::varyings`].
    pub varying_by_node: HashMap<NodeId, usize>,
    /// Variables allocated so far, in allocation order.
    pub vars: Vec<VarEntry>,
    /// [`VarId`] -> index into [`Self::vars`].
    pub var_by_node: HashMap<VarId, usize>,
    /// User-defined functions.
    pub functions: Vec<FunctionEntry>,
    /// [`FunctionId`] -> index into [`Self::functions`].
    pub function_by_id: HashMap<FunctionId, usize>,
    /// User-defined structs.
    pub structs: Vec<StructDecl>,
    /// Struct name -> index into [`Self::structs`].
    pub struct_by_name: HashMap<String, usize>,
    /// Vertex attributes, ordered by location.
    pub attributes: Vec<VertexAttribute>,
    /// Built-in declarations.
    pub builtins: Vec<BuiltinEntry>,
    /// Module-scope WGSL code (polyfills and helper functions).
    pub codes: Vec<String>,
    /// Code already added to [`Self::codes`], for deduplication.
    pub code_set: HashMap<String, usize>,
    /// Per-stage flow code.
    pub flow_code: HashMap<ShaderStage, String>,
    /// Enabled WGSL directives per stage.
    pub directives: HashMap<ShaderStage, Vec<String>>,
    /// Registered declaration names (for collision detection).
    pub declarations: HashMap<String, String>,
    /// The next uniform binding index.
    pub next_binding: u32,
    /// The next varying location.
    pub next_varying_location: u32,
    /// The next vertex attribute location.
    pub next_attribute_location: u32,
    /// Build options.
    pub options: ContextOptions,
}

impl<'a> Context<'a> {
    /// Creates a new context borrowing `arena` with default options.
    #[must_use]
    pub fn new(arena: &'a NodeArena) -> Self {
        Self::with_options(arena, ContextOptions::default())
    }

    /// Creates a new context borrowing `arena` with custom options.
    #[must_use]
    pub fn with_options(arena: &'a NodeArena, options: ContextOptions) -> Self {
        Self {
            arena,
            stage: ShaderStage::Vertex,
            build_stage: None,
            uniforms: Vec::new(),
            uniform_by_node: HashMap::new(),
            varyings: Vec::new(),
            varying_by_node: HashMap::new(),
            vars: Vec::new(),
            var_by_node: HashMap::new(),
            functions: Vec::new(),
            function_by_id: HashMap::new(),
            structs: Vec::new(),
            struct_by_name: HashMap::new(),
            attributes: Vec::new(),
            builtins: Vec::new(),
            codes: Vec::new(),
            code_set: HashMap::new(),
            flow_code: HashMap::new(),
            directives: HashMap::new(),
            declarations: HashMap::new(),
            next_binding: 0,
            next_varying_location: 0,
            next_attribute_location: 0,
            options,
        }
    }

    /// Returns the node with the given id.
    ///
    /// The node is cloned so the emitter can hold it across `&mut self` calls.
    /// Requires `Node: Clone`.
    pub fn node(&self, id: NodeId) -> Result<Node> {
        self.arena
            .get(id)
            .cloned()
            .ok_or(TslError::NodeNotFound(id))
    }

    /// Sets the current shader stage.
    pub fn set_stage(&mut self, stage: ShaderStage) {
        self.stage = stage;
    }

    /// Sets the current build stage.
    pub fn set_build_stage(&mut self, build_stage: BuildStage) {
        self.build_stage = Some(build_stage);
    }

    /// Returns `true` if `name` is a WGSL reserved keyword.
    #[must_use]
    pub fn is_reserved_keyword(name: &str) -> bool {
        WGSL_RESERVED_KEYWORDS.contains(&name)
    }

    /// Registers a declaration name, renaming on collision.
    ///
    /// Returns the (possibly renamed) name. Mirrors
    /// `NodeBuilder::registerDeclaration`.
    pub fn register_declaration(&mut self, name: &str) -> Result<String> {
        let mut candidate = name.to_string();
        let mut index = 1;
        while self.declarations.contains_key(&candidate) || Self::is_reserved_keyword(&candidate) {
            candidate = format!("{name}_{index}");
            index += 1;
        }
        self.declarations
            .insert(candidate.clone(), name.to_string());
        Ok(candidate)
    }

    /// Allocates (or reuses) a uniform for `node`.
    ///
    /// The binding index is assigned in allocation order starting at `0`.
    /// Calling this twice for the same node returns the same index.
    pub fn uniform_from_node(
        &mut self,
        node: NodeId,
        ty: UniformType,
        name: Option<&str>,
    ) -> Result<usize> {
        if let Some(index) = self.uniform_by_node.get(&node) {
            return Ok(*index);
        }
        let binding = self.next_binding;
        self.next_binding = self.next_binding.saturating_add(1);
        let base_name = name.map_or_else(|| format!("nodeUniform{binding}"), str::to_string);
        let name = self.register_declaration(&base_name)?;
        let index = self.uniforms.len();
        self.uniforms.push(UniformEntry {
            node: Some(node),
            decl: UniformDecl::new(name, ty, binding),
            group: 0,
            stage: self.stage,
            wgsl_type: None,
        });
        self.uniform_by_node.insert(node, index);
        Ok(index)
    }

    /// Allocates a uniform with an explicit binding index.
    pub fn add_uniform(&mut self, name: &str, ty: UniformType, binding: u32) -> Result<usize> {
        let name = self.register_declaration(name)?;
        let index = self.uniforms.len();
        self.uniforms.push(UniformEntry {
            node: None,
            decl: UniformDecl::new(name, ty, binding),
            group: 0,
            stage: self.stage,
            wgsl_type: None,
        });
        Ok(index)
    }

    /// Allocates a struct-typed uniform with an explicit binding index.
    ///
    /// The struct must be registered with [`Self::add_struct`]; the emitter
    /// resolves the name to the struct definition.
    pub fn add_struct_uniform(
        &mut self,
        name: &str,
        struct_name: &str,
        binding: u32,
    ) -> Result<usize> {
        let name = self.register_declaration(name)?;
        let index = self.uniforms.len();
        self.uniforms.push(UniformEntry {
            node: None,
            decl: UniformDecl::new(name, UniformType::F32, binding),
            group: 0,
            stage: self.stage,
            wgsl_type: Some(struct_name.to_string()),
        });
        Ok(index)
    }

    /// Allocates a struct-typed uniform bound to `node`.
    ///
    /// Unlike [`Self::add_struct_uniform`] the uniform is referenced from the
    /// node graph, so the emitter marks it (and its struct) as used.
    pub fn struct_uniform_from_node(
        &mut self,
        node: NodeId,
        struct_name: &str,
        name: &str,
        binding: u32,
    ) -> Result<usize> {
        if let Some(index) = self.uniform_by_node.get(&node) {
            return Ok(*index);
        }
        let name = self.register_declaration(name)?;
        let index = self.uniforms.len();
        self.uniforms.push(UniformEntry {
            node: Some(node),
            decl: UniformDecl::new(name, UniformType::F32, binding),
            group: 0,
            stage: self.stage,
            wgsl_type: Some(struct_name.to_string()),
        });
        self.uniform_by_node.insert(node, index);
        Ok(index)
    }

    /// Allocates (or reuses) a uniform by name.
    ///
    /// Used by the emitter for the built-in uniforms (`modelMatrix`, ...).
    #[must_use]
    pub fn auto_uniform(&mut self, name: &str, ty: UniformType) -> usize {
        if let Some(index) = self
            .uniforms
            .iter()
            .position(|uniform| uniform.decl.name == name)
        {
            return index;
        }
        let binding = self.next_binding;
        self.next_binding = self.next_binding.saturating_add(1);
        let name = self
            .register_declaration(name)
            .unwrap_or_else(|_| name.to_string());
        self.uniforms.push(UniformEntry {
            node: None,
            decl: UniformDecl::new(name, ty, binding),
            group: 0,
            stage: self.stage,
            wgsl_type: None,
        });
        self.uniforms.len() - 1
    }

    /// Returns the index of the named uniform.
    #[must_use]
    pub fn uniform_index(&self, name: &str) -> Option<usize> {
        self.uniforms
            .iter()
            .position(|uniform| uniform.decl.name == name)
    }

    /// Allocates (or reuses) a varying for `node`.
    ///
    /// Locations are assigned in allocation order starting at `0`.
    pub fn varying_from_node(
        &mut self,
        node: NodeId,
        ty: UniformType,
        name: Option<&str>,
        interpolation: Option<Interpolation>,
        producer: Option<NodeId>,
    ) -> Result<usize> {
        if let Some(index) = self.varying_by_node.get(&node) {
            return Ok(*index);
        }
        let location = self.next_varying_location;
        self.next_varying_location = self.next_varying_location.saturating_add(1);
        let base_name = name.map_or_else(|| format!("nodeVarying{location}"), str::to_string);
        let name = self.register_declaration(&base_name)?;
        let index = self.varyings.len();
        self.varyings.push(VaryingEntry {
            node: Some(node),
            name,
            ty,
            location,
            interpolation,
            needs_interpolation: true,
            producer,
        });
        self.varying_by_node.insert(node, index);
        Ok(index)
    }

    /// Allocates a varying with an explicit location.
    pub fn add_varying(
        &mut self,
        name: &str,
        ty: UniformType,
        location: u32,
        interpolation: Option<Interpolation>,
    ) -> Result<usize> {
        let name = self.register_declaration(name)?;
        let index = self.varyings.len();
        self.varyings.push(VaryingEntry {
            node: None,
            name,
            ty,
            location,
            interpolation,
            needs_interpolation: true,
            producer: None,
        });
        Ok(index)
    }

    /// Allocates (or reuses) a variable.
    pub fn var_from_node(
        &mut self,
        id: VarId,
        name: Option<&str>,
        ty: UniformType,
        init: Option<NodeId>,
        read_only: bool,
        local: bool,
        address_space: Option<&str>,
        count: Option<u32>,
    ) -> Result<usize> {
        if let Some(index) = self.vars.iter().position(|var| var.id == id) {
            return Ok(index);
        }
        let base_name = name.map_or_else(
            || {
                let prefix = if read_only { "nodeConst" } else { "nodeVar" };
                format!("{prefix}{}", self.vars.len())
            },
            str::to_string,
        );
        let name = self.register_declaration(&base_name)?;
        let index = self.vars.len();
        self.vars.push(VarEntry {
            id,
            name,
            ty,
            init,
            read_only,
            local,
            address_space: address_space.map(str::to_string),
            count,
        });
        self.var_by_node.insert(id, index);
        Ok(index)
    }

    /// Returns the index of the variable with the given id.
    #[must_use]
    pub fn var_index(&self, id: VarId) -> Option<usize> {
        self.vars.iter().position(|var| var.id == id)
    }

    /// Registers a user function.
    pub fn function_definition(
        &mut self,
        id: FunctionId,
        name: &str,
        params: Vec<FunctionParam>,
        return_type: UniformType,
        body: FunctionBody,
    ) -> Result<usize> {
        if self.function_by_id.contains_key(&id) {
            return Err(TslError::DuplicateDeclaration(format!("function {id:?}")));
        }
        let name = self.register_declaration(name)?;
        let index = self.functions.len();
        self.functions.push(FunctionEntry {
            id,
            name,
            params,
            return_type,
            body,
        });
        self.function_by_id.insert(id, index);
        Ok(index)
    }

    /// Returns the index of the function with the given id.
    #[must_use]
    pub fn function_index(&self, id: FunctionId) -> Option<usize> {
        self.function_by_id.get(&id).copied()
    }

    /// Registers a struct declaration.
    pub fn add_struct(
        &mut self,
        name: &str,
        members: Vec<StructMember>,
        is_output: bool,
    ) -> Result<usize> {
        if let Some(index) = self.struct_by_name.get(name) {
            return Ok(*index);
        }
        let index = self.structs.len();
        self.structs
            .push(StructDecl::new(name.to_string(), members, is_output));
        self.struct_by_name.insert(name.to_string(), index);
        Ok(index)
    }

    /// Returns the index of the named struct.
    #[must_use]
    pub fn struct_index(&self, name: &str) -> Option<usize> {
        self.struct_by_name.get(name).copied()
    }

    /// Registers a vertex attribute, reusing an existing one with the same name.
    ///
    /// Returns the assigned location.
    pub fn attribute(&mut self, name: &str, ty: UniformType) -> Result<u32> {
        if let Some(location) = self
            .attributes
            .iter()
            .find(|a| a.name == name)
            .map(|a| a.location)
        {
            return Ok(location);
        }
        let location = self.next_attribute_location;
        self.next_attribute_location = self.next_attribute_location.saturating_add(1);
        let name = self.register_declaration(name)?;
        let alignment = ty.byte_alignment().unwrap_or(4);
        let offset = self
            .attributes
            .iter()
            .map(|attribute| {
                attribute.offset
                    + attribute
                        .ty
                        .byte_size()
                        .and_then(|size| u32::try_from(size).ok())
                        .unwrap_or(0)
            })
            .max()
            .unwrap_or(0);
        let alignment = u32::try_from(alignment).unwrap_or(4);
        let aligned = offset.div_ceil(alignment) * alignment;
        self.attributes
            .push(VertexAttribute::new(name, location, ty, aligned));
        Ok(location)
    }

    /// Registers (or reuses) a built-in declaration.
    ///
    /// Returns the Rust-side property name.
    #[must_use]
    pub fn get_builtin(
        &mut self,
        builtin: &str,
        property: &str,
        ty: UniformType,
        stage: ShaderStage,
    ) -> String {
        if let Some(entry) = self
            .builtins
            .iter()
            .find(|entry| entry.builtin == builtin && entry.stage == stage)
        {
            return entry.property.clone();
        }
        self.builtins.push(BuiltinEntry {
            builtin: builtin.to_string(),
            property: property.to_string(),
            ty,
            stage,
            in_varyings: builtin == "position",
        });
        property.to_string()
    }

    /// Adds module-scope WGSL code, deduplicated by content.
    ///
    /// Returns `true` if the code was added.
    pub fn add_code(&mut self, code: &str) -> bool {
        if self.code_set.contains_key(code) {
            return false;
        }
        let index = self.codes.len();
        self.codes.push(code.to_string());
        self.code_set.insert(code.to_string(), index);
        true
    }

    /// Enables a WGSL directive for `stage`.
    pub fn enable_directive(&mut self, directive: &str, stage: ShaderStage) {
        let directives = self.directives.entry(stage).or_default();
        if !directives.iter().any(|existing| existing == directive) {
            directives.push(directive.to_string());
        }
    }

    /// Appends raw code to the flow of `stage`.
    pub fn add_flow_code(&mut self, stage: ShaderStage, code: &str) {
        let flow = self.flow_code.entry(stage).or_default();
        flow.push_str(code);
    }

    /// Returns the property name of a declared node.
    ///
    /// * uniforms -> the uniform identifier
    /// * varyings -> `varyings.<name>` in the vertex stage, `<name>` otherwise
    /// * variables -> the variable identifier
    pub fn get_property_name(&self, node: NodeId) -> Result<String> {
        if let Some(index) = self.uniform_by_node.get(&node) {
            return Ok(self.uniforms[*index].decl.name.clone());
        }
        if let Some(index) = self.varying_by_node.get(&node) {
            let varying = &self.varyings[*index];
            if self.stage == ShaderStage::Vertex {
                return Ok(format!("varyings.{}", varying.name));
            }
            return Ok(varying.name.clone());
        }
        if let Ok(Node::Var(id)) = self.node(node)
            && let Some(index) = self.var_by_node.get(&id)
        {
            return Ok(self.vars[*index].name.clone());
        }
        Err(TslError::UnknownUniform(format!("node {node:?}")))
    }

    /// Returns the declaration name of a node (alias of [`Self::get_property_name`]).
    pub fn get_declaration_name(&self, node: NodeId) -> Result<String> {
        self.get_property_name(node)
    }

    /// Validates the allocated declarations.
    ///
    /// Checks for duplicate uniform bindings, duplicate varying locations and
    /// duplicate vertex attribute locations.
    pub fn validate(&self) -> Result<()> {
        let mut bindings = HashMap::new();
        for uniform in &self.uniforms {
            let key = (uniform.group, uniform.decl.binding);
            if bindings.insert(key, &uniform.decl.name).is_some() {
                return Err(TslError::DuplicateBinding {
                    binding: uniform.decl.binding,
                    group: uniform.group,
                });
            }
        }
        let mut locations = HashMap::new();
        for varying in &self.varyings {
            if locations.insert(varying.location, &varying.name).is_some() {
                return Err(TslError::DuplicateLocation(varying.location));
            }
        }
        let mut attribute_locations = HashMap::new();
        for attribute in &self.attributes {
            if attribute_locations
                .insert(attribute.location, &attribute.name)
                .is_some()
            {
                return Err(TslError::DuplicateLocation(attribute.location));
            }
        }
        Ok(())
    }
}

impl fmt::Debug for Context<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Context")
            .field("stage", &self.stage)
            .field("build_stage", &self.build_stage)
            .field("uniforms", &self.uniforms)
            .field("varyings", &self.varyings)
            .field("vars", &self.vars)
            .field("functions", &self.functions)
            .field("structs", &self.structs)
            .field("attributes", &self.attributes)
            .field("builtins", &self.builtins)
            .field("next_binding", &self.next_binding)
            .field("next_varying_location", &self.next_varying_location)
            .field("next_attribute_location", &self.next_attribute_location)
            .finish()
    }
}

/// Drives the build of a [`Shader`] into a [`Context`].
///
/// The builder owns the context; [`crate::wgsl::WgslEmitter`] does the actual
/// code generation. This split mirrors the upstream `NodeBuilder` /
/// `WGSLNodeBuilder` relationship while keeping the borrow checker happy.
pub struct NodeBuilder<'a> {
    /// The build context.
    pub context: Context<'a>,
}

impl<'a> NodeBuilder<'a> {
    /// Creates a new builder borrowing `arena`.
    #[must_use]
    pub fn new(arena: &'a NodeArena) -> Self {
        Self {
            context: Context::new(arena),
        }
    }

    /// Creates a new builder borrowing `arena` with custom options.
    #[must_use]
    pub fn with_options(arena: &'a NodeArena, options: ContextOptions) -> Self {
        Self {
            context: Context::with_options(arena, options),
        }
    }

    /// Creates a builder from an existing context.
    #[must_use]
    pub const fn from_context(context: Context<'a>) -> Self {
        Self { context }
    }

    /// Builds `shader` and returns the compiled module.
    pub fn build(&mut self, shader: &Shader) -> Result<crate::wgsl::CompiledShader> {
        crate::wgsl::WgslEmitter::compile(&mut self.context, shader)
    }

    /// Builds `shader` and returns the combined WGSL module.
    pub fn build_to_wgsl(&mut self, shader: &Shader) -> Result<String> {
        Ok(self.build(shader)?.module)
    }
}

/// A TSL shader.
///
/// The frozen fields from CONTRACTS.md §9.3 plus [`Self::arena`], which is
/// required because [`NodeId`]s are arena indices.
pub struct Shader {
    /// The shader name.
    pub name: String,
    /// The vertex-stage root node.
    pub vertex: NodeId,
    /// The fragment-stage root node.
    pub fragment: NodeId,
    /// Pre-declared uniforms.
    pub uniforms: Vec<UniformDecl>,
    /// Shader defines (emitted as comments; WGSL has no preprocessor).
    pub defines: Vec<(String, String)>,
    /// The vertex buffer layout.
    pub vertex_layout: VertexLayout,
    /// The render-target format name (e.g. `"rgba8unorm"`).
    ///
    /// CONTRACTS.md §9.3 types this as `Option<wgpu::TextureFormat>`, but
    /// `three-tsl` must not depend on `wgpu`.
    pub render_target_format: Option<String>,
    /// The node arena the root ids index into.
    pub arena: NodeArena,
}

impl Shader {
    /// Creates a new shader.
    #[must_use]
    pub fn new(name: String, vertex: NodeId, fragment: NodeId, arena: NodeArena) -> Self {
        Self {
            name,
            vertex,
            fragment,
            uniforms: Vec::new(),
            defines: Vec::new(),
            vertex_layout: VertexLayout::new(),
            render_target_format: None,
            arena,
        }
    }

    /// Adds a pre-declared uniform.
    #[must_use]
    pub fn with_uniform(mut self, decl: UniformDecl) -> Self {
        self.uniforms.push(decl);
        self
    }

    /// Adds a define.
    #[must_use]
    pub fn with_define(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.defines.push((name.into(), value.into()));
        self
    }

    /// Sets the vertex layout.
    #[must_use]
    pub fn with_vertex_layout(mut self, layout: VertexLayout) -> Self {
        self.vertex_layout = layout;
        self
    }

    /// Sets the render-target format name.
    #[must_use]
    pub fn with_render_target_format(mut self, format: impl Into<String>) -> Self {
        self.render_target_format = Some(format.into());
        self
    }

    /// Compiles the shader to a combined WGSL module (both entry points).
    pub fn compile_to_wgsl(&self) -> Result<String> {
        let mut context = Context::new(&self.arena);
        crate::wgsl::WgslEmitter::compile_to_wgsl(&mut context, self)
    }

    /// Compiles the shader to a combined WGSL module using `ctx`'s arena.
    ///
    /// The node ids of this shader are interpreted against `ctx`'s arena, which
    /// may differ from [`Self::arena`].
    pub fn compile_to_wgsl_with(&self, ctx: &Context<'_>) -> Result<String> {
        let mut context = ctx.clone();
        crate::wgsl::WgslEmitter::compile_to_wgsl(&mut context, self)
    }

    /// Compiles only the vertex stage to a standalone WGSL module.
    pub fn compile_vertex_to_wgsl(&self) -> Result<String> {
        let mut context = Context::new(&self.arena);
        crate::wgsl::WgslEmitter::compile_stage_to_wgsl(&mut context, self, ShaderStage::Vertex)
    }

    /// Compiles only the fragment stage to a standalone WGSL module.
    pub fn compile_fragment_to_wgsl(&self) -> Result<String> {
        let mut context = Context::new(&self.arena);
        crate::wgsl::WgslEmitter::compile_stage_to_wgsl(&mut context, self, ShaderStage::Fragment)
    }

    /// Compiles the shader to a [`crate::wgsl::CompiledShader`].
    pub fn compile(&self) -> Result<crate::wgsl::CompiledShader> {
        let mut context = Context::new(&self.arena);
        crate::wgsl::WgslEmitter::compile(&mut context, self)
    }
}

impl Default for Shader {
    fn default() -> Self {
        Self::new(String::new(), NodeId(0), NodeId(0), NodeArena::new())
    }
}

impl fmt::Debug for Shader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Shader")
            .field("name", &self.name)
            .field("vertex", &self.vertex)
            .field("fragment", &self.fragment)
            .field("uniforms", &self.uniforms)
            .field("defines", &self.defines)
            .field("vertex_layout", &self.vertex_layout)
            .field("render_target_format", &self.render_target_format)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node::Node;

    fn arena_with(nodes: Vec<Node>) -> NodeArena {
        let mut arena = NodeArena::new();
        for node in nodes {
            arena.insert(node);
        }
        arena
    }

    #[test]
    fn test_shader_stage_name_roundtrip() {
        for stage in [
            ShaderStage::Vertex,
            ShaderStage::Fragment,
            ShaderStage::Compute,
            ShaderStage::Any,
        ] {
            assert_eq!(ShaderStage::from_name(stage.name()), Some(stage));
        }
        assert_eq!(ShaderStage::from_name("nope"), None);
        assert!(ShaderStage::Vertex.is_entry_point());
        assert!(!ShaderStage::Any.is_entry_point());
    }

    #[test]
    fn test_build_stage_order() {
        assert_eq!(
            BuildStage::ALL,
            [BuildStage::Setup, BuildStage::Analyze, BuildStage::Generate]
        );
        for stage in BuildStage::ALL {
            assert_eq!(BuildStage::from_name(stage.name()), Some(stage));
        }
    }

    #[test]
    fn test_interpolation_wgsl_args() {
        assert_eq!(Interpolation::flat().wgsl_args(), "flat");
        assert_eq!(Interpolation::perspective().wgsl_args(), "perspective");
        assert_eq!(
            Interpolation {
                kind: InterpolationKind::Flat,
                sampling: Some(InterpolationSampling::Centroid)
            }
            .wgsl_args(),
            "flat, centroid"
        );
    }

    #[test]
    fn test_uniform_type_ext() {
        assert!(UniformType::F32.is_scalar());
        assert!(UniformType::Vec3.is_vector());
        assert!(UniformType::Mat4.is_matrix());
        assert!(UniformType::Texture2D.is_texture());
        assert!(UniformType::Sampler.is_sampler());
        assert!(UniformType::Ivec3.is_integer());
        assert!(!UniformType::F32.is_integer());
        assert_eq!(UniformType::Vec3.component_type(), Some(UniformType::F32));
        assert_eq!(UniformType::Mat4.component_type(), Some(UniformType::F32));
        assert_eq!(UniformType::Texture2D.component_type(), None);
        assert_eq!(UniformType::Vec3.length(), 3);
        assert_eq!(UniformType::Mat4.length(), 4);
        assert_eq!(UniformType::Color.vector_type(), UniformType::Vec3);
        assert_eq!(UniformType::Mat4.vector_type(), UniformType::Vec4);
        assert_eq!(UniformType::F32.byte_size(), Some(4));
        assert_eq!(UniformType::Vec4.byte_size(), Some(16));
        assert_eq!(UniformType::Mat4.byte_size(), Some(64));
        assert_eq!(UniformType::Texture2D.byte_size(), None);
        assert_eq!(UniformType::Vec3.wgsl_type(), "vec3<f32>");
        assert_eq!(UniformType::Mat4.wgsl_type(), "mat4x4<f32>");
        assert_eq!(UniformType::Color.wgsl_type(), "vec3<f32>");
    }

    #[test]
    fn test_uniform_decl_wgsl_binding() {
        let decl = UniformDecl::new("camera", UniformType::F32, 0);
        assert_eq!(
            uniform_wgsl_binding(&decl),
            "@binding( 0 ) @group( 0 ) var<uniform> camera : f32;"
        );
    }

    #[test]
    fn test_vertex_layout_offsets() {
        let mut layout = VertexLayout::new();
        assert!(layout.is_empty());
        let a = layout.add_attribute("position".to_string(), UniformType::Vec3);
        let b = layout.add_attribute("normal".to_string(), UniformType::Vec3);
        let c = layout.add_attribute("uv".to_string(), UniformType::Vec2);
        assert_eq!((a, b, c), (0, 1, 2));
        assert_eq!(layout.get(0).unwrap().name, "position");
        assert_eq!(layout.location_of("normal"), Some(1));
        assert_eq!(layout.location_of("missing"), None);
        assert_eq!(layout.stride(), 32);
        assert_eq!(layout.get(0).unwrap().offset, 0);
        assert_eq!(layout.get(1).unwrap().offset, 12);
        assert_eq!(layout.get(2).unwrap().offset, 24);
    }

    #[test]
    fn test_vertex_layout_alignment() {
        let mut layout = VertexLayout::new();
        layout.add_attribute("uv".to_string(), UniformType::Vec2);
        layout.add_attribute("position".to_string(), UniformType::Vec4);
        assert_eq!(layout.get(1).unwrap().offset, 16);
    }

    #[test]
    fn test_tsl_error_display() {
        assert!(
            TslError::NodeNotFound(NodeId(3))
                .to_string()
                .contains("not found")
        );
        assert!(
            TslError::UnsupportedNode("Pbr".to_string())
                .to_string()
                .contains("Pbr")
        );
        assert!(
            TslError::DuplicateBinding {
                binding: 1,
                group: 0
            }
            .to_string()
            .contains("binding 1")
        );
        assert!(
            TslError::TypeMismatch {
                expected: "f32".into(),
                found: "i32".into()
            }
            .to_string()
            .contains("f32")
        );
    }

    #[test]
    fn context_uniform_allocation() {
        let arena = arena_with(vec![Node::Float(1.0), Node::Float(2.0)]);
        let mut ctx = Context::new(&arena);
        let a = ctx
            .uniform_from_node(NodeId(0), UniformType::F32, Some("a"))
            .unwrap();
        let b = ctx
            .uniform_from_node(NodeId(1), UniformType::Vec3, Some("b"))
            .unwrap();
        assert_eq!(ctx.uniforms[a].decl.binding, 0);
        assert_eq!(ctx.uniforms[b].decl.binding, 1);
        assert_eq!(ctx.uniforms[a].decl.name, "a");
        assert_eq!(ctx.uniforms[a].group, 0);
        // Deduplication by node.
        let a2 = ctx
            .uniform_from_node(NodeId(0), UniformType::F32, Some("a"))
            .unwrap();
        assert_eq!(a, a2);
        assert_eq!(ctx.uniforms.len(), 2);
        // Explicit binding.
        let c = ctx.add_uniform("c", UniformType::Mat4, 7).unwrap();
        assert_eq!(ctx.uniforms[c].decl.binding, 7);
        assert_eq!(ctx.uniform_index("c"), Some(c));
        // Auto uniform.
        let d = ctx.auto_uniform("modelMatrix", UniformType::Mat4);
        let d2 = ctx.auto_uniform("modelMatrix", UniformType::Mat4);
        assert_eq!(d, d2);
        assert_eq!(ctx.uniforms[d].decl.ty, UniformType::Mat4);
        assert_eq!(ctx.uniforms.len(), 4);
    }

    #[test]
    fn context_struct_uniform() {
        let arena = arena_with(vec![Node::Float(1.0)]);
        let mut ctx = Context::new(&arena);
        ctx.add_struct("CameraUniform", vec![], false).unwrap();
        let index = ctx
            .add_struct_uniform("camera", "CameraUniform", 0)
            .unwrap();
        assert_eq!(
            ctx.uniforms[index].wgsl_type.as_deref(),
            Some("CameraUniform")
        );
        assert_eq!(ctx.uniforms[index].decl.binding, 0);
    }

    #[test]
    fn context_uniform_allocation_default_name() {
        let arena = arena_with(vec![Node::Float(1.0)]);
        let mut ctx = Context::new(&arena);
        let a = ctx
            .uniform_from_node(NodeId(0), UniformType::F32, None)
            .unwrap();
        assert_eq!(ctx.uniforms[a].decl.name, "nodeUniform0");
    }

    #[test]
    fn context_varying_allocation() {
        let arena = arena_with(vec![Node::Vec3([1.0, 2.0, 3.0])]);
        let mut ctx = Context::new(&arena);
        let v = ctx
            .varying_from_node(
                NodeId(0),
                UniformType::Vec3,
                Some("v_color"),
                Some(Interpolation::flat()),
                None,
            )
            .unwrap();
        assert_eq!(ctx.varyings[v].location, 0);
        assert_eq!(ctx.varyings[v].name, "v_color");
        assert!(ctx.varyings[v].needs_interpolation);
        let v2 = ctx
            .varying_from_node(NodeId(0), UniformType::Vec3, Some("v_color"), None, None)
            .unwrap();
        assert_eq!(v, v2);
        assert_eq!(ctx.varyings.len(), 1);
        let explicit = ctx
            .add_varying("v_explicit", UniformType::F32, 9, None)
            .unwrap();
        assert_eq!(ctx.varyings[explicit].location, 9);
    }

    #[test]
    fn context_function_definition() {
        let arena = arena_with(vec![Node::Float(1.0)]);
        let mut ctx = Context::new(&arena);
        let id = FunctionId(0);
        let var_id = VarId(0);
        let params = vec![FunctionParam::new(
            "x".to_string(),
            UniformType::F32,
            var_id,
        )];
        let index = ctx
            .function_definition(
                id,
                "my_fn",
                params.clone(),
                UniformType::F32,
                FunctionBody::Wgsl("return x;".to_string()),
            )
            .unwrap();
        assert_eq!(ctx.functions[index].name, "my_fn");
        assert_eq!(ctx.functions[index].params, params);
        assert_eq!(ctx.function_index(id), Some(index));
        assert_eq!(ctx.function_index(FunctionId(99)), None);
        // Duplicate id is an error.
        assert!(
            ctx.function_definition(
                id,
                "other",
                vec![],
                UniformType::F32,
                FunctionBody::Wgsl(String::new())
            )
            .is_err()
        );
        // Duplicate name is renamed.
        let index2 = ctx
            .function_definition(
                FunctionId(1),
                "my_fn",
                vec![],
                UniformType::F32,
                FunctionBody::Wgsl(String::new()),
            )
            .unwrap();
        assert_eq!(ctx.functions[index2].name, "my_fn_1");
    }

    #[test]
    fn context_var_allocation() {
        let arena = arena_with(vec![Node::Float(1.0)]);
        let mut ctx = Context::new(&arena);
        let id = VarId(0);
        let index = ctx
            .var_from_node(
                id,
                Some("v"),
                UniformType::F32,
                Some(NodeId(0)),
                false,
                false,
                None,
                None,
            )
            .unwrap();
        assert_eq!(ctx.vars[index].name, "v");
        assert_eq!(ctx.vars[index].init, Some(NodeId(0)));
        assert_eq!(ctx.var_index(id), Some(index));
        let again = ctx
            .var_from_node(
                id,
                Some("v"),
                UniformType::F32,
                None,
                false,
                false,
                None,
                None,
            )
            .unwrap();
        assert_eq!(index, again);
        let read_only = ctx
            .var_from_node(
                VarId(1),
                None,
                UniformType::F32,
                None,
                true,
                false,
                None,
                None,
            )
            .unwrap();
        assert_eq!(ctx.vars[read_only].name, "nodeConst1");
        assert!(ctx.vars[read_only].read_only);
    }

    #[test]
    fn context_register_declaration_renames_collisions() {
        let arena = arena_with(vec![Node::Float(1.0)]);
        let mut ctx = Context::new(&arena);
        assert_eq!(ctx.register_declaration("foo").unwrap(), "foo");
        assert_eq!(ctx.register_declaration("foo").unwrap(), "foo_1");
        assert_eq!(ctx.register_declaration("foo").unwrap(), "foo_2");
        assert_eq!(ctx.register_declaration("struct").unwrap(), "struct_1");
        assert_eq!(ctx.register_declaration("main").unwrap(), "main_1");
    }

    #[test]
    fn context_property_names() {
        let arena = arena_with(vec![Node::Float(1.0), Node::Vec3([0.0; 3])]);
        let mut ctx = Context::new(&arena);
        let u = ctx
            .uniform_from_node(NodeId(0), UniformType::F32, Some("u"))
            .unwrap();
        let v = ctx
            .varying_from_node(NodeId(1), UniformType::Vec3, Some("v"), None, None)
            .unwrap();
        ctx.set_stage(ShaderStage::Vertex);
        assert_eq!(ctx.get_property_name(NodeId(0)).unwrap(), "u");
        assert_eq!(ctx.get_property_name(NodeId(1)).unwrap(), "varyings.v");
        ctx.set_stage(ShaderStage::Fragment);
        assert_eq!(ctx.get_property_name(NodeId(1)).unwrap(), "v");
        assert!(ctx.get_property_name(NodeId(99)).is_err());
        assert_eq!(
            ctx.get_declaration_name(NodeId(0)).unwrap(),
            ctx.uniforms[u].decl.name
        );
        assert_eq!(
            ctx.get_declaration_name(NodeId(1)).unwrap(),
            ctx.varyings[v].name
        );
    }

    #[test]
    fn context_attributes() {
        let arena = arena_with(vec![Node::Vec3([0.0; 3])]);
        let mut ctx = Context::new(&arena);
        let p = ctx.attribute("position", UniformType::Vec3).unwrap();
        let n = ctx.attribute("normal", UniformType::Vec3).unwrap();
        let p2 = ctx.attribute("position", UniformType::Vec3).unwrap();
        assert_eq!((p, n, p2), (0, 1, 0));
        assert_eq!(ctx.attributes.len(), 2);
        assert_eq!(ctx.attributes[0].offset, 0);
        assert_eq!(ctx.attributes[1].offset, 12);
    }

    #[test]
    fn context_structs() {
        let arena = arena_with(vec![Node::Float(1.0)]);
        let mut ctx = Context::new(&arena);
        let members = vec![StructMember::new(
            "view_proj".to_string(),
            UniformType::Mat4,
            None,
        )];
        let index = ctx
            .add_struct("CameraUniform", members.clone(), false)
            .unwrap();
        assert_eq!(ctx.structs[index].name, "CameraUniform");
        assert_eq!(ctx.structs[index].members, members);
        assert_eq!(ctx.struct_index("CameraUniform"), Some(index));
        let again = ctx.add_struct("CameraUniform", vec![], false).unwrap();
        assert_eq!(index, again);
    }

    #[test]
    fn context_builtins() {
        let arena = arena_with(vec![Node::Float(1.0)]);
        let mut ctx = Context::new(&arena);
        let p = ctx.get_builtin(
            "position",
            "builtinClipSpace",
            UniformType::Vec4,
            ShaderStage::Vertex,
        );
        let p2 = ctx.get_builtin(
            "position",
            "builtinClipSpace",
            UniformType::Vec4,
            ShaderStage::Vertex,
        );
        assert_eq!(p, "builtinClipSpace");
        assert_eq!(p, p2);
        assert_eq!(ctx.builtins.len(), 1);
        assert!(ctx.builtins[0].in_varyings);
        let f = ctx.get_builtin(
            "front_facing",
            "isFront",
            UniformType::Bool,
            ShaderStage::Fragment,
        );
        assert_eq!(f, "isFront");
        assert!(!ctx.builtins[1].in_varyings);
    }

    #[test]
    fn context_codes_are_deduplicated() {
        let arena = arena_with(vec![Node::Float(1.0)]);
        let mut ctx = Context::new(&arena);
        assert!(ctx.add_code("fn tsl_x() -> f32 { return 1.0; }"));
        assert!(!ctx.add_code("fn tsl_x() -> f32 { return 1.0; }"));
        assert_eq!(ctx.codes.len(), 1);
    }

    #[test]
    fn context_directives() {
        let arena = arena_with(vec![Node::Float(1.0)]);
        let mut ctx = Context::new(&arena);
        ctx.enable_directive("f16", ShaderStage::Fragment);
        ctx.enable_directive("f16", ShaderStage::Fragment);
        ctx.enable_directive("subgroups", ShaderStage::Compute);
        assert_eq!(
            ctx.directives[&ShaderStage::Fragment],
            vec!["f16".to_string()]
        );
        assert_eq!(
            ctx.directives[&ShaderStage::Compute],
            vec!["subgroups".to_string()]
        );
    }

    #[test]
    fn context_flow_code() {
        let arena = arena_with(vec![Node::Float(1.0)]);
        let mut ctx = Context::new(&arena);
        ctx.add_flow_code(ShaderStage::Vertex, "let a = 1.0;\n");
        ctx.add_flow_code(ShaderStage::Vertex, "let b = 2.0;\n");
        assert_eq!(
            ctx.flow_code[&ShaderStage::Vertex],
            "let a = 1.0;\nlet b = 2.0;\n"
        );
    }

    #[test]
    fn context_validate_detects_duplicates() {
        let arena = arena_with(vec![Node::Float(1.0)]);
        let mut ctx = Context::new(&arena);
        ctx.add_uniform("a", UniformType::F32, 0).unwrap();
        ctx.add_uniform("b", UniformType::F32, 0).unwrap();
        assert!(matches!(
            ctx.validate(),
            Err(TslError::DuplicateBinding { .. })
        ));

        let mut ctx = Context::new(&arena);
        ctx.add_varying("a", UniformType::F32, 0, None).unwrap();
        ctx.add_varying("b", UniformType::F32, 0, None).unwrap();
        assert!(matches!(
            ctx.validate(),
            Err(TslError::DuplicateLocation(0))
        ));

        let mut ctx = Context::new(&arena);
        ctx.attributes.push(VertexAttribute::new(
            "a".to_string(),
            0,
            UniformType::F32,
            0,
        ));
        ctx.attributes.push(VertexAttribute::new(
            "b".to_string(),
            0,
            UniformType::F32,
            4,
        ));
        assert!(matches!(
            ctx.validate(),
            Err(TslError::DuplicateLocation(0))
        ));

        let mut ctx = Context::new(&arena);
        ctx.add_uniform("a", UniformType::F32, 0).unwrap();
        ctx.add_varying("v", UniformType::F32, 0, None).unwrap();
        ctx.attributes.push(VertexAttribute::new(
            "p".to_string(),
            0,
            UniformType::F32,
            0,
        ));
        assert!(ctx.validate().is_ok());
    }

    #[test]
    fn context_node_lookup() {
        let arena = arena_with(vec![Node::Float(1.0)]);
        let ctx = Context::new(&arena);
        assert!(matches!(ctx.node(NodeId(0)), Ok(Node::Float(1.0))));
        assert!(matches!(
            ctx.node(NodeId(1)),
            Err(TslError::NodeNotFound(_))
        ));
    }

    #[test]
    fn context_node_is_cloned() {
        let arena = arena_with(vec![Node::Call {
            function: FunctionId(0),
            args: vec![NodeId(0)],
        }]);
        let ctx = Context::new(&arena);
        let node = ctx.node(NodeId(0)).unwrap();
        assert!(matches!(node, Node::Call { args, .. } if args.len() == 1));
    }

    #[test]
    fn context_clone_is_independent() {
        let arena = arena_with(vec![Node::Float(1.0)]);
        let mut ctx = Context::new(&arena);
        ctx.uniform_from_node(NodeId(0), UniformType::F32, Some("a"))
            .unwrap();
        let mut clone = ctx.clone();
        clone
            .uniform_from_node(NodeId(0), UniformType::F32, Some("a"))
            .unwrap();
        clone.add_uniform("b", UniformType::F32, 1).unwrap();
        assert_eq!(ctx.uniforms.len(), 1);
        assert_eq!(clone.uniforms.len(), 2);
    }

    #[test]
    fn context_options_default() {
        let options = ContextOptions::default();
        assert!(options.allow_global_variables);
        assert!(options.allow_early_returns);
        assert!(options.diagnostics);
        assert!(!options.invariant);
        assert!(!options.flip_y);
    }

    #[test]
    fn node_builder_constructors() {
        let arena = arena_with(vec![Node::Float(1.0)]);
        let builder = NodeBuilder::new(&arena);
        assert_eq!(builder.context.stage, ShaderStage::Vertex);
        let builder = NodeBuilder::with_options(
            &arena,
            ContextOptions {
                diagnostics: false,
                ..ContextOptions::default()
            },
        );
        assert!(!builder.context.options.diagnostics);
        let builder = NodeBuilder::from_context(Context::new(&arena));
        assert_eq!(builder.context.uniforms.len(), 0);
    }

    #[test]
    fn shader_constructors_and_debug() {
        let arena = arena_with(vec![Node::Float(1.0), Node::Float(2.0)]);
        let shader = Shader::new("test".to_string(), NodeId(0), NodeId(1), arena)
            .with_uniform(UniformDecl::new("u", UniformType::F32, 0))
            .with_define("FOO", "1")
            .with_vertex_layout(VertexLayout::new().with_attribute("position", UniformType::Vec3))
            .with_render_target_format("rgba8unorm");
        assert_eq!(shader.name, "test");
        assert_eq!(shader.uniforms.len(), 1);
        assert_eq!(shader.defines, vec![("FOO".to_string(), "1".to_string())]);
        assert_eq!(shader.render_target_format.as_deref(), Some("rgba8unorm"));
        assert_eq!(shader.vertex_layout.len(), 1);
        assert!(format!("{shader:?}").contains("test"));
        assert_eq!(Shader::default().name, "");
    }

    #[test]
    fn test_byemuck_color_is_pod() {
        let color = three_math::Color::new_rgb(1.0, 0.5, 0.25);
        assert_eq!(bytemuck::bytes_of(&color).len(), 12);
        assert_eq!(bytemuck::bytes_of(&[1.0f32; 16]).len(), 64);
    }

    #[test]
    fn test_glam_interop() {
        let m = glam::Mat4::from_scale(glam::Vec3::splat(2.0));
        let elements: [f32; 16] = m.to_cols_array();
        assert_eq!(elements[0], 2.0);
        assert_eq!(elements[15], 1.0);
    }

    #[test]
    fn test_num_traits_zero() {
        use num_traits::Zero;
        assert!(0.0f32.is_zero());
        assert!(!1.0f32.is_zero());
    }
}
