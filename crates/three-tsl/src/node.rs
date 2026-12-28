//! The TSL AST: [`Node`], [`NodeId`], [`NodeArena`], and graph algorithms.
//!
//! 1:1 port of the node graph from Three.js r188
//! ([`src/nodes/core/Node.js`](https://github.com/mrdoob/three.js/blob/dev/src/nodes/core/Node.js)
//! and [`src/nodes/core/NodeBuilder.js`](https://github.com/mrdoob/three.js/blob/dev/src/nodes/core/NodeBuilder.js)).
//!
//! ## Design
//!
//! * [`NodeId`] is a dense `u32` index into a [`NodeArena`]. It is `Copy`,
//!   `Eq`, `Hash`, and `Ord`, so it can be used as a `HashMap` key.
//! * [`Node`] is the typed AST. It is `Clone` (not `Copy`, because
//!   [`Node::Call`] owns a `Vec` of arguments). Handles are passed by value;
//!   nodes are accessed by reference through the arena.
//! * [`NodeArena`] owns the nodes in a `Vec`. The graph is a **DAG**, never a
//!   tree: nodes can be shared (common subexpressions). Cycle detection is
//!   provided by [`NodeArena::has_cycle`] / [`NodeArena::topo_sort`].
//! * Type inference is provided by [`Node::node_type`] (static, best-effort)
//!   and [`NodeArena::node_type`] (recursive, with cycle detection).
//!
//! ## Contract notes
//!
//! * The contract's `Node::Color(Color)` literal and `Node::Color { node }`
//!   accessor collide (Rust forbids two variants with the same name). The
//!   literal keeps the contract name [`Node::Color`] (a tuple variant, as
//!   matched by the WGSL emitter) and the accessor is named
//!   [`Node::ColorConvert`].
//! * [`NodeExpr`] is a type alias for [`Node`], matching the contract name.
//! * The `Lighting` / `Pbr` / `Fog` / `ToneMapping` / `Skinning` / `Morph`
//!   variants use named fields; the upstream classes have many more fields
//!   which are resolved by the builder context at code-generation time.

// `NodeId` is a `u32` dense index. Arena lengths are bounded by `u32::MAX`
// (4 billion nodes ≈ 200 GB of `Node` storage), so `usize -> u32` casts
// cannot truncate in practice.
#![allow(clippy::cast_possible_truncation)]

use std::fmt;

use hashbrown::{HashMap, HashSet};
use smallvec::SmallVec;
use three_math::Color;

pub use crate::types::{FunctionId, VarId};
use crate::types::{NodeType, SwizzleMask};

/// A handle to a node in a [`NodeArena`].
///
/// This is a dense `u32` index into the arena's node vector. It is `Copy`,
/// `Eq`, `Hash`, and `Ord`, so it can be used as a `HashMap` key or in
/// sorted collections.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord, Default)]
#[repr(transparent)]
pub struct NodeId(pub u32);

impl NodeId {
    /// Creates a new `NodeId` from a dense index.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Returns the dense index.
    #[must_use]
    pub const fn index(self) -> u32 {
        self.0
    }

    /// Returns the dense index as `usize`.
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "NodeId({})", self.0)
    }
}

/// An error from node arena operations.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum NodeError {
    /// A child reference points past the end of the arena.
    #[error("node index {0} is out of bounds (arena len {1})")]
    OutOfBounds(u32, usize),
    /// A cycle was detected in the node graph (the graph must be a DAG).
    #[error("cycle detected in node graph at node {0}")]
    CycleDetected(u32),
}

/// A typed node in the shading-language graph.
///
/// Handles are indices into a [`NodeArena`]; the graph is a DAG, never a
/// tree, so nodes can be shared. This enum is the AST that the WGSL emitter
/// walks to produce shader source.
///
/// The enum is `Clone` but not `Copy` because [`Node::Call`] owns a
/// `Vec<NodeId>`. Most variants are small (a few `NodeId`s), so cloning is
/// cheap; the arena returns references to avoid cloning in hot paths.
#[derive(Clone, Debug, PartialEq)]
pub enum Node {
    // --- literals ---
    /// A 32-bit float literal.
    Float(f32),
    /// A 32-bit signed integer literal.
    Int(i32),
    /// A 32-bit unsigned integer literal.
    UInt(u32),
    /// A boolean literal.
    Bool(bool),
    /// A 2-component float vector literal.
    Vec2([f32; 2]),
    /// A 3-component float vector literal.
    Vec3([f32; 3]),
    /// A 4-component float vector literal.
    Vec4([f32; 4]),
    /// A color literal (Three.js `Color`, stored as linear RGB).
    ///
    /// This is the tuple variant `Color(Color)` from CONTRACTS.md §9.1. The
    /// `color()` accessor is the separate [`Node::ColorConvert`] struct
    /// variant (Rust forbids two variants with the same name).
    Color(Color),
    /// A 3x3 float matrix literal (column-major, 9 elements).
    Mat3([f32; 9]),
    /// A 4x4 float matrix literal (column-major, 16 elements).
    Mat4([f32; 16]),

    // --- accessors (built-ins) ---
    /// The `uv` vertex attribute at the given channel (vec2).
    Uv {
        /// The UV channel index (0 = `uv`, 1 = `uv1`, ...).
        channel: u32,
    },
    /// The `uv1` vertex attribute (vec2).
    Uv2,
    /// The `uv2` vertex attribute (vec2).
    Uv3,
    /// The `position` vertex attribute (vec3).
    Position,
    /// The vertex position in world space (vec3).
    PositionWorld,
    /// The transformed vertex position in local space (vec3).
    PositionLocal,
    /// The `normal` vertex attribute (vec3).
    Normal,
    /// The vertex normal in world space (vec3).
    NormalWorld,
    /// The vertex normal in local space (vec3).
    NormalLocal,
    /// The shading normal in view space (vec3).
    NormalView,
    /// The normalized direction from the fragment toward the camera (vec3).
    ViewDirection,
    /// The vertex position in view space (vec3).
    ViewPosition,
    /// The camera position in world space (vec3).
    CameraPosition,
    /// The `color()` accessor: converts a value to a color (vec3).
    ///
    /// Upstream: `color` in `src/nodes/tsl/TSLCore.js` —
    /// `new ConvertType('color')`. With `node: None`, returns the default
    /// color; with `node: Some(n)`, converts the value of `n` to a color.
    ///
    /// Named `ColorConvert` because the contract's `Color(Color)` literal
    /// keeps the `Color` name (see [`Node::Color`]).
    ColorConvert {
        /// The optional input node to convert.
        node: Option<NodeId>,
    },
    /// The fragment alpha (float).
    Alpha,
    /// The `color` vertex attribute (vec4).
    VertexColor,
    /// The model-view matrix (mat4).
    ModelViewMatrix,
    /// The camera projection matrix (mat4).
    ProjectionMatrix,
    /// The normal matrix (mat3).
    NormalMatrix,
    /// The object's world matrix (mat4).
    ModelMatrix,
    /// The camera view matrix (mat4).
    ViewMatrix,
    /// The elapsed time in seconds (float).
    Time,
    /// The delta time in seconds (float).
    Timer,
    /// The current frame ID (uint).
    FrameId,
    /// The instance index (uint).
    InstanceIndex,
    /// The draw call index (uint).
    DrawId,
    /// Whether the current fragment is front-facing (bool).
    FrontFacing,

    // --- swizzle / constructors ---
    /// A swizzle of an input vector.
    Swizzle {
        /// The input vector node.
        input: NodeId,
        /// The swizzle mask.
        mask: SwizzleMask,
    },
    /// Constructs a vec2 from two scalar nodes.
    ConstructVec2 {
        /// The x component.
        x: NodeId,
        /// The y component.
        y: NodeId,
    },
    /// Constructs a vec3 from three scalar nodes.
    ConstructVec3 {
        /// The x component.
        x: NodeId,
        /// The y component.
        y: NodeId,
        /// The z component.
        z: NodeId,
    },
    /// Constructs a vec4 from four scalar nodes.
    ConstructVec4 {
        /// The x component.
        x: NodeId,
        /// The y component.
        y: NodeId,
        /// The z component.
        z: NodeId,
        /// The w component.
        w: NodeId,
    },
    /// Constructs a mat3 from three column vectors.
    ConstructMat3 {
        /// The three column vectors.
        columns: [NodeId; 3],
    },
    /// Constructs a mat4 from four column vectors.
    ConstructMat4 {
        /// The four column vectors.
        columns: [NodeId; 4],
    },

    // --- arithmetic ---
    /// Addition (`a + b`).
    Add(NodeId, NodeId),
    /// Subtraction (`a - b`).
    Sub(NodeId, NodeId),
    /// Multiplication (`a * b`).
    Mul(NodeId, NodeId),
    /// Division (`a / b`).
    Div(NodeId, NodeId),
    /// Modulo (`a % b`).
    Mod(NodeId, NodeId),
    /// Power (`a ^ b`).
    Pow(NodeId, NodeId),
    /// Minimum (`min(a, b)`).
    Min(NodeId, NodeId),
    /// Maximum (`max(a, b)`).
    Max(NodeId, NodeId),
    /// Step function (`step(edge, x)`).
    Step(NodeId, NodeId),
    /// Smooth step function (`smoothstep(edge0, edge1, x)`).
    SmoothStep {
        /// The lower edge.
        edge0: NodeId,
        /// The upper edge.
        edge1: NodeId,
        /// The input value.
        x: NodeId,
    },
    /// Absolute value.
    Abs(NodeId),
    /// Sign function.
    Sign(NodeId),
    /// Floor.
    Floor(NodeId),
    /// Ceiling.
    Ceil(NodeId),
    /// Fractional part.
    Fract(NodeId),
    /// Round to nearest integer.
    Round(NodeId),
    /// Sine.
    Sin(NodeId),
    /// Cosine.
    Cos(NodeId),
    /// Tangent.
    Tan(NodeId),
    /// Arc sine.
    Asin(NodeId),
    /// Arc cosine.
    Acos(NodeId),
    /// Arc tangent.
    Atan(NodeId),
    /// Two-argument arc tangent.
    Atan2(NodeId, NodeId),
    /// Hyperbolic sine.
    Sinh(NodeId),
    /// Hyperbolic cosine.
    Cosh(NodeId),
    /// Hyperbolic tangent.
    Tanh(NodeId),
    /// Exponential (`e^x`).
    Exp(NodeId),
    /// Base-2 exponential (`2^x`).
    Exp2(NodeId),
    /// Natural logarithm.
    Log(NodeId),
    /// Base-2 logarithm.
    Log2(NodeId),
    /// Square root.
    Sqrt(NodeId),
    /// Inverse square root.
    Inversesqrt(NodeId),
    /// Dot product.
    Dot(NodeId, NodeId),
    /// Cross product.
    Cross(NodeId, NodeId),
    /// Normalize a vector.
    Normalize(NodeId),
    /// Length of a vector.
    Length(NodeId),
    /// Distance between two vectors.
    Distance(NodeId, NodeId),
    /// Reflect a vector about a normal.
    Reflect(NodeId, NodeId),
    /// Refract a vector through a surface.
    Refract {
        /// The incident vector.
        input: NodeId,
        /// The surface normal.
        normal: NodeId,
        /// The ratio of indices of refraction.
        eta: NodeId,
    },

    // --- matrices / vectors ---
    /// Multiply a mat3 by a vec3.
    Mat3MulVec3 {
        /// The matrix.
        m: NodeId,
        /// The vector.
        v: NodeId,
    },
    /// Multiply a mat4 by a vec4.
    Mat4MulVec4 {
        /// The matrix.
        m: NodeId,
        /// The vector.
        v: NodeId,
    },
    /// Multiply two mat4 matrices.
    Mat4MulMat4 {
        /// The left matrix.
        a: NodeId,
        /// The right matrix.
        b: NodeId,
    },
    /// Multiply a mat4 by a mat3.
    Mat4MulMat3 {
        /// The left matrix.
        a: NodeId,
        /// The right matrix.
        b: NodeId,
    },
    /// Multiply two mat3 matrices.
    Mat3MulMat3 {
        /// The left matrix.
        a: NodeId,
        /// The right matrix.
        b: NodeId,
    },
    /// Inverse of a mat4.
    InverseMat4(NodeId),
    /// Transpose of a mat4.
    TransposeMat4(NodeId),
    /// Determinant of a mat4.
    DeterminantMat4(NodeId),
    /// Extract the upper-left mat3 from a mat4.
    Mat4ToMat3(NodeId),

    // --- conversion ---
    /// Convert to float.
    ToFloat(NodeId),
    /// Convert to int.
    ToInt(NodeId),
    /// Convert to uint.
    ToUInt(NodeId),
    /// Convert to bool.
    ToBool(NodeId),
    /// Convert to vec2.
    ToVec2(NodeId),
    /// Convert to vec3.
    ToVec3(NodeId),
    /// Convert to vec4.
    ToVec4(NodeId),
    /// Convert to color (vec3).
    ToColor(NodeId),

    // --- control flow ---
    /// Ternary select (`cond ? if_true : if_false`).
    Select {
        /// The condition.
        cond: NodeId,
        /// The value if true.
        if_true: NodeId,
        /// The value if false.
        if_false: NodeId,
    },
    /// If statement (`if (cond) { then } else { else_ }`).
    If {
        /// The condition.
        cond: NodeId,
        /// The then branch.
        then: NodeId,
        /// The optional else branch.
        else_: Option<NodeId>,
    },

    // --- texture / sampling ---
    /// Sample a texture.
    TextureSample {
        /// The texture node.
        texture: NodeId,
        /// The UV coordinates.
        uv: NodeId,
        /// The optional sampler node.
        sampler: Option<NodeId>,
    },
    /// Sample a texture at an explicit mip level.
    TextureSampleLevel {
        /// The texture node.
        texture: NodeId,
        /// The UV coordinates.
        uv: NodeId,
        /// The mip level.
        level: NodeId,
    },
    /// Sample a texture with a bias.
    TextureSampleBias {
        /// The texture node.
        texture: NodeId,
        /// The UV coordinates.
        uv: NodeId,
        /// The bias.
        bias: NodeId,
    },
    /// Load a texel from a texture.
    TextureLoad {
        /// The texture node.
        texture: NodeId,
        /// The texture coordinates.
        coord: NodeId,
    },

    // --- lighting / PBR / fog / tonemapping / skinning ---
    /// Lighting model evaluation.
    ///
    /// `model`: 0 = Lambert, 1 = Phong, 2 = Physical.
    Lighting {
        /// The lighting model selector.
        model: u32,
        /// Diffuse color.
        diffuse: NodeId,
        /// Specular color.
        specular: NodeId,
        /// Surface normal.
        normal: NodeId,
        /// View direction (surface to camera).
        view_direction: NodeId,
        /// Light inputs: pairs of (direction, color) or single color nodes.
        lights: SmallVec<NodeId, 4>,
    },
    /// Physically-based rendering evaluation.
    Pbr {
        /// Diffuse color.
        diffuse: NodeId,
        /// Metalness.
        metalness: NodeId,
        /// Roughness.
        roughness: NodeId,
        /// Surface normal.
        normal: NodeId,
        /// View direction (surface to camera).
        view_direction: NodeId,
        /// Emissive color.
        emissive: NodeId,
        /// Optional environment/IBL input.
        environment: Option<NodeId>,
        /// Optional occlusion input.
        occlusion: Option<NodeId>,
    },
    /// Fog evaluation.
    Fog {
        /// The fog color.
        color: NodeId,
        /// Fog density (`FogExp2`) or near distance (linear fog).
        density: NodeId,
        /// Far distance (linear fog only).
        far: Option<NodeId>,
        /// The fragment depth used to compute the fog factor.
        depth: NodeId,
        /// Whether this is exponential-squared fog (`true`) or linear (`false`).
        exp2: bool,
    },
    /// Tone mapping evaluation.
    ToneMapping {
        /// The tone mapping mode (see `ToneMappingMode`).
        mode: u32,
        /// The input color.
        color: NodeId,
        /// The exposure adjustment.
        exposure: NodeId,
    },
    /// Skinning evaluation.
    Skinning {
        /// The bind matrix.
        bind_matrix: NodeId,
        /// The inverse bind matrix.
        bind_matrix_inverse: NodeId,
        /// The bone matrices (mat4 array).
        bone_matrices: NodeId,
        /// The skin weights (vec4).
        skin_weight: NodeId,
        /// The skin indices (uvec4 or vec4).
        skin_index: NodeId,
        /// The input position or normal to transform.
        input: NodeId,
        /// Whether to transform a normal (`true`) or a position (`false`).
        is_normal: bool,
    },
    /// Morph target evaluation.
    Morph {
        /// The base position or normal.
        input: NodeId,
        /// The morph target positions or normals.
        targets: SmallVec<NodeId, 4>,
        /// The morph target influences.
        influences: NodeId,
    },

    // --- user function call ---
    /// A call to a user-defined TSL function.
    Call {
        /// The function being called.
        function: FunctionId,
        /// The call arguments.
        args: Vec<NodeId>,
    },

    // --- variable reference ---
    /// A reference to a variable allocated by the builder.
    Var(VarId),
}

impl Node {
    /// Returns the child node IDs of this node.
    ///
    /// The result is a `SmallVec` with inline capacity 8. Leaf nodes
    /// (literals, most accessors, `Var`) return an empty vec.
    #[must_use]
    pub fn children(&self) -> SmallVec<NodeId, 8> {
        let mut children: SmallVec<NodeId, 8> = SmallVec::new();
        match self {
            Node::Swizzle { input, .. } => children.push(*input),
            Node::ConstructVec2 { x, y } => {
                children.push(*x);
                children.push(*y);
            }
            Node::ConstructVec3 { x, y, z } => {
                children.push(*x);
                children.push(*y);
                children.push(*z);
            }
            Node::ConstructVec4 { x, y, z, w } => {
                children.push(*x);
                children.push(*y);
                children.push(*z);
                children.push(*w);
            }
            Node::ConstructMat3 { columns } => {
                children.extend(columns.iter().copied());
            }
            Node::ConstructMat4 { columns } => {
                children.extend(columns.iter().copied());
            }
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
            | Node::Reflect(a, b)
            | Node::Mat3MulVec3 { m: a, v: b }
            | Node::Mat4MulVec4 { m: a, v: b }
            | Node::Mat4MulMat4 { a, b }
            | Node::Mat4MulMat3 { a, b }
            | Node::Mat3MulMat3 { a, b } => {
                children.push(*a);
                children.push(*b);
            }
            Node::SmoothStep { edge0, edge1, x } => {
                children.push(*edge0);
                children.push(*edge1);
                children.push(*x);
            }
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
            | Node::Normalize(a)
            | Node::Length(a)
            | Node::InverseMat4(a)
            | Node::TransposeMat4(a)
            | Node::DeterminantMat4(a)
            | Node::Mat4ToMat3(a)
            | Node::ToFloat(a)
            | Node::ToInt(a)
            | Node::ToUInt(a)
            | Node::ToBool(a)
            | Node::ToVec2(a)
            | Node::ToVec3(a)
            | Node::ToVec4(a)
            | Node::ToColor(a) => children.push(*a),
            Node::Refract { input, normal, eta } => {
                children.push(*input);
                children.push(*normal);
                children.push(*eta);
            }
            Node::Select {
                cond,
                if_true,
                if_false,
            } => {
                children.push(*cond);
                children.push(*if_true);
                children.push(*if_false);
            }
            Node::If { cond, then, else_ } => {
                children.push(*cond);
                children.push(*then);
                if let Some(else_) = else_ {
                    children.push(*else_);
                }
            }
            Node::TextureSample {
                texture,
                uv,
                sampler,
            } => {
                children.push(*texture);
                children.push(*uv);
                if let Some(sampler) = sampler {
                    children.push(*sampler);
                }
            }
            Node::TextureSampleLevel { texture, uv, level } => {
                children.push(*texture);
                children.push(*uv);
                children.push(*level);
            }
            Node::TextureSampleBias { texture, uv, bias } => {
                children.push(*texture);
                children.push(*uv);
                children.push(*bias);
            }
            Node::TextureLoad { texture, coord } => {
                children.push(*texture);
                children.push(*coord);
            }
            Node::Lighting {
                diffuse,
                specular,
                normal,
                view_direction,
                lights,
                ..
            } => {
                children.push(*diffuse);
                children.push(*specular);
                children.push(*normal);
                children.push(*view_direction);
                children.extend(lights.iter().copied());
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
                children.push(*diffuse);
                children.push(*metalness);
                children.push(*roughness);
                children.push(*normal);
                children.push(*view_direction);
                children.push(*emissive);
                if let Some(environment) = environment {
                    children.push(*environment);
                }
                if let Some(occlusion) = occlusion {
                    children.push(*occlusion);
                }
            }
            Node::Fog {
                color,
                density,
                far,
                depth,
                ..
            } => {
                children.push(*color);
                children.push(*density);
                if let Some(far) = far {
                    children.push(*far);
                }
                children.push(*depth);
            }
            Node::ToneMapping {
                color, exposure, ..
            } => {
                children.push(*color);
                children.push(*exposure);
            }
            Node::Skinning {
                bind_matrix,
                bind_matrix_inverse,
                bone_matrices,
                skin_weight,
                skin_index,
                input,
                ..
            } => {
                children.push(*bind_matrix);
                children.push(*bind_matrix_inverse);
                children.push(*bone_matrices);
                children.push(*skin_weight);
                children.push(*skin_index);
                children.push(*input);
            }
            Node::Morph {
                input,
                targets,
                influences,
            } => {
                children.push(*input);
                children.extend(targets.iter().copied());
                children.push(*influences);
            }
            Node::Call { args, .. } => {
                children.extend(args.iter().copied());
            }
            Node::ColorConvert { node } => {
                if let Some(node) = node {
                    children.push(*node);
                }
            }
            // Leaves: literals, accessors without inputs, Var.
            Node::Float(_)
            | Node::Int(_)
            | Node::UInt(_)
            | Node::Bool(_)
            | Node::Vec2(_)
            | Node::Vec3(_)
            | Node::Vec4(_)
            | Node::Color(_)
            | Node::Mat3(_)
            | Node::Mat4(_)
            | Node::Uv { .. }
            | Node::Uv2
            | Node::Uv3
            | Node::Position
            | Node::PositionWorld
            | Node::PositionLocal
            | Node::Normal
            | Node::NormalWorld
            | Node::NormalLocal
            | Node::NormalView
            | Node::ViewDirection
            | Node::ViewPosition
            | Node::CameraPosition
            | Node::Alpha
            | Node::VertexColor
            | Node::ModelViewMatrix
            | Node::ProjectionMatrix
            | Node::NormalMatrix
            | Node::ModelMatrix
            | Node::ViewMatrix
            | Node::Time
            | Node::Timer
            | Node::FrameId
            | Node::InstanceIndex
            | Node::DrawId
            | Node::FrontFacing
            | Node::Var(_) => {}
        }
        children
    }

    /// Returns the static (non-recursive) type of this node.
    ///
    /// For nodes whose type depends on their children (arithmetic, swizzle,
    /// select, function calls, variables), this returns
    /// [`NodeType::Unknown`]. Use [`NodeArena::node_type`] for full recursive
    /// type inference.
    #[must_use]
    pub fn node_type(&self) -> NodeType {
        // Grouped by result type so clippy::match_same_arms stays quiet.
        match self {
            // --- float ---
            Node::Float(_)
            | Node::Alpha
            | Node::Time
            | Node::Timer
            | Node::Dot(..)
            | Node::Length(_)
            | Node::Distance(..)
            | Node::DeterminantMat4(_)
            | Node::ToFloat(_) => NodeType::Float,

            // --- int ---
            Node::Int(_) | Node::ToInt(_) => NodeType::Int,

            // --- uint ---
            Node::UInt(_)
            | Node::FrameId
            | Node::InstanceIndex
            | Node::DrawId
            | Node::ToUInt(_) => NodeType::UInt,

            // --- bool ---
            Node::Bool(_) | Node::FrontFacing | Node::ToBool(_) => NodeType::Bool,

            // --- vec2 ---
            Node::Vec2(_)
            | Node::Uv { .. }
            | Node::Uv2
            | Node::Uv3
            | Node::ConstructVec2 { .. }
            | Node::ToVec2(_) => NodeType::Vec2,

            // --- vec3 ---
            Node::Vec3(_)
            | Node::Position
            | Node::PositionWorld
            | Node::PositionLocal
            | Node::Normal
            | Node::NormalWorld
            | Node::NormalLocal
            | Node::NormalView
            | Node::ViewDirection
            | Node::ViewPosition
            | Node::CameraPosition
            | Node::Cross(..)
            | Node::Mat3MulVec3 { .. }
            | Node::ConstructVec3 { .. }
            | Node::ToVec3(_) => NodeType::Vec3,

            // --- vec4 ---
            Node::Vec4(_)
            | Node::VertexColor
            | Node::TextureSample { .. }
            | Node::TextureSampleLevel { .. }
            | Node::TextureSampleBias { .. }
            | Node::TextureLoad { .. }
            | Node::Mat4MulVec4 { .. }
            | Node::ConstructVec4 { .. }
            | Node::ToVec4(_) => NodeType::Vec4,

            // --- color ---
            Node::Color(_) | Node::ColorConvert { .. } | Node::ToColor(_) => NodeType::Color,

            // --- mat3 ---
            Node::Mat3(_)
            | Node::NormalMatrix
            | Node::Mat3MulMat3 { .. }
            | Node::ConstructMat3 { .. }
            | Node::Mat4ToMat3(_) => NodeType::Mat3,

            // --- mat4 ---
            Node::Mat4(_)
            | Node::ModelViewMatrix
            | Node::ProjectionMatrix
            | Node::ModelMatrix
            | Node::ViewMatrix
            | Node::Mat4MulMat4 { .. }
            | Node::Mat4MulMat3 { .. }
            | Node::InverseMat4(_)
            | Node::TransposeMat4(_)
            | Node::ConstructMat4 { .. } => NodeType::Mat4,

            // --- void ---
            Node::If { .. } => NodeType::Void,

            // --- unknown (child-dependent or context-resolved) ---
            Node::Swizzle { .. }
            | Node::Add(..)
            | Node::Sub(..)
            | Node::Mul(..)
            | Node::Div(..)
            | Node::Mod(..)
            | Node::Pow(..)
            | Node::Min(..)
            | Node::Max(..)
            | Node::Step(..)
            | Node::SmoothStep { .. }
            | Node::Abs(_)
            | Node::Sign(_)
            | Node::Floor(_)
            | Node::Ceil(_)
            | Node::Fract(_)
            | Node::Round(_)
            | Node::Sin(_)
            | Node::Cos(_)
            | Node::Tan(_)
            | Node::Asin(_)
            | Node::Acos(_)
            | Node::Atan(_)
            | Node::Atan2(..)
            | Node::Sinh(_)
            | Node::Cosh(_)
            | Node::Tanh(_)
            | Node::Exp(_)
            | Node::Exp2(_)
            | Node::Log(_)
            | Node::Log2(_)
            | Node::Sqrt(_)
            | Node::Inversesqrt(_)
            | Node::Normalize(_)
            | Node::Reflect(..)
            | Node::Refract { .. }
            | Node::Select { .. }
            | Node::Lighting { .. }
            | Node::Pbr { .. }
            | Node::Fog { .. }
            | Node::ToneMapping { .. }
            | Node::Skinning { .. }
            | Node::Morph { .. }
            | Node::Call { .. }
            | Node::Var(_) => NodeType::Unknown,
        }
    }
}

/// A type alias for [`Node`], matching the contract name `NodeExpr`.
///
/// The contract (section 9.1) names the AST type `NodeExpr` in the required
/// contracts list but `Node` in the enum definition. Both names are provided.
pub type NodeExpr = Node;

/// Computes the result type of a swizzle operation.
///
/// The result has `mask.len()` components of the input's component type.
/// For example, swizzling a `Vec3` with `.xy` yields `Vec2`.
#[must_use]
fn swizzle_result_type(input: NodeType, mask: SwizzleMask) -> NodeType {
    let comp = input.component_type().unwrap_or(NodeType::Float);
    vector_type_of(comp, mask.len())
}

/// Builds a vector type from a scalar component type and a component count.
#[must_use]
fn vector_type_of(comp: NodeType, len: usize) -> NodeType {
    match (comp, len) {
        (NodeType::Float, 1) => NodeType::Float,
        (NodeType::Float, 2) => NodeType::Vec2,
        (NodeType::Float, 3) => NodeType::Vec3,
        (NodeType::Float, 4) => NodeType::Vec4,
        (NodeType::Int, 1) => NodeType::Int,
        (NodeType::Int, 2) => NodeType::Ivec2,
        (NodeType::Int, 3) => NodeType::Ivec3,
        (NodeType::Int, 4) => NodeType::Ivec4,
        (NodeType::UInt, 1) => NodeType::UInt,
        (NodeType::UInt, 2) => NodeType::Uvec2,
        (NodeType::UInt, 3) => NodeType::Uvec3,
        (NodeType::UInt, 4) => NodeType::Uvec4,
        (NodeType::Bool, 1) => NodeType::Bool,
        (NodeType::Bool, 2) => NodeType::Bvec2,
        (NodeType::Bool, 3) => NodeType::Bvec3,
        (NodeType::Bool, 4) => NodeType::Bvec4,
        _ => NodeType::Unknown,
    }
}

/// An arena that owns the nodes of a TSL graph.
///
/// Nodes are appended to a `Vec` and referenced by [`NodeId`]. The graph is
/// a DAG: cycles are rejected by [`NodeArena::insert_checked`] and detected
/// by [`NodeArena::has_cycle`]. Shared subexpressions (the same [`NodeId`]
/// referenced from multiple parents) are allowed and encouraged — the WGSL
/// emitter performs common-subexpression elimination at code-generation time.
#[derive(Clone, Debug, Default)]
pub struct NodeArena {
    nodes: Vec<Node>,
}

impl NodeArena {
    /// Creates a new, empty arena.
    #[must_use]
    pub fn new() -> Self {
        Self { nodes: Vec::new() }
    }

    /// Creates a new, empty arena with the given capacity.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            nodes: Vec::with_capacity(capacity),
        }
    }

    /// Inserts a node into the arena and returns its [`NodeId`].
    ///
    /// This is an unchecked insertion: child references are not validated.
    /// Use [`NodeArena::insert_checked`] for validated insertion.
    pub fn insert(&mut self, node: Node) -> NodeId {
        let id = NodeId(self.nodes.len() as u32);
        self.nodes.push(node);
        id
    }

    /// Inserts a node into the arena after validating that all child
    /// references are in bounds and that the graph remains a DAG.
    ///
    /// # Errors
    ///
    /// Returns [`NodeError::OutOfBounds`] if a child reference points past
    /// the end of the arena, or [`NodeError::CycleDetected`] if the insertion
    /// would create a cycle.
    pub fn insert_checked(&mut self, node: Node) -> Result<NodeId, NodeError> {
        for child in node.children() {
            if child.0 as usize >= self.nodes.len() {
                return Err(NodeError::OutOfBounds(child.0, self.nodes.len()));
            }
        }
        let id = NodeId(self.nodes.len() as u32);
        self.nodes.push(node);
        if self.has_cycle() {
            self.nodes.pop();
            return Err(NodeError::CycleDetected(id.0));
        }
        Ok(id)
    }

    /// Returns a reference to the node with the given ID, or `None` if the
    /// ID is out of bounds.
    #[must_use]
    pub fn get(&self, id: NodeId) -> Option<&Node> {
        self.nodes.get(id.0 as usize)
    }

    /// Returns a mutable reference to the node with the given ID, or `None`
    /// if the ID is out of bounds.
    ///
    /// # Safety
    ///
    /// Mutating a node's children can create a cycle or an out-of-bounds
    /// reference. Call [`NodeArena::validate`] after mutation if correctness
    /// matters.
    #[must_use]
    pub fn get_mut(&mut self, id: NodeId) -> Option<&mut Node> {
        self.nodes.get_mut(id.0 as usize)
    }

    /// Returns the number of nodes in the arena.
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Returns `true` if the arena is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Iterates over all nodes in insertion order, yielding `(NodeId, &Node)`.
    pub fn iter(&self) -> impl Iterator<Item = (NodeId, &Node)> {
        self.nodes
            .iter()
            .enumerate()
            .map(|(i, node)| (NodeId(i as u32), node))
    }

    /// Removes all nodes from the arena.
    pub fn clear(&mut self) {
        self.nodes.clear();
    }

    /// Returns the child node IDs of the node with the given ID.
    ///
    /// # Errors
    ///
    /// Returns [`NodeError::OutOfBounds`] if the ID is out of bounds.
    pub fn children(&self, id: NodeId) -> Result<SmallVec<NodeId, 8>, NodeError> {
        let node = self
            .get(id)
            .ok_or(NodeError::OutOfBounds(id.0, self.nodes.len()))?;
        Ok(node.children())
    }

    /// Returns `true` if the graph contains a cycle.
    ///
    /// With append-only insertion the graph is always a DAG; this detects
    /// cycles introduced by mutating nodes via [`NodeArena::get_mut`].
    #[must_use]
    pub fn has_cycle(&self) -> bool {
        self.topo_sort().is_err()
    }

    /// Returns `true` if the graph is a DAG (no cycles).
    #[must_use]
    pub fn is_dag(&self) -> bool {
        !self.has_cycle()
    }

    /// Validates the graph: all child references must be in bounds and the
    /// graph must be a DAG.
    ///
    /// # Errors
    ///
    /// Returns [`NodeError::OutOfBounds`] for an out-of-bounds child
    /// reference, or [`NodeError::CycleDetected`] for a cycle.
    pub fn validate(&self) -> Result<(), NodeError> {
        for (_, node) in self.iter() {
            for child in node.children() {
                if child.0 as usize >= self.nodes.len() {
                    return Err(NodeError::OutOfBounds(child.0, self.nodes.len()));
                }
            }
        }
        self.topo_sort()?;
        Ok(())
    }

    /// Returns a topological ordering of the nodes (children before parents).
    ///
    /// # Errors
    ///
    /// Returns [`NodeError::CycleDetected`] if the graph contains a cycle.
    pub fn topo_sort(&self) -> Result<Vec<NodeId>, NodeError> {
        let mut visited = vec![false; self.nodes.len()];
        let mut in_stack = vec![false; self.nodes.len()];
        let mut result = Vec::with_capacity(self.nodes.len());
        for i in 0..self.nodes.len() {
            let id = NodeId(i as u32);
            if !visited[i] {
                self.topo_dfs(id, &mut visited, &mut in_stack, &mut result)?;
            }
        }
        Ok(result)
    }

    /// Depth-first search helper for [`NodeArena::topo_sort`].
    fn topo_dfs(
        &self,
        id: NodeId,
        visited: &mut [bool],
        in_stack: &mut [bool],
        result: &mut Vec<NodeId>,
    ) -> Result<(), NodeError> {
        let i = id.0 as usize;
        if in_stack[i] {
            return Err(NodeError::CycleDetected(id.0));
        }
        if visited[i] {
            return Ok(());
        }
        in_stack[i] = true;
        for child in self.children(id)? {
            self.topo_dfs(child, visited, in_stack, result)?;
        }
        in_stack[i] = false;
        visited[i] = true;
        result.push(id);
        Ok(())
    }

    /// Infers the type of the node with the given ID by recursively
    /// inferring the types of its children.
    ///
    /// Uses memoization and cycle detection. Function calls ([`Node::Call`])
    /// and variable references ([`Node::Var`]) return
    /// [`NodeType::Unknown`] because their types are resolved by the builder
    /// context, not the arena.
    ///
    /// # Errors
    ///
    /// Returns [`NodeError::OutOfBounds`] if the ID is out of bounds, or
    /// [`NodeError::CycleDetected`] if the graph contains a cycle.
    pub fn node_type(&self, id: NodeId) -> Result<NodeType, NodeError> {
        let mut memo: HashMap<NodeId, NodeType> = HashMap::new();
        let mut in_stack: HashSet<NodeId> = HashSet::new();
        self.node_type_impl(id, &mut memo, &mut in_stack)
    }

    /// Recursive helper for [`NodeArena::node_type`].
    fn node_type_impl(
        &self,
        id: NodeId,
        memo: &mut HashMap<NodeId, NodeType>,
        in_stack: &mut HashSet<NodeId>,
    ) -> Result<NodeType, NodeError> {
        if let Some(&ty) = memo.get(&id) {
            return Ok(ty);
        }
        if !in_stack.insert(id) {
            return Err(NodeError::CycleDetected(id.0));
        }
        let node = self
            .get(id)
            .ok_or(NodeError::OutOfBounds(id.0, self.nodes.len()))?;
        let ty = self.infer_type(node, memo, in_stack)?;
        in_stack.remove(&id);
        memo.insert(id, ty);
        Ok(ty)
    }

    /// Infers the type of a node by recursively inferring its children.
    fn infer_type(
        &self,
        node: &Node,
        memo: &mut HashMap<NodeId, NodeType>,
        in_stack: &mut HashSet<NodeId>,
    ) -> Result<NodeType, NodeError> {
        match node {
            // Literals and accessors: static types.
            Node::Float(_)
            | Node::Int(_)
            | Node::UInt(_)
            | Node::Bool(_)
            | Node::Vec2(_)
            | Node::Vec3(_)
            | Node::Vec4(_)
            | Node::Color(_)
            | Node::Mat3(_)
            | Node::Mat4(_)
            | Node::Uv { .. }
            | Node::Uv2
            | Node::Uv3
            | Node::Position
            | Node::PositionWorld
            | Node::PositionLocal
            | Node::Normal
            | Node::NormalWorld
            | Node::NormalLocal
            | Node::NormalView
            | Node::ViewDirection
            | Node::ViewPosition
            | Node::CameraPosition
            | Node::ColorConvert { .. }
            | Node::Alpha
            | Node::VertexColor
            | Node::ModelViewMatrix
            | Node::ProjectionMatrix
            | Node::NormalMatrix
            | Node::ModelMatrix
            | Node::ViewMatrix
            | Node::Time
            | Node::Timer
            | Node::FrameId
            | Node::InstanceIndex
            | Node::DrawId
            | Node::FrontFacing
            | Node::ConstructVec2 { .. }
            | Node::ConstructVec3 { .. }
            | Node::ConstructVec4 { .. }
            | Node::ConstructMat3 { .. }
            | Node::ConstructMat4 { .. }
            | Node::Dot(..)
            | Node::Cross(..)
            | Node::Length(_)
            | Node::Distance(..)
            | Node::Mat3MulVec3 { .. }
            | Node::Mat4MulVec4 { .. }
            | Node::Mat4MulMat4 { .. }
            | Node::Mat4MulMat3 { .. }
            | Node::Mat3MulMat3 { .. }
            | Node::InverseMat4(_)
            | Node::TransposeMat4(_)
            | Node::DeterminantMat4(_)
            | Node::Mat4ToMat3(_)
            | Node::ToFloat(_)
            | Node::ToInt(_)
            | Node::ToUInt(_)
            | Node::ToBool(_)
            | Node::ToVec2(_)
            | Node::ToVec3(_)
            | Node::ToVec4(_)
            | Node::ToColor(_)
            | Node::If { .. }
            | Node::TextureSample { .. }
            | Node::TextureSampleLevel { .. }
            | Node::TextureSampleBias { .. }
            | Node::TextureLoad { .. }
            | Node::Lighting { .. }
            | Node::Pbr { .. }
            | Node::Fog { .. }
            | Node::ToneMapping { .. }
            | Node::Skinning { .. }
            | Node::Morph { .. }
            | Node::Call { .. }
            | Node::Var(_) => Ok(node.node_type()),

            // Swizzle: reshape the input type.
            Node::Swizzle { input, mask } => {
                let input_type = self.node_type_impl(*input, memo, in_stack)?;
                Ok(swizzle_result_type(input_type, *mask))
            }

            // Binary arithmetic: promote the operand types.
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
            | Node::Reflect(a, b) => {
                let ta = self.node_type_impl(*a, memo, in_stack)?;
                let tb = self.node_type_impl(*b, memo, in_stack)?;
                Ok(NodeType::promote(ta, tb))
            }

            // Ternary arithmetic: promote all three.
            Node::SmoothStep { edge0, edge1, x } => {
                let t0 = self.node_type_impl(*edge0, memo, in_stack)?;
                let t1 = self.node_type_impl(*edge1, memo, in_stack)?;
                let tx = self.node_type_impl(*x, memo, in_stack)?;
                Ok(NodeType::promote(NodeType::promote(t0, t1), tx))
            }

            // Unary arithmetic: type of the operand.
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
            | Node::Normalize(a) => self.node_type_impl(*a, memo, in_stack),

            Node::Refract { input, .. } => self.node_type_impl(*input, memo, in_stack),

            // Select: promote the two branches.
            Node::Select {
                if_true, if_false, ..
            } => {
                let tt = self.node_type_impl(*if_true, memo, in_stack)?;
                let tf = self.node_type_impl(*if_false, memo, in_stack)?;
                Ok(NodeType::promote(tt, tf))
            }
        }
    }
}

impl std::ops::Index<NodeId> for NodeArena {
    type Output = Node;

    /// Returns a reference to the node with the given ID.
    ///
    /// # Panics
    ///
    /// Panics if the ID is out of bounds.
    fn index(&self, id: NodeId) -> &Self::Output {
        self.get(id).expect("NodeId out of bounds in NodeArena")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::SwizzleMask;

    // === Arena basics ===

    #[test]
    fn node_arena_insert_get() {
        let mut arena = NodeArena::new();
        assert!(arena.is_empty());
        assert_eq!(arena.len(), 0);

        let a = arena.insert(Node::Float(1.0));
        let b = arena.insert(Node::Vec3([1.0, 2.0, 3.0]));
        let c = arena.insert(Node::Add(a, b));

        assert_eq!(arena.len(), 3);
        assert!(!arena.is_empty());
        assert_eq!(a, NodeId(0));
        assert_eq!(b, NodeId(1));
        assert_eq!(c, NodeId(2));

        assert_eq!(arena.get(a), Some(&Node::Float(1.0)));
        assert_eq!(arena.get(b), Some(&Node::Vec3([1.0, 2.0, 3.0])));
        assert_eq!(arena.get(c), Some(&Node::Add(a, b)));

        // Index syntax
        assert_eq!(arena[a], Node::Float(1.0));
        assert_eq!(arena[c], Node::Add(a, b));
    }

    #[test]
    fn test_node_arena_out_of_bounds() {
        let arena = NodeArena::new();
        assert_eq!(arena.get(NodeId(0)), None);
        assert_eq!(arena.get(NodeId(999)), None);
        assert_eq!(arena.children(NodeId(0)), Err(NodeError::OutOfBounds(0, 0)));
        assert_eq!(
            arena.node_type(NodeId(0)),
            Err(NodeError::OutOfBounds(0, 0))
        );
    }

    #[test]
    fn test_node_arena_with_capacity() {
        let arena = NodeArena::with_capacity(100);
        assert!(arena.is_empty());
        assert_eq!(arena.len(), 0);
    }

    #[test]
    fn test_node_arena_clear() {
        let mut arena = NodeArena::new();
        arena.insert(Node::Float(1.0));
        arena.insert(Node::Float(2.0));
        assert_eq!(arena.len(), 2);
        arena.clear();
        assert!(arena.is_empty());
        assert_eq!(arena.len(), 0);
    }

    #[test]
    fn test_node_arena_iter() {
        let mut arena = NodeArena::new();
        arena.insert(Node::Float(1.0));
        arena.insert(Node::Float(2.0));
        arena.insert(Node::Float(3.0));

        let collected: Vec<(NodeId, &Node)> = arena.iter().collect();
        assert_eq!(collected.len(), 3);
        assert_eq!(collected[0].0, NodeId(0));
        assert_eq!(collected[1].0, NodeId(1));
        assert_eq!(collected[2].0, NodeId(2));
        assert_eq!(*collected[0].1, Node::Float(1.0));
        assert_eq!(*collected[2].1, Node::Float(3.0));
    }

    #[test]
    fn test_node_arena_clone() {
        let mut arena = NodeArena::new();
        arena.insert(Node::Float(1.0));
        let clone = arena.clone();
        assert_eq!(clone.len(), 1);
        assert_eq!(clone.get(NodeId(0)), Some(&Node::Float(1.0)));
    }

    #[test]
    fn test_node_arena_insert_checked() {
        let mut arena = NodeArena::new();
        let a = arena.insert(Node::Float(1.0));

        // Valid insertion
        let b = arena.insert_checked(Node::Add(a, a));
        assert!(b.is_ok());
        assert_eq!(arena.len(), 2);

        // Out-of-bounds child
        let bad = arena.insert_checked(Node::Add(NodeId(999), a));
        assert_eq!(bad, Err(NodeError::OutOfBounds(999, 2)));
        assert_eq!(arena.len(), 2);
    }

    #[test]
    fn test_node_arena_get_mut() {
        let mut arena = NodeArena::new();
        let a = arena.insert(Node::Float(1.0));
        {
            let node = arena.get_mut(a).unwrap();
            *node = Node::Float(2.0);
        }
        assert_eq!(arena.get(a), Some(&Node::Float(2.0)));
        assert_eq!(arena.get_mut(NodeId(999)), None);
    }

    // === Literals ===

    #[test]
    fn node_literal_constructors() {
        let mut arena = NodeArena::new();

        let f = arena.insert(Node::Float(std::f32::consts::PI));
        let i = arena.insert(Node::Int(-42));
        let u = arena.insert(Node::UInt(42));
        let b = arena.insert(Node::Bool(true));
        let v2 = arena.insert(Node::Vec2([1.0, 2.0]));
        let v3 = arena.insert(Node::Vec3([1.0, 2.0, 3.0]));
        let v4 = arena.insert(Node::Vec4([1.0, 2.0, 3.0, 4.0]));
        let c = arena.insert(Node::Color(Color::new_rgb(0.5, 0.25, 0.125)));
        let m3 = arena.insert(Node::Mat3([1.0; 9]));
        let m4 = arena.insert(Node::Mat4([1.0; 16]));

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

        // Static node_type matches
        assert_eq!(Node::Float(1.0).node_type(), NodeType::Float);
        assert_eq!(Node::Int(1).node_type(), NodeType::Int);
        assert_eq!(Node::UInt(1).node_type(), NodeType::UInt);
        assert_eq!(Node::Bool(true).node_type(), NodeType::Bool);
        assert_eq!(Node::Vec2([0.0; 2]).node_type(), NodeType::Vec2);
        assert_eq!(Node::Vec3([0.0; 3]).node_type(), NodeType::Vec3);
        assert_eq!(Node::Vec4([0.0; 4]).node_type(), NodeType::Vec4);
        assert_eq!(
            Node::Color(Color::new_rgb(1.0, 1.0, 1.0)).node_type(),
            NodeType::Color
        );
        assert_eq!(Node::Mat3([0.0; 9]).node_type(), NodeType::Mat3);
        assert_eq!(Node::Mat4([0.0; 16]).node_type(), NodeType::Mat4);
    }

    #[test]
    fn test_node_literal_values() {
        assert_eq!(Node::Float(1.5), Node::Float(1.5));
        assert_ne!(Node::Float(1.5), Node::Float(2.5));
        assert_eq!(Node::Int(-1), Node::Int(-1));
        assert_eq!(Node::UInt(0), Node::UInt(0));
        assert_eq!(Node::Bool(false), Node::Bool(false));
        assert_eq!(Node::Vec2([1.0, 2.0]), Node::Vec2([1.0, 2.0]));
        assert_eq!(Node::Vec3([1.0, 2.0, 3.0]), Node::Vec3([1.0, 2.0, 3.0]));
        assert_eq!(
            Node::Vec4([1.0, 2.0, 3.0, 4.0]),
            Node::Vec4([1.0, 2.0, 3.0, 4.0])
        );
    }

    // === Accessors ===

    #[test]
    fn test_node_accessor_types() {
        let mut arena = NodeArena::new();

        let uv = arena.insert(Node::Uv { channel: 0 });
        let uv2 = arena.insert(Node::Uv2);
        let uv3 = arena.insert(Node::Uv3);
        let pos = arena.insert(Node::Position);
        let pos_world = arena.insert(Node::PositionWorld);
        let pos_local = arena.insert(Node::PositionLocal);
        let normal = arena.insert(Node::Normal);
        let normal_world = arena.insert(Node::NormalWorld);
        let normal_local = arena.insert(Node::NormalLocal);
        let normal_view = arena.insert(Node::NormalView);
        let view_dir = arena.insert(Node::ViewDirection);
        let view_pos = arena.insert(Node::ViewPosition);
        let cam_pos = arena.insert(Node::CameraPosition);
        let color = arena.insert(Node::ColorConvert { node: None });
        let alpha = arena.insert(Node::Alpha);
        let vertex_color = arena.insert(Node::VertexColor);
        let mv = arena.insert(Node::ModelViewMatrix);
        let proj = arena.insert(Node::ProjectionMatrix);
        let normal_mat = arena.insert(Node::NormalMatrix);
        let model = arena.insert(Node::ModelMatrix);
        let view = arena.insert(Node::ViewMatrix);
        let time = arena.insert(Node::Time);
        let timer = arena.insert(Node::Timer);
        let frame_id = arena.insert(Node::FrameId);
        let instance_index = arena.insert(Node::InstanceIndex);
        let draw_id = arena.insert(Node::DrawId);
        let front_facing = arena.insert(Node::FrontFacing);

        assert_eq!(arena.node_type(uv), Ok(NodeType::Vec2));
        assert_eq!(arena.node_type(uv2), Ok(NodeType::Vec2));
        assert_eq!(arena.node_type(uv3), Ok(NodeType::Vec2));
        assert_eq!(arena.node_type(pos), Ok(NodeType::Vec3));
        assert_eq!(arena.node_type(pos_world), Ok(NodeType::Vec3));
        assert_eq!(arena.node_type(pos_local), Ok(NodeType::Vec3));
        assert_eq!(arena.node_type(normal), Ok(NodeType::Vec3));
        assert_eq!(arena.node_type(normal_world), Ok(NodeType::Vec3));
        assert_eq!(arena.node_type(normal_local), Ok(NodeType::Vec3));
        assert_eq!(arena.node_type(normal_view), Ok(NodeType::Vec3));
        assert_eq!(arena.node_type(view_dir), Ok(NodeType::Vec3));
        assert_eq!(arena.node_type(view_pos), Ok(NodeType::Vec3));
        assert_eq!(arena.node_type(cam_pos), Ok(NodeType::Vec3));
        assert_eq!(arena.node_type(color), Ok(NodeType::Color));
        assert_eq!(arena.node_type(alpha), Ok(NodeType::Float));
        assert_eq!(arena.node_type(vertex_color), Ok(NodeType::Vec4));
        assert_eq!(arena.node_type(mv), Ok(NodeType::Mat4));
        assert_eq!(arena.node_type(proj), Ok(NodeType::Mat4));
        assert_eq!(arena.node_type(normal_mat), Ok(NodeType::Mat3));
        assert_eq!(arena.node_type(model), Ok(NodeType::Mat4));
        assert_eq!(arena.node_type(view), Ok(NodeType::Mat4));
        assert_eq!(arena.node_type(time), Ok(NodeType::Float));
        assert_eq!(arena.node_type(timer), Ok(NodeType::Float));
        assert_eq!(arena.node_type(frame_id), Ok(NodeType::UInt));
        assert_eq!(arena.node_type(instance_index), Ok(NodeType::UInt));
        assert_eq!(arena.node_type(draw_id), Ok(NodeType::UInt));
        assert_eq!(arena.node_type(front_facing), Ok(NodeType::Bool));
    }

    #[test]
    fn test_node_accessor_children() {
        // Accessors without inputs are leaves.
        for node in [
            Node::Uv { channel: 0 },
            Node::Uv2,
            Node::Uv3,
            Node::Position,
            Node::PositionWorld,
            Node::PositionLocal,
            Node::Normal,
            Node::NormalWorld,
            Node::NormalLocal,
            Node::NormalView,
            Node::ViewDirection,
            Node::ViewPosition,
            Node::CameraPosition,
            Node::Alpha,
            Node::VertexColor,
            Node::ModelViewMatrix,
            Node::ProjectionMatrix,
            Node::NormalMatrix,
            Node::ModelMatrix,
            Node::ViewMatrix,
            Node::Time,
            Node::Timer,
            Node::FrameId,
            Node::InstanceIndex,
            Node::DrawId,
            Node::FrontFacing,
        ] {
            assert!(node.children().is_empty(), "{node:?} should be a leaf");
        }

        // ColorConvert with an input has one child.
        let input = NodeId(0);
        let color = Node::ColorConvert { node: Some(input) };
        assert_eq!(color.children(), SmallVec::<NodeId, 8>::from([input]));

        let color_none = Node::ColorConvert { node: None };
        assert!(color_none.children().is_empty());
    }

    // === Type inference ===

    #[test]
    fn node_type_inference() {
        let mut arena = NodeArena::new();

        // Literals
        let f = arena.insert(Node::Float(1.0));
        let i = arena.insert(Node::Int(1));
        let v3 = arena.insert(Node::Vec3([1.0; 3]));

        // Arithmetic
        let add_ff = arena.insert(Node::Add(f, f));
        let add_fi = arena.insert(Node::Add(f, i));
        let add_v3f = arena.insert(Node::Add(v3, f));
        let mul_v3v3 = arena.insert(Node::Mul(v3, v3));

        assert_eq!(arena.node_type(add_ff), Ok(NodeType::Float));
        assert_eq!(arena.node_type(add_fi), Ok(NodeType::Float));
        assert_eq!(arena.node_type(add_v3f), Ok(NodeType::Vec3));
        assert_eq!(arena.node_type(mul_v3v3), Ok(NodeType::Vec3));

        // Unary
        let abs = arena.insert(Node::Abs(v3));
        let sin = arena.insert(Node::Sin(f));
        let normalize = arena.insert(Node::Normalize(v3));
        assert_eq!(arena.node_type(abs), Ok(NodeType::Vec3));
        assert_eq!(arena.node_type(sin), Ok(NodeType::Float));
        assert_eq!(arena.node_type(normalize), Ok(NodeType::Vec3));

        // Dot / cross / length
        let dot = arena.insert(Node::Dot(v3, v3));
        let cross = arena.insert(Node::Cross(v3, v3));
        let length = arena.insert(Node::Length(v3));
        assert_eq!(arena.node_type(dot), Ok(NodeType::Float));
        assert_eq!(arena.node_type(cross), Ok(NodeType::Vec3));
        assert_eq!(arena.node_type(length), Ok(NodeType::Float));

        // Swizzle
        let sw = arena.insert(Node::Swizzle {
            input: v3,
            mask: SwizzleMask::XY,
        });
        let sw1 = arena.insert(Node::Swizzle {
            input: v3,
            mask: SwizzleMask::X,
        });
        let sw4_input = arena.insert(Node::Vec4([1.0; 4]));
        let sw4 = arena.insert(Node::Swizzle {
            input: sw4_input,
            mask: SwizzleMask::XYZW,
        });
        assert_eq!(arena.node_type(sw), Ok(NodeType::Vec2));
        assert_eq!(arena.node_type(sw1), Ok(NodeType::Float));
        assert_eq!(arena.node_type(sw4), Ok(NodeType::Vec4));

        // Constructors
        let cv2 = arena.insert(Node::ConstructVec2 { x: f, y: f });
        let cv3 = arena.insert(Node::ConstructVec3 { x: f, y: f, z: f });
        let cv4 = arena.insert(Node::ConstructVec4 {
            x: f,
            y: f,
            z: f,
            w: f,
        });
        assert_eq!(arena.node_type(cv2), Ok(NodeType::Vec2));
        assert_eq!(arena.node_type(cv3), Ok(NodeType::Vec3));
        assert_eq!(arena.node_type(cv4), Ok(NodeType::Vec4));

        // Conversions
        let to_int = arena.insert(Node::ToInt(f));
        let to_float = arena.insert(Node::ToFloat(i));
        let to_vec3 = arena.insert(Node::ToVec3(f));
        assert_eq!(arena.node_type(to_int), Ok(NodeType::Int));
        assert_eq!(arena.node_type(to_float), Ok(NodeType::Float));
        assert_eq!(arena.node_type(to_vec3), Ok(NodeType::Vec3));

        // Select
        let cond = arena.insert(Node::Bool(true));
        let select = arena.insert(Node::Select {
            cond,
            if_true: v3,
            if_false: v3,
        });
        assert_eq!(arena.node_type(select), Ok(NodeType::Vec3));

        // Matrix ops
        let m4 = arena.insert(Node::Mat4([1.0; 16]));
        let m4mul = arena.insert(Node::Mat4MulMat4 { a: m4, b: m4 });
        let det = arena.insert(Node::DeterminantMat4(m4));
        let inv = arena.insert(Node::InverseMat4(m4));
        assert_eq!(arena.node_type(m4mul), Ok(NodeType::Mat4));
        assert_eq!(arena.node_type(det), Ok(NodeType::Float));
        assert_eq!(arena.node_type(inv), Ok(NodeType::Mat4));
    }

    #[test]
    fn test_node_type_inference_unknown() {
        let mut arena = NodeArena::new();
        let f = arena.insert(Node::Float(1.0));

        // Function calls and variables resolve to Unknown at the arena level.
        let call = arena.insert(Node::Call {
            function: FunctionId::new(0),
            args: vec![f],
        });
        let var = arena.insert(Node::Var(VarId::new(0)));
        assert_eq!(arena.node_type(call), Ok(NodeType::Unknown));
        assert_eq!(arena.node_type(var), Ok(NodeType::Unknown));

        // If is a statement.
        let if_node = arena.insert(Node::If {
            cond: f,
            then: f,
            else_: None,
        });
        assert_eq!(arena.node_type(if_node), Ok(NodeType::Void));
    }

    #[test]
    fn test_node_type_inference_deep() {
        let mut arena = NodeArena::new();
        let a = arena.insert(Node::Float(1.0));
        let b = arena.insert(Node::Float(2.0));
        // Deep chain: ((a + b) * (a + b)) + ((a + b) * (a + b))
        let ab = arena.insert(Node::Add(a, b));
        let mul = arena.insert(Node::Mul(ab, ab));
        let deep = arena.insert(Node::Add(mul, mul));
        assert_eq!(arena.node_type(deep), Ok(NodeType::Float));
    }

    // === Graph algorithms ===

    #[test]
    fn node_dag_shared_subexpression() {
        let mut arena = NodeArena::new();
        let a = arena.insert(Node::Float(1.0));
        let b = arena.insert(Node::Float(2.0));
        let sum = arena.insert(Node::Add(a, b));
        // sum is shared by two parents
        let mul = arena.insert(Node::Mul(sum, sum));
        let add = arena.insert(Node::Add(mul, sum));

        assert!(arena.is_dag());
        assert!(!arena.has_cycle());
        assert!(arena.validate().is_ok());

        // Children
        assert_eq!(arena.children(sum), Ok(SmallVec::<NodeId, 8>::from([a, b])));
        assert_eq!(
            arena.children(mul),
            Ok(SmallVec::<NodeId, 8>::from([sum, sum]))
        );
        assert_eq!(
            arena.children(add),
            Ok(SmallVec::<NodeId, 8>::from([mul, sum]))
        );

        // Topological sort: children before parents
        let order = arena.topo_sort().unwrap();
        assert_eq!(order.len(), 5);
        let pos_a = order.iter().position(|&id| id == a).unwrap();
        let pos_b = order.iter().position(|&id| id == b).unwrap();
        let pos_sum = order.iter().position(|&id| id == sum).unwrap();
        let pos_mul = order.iter().position(|&id| id == mul).unwrap();
        let pos_add = order.iter().position(|&id| id == add).unwrap();
        assert!(pos_a < pos_sum);
        assert!(pos_b < pos_sum);
        assert!(pos_sum < pos_mul);
        assert!(pos_mul < pos_add);
    }

    #[test]
    fn node_cycle_detection() {
        let mut arena = NodeArena::new();
        let a = arena.insert(Node::Float(1.0));
        let b = arena.insert(Node::Add(a, a));

        assert!(!arena.has_cycle());
        assert!(arena.validate().is_ok());

        // Create a cycle: make node a reference b (which references a).
        {
            let node = arena.get_mut(a).unwrap();
            *node = Node::Add(b, b);
        }

        assert!(arena.has_cycle());
        assert!(!arena.is_dag());
        assert_eq!(arena.validate(), Err(NodeError::CycleDetected(a.0)));
        assert!(arena.topo_sort().is_err());

        // node_type also detects the cycle
        assert_eq!(arena.node_type(a), Err(NodeError::CycleDetected(a.0)));
    }

    #[test]
    fn test_node_self_cycle() {
        let mut arena = NodeArena::new();
        let a = arena.insert(Node::Float(1.0));
        // Make a reference itself.
        {
            let node = arena.get_mut(a).unwrap();
            *node = Node::Add(a, a);
        }
        assert!(arena.has_cycle());
        assert_eq!(arena.validate(), Err(NodeError::CycleDetected(a.0)));
    }

    #[test]
    fn test_node_topo_sort_empty() {
        let arena = NodeArena::new();
        assert_eq!(arena.topo_sort(), Ok(vec![]));
        assert!(arena.validate().is_ok());
        assert!(!arena.has_cycle());
    }

    #[test]
    fn test_node_topo_sort_linear() {
        let mut arena = NodeArena::new();
        let a = arena.insert(Node::Float(1.0));
        let b = arena.insert(Node::Add(a, a));
        let c = arena.insert(Node::Mul(b, b));
        let order = arena.topo_sort().unwrap();
        assert_eq!(order, vec![a, b, c]);
    }

    // === Children ===

    #[test]
    fn test_node_children() {
        let a = NodeId(0);
        let b = NodeId(1);
        let c = NodeId(2);
        let d = NodeId(3);

        assert!(Node::Float(1.0).children().is_empty());
        assert_eq!(
            Node::Add(a, b).children(),
            SmallVec::<NodeId, 8>::from([a, b])
        );
        assert_eq!(
            Node::ConstructVec3 { x: a, y: b, z: c }.children(),
            SmallVec::<NodeId, 8>::from([a, b, c])
        );
        assert_eq!(
            Node::ConstructVec4 {
                x: a,
                y: b,
                z: c,
                w: d
            }
            .children(),
            SmallVec::<NodeId, 8>::from([a, b, c, d])
        );
        assert_eq!(
            Node::ConstructMat3 { columns: [a, b, c] }.children(),
            SmallVec::<NodeId, 8>::from([a, b, c])
        );
        assert_eq!(
            Node::ConstructMat4 {
                columns: [a, b, c, d]
            }
            .children(),
            SmallVec::<NodeId, 8>::from([a, b, c, d])
        );
        assert_eq!(
            Node::Swizzle {
                input: a,
                mask: SwizzleMask::XY
            }
            .children(),
            SmallVec::<NodeId, 8>::from([a])
        );
        assert_eq!(
            Node::SmoothStep {
                edge0: a,
                edge1: b,
                x: c
            }
            .children(),
            SmallVec::<NodeId, 8>::from([a, b, c])
        );
        assert_eq!(
            Node::Select {
                cond: a,
                if_true: b,
                if_false: c
            }
            .children(),
            SmallVec::<NodeId, 8>::from([a, b, c])
        );
        assert_eq!(
            Node::If {
                cond: a,
                then: b,
                else_: Some(c)
            }
            .children(),
            SmallVec::<NodeId, 8>::from([a, b, c])
        );
        assert_eq!(
            Node::If {
                cond: a,
                then: b,
                else_: None
            }
            .children(),
            SmallVec::<NodeId, 8>::from([a, b])
        );
        assert_eq!(Node::Abs(a).children(), SmallVec::<NodeId, 8>::from([a]));
        assert_eq!(
            Node::Var(VarId::new(0)).children(),
            SmallVec::<NodeId, 8>::new()
        );
    }

    #[test]
    fn test_node_children_complex() {
        let a = NodeId(0);
        let b = NodeId(1);
        let c = NodeId(2);
        let d = NodeId(3);
        let e = NodeId(4);
        let f = NodeId(5);

        // Lighting: 4 named + lights
        let lighting = Node::Lighting {
            model: 0,
            diffuse: a,
            specular: b,
            normal: c,
            view_direction: d,
            lights: SmallVec::<NodeId, 4>::from([e, f]),
        };
        assert_eq!(
            lighting.children(),
            SmallVec::<NodeId, 8>::from([a, b, c, d, e, f])
        );

        // Pbr: 6 named + 2 optional
        let pbr = Node::Pbr {
            diffuse: a,
            metalness: b,
            roughness: c,
            normal: d,
            view_direction: e,
            emissive: f,
            environment: Some(a),
            occlusion: None,
        };
        assert_eq!(
            pbr.children(),
            SmallVec::<NodeId, 8>::from([a, b, c, d, e, f, a])
        );

        // Skinning: 6 named
        let skinning = Node::Skinning {
            bind_matrix: a,
            bind_matrix_inverse: b,
            bone_matrices: c,
            skin_weight: d,
            skin_index: e,
            input: f,
            is_normal: false,
        };
        assert_eq!(
            skinning.children(),
            SmallVec::<NodeId, 8>::from([a, b, c, d, e, f])
        );

        // Morph: input + targets + influences
        let morph = Node::Morph {
            input: a,
            targets: SmallVec::<NodeId, 4>::from([b, c]),
            influences: d,
        };
        assert_eq!(morph.children(), SmallVec::<NodeId, 8>::from([a, b, c, d]));

        // Call: args
        let call = Node::Call {
            function: FunctionId::new(0),
            args: vec![a, b, c],
        };
        assert_eq!(call.children(), SmallVec::<NodeId, 8>::from([a, b, c]));
    }

    // === Swizzle ===

    #[test]
    fn test_node_swizzle() {
        let mut arena = NodeArena::new();
        let v3 = arena.insert(Node::Vec3([1.0, 2.0, 3.0]));

        let sw_xy = arena.insert(Node::Swizzle {
            input: v3,
            mask: SwizzleMask::XY,
        });
        let sw_xyz = arena.insert(Node::Swizzle {
            input: v3,
            mask: SwizzleMask::XYZ,
        });
        let sw_x = arena.insert(Node::Swizzle {
            input: v3,
            mask: SwizzleMask::X,
        });
        let sw_rgba = arena.insert(Node::Swizzle {
            input: v3,
            mask: SwizzleMask::RGBA,
        });

        assert_eq!(arena.node_type(sw_xy), Ok(NodeType::Vec2));
        assert_eq!(arena.node_type(sw_xyz), Ok(NodeType::Vec3));
        assert_eq!(arena.node_type(sw_x), Ok(NodeType::Float));
        assert_eq!(arena.node_type(sw_rgba), Ok(NodeType::Vec4));
    }

    #[test]
    fn test_node_swizzle_int_vector() {
        let mut arena = NodeArena::new();
        // ConstructVec2 is always a float vec2 (its inputs are converted),
        // so swizzling it yields float components.
        let iv = arena.insert(Node::Int(1));
        let v2 = arena.insert(Node::ConstructVec2 { x: iv, y: iv });
        let sw = arena.insert(Node::Swizzle {
            input: v2,
            mask: SwizzleMask::X,
        });
        assert_eq!(arena.node_type(sw), Ok(NodeType::Float));

        // Swizzling a float vec4 with a 2-component mask yields vec2.
        let v4 = arena.insert(Node::Vec4([1.0; 4]));
        let sw2 = arena.insert(Node::Swizzle {
            input: v4,
            mask: SwizzleMask::XY,
        });
        assert_eq!(arena.node_type(sw2), Ok(NodeType::Vec2));
    }

    // === Constructors ===

    #[test]
    fn test_node_constructors() {
        let mut arena = NodeArena::new();
        let a = arena.insert(Node::Float(1.0));
        let b = arena.insert(Node::Float(2.0));
        let c = arena.insert(Node::Float(3.0));
        let d = arena.insert(Node::Float(4.0));

        let v2 = arena.insert(Node::ConstructVec2 { x: a, y: b });
        let v3 = arena.insert(Node::ConstructVec3 { x: a, y: b, z: c });
        let v4 = arena.insert(Node::ConstructVec4 {
            x: a,
            y: b,
            z: c,
            w: d,
        });
        let m3 = arena.insert(Node::ConstructMat3 {
            columns: [v3, v3, v3],
        });
        let m4 = arena.insert(Node::ConstructMat4 {
            columns: [v4, v4, v4, v4],
        });

        assert_eq!(arena.node_type(v2), Ok(NodeType::Vec2));
        assert_eq!(arena.node_type(v3), Ok(NodeType::Vec3));
        assert_eq!(arena.node_type(v4), Ok(NodeType::Vec4));
        assert_eq!(arena.node_type(m3), Ok(NodeType::Mat3));
        assert_eq!(arena.node_type(m4), Ok(NodeType::Mat4));
    }

    // === Arithmetic ===

    #[test]
    fn test_node_arithmetic() {
        let mut arena = NodeArena::new();
        let a = arena.insert(Node::Float(1.0));
        let b = arena.insert(Node::Float(2.0));

        let ops = [
            arena.insert(Node::Add(a, b)),
            arena.insert(Node::Sub(a, b)),
            arena.insert(Node::Mul(a, b)),
            arena.insert(Node::Div(a, b)),
            arena.insert(Node::Mod(a, b)),
            arena.insert(Node::Pow(a, b)),
            arena.insert(Node::Min(a, b)),
            arena.insert(Node::Max(a, b)),
            arena.insert(Node::Step(a, b)),
            arena.insert(Node::Atan2(a, b)),
            arena.insert(Node::Distance(a, b)),
            arena.insert(Node::Reflect(a, b)),
        ];
        for op in ops {
            assert_eq!(arena.node_type(op), Ok(NodeType::Float));
        }

        let smooth = arena.insert(Node::SmoothStep {
            edge0: a,
            edge1: b,
            x: a,
        });
        assert_eq!(arena.node_type(smooth), Ok(NodeType::Float));
    }

    #[test]
    fn test_node_unary() {
        let mut arena = NodeArena::new();
        let v3 = arena.insert(Node::Vec3([1.0; 3]));

        let ops = [
            arena.insert(Node::Abs(v3)),
            arena.insert(Node::Sign(v3)),
            arena.insert(Node::Floor(v3)),
            arena.insert(Node::Ceil(v3)),
            arena.insert(Node::Fract(v3)),
            arena.insert(Node::Round(v3)),
            arena.insert(Node::Sin(v3)),
            arena.insert(Node::Cos(v3)),
            arena.insert(Node::Tan(v3)),
            arena.insert(Node::Asin(v3)),
            arena.insert(Node::Acos(v3)),
            arena.insert(Node::Atan(v3)),
            arena.insert(Node::Sinh(v3)),
            arena.insert(Node::Cosh(v3)),
            arena.insert(Node::Tanh(v3)),
            arena.insert(Node::Exp(v3)),
            arena.insert(Node::Exp2(v3)),
            arena.insert(Node::Log(v3)),
            arena.insert(Node::Log2(v3)),
            arena.insert(Node::Sqrt(v3)),
            arena.insert(Node::Inversesqrt(v3)),
            arena.insert(Node::Normalize(v3)),
        ];
        for op in ops {
            assert_eq!(arena.node_type(op), Ok(NodeType::Vec3));
        }
    }

    #[test]
    fn test_node_matrix_ops() {
        let mut arena = NodeArena::new();
        let m3 = arena.insert(Node::Mat3([1.0; 9]));
        let m4 = arena.insert(Node::Mat4([1.0; 16]));
        let v3 = arena.insert(Node::Vec3([1.0; 3]));
        let v4 = arena.insert(Node::Vec4([1.0; 4]));

        let mv3 = arena.insert(Node::Mat3MulVec3 { m: m3, v: v3 });
        let mv4 = arena.insert(Node::Mat4MulVec4 { m: m4, v: v4 });
        let mm44 = arena.insert(Node::Mat4MulMat4 { a: m4, b: m4 });
        let mm43 = arena.insert(Node::Mat4MulMat3 { a: m4, b: m3 });
        let mm33 = arena.insert(Node::Mat3MulMat3 { a: m3, b: m3 });
        let inv = arena.insert(Node::InverseMat4(m4));
        let tr = arena.insert(Node::TransposeMat4(m4));
        let det = arena.insert(Node::DeterminantMat4(m4));
        let to3 = arena.insert(Node::Mat4ToMat3(m4));

        assert_eq!(arena.node_type(mv3), Ok(NodeType::Vec3));
        assert_eq!(arena.node_type(mv4), Ok(NodeType::Vec4));
        assert_eq!(arena.node_type(mm44), Ok(NodeType::Mat4));
        assert_eq!(arena.node_type(mm43), Ok(NodeType::Mat4));
        assert_eq!(arena.node_type(mm33), Ok(NodeType::Mat3));
        assert_eq!(arena.node_type(inv), Ok(NodeType::Mat4));
        assert_eq!(arena.node_type(tr), Ok(NodeType::Mat4));
        assert_eq!(arena.node_type(det), Ok(NodeType::Float));
        assert_eq!(arena.node_type(to3), Ok(NodeType::Mat3));
    }

    #[test]
    fn test_node_refract() {
        let mut arena = NodeArena::new();
        let v3 = arena.insert(Node::Vec3([1.0; 3]));
        let eta = arena.insert(Node::Float(1.5));
        let refract = arena.insert(Node::Refract {
            input: v3,
            normal: v3,
            eta,
        });
        assert_eq!(arena.node_type(refract), Ok(NodeType::Vec3));
        assert_eq!(
            arena[refract].children(),
            SmallVec::<NodeId, 8>::from([v3, v3, eta])
        );
    }

    // === Texture ===

    #[test]
    fn test_node_texture() {
        let mut arena = NodeArena::new();
        let tex = arena.insert(Node::Uv { channel: 0 });
        let uv = arena.insert(Node::Uv { channel: 0 });
        let sampler = arena.insert(Node::Float(0.0));

        let sample = arena.insert(Node::TextureSample {
            texture: tex,
            uv,
            sampler: Some(sampler),
        });
        let sample_none = arena.insert(Node::TextureSample {
            texture: tex,
            uv,
            sampler: None,
        });
        let level = arena.insert(Node::TextureSampleLevel {
            texture: tex,
            uv,
            level: sampler,
        });
        let bias = arena.insert(Node::TextureSampleBias {
            texture: tex,
            uv,
            bias: sampler,
        });
        let load = arena.insert(Node::TextureLoad {
            texture: tex,
            coord: uv,
        });

        for id in [sample, sample_none, level, bias, load] {
            assert_eq!(arena.node_type(id), Ok(NodeType::Vec4));
        }
        assert_eq!(
            arena[sample].children(),
            SmallVec::<NodeId, 8>::from([tex, uv, sampler])
        );
        assert_eq!(
            arena[sample_none].children(),
            SmallVec::<NodeId, 8>::from([tex, uv])
        );
    }

    // === NodeExpr alias ===

    #[test]
    fn test_node_expr_alias() {
        fn assert_same_type<T>(_: T, _: T) {}
        let node: Node = Node::Float(1.0);
        let expr: NodeExpr = Node::Float(1.0);
        assert_same_type(node, expr);
    }

    #[test]
    fn test_node_id_display() {
        assert_eq!(NodeId(42).to_string(), "NodeId(42)");
        assert_eq!(NodeId::new(0).index(), 0);
        assert_eq!(NodeId::new(7).as_usize(), 7);
    }

    #[test]
    fn test_node_error_display() {
        assert_eq!(
            NodeError::OutOfBounds(5, 3).to_string(),
            "node index 5 is out of bounds (arena len 3)"
        );
        assert_eq!(
            NodeError::CycleDetected(7).to_string(),
            "cycle detected in node graph at node 7"
        );
    }
}
