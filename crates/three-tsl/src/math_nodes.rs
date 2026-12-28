//! Math nodes for `three-tsl` — a 1:1 Rust port of the mathematical half of
//! Three.js **r188**'s TSL node library.
//!
//! # Upstream map
//!
//! | Upstream (r188) | Rust |
//! | --- | --- |
//! | `src/nodes/math/MathNode.js` | unary / binary / ternary math below |
//! | `src/nodes/math/OperatorNode.js` | [`add`], [`sub`], [`mul`], [`div`], [`mod_`], … |
//! | `src/nodes/math/ConditionalNode.js` | [`select`], [`if_`] |
//! | `src/nodes/math/Hash.js` | [`hash`] (PCG hash) |
//! | `src/nodes/math/TriNoise3D.js` | [`tri_noise_3d`] |
//! | `src/nodes/math/MathUtils.js` | [`orthonormal_basis`], [`parabola`], [`gain`], [`pcurve`], [`sinc`] |
//! | `examples/jsm/tsl/math/curlNoise.js` | [`snoise`], [`snoise_vec3`] (Ashima simplex 3D) |
//! | `examples/jsm/math/ImprovedNoise.js` | [`perlin_noise`] (gradient Perlin) |
//! | `src/nodes/accessors/Normal.js`, `Tangent.js`, `Bitangent.js` | [`transform_normal`], [`transform_direction`], [`bitangent`] |
//!
//! # Arena convention (contract note)
//!
//! CONTRACTS.md §9.2 writes the builder surface without an arena
//! (`pub fn float(v: f32) -> NodeId`).  In this crate every node constructor
//! takes `&mut NodeArena` as its first argument and returns the allocated
//! [`NodeId`] — the same convention used by [`crate::accessors`] and every
//! other node module.  This is a deliberate, crate-wide deviation from the
//! literal contract text: `NodeId` is a dense index into a `NodeArena`, so the
//! arena has to be available at construction time.  The free functions below
//! are the canonical surface; [`NodeMath`] and the [`std::ops`] impls are
//! provided for ergonomic chaining and allocate into a thread-local global
//! arena (see [`with_global_arena`]).
//!
//! # Completeness notes
//!
//! * Every function maps onto a frozen `Node` variant from CONTRACTS.md §9.1.
//!   Where the contract has no variant (comparisons, `dFdx`, `all`/`any`,
//!   bitwise ops, `mat3` inverse/transpose) the operation is either composed
//!   from existing variants or omitted and documented.
//! * Swizzles are built from canonical single-component [`SwizzleMask`]s and
//!   [`Node::ConstructVec2`]/[`Node::ConstructVec3`]/[`Node::ConstructVec4`]
//!   so that the emitted WGSL does not depend on the emitter supporting
//!   `SwizzleMask::Custom`.
//! * [`refract`] and [`faceforward`] are composed from arithmetic + [`step`]
//!   (the `Node::Refract` variant exists but is not yet emitted by
//!   `crate::wgsl`).
//!
//! # Example
//!
//! ```ignore
//! let mut arena = NodeArena::new();
//! let a = vec3(&mut arena, 1.0, 2.0, 3.0);
//! let b = vec3(&mut arena, 4.0, 5.0, 6.0);
//! let n = normalize(&mut arena, add(&mut arena, a, b));
//! ```

use std::cell::RefCell;

use three_math::Color;

use crate::node::{Node, NodeArena, NodeId};
use crate::types::SwizzleMask;

// ============================================================================
// Private node-construction macros
// ============================================================================
//
// `&mut NodeArena` is not `Copy`, so `add(arena, add(arena, a, b), c)` would
// borrow the arena twice.  Each macro binds its operands to locals *before*
// touching the arena, which makes arbitrarily deep nesting legal.  This mirrors
// the macros in `fog_nodes.rs`.

macro_rules! n_unary {
    ($arena:ident, $variant:ident, $a:expr) => {{
        let a = $a;
        $arena.insert(Node::$variant(a))
    }};
}

macro_rules! n_binary {
    ($arena:ident, $variant:ident, $a:expr, $b:expr) => {{
        let a = $a;
        let b = $b;
        $arena.insert(Node::$variant(a, b))
    }};
}

macro_rules! n_smoothstep {
    ($arena:ident, $edge0:expr, $edge1:expr, $x:expr) => {{
        let edge0 = $edge0;
        let edge1 = $edge1;
        let x = $x;
        $arena.insert(Node::SmoothStep { edge0, edge1, x })
    }};
}

macro_rules! n_swizzle {
    ($arena:ident, $input:expr, $mask:expr) => {{
        let input = $input;
        let mask = $mask;
        $arena.insert(Node::Swizzle { input, mask })
    }};
}

// ============================================================================
// Global arena (operator overloading)
// ============================================================================
//
// `impl Add for NodeId` cannot take an arena argument, so operator expressions
// are allocated into a thread-local global arena.  Use [`with_global_arena`] to
// inspect or drain it.  Arena-based construction (the free functions above) is
// unaffected.

thread_local! {
    /// Thread-local arena backing the [`std::ops`] impls and [`NodeMath`].
    static GLOBAL_ARENA: RefCell<NodeArena> = RefCell::new(NodeArena::new());
}

/// Runs `f` with mutable access to the thread-local global node arena that
/// backs operator overloading and [`NodeMath`].
///
/// # Example
///
/// ```ignore
/// let c = a + b; // allocated in the global arena
/// let node = with_global_arena(|arena| arena.get(c).copied());
/// ```
pub fn with_global_arena<T>(f: impl FnOnce(&mut NodeArena) -> T) -> T {
    GLOBAL_ARENA.with(|arena| f(&mut arena.borrow_mut()))
}

/// Returns the number of nodes currently allocated in the global arena.
#[must_use]
pub fn global_arena_len() -> usize {
    GLOBAL_ARENA.with(|arena| arena.borrow().len())
}

/// Drains the global arena, returning its nodes and leaving it empty.
///
/// The returned [`NodeId`]s remain valid for the returned [`NodeArena`].
#[must_use]
pub fn drain_global_arena() -> NodeArena {
    GLOBAL_ARENA.with(|arena| std::mem::take(&mut *arena.borrow_mut()))
}

/// Allocates `node` into the thread-local global arena.
fn mint_global(node: Node) -> NodeId {
    GLOBAL_ARENA.with(|arena| arena.borrow_mut().insert(node))
}

/// Allocates a float literal into the global arena.
fn float_global(v: f32) -> NodeId {
    mint_global(Node::Float(v))
}

// ============================================================================
// `NodeValue` — ergonomic literal / handle conversion
// ============================================================================

/// A value that can be converted into a [`NodeId`] inside an arena.
///
/// Implemented for [`NodeId`] (identity) and the scalar literal types.  This
/// lets constructors such as [`vec3`] accept a mix of handles and literals:
///
/// ```ignore
/// let v = vec3(&mut arena, position, 0.0, 0.0);
/// ```
///
/// Note: unconstrained float literals default to `f64` in generic position, so
/// [`NodeValue`] is implemented for `f64` as well (converted with `as f32`).
pub trait NodeValue {
    /// Converts `self` into a [`NodeId`], allocating literals into `arena`.
    fn into_node(self, arena: &mut NodeArena) -> NodeId;
}

impl NodeValue for NodeId {
    #[inline]
    fn into_node(self, _arena: &mut NodeArena) -> NodeId {
        self
    }
}

impl NodeValue for f32 {
    #[inline]
    fn into_node(self, arena: &mut NodeArena) -> NodeId {
        float(arena, self)
    }
}

impl NodeValue for f64 {
    #[inline]
    fn into_node(self, arena: &mut NodeArena) -> NodeId {
        float(arena, self as f32)
    }
}

impl NodeValue for i32 {
    #[inline]
    fn into_node(self, arena: &mut NodeArena) -> NodeId {
        int(arena, self)
    }
}

impl NodeValue for u32 {
    #[inline]
    fn into_node(self, arena: &mut NodeArena) -> NodeId {
        uint(arena, self)
    }
}

impl NodeValue for bool {
    #[inline]
    fn into_node(self, arena: &mut NodeArena) -> NodeId {
        bool_node(arena, self)
    }
}

// ============================================================================
// Literals & constructors
// ============================================================================

/// Allocates a 32-bit float literal.  Upstream: `float(x)` in `TSLCore.js`.
#[must_use]
pub fn float(arena: &mut NodeArena, v: f32) -> NodeId {
    arena.insert(Node::Float(v))
}

/// Allocates a 32-bit signed integer literal.  Upstream: `int(x)`.
#[must_use]
pub fn int(arena: &mut NodeArena, v: i32) -> NodeId {
    arena.insert(Node::Int(v))
}

/// Allocates a 32-bit unsigned integer literal.  Upstream: `uint(x)`.
#[must_use]
pub fn uint(arena: &mut NodeArena, v: u32) -> NodeId {
    arena.insert(Node::UInt(v))
}

/// Allocates a boolean literal.  Upstream: `bool(x)`.
#[must_use]
pub fn bool_node(arena: &mut NodeArena, v: bool) -> NodeId {
    arena.insert(Node::Bool(v))
}

/// Constructs a `vec2` from two [`NodeValue`]s.  Upstream: `vec2(x, y)`.
#[must_use]
pub fn vec2<X, Y>(arena: &mut NodeArena, x: X, y: Y) -> NodeId
where
    X: NodeValue,
    Y: NodeValue,
{
    let x = x.into_node(arena);
    let y = y.into_node(arena);
    arena.insert(Node::ConstructVec2 { x, y })
}

/// Constructs a `vec3` from three [`NodeValue`]s.  Upstream: `vec3(x, y, z)`.
#[must_use]
pub fn vec3<X, Y, Z>(arena: &mut NodeArena, x: X, y: Y, z: Z) -> NodeId
where
    X: NodeValue,
    Y: NodeValue,
    Z: NodeValue,
{
    let x = x.into_node(arena);
    let y = y.into_node(arena);
    let z = z.into_node(arena);
    arena.insert(Node::ConstructVec3 { x, y, z })
}

/// Constructs a `vec4` from four [`NodeValue`]s.  Upstream: `vec4(x, y, z, w)`.
#[must_use]
pub fn vec4<X, Y, Z, W>(arena: &mut NodeArena, x: X, y: Y, z: Z, w: W) -> NodeId
where
    X: NodeValue,
    Y: NodeValue,
    Z: NodeValue,
    W: NodeValue,
{
    let x = x.into_node(arena);
    let y = y.into_node(arena);
    let z = z.into_node(arena);
    let w = w.into_node(arena);
    arena.insert(Node::ConstructVec4 { x, y, z, w })
}

/// Constructs a `vec2` from two scalar [`NodeId`]s.  Upstream: `vec2(x, y)`.
#[must_use]
pub fn construct_vec2(arena: &mut NodeArena, x: NodeId, y: NodeId) -> NodeId {
    arena.insert(Node::ConstructVec2 { x, y })
}

/// Constructs a `vec3` from three scalar [`NodeId`]s.
#[must_use]
pub fn construct_vec3(arena: &mut NodeArena, x: NodeId, y: NodeId, z: NodeId) -> NodeId {
    arena.insert(Node::ConstructVec3 { x, y, z })
}

/// Constructs a `vec4` from four scalar [`NodeId`]s.
#[must_use]
pub fn construct_vec4(arena: &mut NodeArena, x: NodeId, y: NodeId, z: NodeId, w: NodeId) -> NodeId {
    arena.insert(Node::ConstructVec4 { x, y, z, w })
}

/// Constructs a `vec4` from a `vec3` and a scalar `w`: `vec4(v.xyz, w)`.
/// Upstream: `vec4(vec3, w)`.
#[must_use]
pub fn vec4_from_vec3(arena: &mut NodeArena, v: NodeId, w: NodeId) -> NodeId {
    let x = swz(arena, v, 0);
    let y = swz(arena, v, 1);
    let z = swz(arena, v, 2);
    arena.insert(Node::ConstructVec4 { x, y, z, w })
}

/// Constructs a `vec3` from a `vec2` and a scalar `z`: `vec3(v.xy, z)`.
#[must_use]
pub fn vec3_from_vec2(arena: &mut NodeArena, v: NodeId, z: NodeId) -> NodeId {
    let x = swz(arena, v, 0);
    let y = swz(arena, v, 1);
    arena.insert(Node::ConstructVec3 { x, y, z })
}

/// Allocates a `mat3` literal (column-major, 9 elements).  Upstream: `mat3(...)`.
#[must_use]
pub fn mat3(arena: &mut NodeArena, m: [f32; 9]) -> NodeId {
    arena.insert(Node::Mat3(m))
}

/// Allocates a `mat4` literal (column-major, 16 elements).  Upstream: `mat4(...)`.
#[must_use]
pub fn mat4(arena: &mut NodeArena, m: [f32; 16]) -> NodeId {
    arena.insert(Node::Mat4(m))
}

/// Constructs a `mat3` from three column vectors.  Upstream: `mat3(c0, c1, c2)`.
#[must_use]
pub fn mat3_cols(arena: &mut NodeArena, c0: NodeId, c1: NodeId, c2: NodeId) -> NodeId {
    arena.insert(Node::ConstructMat3 {
        columns: [c0, c1, c2],
    })
}

/// Constructs a `mat4` from four column vectors.  Upstream: `mat4(c0, c1, c2, c3)`.
#[must_use]
pub fn mat4_cols(arena: &mut NodeArena, c0: NodeId, c1: NodeId, c2: NodeId, c3: NodeId) -> NodeId {
    arena.insert(Node::ConstructMat4 {
        columns: [c0, c1, c2, c3],
    })
}

/// Allocates a [`Color`] literal.  Upstream: `color(r, g, b)`.
///
/// Maps to `Node::Color(Color)` (the tuple-variant literal); the `color()`
/// *accessor* is the separate `Node::ColorConvert` variant in `node.rs`.
#[must_use]
pub fn color_literal(arena: &mut NodeArena, c: Color) -> NodeId {
    arena.insert(Node::Color(c))
}

/// Allocates an RGB color literal from three components.
#[must_use]
pub fn color_rgb(arena: &mut NodeArena, r: f32, g: f32, b: f32) -> NodeId {
    color_literal(arena, Color::new_rgb(r, g, b))
}

// ============================================================================
// Constants (MathNode.js)
// ============================================================================

/// Returns the node `PI` (`Math.PI`).  Upstream: `PI` in `MathNode.js`.
#[must_use]
pub fn pi(arena: &mut NodeArena) -> NodeId {
    float(arena, std::f32::consts::PI)
}

/// Returns the node `2 * PI`.  Upstream: `TWO_PI`.
#[must_use]
pub fn two_pi(arena: &mut NodeArena) -> NodeId {
    float(arena, std::f32::consts::PI * 2.0)
}

/// Returns the node `PI / 2`.  Upstream: `HALF_PI`.
#[must_use]
pub fn half_pi(arena: &mut NodeArena) -> NodeId {
    float(arena, std::f32::consts::PI * 0.5)
}

/// Returns the node `1e-6` (floating-point epsilon).  Upstream: `EPSILON`.
#[must_use]
pub fn epsilon(arena: &mut NodeArena) -> NodeId {
    float(arena, 1e-6)
}

/// Returns the node `1e6` (stand-in for infinity).  Upstream: `INFINITY`.
#[must_use]
pub fn infinity_node(arena: &mut NodeArena) -> NodeId {
    float(arena, 1e6)
}

// ============================================================================
// Swizzles
// ============================================================================

/// Allocates a [`Node::Swizzle`] with an explicit [`SwizzleMask`].
///
/// Prefer canonical masks (`X`, `Y`, `Z`, `W`, `XY`, `XZ`, `YZ`, `XYZ`,
/// `XYZW`, `RGB`, `RGBA`); non-canonical sequences are emulated with
/// [`construct_vec2`]/[`construct_vec3`]/[`construct_vec4`] internally so the
/// emitted WGSL never depends on `SwizzleMask::Custom`.
#[must_use]
pub fn swizzle(arena: &mut NodeArena, input: NodeId, mask: SwizzleMask) -> NodeId {
    n_swizzle!(arena, input, mask)
}

/// Returns the single component `c` (`0..=3`) of `input` as a scalar.
fn swz(arena: &mut NodeArena, input: NodeId, c: u8) -> NodeId {
    let mask = match c {
        0 => SwizzleMask::X,
        1 => SwizzleMask::Y,
        2 => SwizzleMask::Z,
        _ => SwizzleMask::W,
    };
    n_swizzle!(arena, input, mask)
}

/// Builds a `vec2` from two components of `input`.
#[must_use]
pub fn swz2(arena: &mut NodeArena, input: NodeId, c0: u8, c1: u8) -> NodeId {
    let a = swz(arena, input, c0);
    let b = swz(arena, input, c1);
    arena.insert(Node::ConstructVec2 { x: a, y: b })
}

/// Builds a `vec3` from three components of `input`.
fn swz3(arena: &mut NodeArena, input: NodeId, c0: u8, c1: u8, c2: u8) -> NodeId {
    let a = swz(arena, input, c0);
    let b = swz(arena, input, c1);
    let c = swz(arena, input, c2);
    arena.insert(Node::ConstructVec3 { x: a, y: b, z: c })
}

/// Builds a `vec4` from four components of `input`.
fn swz4(arena: &mut NodeArena, input: NodeId, c0: u8, c1: u8, c2: u8, c3: u8) -> NodeId {
    let a = swz(arena, input, c0);
    let b = swz(arena, input, c1);
    let c = swz(arena, input, c2);
    let d = swz(arena, input, c3);
    arena.insert(Node::ConstructVec4 {
        x: a,
        y: b,
        z: c,
        w: d,
    })
}

// ============================================================================
// Unary math (MathNode.js — one input)
// ============================================================================

/// `abs(x)`.  Upstream: `MathNode.ABS`.
#[must_use]
pub fn abs(arena: &mut NodeArena, x: NodeId) -> NodeId {
    n_unary!(arena, Abs, x)
}

/// `sign(x)`.  Upstream: `MathNode.SIGN`.
#[must_use]
pub fn sign(arena: &mut NodeArena, x: NodeId) -> NodeId {
    n_unary!(arena, Sign, x)
}

/// `floor(x)`.  Upstream: `MathNode.FLOOR`.
#[must_use]
pub fn floor(arena: &mut NodeArena, x: NodeId) -> NodeId {
    n_unary!(arena, Floor, x)
}

/// `ceil(x)`.  Upstream: `MathNode.CEIL`.
#[must_use]
pub fn ceil(arena: &mut NodeArena, x: NodeId) -> NodeId {
    n_unary!(arena, Ceil, x)
}

/// `fract(x)`.  Upstream: `MathNode.FRACT`.
#[must_use]
pub fn fract(arena: &mut NodeArena, x: NodeId) -> NodeId {
    n_unary!(arena, Fract, x)
}

/// `round(x)`.  Upstream: `MathNode.ROUND`.
#[must_use]
pub fn round(arena: &mut NodeArena, x: NodeId) -> NodeId {
    n_unary!(arena, Round, x)
}

/// `sin(x)`.  Upstream: `MathNode.SIN`.
#[must_use]
pub fn sin(arena: &mut NodeArena, x: NodeId) -> NodeId {
    n_unary!(arena, Sin, x)
}

/// `cos(x)`.  Upstream: `MathNode.COS`.
#[must_use]
pub fn cos(arena: &mut NodeArena, x: NodeId) -> NodeId {
    n_unary!(arena, Cos, x)
}

/// `tan(x)`.  Upstream: `MathNode.TAN`.
#[must_use]
pub fn tan(arena: &mut NodeArena, x: NodeId) -> NodeId {
    n_unary!(arena, Tan, x)
}

/// `asin(x)`.  Upstream: `MathNode.ASIN`.
#[must_use]
pub fn asin(arena: &mut NodeArena, x: NodeId) -> NodeId {
    n_unary!(arena, Asin, x)
}

/// `acos(x)`.  Upstream: `MathNode.ACOS`.
#[must_use]
pub fn acos(arena: &mut NodeArena, x: NodeId) -> NodeId {
    n_unary!(arena, Acos, x)
}

/// `atan(x)`.  Upstream: `MathNode.ATAN` (one-argument form).
#[must_use]
pub fn atan(arena: &mut NodeArena, x: NodeId) -> NodeId {
    n_unary!(arena, Atan, x)
}

/// `sinh(x)`.  Upstream: `MathNode.SINH`.
#[must_use]
pub fn sinh(arena: &mut NodeArena, x: NodeId) -> NodeId {
    n_unary!(arena, Sinh, x)
}

/// `cosh(x)`.  Upstream: `MathNode.COSH`.
#[must_use]
pub fn cosh(arena: &mut NodeArena, x: NodeId) -> NodeId {
    n_unary!(arena, Cosh, x)
}

/// `tanh(x)`.  Upstream: `MathNode.TANH`.
#[must_use]
pub fn tanh(arena: &mut NodeArena, x: NodeId) -> NodeId {
    n_unary!(arena, Tanh, x)
}

/// `exp(x)`.  Upstream: `MathNode.EXP`.
#[must_use]
pub fn exp(arena: &mut NodeArena, x: NodeId) -> NodeId {
    n_unary!(arena, Exp, x)
}

/// `exp2(x)`.  Upstream: `MathNode.EXP2`.
#[must_use]
pub fn exp2(arena: &mut NodeArena, x: NodeId) -> NodeId {
    n_unary!(arena, Exp2, x)
}

/// `log(x)`.  Upstream: `MathNode.LOG`.
#[must_use]
pub fn log(arena: &mut NodeArena, x: NodeId) -> NodeId {
    n_unary!(arena, Log, x)
}

/// `log2(x)`.  Upstream: `MathNode.LOG2`.
#[must_use]
pub fn log2(arena: &mut NodeArena, x: NodeId) -> NodeId {
    n_unary!(arena, Log2, x)
}

/// `sqrt(x)`.  Upstream: `MathNode.SQRT`.
#[must_use]
pub fn sqrt(arena: &mut NodeArena, x: NodeId) -> NodeId {
    n_unary!(arena, Sqrt, x)
}

/// `inversesqrt(x)`.  Upstream: `MathNode.INVERSE_SQRT`.
#[must_use]
pub fn inversesqrt(arena: &mut NodeArena, x: NodeId) -> NodeId {
    n_unary!(arena, Inversesqrt, x)
}

/// `normalize(x)`.  Upstream: `MathNode.NORMALIZE`.
#[must_use]
pub fn normalize(arena: &mut NodeArena, x: NodeId) -> NodeId {
    n_unary!(arena, Normalize, x)
}

/// `length(x)`.  Upstream: `MathNode.LENGTH`.
#[must_use]
pub fn length(arena: &mut NodeArena, x: NodeId) -> NodeId {
    n_unary!(arena, Length, x)
}

/// `lengthSq(x) = dot(x, x)`.  Upstream: `lengthSq` in `MathNode.js`.
#[must_use]
pub fn length_sq(arena: &mut NodeArena, x: NodeId) -> NodeId {
    dot(arena, x, x)
}

/// `-x`, composed as `0 - x`.  Upstream: `MathNode.NEGATE`.
#[must_use]
pub fn negate(arena: &mut NodeArena, x: NodeId) -> NodeId {
    n_binary!(arena, Sub, float(arena, 0.0), x)
}

/// `1 - x`.  Upstream: `MathNode.ONE_MINUS`.
#[must_use]
pub fn one_minus(arena: &mut NodeArena, x: NodeId) -> NodeId {
    n_binary!(arena, Sub, float(arena, 1.0), x)
}

/// `1 / x`.  Upstream: `MathNode.RECIPROCAL`.
#[must_use]
pub fn reciprocal(arena: &mut NodeArena, x: NodeId) -> NodeId {
    n_binary!(arena, Div, float(arena, 1.0), x)
}

/// `trunc(x) = sign(x) * floor(abs(x))`.  Upstream: `MathNode.TRUNC`.
#[must_use]
pub fn trunc(arena: &mut NodeArena, x: NodeId) -> NodeId {
    let s = sign(arena, x);
    let a = abs(arena, x);
    let f = floor(arena, a);
    mul(arena, s, f)
}

/// `radians(x) = x * PI / 180`.  Upstream: `MathNode.RADIANS`.
#[must_use]
pub fn radians(arena: &mut NodeArena, x: NodeId) -> NodeId {
    let k = float(arena, std::f32::consts::PI / 180.0);
    mul(arena, x, k)
}

/// `degrees(x) = x * 180 / PI`.  Upstream: `MathNode.DEGREES`.
#[must_use]
pub fn degrees(arena: &mut NodeArena, x: NodeId) -> NodeId {
    let k = float(arena, 180.0 / std::f32::consts::PI);
    mul(arena, x, k)
}

/// `clamp(x, 0, 1)`.  Upstream: `saturate` in `MathNode.js`.
#[must_use]
pub fn saturate(arena: &mut NodeArena, x: NodeId) -> NodeId {
    let lo = float(arena, 0.0);
    let hi = float(arena, 1.0);
    clamp(arena, x, lo, hi)
}

/// `cbrt(x) = sign(x) * pow(abs(x), 1/3)`.  Upstream: `cbrt` in `MathNode.js`.
#[must_use]
pub fn cbrt(arena: &mut NodeArena, x: NodeId) -> NodeId {
    let s = sign(arena, x);
    let a = abs(arena, x);
    let k = float(arena, 1.0 / 3.0);
    let p = pow(arena, a, k);
    mul(arena, s, p)
}

/// `x * x`.  Upstream: `pow2` in `MathNode.js`.
#[must_use]
pub fn pow2(arena: &mut NodeArena, x: NodeId) -> NodeId {
    mul(arena, x, x)
}

/// `x * x * x`.  Upstream: `pow3` in `MathNode.js`.
#[must_use]
pub fn pow3(arena: &mut NodeArena, x: NodeId) -> NodeId {
    let x2 = mul(arena, x, x);
    mul(arena, x2, x)
}

/// `x^4`.  Upstream: `pow4` in `MathNode.js`.
#[must_use]
pub fn pow4(arena: &mut NodeArena, x: NodeId) -> NodeId {
    let x2 = mul(arena, x, x);
    mul(arena, x2, x2)
}

/// `asinh(x) = log(x + sqrt(x^2 + 1))`.  Upstream: `MathNode.ASINH`.
#[must_use]
pub fn asinh(arena: &mut NodeArena, x: NodeId) -> NodeId {
    let x2 = mul(arena, x, x);
    let one = float(arena, 1.0);
    let sum = add(arena, x2, one);
    let s = sqrt(arena, sum);
    let total = add(arena, x, s);
    log(arena, total)
}

/// `acosh(x) = log(x + sqrt(x^2 - 1))`.  Upstream: `MathNode.ACOSH`.
#[must_use]
pub fn acosh(arena: &mut NodeArena, x: NodeId) -> NodeId {
    let x2 = mul(arena, x, x);
    let one = float(arena, 1.0);
    let diff = sub(arena, x2, one);
    let s = sqrt(arena, diff);
    let total = add(arena, x, s);
    log(arena, total)
}

/// `atanh(x) = 0.5 * log((1 + x) / (1 - x))`.  Upstream: `MathNode.ATANH`.
#[must_use]
pub fn atanh(arena: &mut NodeArena, x: NodeId) -> NodeId {
    let one = float(arena, 1.0);
    let num = add(arena, one, x);
    let den = sub(arena, one, x);
    let q = div(arena, num, den);
    let l = log(arena, q);
    let half = float(arena, 0.5);
    mul(arena, half, l)
}

/// `transpose(m)` for a `mat4`.  Upstream: `MathNode.TRANSPOSE`.
#[must_use]
pub fn transpose_mat4(arena: &mut NodeArena, m: NodeId) -> NodeId {
    n_unary!(arena, TransposeMat4, m)
}

/// `determinant(m)` for a `mat4`.  Upstream: `MathNode.DETERMINANT`.
#[must_use]
pub fn determinant_mat4(arena: &mut NodeArena, m: NodeId) -> NodeId {
    n_unary!(arena, DeterminantMat4, m)
}

/// `inverse(m)` for a `mat4` (adjugate / determinant).  Upstream: `MathNode.INVERSE`.
#[must_use]
pub fn inverse_mat4(arena: &mut NodeArena, m: NodeId) -> NodeId {
    n_unary!(arena, InverseMat4, m)
}

/// Extracts the upper-left `mat3` of a `mat4`.  Upstream: `mat3(m)` / `Mat4ToMat3`.
#[must_use]
pub fn mat4_to_mat3(arena: &mut NodeArena, m: NodeId) -> NodeId {
    n_unary!(arena, Mat4ToMat3, m)
}

/// Converts `x` to `float`.  Upstream: `ConvertNode` / `toFloat()`.
#[must_use]
pub fn to_float(arena: &mut NodeArena, x: NodeId) -> NodeId {
    n_unary!(arena, ToFloat, x)
}

/// Converts `x` to `int`.
#[must_use]
pub fn to_int(arena: &mut NodeArena, x: NodeId) -> NodeId {
    n_unary!(arena, ToInt, x)
}

/// Converts `x` to `uint`.
#[must_use]
pub fn to_uint(arena: &mut NodeArena, x: NodeId) -> NodeId {
    n_unary!(arena, ToUInt, x)
}

/// Converts `x` to `bool`.
#[must_use]
pub fn to_bool(arena: &mut NodeArena, x: NodeId) -> NodeId {
    n_unary!(arena, ToBool, x)
}

/// Converts `x` to `vec2`.
#[must_use]
pub fn to_vec2(arena: &mut NodeArena, x: NodeId) -> NodeId {
    n_unary!(arena, ToVec2, x)
}

/// Converts `x` to `vec3`.
#[must_use]
pub fn to_vec3(arena: &mut NodeArena, x: NodeId) -> NodeId {
    n_unary!(arena, ToVec3, x)
}

/// Converts `x` to `vec4`.
#[must_use]
pub fn to_vec4(arena: &mut NodeArena, x: NodeId) -> NodeId {
    n_unary!(arena, ToVec4, x)
}

/// Converts `x` to `color` (`vec3`).
#[must_use]
pub fn to_color(arena: &mut NodeArena, x: NodeId) -> NodeId {
    n_unary!(arena, ToColor, x)
}

// ============================================================================
// Binary math (MathNode.js — two inputs, OperatorNode.js)
// ============================================================================

/// `a + b`.  Upstream: `add` in `OperatorNode.js`.
#[must_use]
pub fn add(arena: &mut NodeArena, a: NodeId, b: NodeId) -> NodeId {
    n_binary!(arena, Add, a, b)
}

/// `a - b`.  Upstream: `sub`.
#[must_use]
pub fn sub(arena: &mut NodeArena, a: NodeId, b: NodeId) -> NodeId {
    n_binary!(arena, Sub, a, b)
}

/// `a * b`.  Upstream: `mul`.
#[must_use]
pub fn mul(arena: &mut NodeArena, a: NodeId, b: NodeId) -> NodeId {
    n_binary!(arena, Mul, a, b)
}

/// `a / b`.  Upstream: `div`.
#[must_use]
pub fn div(arena: &mut NodeArena, a: NodeId, b: NodeId) -> NodeId {
    n_binary!(arena, Div, a, b)
}

/// `a % b` (floored modulo for floats, truncated for integers).  Upstream: `mod`.
#[must_use]
pub fn mod_(arena: &mut NodeArena, a: NodeId, b: NodeId) -> NodeId {
    n_binary!(arena, Mod, a, b)
}

/// `a ^ b`.  Upstream: `pow`.
#[must_use]
pub fn pow(arena: &mut NodeArena, a: NodeId, b: NodeId) -> NodeId {
    n_binary!(arena, Pow, a, b)
}

/// `min(a, b)`.  Upstream: `MathNode.MIN`.
#[must_use]
pub fn min(arena: &mut NodeArena, a: NodeId, b: NodeId) -> NodeId {
    n_binary!(arena, Min, a, b)
}

/// `max(a, b)`.  Upstream: `MathNode.MAX`.
#[must_use]
pub fn max(arena: &mut NodeArena, a: NodeId, b: NodeId) -> NodeId {
    n_binary!(arena, Max, a, b)
}

/// Variadic `min`.  Upstream: `min(a, b, c, ...)` (left-associated).
#[must_use]
pub fn min_many(arena: &mut NodeArena, values: &[NodeId]) -> NodeId {
    let mut acc = values.first().copied().unwrap_or_else(|| float(arena, 0.0));
    for &v in values.iter().skip(1) {
        acc = min(arena, acc, v);
    }
    acc
}

/// Variadic `max`.  Upstream: `max(a, b, c, ...)` (left-associated).
#[must_use]
pub fn max_many(arena: &mut NodeArena, values: &[NodeId]) -> NodeId {
    let mut acc = values.first().copied().unwrap_or_else(|| float(arena, 0.0));
    for &v in values.iter().skip(1) {
        acc = max(arena, acc, v);
    }
    acc
}

/// `step(edge, x)` — `0` if `x < edge`, else `1`.  Upstream: `MathNode.STEP`.
#[must_use]
pub fn step(arena: &mut NodeArena, edge: NodeId, x: NodeId) -> NodeId {
    n_binary!(arena, Step, edge, x)
}

/// `atan2(y, x)`.  Upstream: `MathNode.ATAN2`.
#[must_use]
pub fn atan2(arena: &mut NodeArena, y: NodeId, x: NodeId) -> NodeId {
    n_binary!(arena, Atan2, y, x)
}

/// `dot(a, b)`.  Upstream: `MathNode.DOT`.
#[must_use]
pub fn dot(arena: &mut NodeArena, a: NodeId, b: NodeId) -> NodeId {
    n_binary!(arena, Dot, a, b)
}

/// `cross(a, b)`.  Upstream: `MathNode.CROSS`.
#[must_use]
pub fn cross(arena: &mut NodeArena, a: NodeId, b: NodeId) -> NodeId {
    n_binary!(arena, Cross, a, b)
}

/// `distance(a, b)`.  Upstream: `MathNode.DISTANCE`.
#[must_use]
pub fn distance(arena: &mut NodeArena, a: NodeId, b: NodeId) -> NodeId {
    n_binary!(arena, Distance, a, b)
}

/// `reflect(I, N)`.  Upstream: `MathNode.REFLECT`.
#[must_use]
pub fn reflect(arena: &mut NodeArena, i: NodeId, n: NodeId) -> NodeId {
    n_binary!(arena, Reflect, i, n)
}

/// `abs(a - b)`.  Upstream: `MathNode.DIFFERENCE`.
#[must_use]
pub fn difference(arena: &mut NodeArena, a: NodeId, b: NodeId) -> NodeId {
    let d = sub(arena, a, b);
    abs(arena, d)
}

// ============================================================================
// Ternary / control flow (MathNode.js — three inputs, ConditionalNode.js)
// ============================================================================

/// `mix(a, b, t) = a + (b - a) * t`.  Upstream: `MathNode.MIX`.
#[must_use]
pub fn mix(arena: &mut NodeArena, a: NodeId, b: NodeId, t: NodeId) -> NodeId {
    let d = sub(arena, b, a);
    let dt = mul(arena, d, t);
    add(arena, a, dt)
}

/// `clamp(x, low, high) = min(max(x, low), high)`.  Upstream: `clamp`.
#[must_use]
pub fn clamp(arena: &mut NodeArena, x: NodeId, low: NodeId, high: NodeId) -> NodeId {
    let m = max(arena, x, low);
    min(arena, m, high)
}

/// `smoothstep(edge0, edge1, x)`.  Upstream: `MathNode.SMOOTHSTEP`.
#[must_use]
pub fn smoothstep(arena: &mut NodeArena, edge0: NodeId, edge1: NodeId, x: NodeId) -> NodeId {
    n_smoothstep!(arena, edge0, edge1, x)
}

/// `faceforward(N, I, Nref)` — `N` if `dot(Nref, I) < 0`, else `-N`.
///
/// Composed as `N * (1 - 2 * step(0, dot(Nref, I)))` (the contract has no
/// comparison variant).  Upstream: `MathNode.FACEFORWARD`.
#[must_use]
pub fn faceforward(arena: &mut NodeArena, n: NodeId, i: NodeId, nref: NodeId) -> NodeId {
    let d = dot(arena, nref, i);
    let zero = float(arena, 0.0);
    let s = step(arena, zero, d);
    let two = float(arena, 2.0);
    let two_s = mul(arena, two, s);
    let one = float(arena, 1.0);
    let factor = sub(arena, one, two_s);
    mul(arena, n, factor)
}

/// `refract(I, N, eta)` — Snell's law, with total internal reflection returning
/// the zero vector.
///
/// Composed from arithmetic + [`step`] because the `Node::Refract` variant is
/// not yet emitted by `crate::wgsl`.  Upstream: `MathNode.REFRACT`.
#[must_use]
pub fn refract(arena: &mut NodeArena, i: NodeId, n: NodeId, eta: NodeId) -> NodeId {
    let d = dot(arena, n, i);
    let eta2 = mul(arena, eta, eta);
    let one = float(arena, 1.0);
    let d2 = mul(arena, d, d);
    let one_d2 = sub(arena, one, d2);
    let eta2_one_d2 = mul(arena, eta2, one_d2);
    let k = sub(arena, one, eta2_one_d2);
    let zero = float(arena, 0.0);
    let k_clamped = max(arena, k, zero);
    let s = sqrt(arena, k_clamped);
    let eta_d = mul(arena, eta, d);
    let offset_sum = add(arena, eta_d, s);
    let offset = mul(arena, offset_sum, n);
    let eta_i = mul(arena, eta, i);
    let body = sub(arena, eta_i, offset);
    let ok = step(arena, zero, k);
    mul(arena, body, ok)
}

/// `select(cond, if_true, if_false)` — per-component ternary.
/// Upstream: `select` in `ConditionalNode.js`.
#[must_use]
pub fn select(arena: &mut NodeArena, cond: NodeId, if_true: NodeId, if_false: NodeId) -> NodeId {
    arena.insert(Node::Select {
        cond,
        if_true,
        if_false,
    })
}

/// `if (cond) { then } else { else_ }` — statement form.
/// Upstream: `If` / `Else` in `ConditionalNode.js`.
#[must_use]
pub fn if_(arena: &mut NodeArena, cond: NodeId, then: NodeId, else_: Option<NodeId>) -> NodeId {
    arena.insert(Node::If { cond, then, else_ })
}

// ============================================================================
// Matrix / vector ops (MathNode.js matrices section)
// ============================================================================

/// `mat3 * vec3`.  Upstream: `MathNode` matrix multiplication.
///
/// Named `_node` to avoid colliding with the CPU-side `mat3_mul_vec3` helper in
/// `crate::tonemapping_nodes`.
#[must_use]
pub fn mat3_mul_vec3_node(arena: &mut NodeArena, m: NodeId, v: NodeId) -> NodeId {
    arena.insert(Node::Mat3MulVec3 { m, v })
}

/// `mat4 * vec4`.
#[must_use]
pub fn mat4_mul_vec4(arena: &mut NodeArena, m: NodeId, v: NodeId) -> NodeId {
    arena.insert(Node::Mat4MulVec4 { m, v })
}

/// `mat4 * mat4`.
#[must_use]
pub fn mat4_mul_mat4(arena: &mut NodeArena, a: NodeId, b: NodeId) -> NodeId {
    arena.insert(Node::Mat4MulMat4 { a, b })
}

/// `mat3 * mat3`.
#[must_use]
pub fn mat3_mul_mat3(arena: &mut NodeArena, a: NodeId, b: NodeId) -> NodeId {
    arena.insert(Node::Mat3MulMat3 { a, b })
}

/// `mat4 * mat3`.
#[must_use]
pub fn mat4_mul_mat3(arena: &mut NodeArena, a: NodeId, b: NodeId) -> NodeId {
    arena.insert(Node::Mat4MulMat3 { a, b })
}

// ============================================================================
// Derived helpers (compose the primitives above)
// ============================================================================

/// Transforms a direction by a `mat4` and normalizes:
/// `normalize((mat4 * vec4(dir, 0)).xyz)`.
/// Upstream: `MathNode.TRANSFORM_DIRECTION` / `transformDirection`.
#[must_use]
pub fn transform_direction(arena: &mut NodeArena, dir: NodeId, m: NodeId) -> NodeId {
    let zero = float(arena, 0.0);
    let v = vec4_from_vec3(arena, dir, zero);
    let r = mat4_mul_vec4(arena, m, v);
    let r3 = swizzle(arena, r, SwizzleMask::XYZ);
    normalize(arena, r3)
}

/// Transforms a direction by a `mat3` and normalizes.
#[must_use]
pub fn transform_direction3(arena: &mut NodeArena, dir: NodeId, m: NodeId) -> NodeId {
    let r = mat3_mul_vec3_node(arena, m, dir);
    normalize(arena, r)
}

/// Transforms a normal by the inverse-transpose of a `mat4` and normalizes.
///
/// Uses the identity `mat3((M^T)^-1) == mat3(M^-1).transpose()`, so only
/// `mat4` variants are required.  Upstream: `transformNormal` in `Normal.js`.
#[must_use]
pub fn transform_normal(arena: &mut NodeArena, normal: NodeId, m: NodeId) -> NodeId {
    let t = transpose_mat4(arena, m);
    let inv = inverse_mat4(arena, t);
    let m3 = mat4_to_mat3(arena, inv);
    let r = mat3_mul_vec3_node(arena, m3, normal);
    normalize(arena, r)
}

/// Transforms a world-space normal to view space by the (orthonormal) view
/// matrix: `normalize((view * vec4(n, 0)).xyz)`.
/// Upstream: `transformNormalByViewMatrix` in `MathNode.js`.
#[must_use]
pub fn transform_normal_by_view_matrix(
    arena: &mut NodeArena,
    normal: NodeId,
    view: NodeId,
) -> NodeId {
    let zero = float(arena, 0.0);
    let v = vec4_from_vec3(arena, normal, zero);
    let r = mat4_mul_vec4(arena, view, v);
    let r3 = swizzle(arena, r, SwizzleMask::XYZ);
    normalize(arena, r3)
}

/// Transforms a view-space normal to world space by the inverse view matrix:
/// `normalize((vec4(n, 0) * view).xyz)`.
/// Upstream: `transformNormalByInverseViewMatrix` in `MathNode.js`.
#[must_use]
pub fn transform_normal_by_inverse_view_matrix(
    arena: &mut NodeArena,
    normal: NodeId,
    view: NodeId,
) -> NodeId {
    // vec4 * mat4 == transpose(mat4) * vec4 in WGSL.
    let t = transpose_mat4(arena, view);
    let zero = float(arena, 0.0);
    let v = vec4_from_vec3(arena, normal, zero);
    let r = mat4_mul_vec4(arena, t, v);
    let r3 = swizzle(arena, r, SwizzleMask::XYZ);
    normalize(arena, r3)
}

/// Returns a right-handed orthonormal basis `(tangent, bitangent, normal)` as
/// the columns of a `mat3`.
///
/// Duff et al. (2017), "Building an Orthonormal Basis, Revisited", Listing 3.
/// Upstream: `orthonormalBasis` in `MathUtils.js`.
#[must_use]
pub fn orthonormal_basis(arena: &mut NodeArena, normal: NodeId) -> NodeId {
    let zero = float(arena, 0.0);
    let one = float(arena, 1.0);
    let neg_one = float(arena, -1.0);
    let two = float(arena, 2.0);
    // signZ = normal.z >= 0 ? 1 : -1  ==  2 * step(0, normal.z) - 1
    let nz = swz(arena, normal, 2);
    let step_z = step(arena, zero, nz);
    let two_step = mul(arena, two, step_z);
    let sign_z = sub(arena, two_step, one);
    let sign_z_nz = add(arena, sign_z, nz);
    let a = div(arena, neg_one, sign_z_nz);
    let nx = swz(arena, normal, 0);
    let ny = swz(arena, normal, 1);
    let nx_ny = mul(arena, nx, ny);
    let b = mul(arena, nx_ny, a);
    // tangent = vec3(nx*nx*a*signZ + 1, b*signZ, -nx*signZ)
    let nx2 = mul(arena, nx, nx);
    let nx2_a = mul(arena, nx2, a);
    let nx2_a_sz = mul(arena, nx2_a, sign_z);
    let t0 = add(arena, nx2_a_sz, one);
    let t1 = mul(arena, b, sign_z);
    let nx_sz = mul(arena, nx, sign_z);
    let t2 = negate(arena, nx_sz);
    let tangent = vec3(arena, t0, t1, t2);
    // bitangent = vec3(b, ny*ny*a + signZ, -ny)
    let ny2 = mul(arena, ny, ny);
    let ny2_a = mul(arena, ny2, a);
    let u1 = add(arena, ny2_a, sign_z);
    let u2 = negate(arena, ny);
    let bitangent = vec3(arena, b, u1, u2);
    mat3_cols(arena, tangent, bitangent, normal)
}

/// Computes the bitangent from a normal and a `vec4` tangent (`.w` is the
/// handedness): `normalize(cross(normal, tangent.xyz) * tangent.w)`.
/// Upstream: `getBitangent` in `accessors/Bitangent.js`.
#[must_use]
pub fn bitangent(arena: &mut NodeArena, normal: NodeId, tangent: NodeId) -> NodeId {
    let t3 = swizzle(arena, tangent, SwizzleMask::XYZ);
    let w = swz(arena, tangent, 3);
    let c = cross(arena, normal, t3);
    let scaled = mul(arena, c, w);
    normalize(arena, scaled)
}

/// `parabola(x, k) = (4 * x * (1 - x))^k`.  Upstream: `MathUtils.js`.
#[must_use]
pub fn parabola(arena: &mut NodeArena, x: NodeId, k: NodeId) -> NodeId {
    let four = float(arena, 4.0);
    let one = float(arena, 1.0);
    let one_x = sub(arena, one, x);
    let x_one_x = mul(arena, x, one_x);
    let inner = mul(arena, four, x_one_x);
    pow(arena, inner, k)
}

/// `gain(x, k)` — expands the sides, compresses the center.  Upstream: `MathUtils.js`.
///
/// The condition is `step(x, 0.5)`, a `f32`; `select` requires a `bool`, so it
/// is wrapped in [`to_bool`] (`!= 0.0`).
#[must_use]
pub fn gain(arena: &mut NodeArena, x: NodeId, k: NodeId) -> NodeId {
    let half = float(arena, 0.5);
    let two = float(arena, 2.0);
    let one = float(arena, 1.0);
    let step_cond = step(arena, x, half);
    let cond = to_bool(arena, step_cond);
    let two_x = mul(arena, two, x);
    let left_pow = pow(arena, two_x, k);
    let left = mul(arena, left_pow, half);
    let one_x = sub(arena, one, x);
    let two_one_x = mul(arena, two, one_x);
    let right_pow = pow(arena, two_one_x, k);
    let right_scaled = mul(arena, right_pow, half);
    let right = sub(arena, one, right_scaled);
    select(arena, cond, left, right)
}

/// `pcurve(x, a, b)` — generalized `parabola`.  Upstream: `MathUtils.js`.
#[must_use]
pub fn pcurve(arena: &mut NodeArena, x: NodeId, a: NodeId, b: NodeId) -> NodeId {
    let xa = pow(arena, x, a);
    let one = float(arena, 1.0);
    let one_x = sub(arena, one, x);
    let ob = pow(arena, one_x, b);
    let den = add(arena, xa, ob);
    let ratio = div(arena, xa, den);
    let inv_a = reciprocal(arena, a);
    pow(arena, ratio, inv_a)
}

/// `sinc(x, k) = sin(|PI * (k * x - 1)| clamped to epsilon) / arg`.
/// Upstream: `MathUtils.js`.
#[must_use]
pub fn sinc(arena: &mut NodeArena, x: NodeId, k: NodeId) -> NodeId {
    let pi_node = pi(arena);
    let kx = mul(arena, k, x);
    let one = float(arena, 1.0);
    let kx_1 = sub(arena, kx, one);
    let pi_kx = mul(arena, pi_node, kx_1);
    let arg = abs(arena, pi_kx);
    let eps = epsilon(arena);
    let arg = max(arena, arg, eps);
    let s = sin(arena, arg);
    div(arena, s, arg)
}

// ============================================================================
// Noise
// ============================================================================

/// Permutation polynomial `mod(x * x * 34 + x, 289)` on a `vec4`.
/// Upstream: `permute` in `examples/jsm/tsl/math/curlNoise.js`.
fn permute4(arena: &mut NodeArena, x: NodeId) -> NodeId {
    let x2 = mul(arena, x, x);
    let c34 = float(arena, 34.0);
    let x34 = mul(arena, x2, c34);
    let plus = add(arena, x34, x);
    let c289 = float(arena, 289.0);
    mod_(arena, plus, c289)
}

/// 3D simplex noise (Ashima Arts / Ian McEwan, `webgl-noise`), ported
/// operation-for-operation from
/// `examples/jsm/tsl/math/curlNoise.js` (`snoise`).
///
/// Returns a value in roughly `[-1, 1]`.  The implementation uses only frozen
/// `Node` variants; swizzles are emulated with `ConstructVec*` so the emitted
/// WGSL does not depend on `SwizzleMask::Custom`.
#[must_use]
pub fn snoise(arena: &mut NodeArena, v: NodeId) -> NodeId {
    // C = (1/6, 1/3), D = (0, 0.5, 1, 2)
    let c = vec2(arena, 1.0 / 6.0, 1.0 / 3.0);
    let d = vec4(arena, 0.0, 0.5, 1.0, 2.0);
    let cyyy = swz3(arena, c, 1, 1, 1);
    let cxxx = swz3(arena, c, 0, 0, 0);
    let cx = swz(arena, c, 0);
    let cy = swz(arena, c, 1);
    let dyyy = swz3(arena, d, 1, 1, 1);
    let dwyz = swz3(arena, d, 3, 1, 2);
    let dxzx = swz3(arena, d, 0, 2, 0);

    // First corner: i = floor(v + dot(v, C.yyy)); x0 = v - i + dot(i, C.xxx)
    let v_dot = dot(arena, v, cyyy);
    let v_add = add(arena, v, v_dot);
    let i = floor(arena, v_add);
    let v_sub_i = sub(arena, v, i);
    let i_dot = dot(arena, i, cxxx);
    let x0 = add(arena, v_sub_i, i_dot);

    // Other corners
    let x0_yzx = swz3(arena, x0, 1, 2, 0);
    let x0_xyz = swizzle(arena, x0, SwizzleMask::XYZ);
    let g = step(arena, x0_yzx, x0_xyz);
    let one = float(arena, 1.0);
    let l = sub(arena, one, g);
    let lzxy = swz3(arena, l, 2, 0, 1);
    let gxyz = swizzle(arena, g, SwizzleMask::XYZ);
    let i1 = min(arena, gxyz, lzxy);
    let i2 = max(arena, gxyz, lzxy);
    let x0_i1 = sub(arena, x0, i1);
    let x1 = add(arena, x0_i1, cx);
    let x0_i2 = sub(arena, x0, i2);
    let x2 = add(arena, x0_i2, cy);
    let x3 = sub(arena, x0, dyyy);

    // Permutations
    let c289 = float(arena, 289.0);
    let i = mod_(arena, i, c289);
    let iz = swz(arena, i, 2);
    let iy = swz(arena, i, 1);
    let ix = swz(arena, i, 0);
    let i1z = swz(arena, i1, 2);
    let i2z = swz(arena, i2, 2);
    let i1y = swz(arena, i1, 1);
    let i2y = swz(arena, i2, 1);
    let i1x = swz(arena, i1, 0);
    let i2x = swz(arena, i2, 0);
    let z0 = float(arena, 0.0);
    let o1 = float(arena, 1.0);
    let t0_vec = vec4(arena, z0, i1z, i2z, o1);
    let t0 = add(arena, iz, t0_vec);
    let p0 = permute4(arena, t0);
    let p0_iy = add(arena, p0, iy);
    let t1_vec = vec4(arena, z0, i1y, i2y, o1);
    let t1 = add(arena, p0_iy, t1_vec);
    let p1 = permute4(arena, t1);
    let p1_ix = add(arena, p1, ix);
    let t2_vec = vec4(arena, z0, i1x, i2x, o1);
    let t2 = add(arena, p1_ix, t2_vec);
    let p = permute4(arena, t2);

    // Gradients: 7x7 points over a square, mapped onto an octahedron.
    let n_ = float(arena, 1.0 / 7.0);
    let n_dwyz = mul(arena, n_, dwyz);
    let ns = sub(arena, n_dwyz, dxzx);
    let nsz = swz(arena, ns, 2);
    let p_nsz = mul(arena, p, nsz);
    let p_nsz2 = mul(arena, p_nsz, nsz);
    let p_floor = floor(arena, p_nsz2);
    let c49 = float(arena, 49.0);
    let p49 = mul(arena, c49, p_floor);
    let j = sub(arena, p, p49);
    let j_nsz = mul(arena, j, nsz);
    let x_ = floor(arena, j_nsz);
    let nsyyyy = swz4(arena, ns, 1, 1, 1, 1);
    let nsx = swz(arena, ns, 0);
    let x_nsx = mul(arena, x_, nsx);
    let x = add(arena, x_nsx, nsyyyy);
    let c7 = float(arena, 7.0);
    let seven_x = mul(arena, c7, x_);
    let j_seven = sub(arena, j, seven_x);
    let y_floor = floor(arena, j_seven);
    let y_nsx = mul(arena, y_floor, nsx);
    let y = add(arena, y_nsx, nsyyyy);
    let abs_x = abs(arena, x);
    let abs_y = abs(arena, y);
    let one_abs_x = sub(arena, one, abs_x);
    let h = sub(arena, one_abs_x, abs_y);

    let x0s = swz(arena, x, 0);
    let x1s = swz(arena, x, 1);
    let y0s = swz(arena, y, 0);
    let y1s = swz(arena, y, 1);
    let b0 = vec4(arena, x0s, x1s, y0s, y1s);
    let x2s = swz(arena, x, 2);
    let x3s = swz(arena, x, 3);
    let y2s = swz(arena, y, 2);
    let y3s = swz(arena, y, 3);
    let b1 = vec4(arena, x2s, x3s, y2s, y3s);
    let c2 = float(arena, 2.0);
    let b0_floor = floor(arena, b0);
    let b0_two = mul(arena, b0_floor, c2);
    let s0 = add(arena, b0_two, o1);
    let b1_floor = floor(arena, b1);
    let b1_two = mul(arena, b1_floor, c2);
    let s1 = add(arena, b1_two, o1);
    // sh = -step(h, vec4(0))
    let z0v = float(arena, 0.0);
    let step_h = step(arena, h, z0v);
    let sh = negate(arena, step_h);

    let b0_xzyw = swz4(arena, b0, 0, 2, 1, 3);
    let s0_xzyw = swz4(arena, s0, 0, 2, 1, 3);
    let sh_xxyy = swz4(arena, sh, 0, 0, 1, 1);
    let s0_sh = mul(arena, s0_xzyw, sh_xxyy);
    let a0 = add(arena, b0_xzyw, s0_sh);
    let b1_xzyw = swz4(arena, b1, 0, 2, 1, 3);
    let s1_xzyw = swz4(arena, s1, 0, 2, 1, 3);
    let sh_zzww = swz4(arena, sh, 2, 2, 3, 3);
    let s1_sh = mul(arena, s1_xzyw, sh_zzww);
    let a1 = add(arena, b1_xzyw, s1_sh);

    let a0_0 = swz(arena, a0, 0);
    let a0_1 = swz(arena, a0, 1);
    let a0_2 = swz(arena, a0, 2);
    let a0_3 = swz(arena, a0, 3);
    let a1_0 = swz(arena, a1, 0);
    let a1_1 = swz(arena, a1, 1);
    let a1_2 = swz(arena, a1, 2);
    let a1_3 = swz(arena, a1, 3);
    let h0 = swz(arena, h, 0);
    let h1 = swz(arena, h, 1);
    let h2 = swz(arena, h, 2);
    let h3 = swz(arena, h, 3);
    let p0v = vec3(arena, a0_0, a0_1, h0);
    let p1v = vec3(arena, a0_2, a0_3, h1);
    let p2v = vec3(arena, a1_0, a1_1, h2);
    let p3v = vec3(arena, a1_2, a1_3, h3);

    // Normalise gradients (exact 1/sqrt, matching curlNoise.js).
    let d00 = dot(arena, p0v, p0v);
    let d11 = dot(arena, p1v, p1v);
    let d22 = dot(arena, p2v, p2v);
    let d33 = dot(arena, p3v, p3v);
    let norm_vec = vec4(arena, d00, d11, d22, d33);
    let norm = inversesqrt(arena, norm_vec);
    let n0 = swz(arena, norm, 0);
    let n1 = swz(arena, norm, 1);
    let n2 = swz(arena, norm, 2);
    let n3 = swz(arena, norm, 3);
    let p0n = mul(arena, p0v, n0);
    let p1n = mul(arena, p1v, n1);
    let p2n = mul(arena, p2v, n2);
    let p3n = mul(arena, p3v, n3);

    // Mix final noise value: 0.5 + 12 * dot(m^3, dots)
    let xx0 = dot(arena, x0, x0);
    let xx1 = dot(arena, x1, x1);
    let xx2 = dot(arena, x2, x2);
    let xx3 = dot(arena, x3, x3);
    let xxd = vec4(arena, xx0, xx1, xx2, xx3);
    let c06 = float(arena, 0.6);
    let m_sub = sub(arena, c06, xxd);
    let z = float(arena, 0.0);
    let m = max(arena, m_sub, z);
    let m2 = mul(arena, m, m);
    let m3 = mul(arena, m2, m);
    let q0 = dot(arena, p0n, x0);
    let q1 = dot(arena, p1n, x1);
    let q2 = dot(arena, p2n, x2);
    let q3 = dot(arena, p3n, x3);
    let dots = vec4(arena, q0, q1, q2, q3);
    let m3_dots = dot(arena, m3, dots);
    let c12 = float(arena, 12.0);
    let scaled = mul(arena, c12, m3_dots);
    let c05 = float(arena, 0.5);
    add(arena, c05, scaled)
}

/// Three independent 3D simplex noise samples packed into a `vec3`.
/// Upstream: `snoiseVec3` in `examples/jsm/tsl/math/curlNoise.js`.
#[must_use]
pub fn snoise_vec3(arena: &mut NodeArena, x: NodeId) -> NodeId {
    let two = float(arena, 2.0);
    let one = float(arena, 1.0);
    let x_xyz = swizzle(arena, x, SwizzleMask::XYZ);
    let x_two = mul(arena, x_xyz, two);
    let x_two_one = sub(arena, x_two, one);
    let a = snoise(arena, x_two_one);

    let c19_1 = float(arena, 19.1);
    let xy = swz(arena, x, 1);
    let y = sub(arena, xy, c19_1);
    let c33_4 = float(arena, 33.4);
    let xz = swz(arena, x, 2);
    let z = add(arena, xz, c33_4);
    let c47_2 = float(arena, 47.2);
    let x0 = swz(arena, x, 0);
    let xx = add(arena, x0, c47_2);
    let b_in = vec3(arena, y, z, xx);
    let b_s = snoise(arena, b_in);
    let b_two = mul(arena, b_s, two);
    let b = sub(arena, b_two, one);

    let c74_2 = float(arena, 74.2);
    let xz2 = swz(arena, x, 2);
    let z2 = add(arena, xz2, c74_2);
    let c124_5 = float(arena, 124.5);
    let x0b = swz(arena, x, 0);
    let x2 = sub(arena, x0b, c124_5);
    let c99_4 = float(arena, 99.4);
    let xy2 = swz(arena, x, 1);
    let y2 = add(arena, xy2, c99_4);
    let c_in = vec3(arena, z2, x2, y2);
    let c_s = snoise(arena, c_in);
    let c_two = mul(arena, c_s, two);
    let c = sub(arena, c_two, one);

    vec3(arena, a, b, c)
}

/// Hash-based 3D gradient Perlin noise.
///
/// The classic Perlin fade curve (`f*f*(3-2*f)`) and trilinear interpolation
/// are used, but the 12-entry gradient table of `ImprovedNoise.js` is replaced
/// by a continuous, hash-derived gradient field so the whole algorithm is
/// expressible with the frozen arithmetic `Node` variants (no table lookups,
/// no comparisons).  The result is a proper gradient noise in roughly `[-1, 1]`
/// that vanishes at integer lattice points.
#[must_use]
pub fn perlin_noise(arena: &mut NodeArena, p: NodeId) -> NodeId {
    let i = floor(arena, p);
    let f = fract(arena, p);
    // u = f * f * (3 - 2 * f)  (Perlin fade)
    let f2 = mul(arena, f, f);
    let c3 = float(arena, 3.0);
    let c2 = float(arena, 2.0);
    let two_f = mul(arena, c2, f);
    let three_two_f = sub(arena, c3, two_f);
    let u = mul(arena, f2, three_two_f);

    let zero = vec3(arena, 0.0, 0.0, 0.0);
    let one_x = vec3(arena, 1.0, 0.0, 0.0);
    let one_y = vec3(arena, 0.0, 1.0, 0.0);
    let one_z = vec3(arena, 0.0, 0.0, 1.0);
    let one_xy = vec3(arena, 1.0, 1.0, 0.0);
    let one_xz = vec3(arena, 1.0, 0.0, 1.0);
    let one_yz = vec3(arena, 0.0, 1.0, 1.0);
    let one_xyz = vec3(arena, 1.0, 1.0, 1.0);

    let i_x = add(arena, i, one_x);
    let i_y = add(arena, i, one_y);
    let i_xy = add(arena, i, one_xy);
    let i_z = add(arena, i, one_z);
    let i_xz = add(arena, i, one_xz);
    let i_yz = add(arena, i, one_yz);
    let i_xyz = add(arena, i, one_xyz);

    let n000 = perlin_corner(arena, i, zero, f);
    let n100 = perlin_corner(arena, i_x, one_x, f);
    let n010 = perlin_corner(arena, i_y, one_y, f);
    let n110 = perlin_corner(arena, i_xy, one_xy, f);
    let n001 = perlin_corner(arena, i_z, one_z, f);
    let n101 = perlin_corner(arena, i_xz, one_xz, f);
    let n011 = perlin_corner(arena, i_yz, one_yz, f);
    let n111 = perlin_corner(arena, i_xyz, one_xyz, f);

    let ux = swz(arena, u, 0);
    let uy = swz(arena, u, 1);
    let uz = swz(arena, u, 2);

    let x00 = mix(arena, n000, n100, ux);
    let x10 = mix(arena, n010, n110, ux);
    let x01 = mix(arena, n001, n101, ux);
    let x11 = mix(arena, n011, n111, ux);
    let y0 = mix(arena, x00, x10, uy);
    let y1 = mix(arena, x01, x11, uy);
    mix(arena, y0, y1, uz)
}

/// One corner contribution of [`perlin_noise`]: `dot(gradient(cell), p - cell)`.
fn perlin_corner(arena: &mut NodeArena, cell: NodeId, offset: NodeId, f: NodeId) -> NodeId {
    let g = perlin_gradient(arena, cell);
    let d = sub(arena, f, offset);
    dot(arena, g, d)
}

/// Continuous gradient derived from a hash of the lattice cell.
fn perlin_gradient(arena: &mut NodeArena, cell: NodeId) -> NodeId {
    // h = fract(sin(dot(cell, (127.1, 311.7, 74.7))) * 43758.5453)
    let freq = vec3(arena, 127.1, 311.7, 74.7);
    let d = dot(arena, cell, freq);
    let s = sin(arena, d);
    let c43758 = float(arena, 43_758.547_f32);
    let s_scaled = mul(arena, s, c43758);
    let h = fract(arena, s_scaled);
    // Map h onto a smooth closed curve of gradient directions.
    let tau = float(arena, std::f32::consts::TAU);
    let theta = mul(arena, h, tau);
    let gx = sin(arena, theta);
    let gy = cos(arena, theta);
    let c2 = float(arena, 2.0);
    let two_theta = mul(arena, theta, c2);
    let gz = sin(arena, two_theta);
    vec3(arena, gx, gy, gz)
}

/// Triangle-wave noise 3D, ported from `src/nodes/math/TriNoise3D.js`.
///
/// The upstream `Loop { start: 0, end: 3, condition: "<=" }` runs four
/// iterations; it is unrolled here because the frozen `Node` enum has no loop
/// node.  `tri(x) = |fract(x) - 0.5|`.
#[must_use]
pub fn tri_noise_3d(
    arena: &mut NodeArena,
    position: NodeId,
    speed: NodeId,
    time: NodeId,
) -> NodeId {
    let mut p = position;
    let mut z = float(arena, 1.4);
    let mut rz = float(arena, 0.0);
    let mut bp = p;
    let two = float(arena, 2.0);
    let one = float(arena, 1.0);
    let point_five = float(arena, 0.5);
    let point_14 = float(arena, 0.14);
    let point_1 = float(arena, 0.1);
    let one_8 = float(arena, 1.8);
    let one_5 = float(arena, 1.5);
    let one_2 = float(arena, 1.2);
    for _ in 0..4 {
        // dg = tri3(bp * 2)
        let bp2 = mul(arena, bp, two);
        let dg = tri3(arena, bp2);
        // p += dg + time * (0.1 * speed)
        let point_1_speed = mul(arena, point_1, speed);
        let dt = mul(arena, time, point_1_speed);
        let dg_dt = add(arena, dg, dt);
        p = add(arena, p, dg_dt);
        // bp *= 1.8; z *= 1.5; p *= 1.2
        bp = mul(arena, bp, one_8);
        z = mul(arena, z, one_5);
        p = mul(arena, p, one_2);
        // t = tri(p.z + tri(p.x + tri(p.y)))
        let py = swz(arena, p, 1);
        let ty = tri(arena, py, point_five, one);
        let px = swz(arena, p, 0);
        let px_ty = add(arena, px, ty);
        let tx = tri(arena, px_ty, point_five, one);
        let pz = swz(arena, p, 2);
        let pz_tx = add(arena, pz, tx);
        let tz = tri(arena, pz_tx, point_five, one);
        // rz += t / z
        let tz_z = div(arena, tz, z);
        rz = add(arena, rz, tz_z);
        // bp += 0.14
        bp = add(arena, bp, point_14);
    }
    let _ = (one, point_five);
    rz
}

/// `tri(x) = |fract(x) - 0.5|` (internal helper for [`tri_noise_3d`]).
fn tri(arena: &mut NodeArena, x: NodeId, point_five: NodeId, one: NodeId) -> NodeId {
    let _ = one;
    let f = fract(arena, x);
    let d = sub(arena, f, point_five);
    abs(arena, d)
}

/// `tri3(p) = vec3(tri(p.z + tri(p.y)), tri(p.z + tri(p.x)), tri(p.y + tri(p.x)))`.
fn tri3(arena: &mut NodeArena, p: NodeId) -> NodeId {
    let point_five = float(arena, 0.5);
    let one = float(arena, 1.0);
    let py = swz(arena, p, 1);
    let ty = tri(arena, py, point_five, one);
    let px = swz(arena, p, 0);
    let tx = tri(arena, px, point_five, one);
    let pz = swz(arena, p, 2);
    let tz = tri(arena, pz, point_five, one);
    let tz_ty = add(arena, tz, ty);
    let a = tri(arena, tz_ty, point_five, one);
    let tz_tx = add(arena, tz, tx);
    let b = tri(arena, tz_tx, point_five, one);
    let ty_tx = add(arena, ty, tx);
    let c = tri(arena, ty_tx, point_five, one);
    vec3(arena, a, b, c)
}

/// PCG hash from `src/nodes/math/Hash.js`.
///
/// ```text
/// state  = seed * 747796405 + 2891336453
/// word   = ((state >> ((state >> 28) + 4)) ^ state) * 277803737
/// result = (word >> 22) ^ word
/// return result / 2^32
/// ```
///
/// The frozen `Node` enum has no shift/XOR variants, so both are composed from
/// integer `div` / `mod` / `mul` / `add` (see [`xor_u32`]).  The result is in
/// `[0, 1)`.
#[must_use]
pub fn hash(arena: &mut NodeArena, seed: NodeId) -> NodeId {
    let seed_u = to_uint(arena, seed);
    let c747 = uint(arena, 747796405);
    let state_mul = mul(arena, seed_u, c747);
    let c2891 = uint(arena, 2891336453);
    let state = add(arena, state_mul, c2891);
    let s28 = shift_right_const_u32(arena, state, 28);
    let c4 = uint(arena, 4);
    let k = add(arena, s28, c4);
    let shifted = shift_right_u32(arena, state, k);
    let xored = xor_u32(arena, shifted, state);
    let c277 = uint(arena, 277803737);
    let word = mul(arena, xored, c277);
    let w22 = shift_right_const_u32(arena, word, 22);
    let result = xor_u32(arena, w22, word);
    let result_f = to_float(arena, result);
    let scale = float(arena, 1.0 / 4294967296.0);
    mul(arena, result_f, scale)
}

/// `a ^ b` for `u32` nodes, composed bit-by-bit:
/// `sum_i 2^i * (((a >> i) + (b >> i)) % 2)`.
///
/// This is exact (all operations are integer) and uses only frozen variants.
fn xor_u32(arena: &mut NodeArena, a: NodeId, b: NodeId) -> NodeId {
    let mut acc = uint(arena, 0);
    for i in 0..32u32 {
        let pow = 1u32 << i;
        let pow_node = uint(arena, pow);
        let ai = div(arena, a, pow_node);
        let bi = div(arena, b, pow_node);
        let sum = add(arena, ai, bi);
        let two = uint(arena, 2);
        let bit = mod_(arena, sum, two);
        let term = mul(arena, bit, pow_node);
        acc = add(arena, acc, term);
    }
    acc
}

/// `a >> amount` for `u32` nodes with a *dynamic* shift amount.
///
/// Implemented as `a / 2^amount` using `exp2`.  Exact for `amount <= 24`
/// (the PCG hash only shifts by 4..=19).
fn shift_right_u32(arena: &mut NodeArena, a: NodeId, amount: NodeId) -> NodeId {
    let amount_f = to_float(arena, amount);
    let pow_f = exp2(arena, amount_f);
    let pow = to_uint(arena, pow_f);
    div(arena, a, pow)
}

/// `a >> amount` for `u32` nodes with a constant shift amount.
fn shift_right_const_u32(arena: &mut NodeArena, a: NodeId, amount: u32) -> NodeId {
    let divisor = uint(arena, 1u32 << amount);
    div(arena, a, divisor)
}

/// Sine-based random value in `[0, 1)` from a `vec2` UV.
/// Upstream: `rand` in `MathNode.js`.
#[must_use]
pub fn rand(arena: &mut NodeArena, uv: NodeId) -> NodeId {
    let a = vec2(arena, 12.9898, 78.233);
    let dt = dot(arena, uv, a);
    let pi_node = pi(arena);
    let sn = mod_(arena, dt, pi_node);
    let s = sin(arena, sn);
    let c43758 = float(arena, 43_758.547_f32);
    let scaled = mul(arena, s, c43758);
    fract(arena, scaled)
}

// ============================================================================
// Operator overloading (CONTRACTS.md §9.2)
// ============================================================================
//
// `impl Add for NodeId` cannot take an arena, so these allocate into the
// thread-local global arena.  Inspect with [`with_global_arena`].

impl std::ops::Add for NodeId {
    type Output = NodeId;

    fn add(self, rhs: NodeId) -> NodeId {
        mint_global(Node::Add(self, rhs))
    }
}

impl std::ops::Sub for NodeId {
    type Output = NodeId;

    fn sub(self, rhs: NodeId) -> NodeId {
        mint_global(Node::Sub(self, rhs))
    }
}

impl std::ops::Mul for NodeId {
    type Output = NodeId;

    fn mul(self, rhs: NodeId) -> NodeId {
        mint_global(Node::Mul(self, rhs))
    }
}

impl std::ops::Div for NodeId {
    type Output = NodeId;

    fn div(self, rhs: NodeId) -> NodeId {
        mint_global(Node::Div(self, rhs))
    }
}

impl std::ops::Rem for NodeId {
    type Output = NodeId;

    fn rem(self, rhs: NodeId) -> NodeId {
        mint_global(Node::Mod(self, rhs))
    }
}

impl std::ops::Neg for NodeId {
    type Output = NodeId;

    fn neg(self) -> NodeId {
        mint_global(Node::Sub(float_global(0.0), self))
    }
}

/// Internal helper for the mixed-type operator impls: converts a scalar
/// literal to `f32` without a trivial cast for the `f32` case.
trait AsF32 {
    /// Converts `self` to `f32`.
    fn into_f32(self) -> f32;
}

impl AsF32 for f32 {
    #[inline]
    fn into_f32(self) -> f32 {
        self
    }
}

impl AsF32 for f64 {
    #[inline]
    fn into_f32(self) -> f32 {
        self as f32
    }
}

macro_rules! impl_mixed_ops {
    ($($ty:ty => $variant:ident),* $(,)?) => {
        $(
            impl std::ops::Add<$ty> for NodeId {
                type Output = NodeId;
                fn add(self, rhs: $ty) -> NodeId {
                    let rhs = mint_global(Node::$variant(rhs.into_f32()));
                    mint_global(Node::Add(self, rhs))
                }
            }
            impl std::ops::Add<NodeId> for $ty {
                type Output = NodeId;
                fn add(self, rhs: NodeId) -> NodeId {
                    let lhs = mint_global(Node::$variant(self.into_f32()));
                    mint_global(Node::Add(lhs, rhs))
                }
            }
            impl std::ops::Sub<$ty> for NodeId {
                type Output = NodeId;
                fn sub(self, rhs: $ty) -> NodeId {
                    let rhs = mint_global(Node::$variant(rhs.into_f32()));
                    mint_global(Node::Sub(self, rhs))
                }
            }
            impl std::ops::Sub<NodeId> for $ty {
                type Output = NodeId;
                fn sub(self, rhs: NodeId) -> NodeId {
                    let lhs = mint_global(Node::$variant(self.into_f32()));
                    mint_global(Node::Sub(lhs, rhs))
                }
            }
            impl std::ops::Mul<$ty> for NodeId {
                type Output = NodeId;
                fn mul(self, rhs: $ty) -> NodeId {
                    let rhs = mint_global(Node::$variant(rhs.into_f32()));
                    mint_global(Node::Mul(self, rhs))
                }
            }
            impl std::ops::Mul<NodeId> for $ty {
                type Output = NodeId;
                fn mul(self, rhs: NodeId) -> NodeId {
                    let lhs = mint_global(Node::$variant(self.into_f32()));
                    mint_global(Node::Mul(lhs, rhs))
                }
            }
            impl std::ops::Div<$ty> for NodeId {
                type Output = NodeId;
                fn div(self, rhs: $ty) -> NodeId {
                    let rhs = mint_global(Node::$variant(rhs.into_f32()));
                    mint_global(Node::Div(self, rhs))
                }
            }
            impl std::ops::Div<NodeId> for $ty {
                type Output = NodeId;
                fn div(self, rhs: NodeId) -> NodeId {
                    let lhs = mint_global(Node::$variant(self.into_f32()));
                    mint_global(Node::Div(lhs, rhs))
                }
            }
        )*
    };
}

impl_mixed_ops!(f32 => Float, f64 => Float);

// ============================================================================
// `NodeMath` trait (CONTRACTS.md §9.2)
// ============================================================================

/// Method-chaining math surface for [`NodeId`], mirroring Three.js TSL's
/// prototype chaining (`x.sin()`, `v.normalize()`, `a.dot(b)`, ...).
///
/// Each method allocates into the thread-local global arena (see
/// [`with_global_arena`]).  For arena-local construction use the free
/// functions of the same name.
pub trait NodeMath {
    /// `sin(self)`.
    fn sin(self) -> NodeId;
    /// `cos(self)`.
    fn cos(self) -> NodeId;
    /// `tan(self)`.
    fn tan(self) -> NodeId;
    /// `asin(self)`.
    fn asin(self) -> NodeId;
    /// `acos(self)`.
    fn acos(self) -> NodeId;
    /// `atan(self)`.
    fn atan(self) -> NodeId;
    /// `sinh(self)`.
    fn sinh(self) -> NodeId;
    /// `cosh(self)`.
    fn cosh(self) -> NodeId;
    /// `tanh(self)`.
    fn tanh(self) -> NodeId;
    /// `exp(self)`.
    fn exp(self) -> NodeId;
    /// `exp2(self)`.
    fn exp2(self) -> NodeId;
    /// `log(self)`.
    fn log(self) -> NodeId;
    /// `log2(self)`.
    fn log2(self) -> NodeId;
    /// `sqrt(self)`.
    fn sqrt(self) -> NodeId;
    /// `inversesqrt(self)`.
    fn inversesqrt(self) -> NodeId;
    /// `abs(self)`.
    fn abs(self) -> NodeId;
    /// `sign(self)`.
    fn sign(self) -> NodeId;
    /// `floor(self)`.
    fn floor(self) -> NodeId;
    /// `ceil(self)`.
    fn ceil(self) -> NodeId;
    /// `fract(self)`.
    fn fract(self) -> NodeId;
    /// `round(self)`.
    fn round(self) -> NodeId;
    /// `normalize(self)`.
    fn normalize(self) -> NodeId;
    /// `length(self)`.
    fn length(self) -> NodeId;
    /// `lengthSq(self) = dot(self, self)`.
    fn length_sq(self) -> NodeId;
    /// `-self`.
    fn negate(self) -> NodeId;
    /// `1 - self`.
    fn one_minus(self) -> NodeId;
    /// `1 / self`.
    fn reciprocal(self) -> NodeId;
    /// `trunc(self)`.
    fn trunc(self) -> NodeId;
    /// `radians(self)`.
    fn radians(self) -> NodeId;
    /// `degrees(self)`.
    fn degrees(self) -> NodeId;
    /// `clamp(self, 0, 1)`.
    fn saturate(self) -> NodeId;
    /// `cbrt(self)`.
    fn cbrt(self) -> NodeId;
    /// `self * self`.
    fn pow2(self) -> NodeId;
    /// `self^3`.
    fn pow3(self) -> NodeId;
    /// `self^4`.
    fn pow4(self) -> NodeId;
    /// `asinh(self)`.
    fn asinh(self) -> NodeId;
    /// `acosh(self)`.
    fn acosh(self) -> NodeId;
    /// `atanh(self)`.
    fn atanh(self) -> NodeId;
    /// `transpose(self)` (mat4).
    fn transpose(self) -> NodeId;
    /// `determinant(self)` (mat4).
    fn determinant(self) -> NodeId;
    /// `inverse(self)` (mat4).
    fn inverse(self) -> NodeId;
    /// `dot(self, rhs)`.
    fn dot(self, rhs: NodeId) -> NodeId;
    /// `cross(self, rhs)`.
    fn cross(self, rhs: NodeId) -> NodeId;
    /// `distance(self, rhs)`.
    fn distance(self, rhs: NodeId) -> NodeId;
    /// `reflect(self, rhs)`.
    fn reflect(self, rhs: NodeId) -> NodeId;
    /// `pow(self, rhs)`.
    fn pow(self, rhs: NodeId) -> NodeId;
    /// `min(self, rhs)`.
    fn min(self, rhs: NodeId) -> NodeId;
    /// `max(self, rhs)`.
    fn max(self, rhs: NodeId) -> NodeId;
    /// `step(self, rhs)` — `self` is the edge.
    fn step(self, rhs: NodeId) -> NodeId;
    /// `mix(self, rhs, t)` — `self` is `a`.
    fn mix(self, rhs: NodeId, t: NodeId) -> NodeId;
    /// `clamp(self, low, high)`.
    fn clamp(self, low: NodeId, high: NodeId) -> NodeId;
    /// `smoothstep(self, rhs, x)` — `self` is `edge0`.
    fn smoothstep(self, rhs: NodeId, x: NodeId) -> NodeId;
    /// `self + rhs`.
    fn add(self, rhs: NodeId) -> NodeId;
    /// `self - rhs`.
    fn sub(self, rhs: NodeId) -> NodeId;
    /// `self * rhs`.
    fn mul(self, rhs: NodeId) -> NodeId;
    /// `self / rhs`.
    fn div(self, rhs: NodeId) -> NodeId;
    /// `self % rhs`.
    fn rem(self, rhs: NodeId) -> NodeId;
}

impl NodeMath for NodeId {
    #[inline]
    fn sin(self) -> NodeId {
        mint_global(Node::Sin(self))
    }
    #[inline]
    fn cos(self) -> NodeId {
        mint_global(Node::Cos(self))
    }
    #[inline]
    fn tan(self) -> NodeId {
        mint_global(Node::Tan(self))
    }
    #[inline]
    fn asin(self) -> NodeId {
        mint_global(Node::Asin(self))
    }
    #[inline]
    fn acos(self) -> NodeId {
        mint_global(Node::Acos(self))
    }
    #[inline]
    fn atan(self) -> NodeId {
        mint_global(Node::Atan(self))
    }
    #[inline]
    fn sinh(self) -> NodeId {
        mint_global(Node::Sinh(self))
    }
    #[inline]
    fn cosh(self) -> NodeId {
        mint_global(Node::Cosh(self))
    }
    #[inline]
    fn tanh(self) -> NodeId {
        mint_global(Node::Tanh(self))
    }
    #[inline]
    fn exp(self) -> NodeId {
        mint_global(Node::Exp(self))
    }
    #[inline]
    fn exp2(self) -> NodeId {
        mint_global(Node::Exp2(self))
    }
    #[inline]
    fn log(self) -> NodeId {
        mint_global(Node::Log(self))
    }
    #[inline]
    fn log2(self) -> NodeId {
        mint_global(Node::Log2(self))
    }
    #[inline]
    fn sqrt(self) -> NodeId {
        mint_global(Node::Sqrt(self))
    }
    #[inline]
    fn inversesqrt(self) -> NodeId {
        mint_global(Node::Inversesqrt(self))
    }
    #[inline]
    fn abs(self) -> NodeId {
        mint_global(Node::Abs(self))
    }
    #[inline]
    fn sign(self) -> NodeId {
        mint_global(Node::Sign(self))
    }
    #[inline]
    fn floor(self) -> NodeId {
        mint_global(Node::Floor(self))
    }
    #[inline]
    fn ceil(self) -> NodeId {
        mint_global(Node::Ceil(self))
    }
    #[inline]
    fn fract(self) -> NodeId {
        mint_global(Node::Fract(self))
    }
    #[inline]
    fn round(self) -> NodeId {
        mint_global(Node::Round(self))
    }
    #[inline]
    fn normalize(self) -> NodeId {
        mint_global(Node::Normalize(self))
    }
    #[inline]
    fn length(self) -> NodeId {
        mint_global(Node::Length(self))
    }
    #[inline]
    fn length_sq(self) -> NodeId {
        mint_global(Node::Dot(self, self))
    }
    #[inline]
    fn negate(self) -> NodeId {
        mint_global(Node::Sub(float_global(0.0), self))
    }
    #[inline]
    fn one_minus(self) -> NodeId {
        mint_global(Node::Sub(float_global(1.0), self))
    }
    #[inline]
    fn reciprocal(self) -> NodeId {
        mint_global(Node::Div(float_global(1.0), self))
    }
    #[inline]
    fn trunc(self) -> NodeId {
        let s = mint_global(Node::Sign(self));
        let a = mint_global(Node::Abs(self));
        let f = mint_global(Node::Floor(a));
        mint_global(Node::Mul(s, f))
    }
    #[inline]
    fn radians(self) -> NodeId {
        mint_global(Node::Mul(self, float_global(std::f32::consts::PI / 180.0)))
    }
    #[inline]
    fn degrees(self) -> NodeId {
        mint_global(Node::Mul(self, float_global(180.0 / std::f32::consts::PI)))
    }
    #[inline]
    fn saturate(self) -> NodeId {
        let lo = float_global(0.0);
        let hi = float_global(1.0);
        let m = mint_global(Node::Max(self, lo));
        mint_global(Node::Min(m, hi))
    }
    #[inline]
    fn cbrt(self) -> NodeId {
        let s = mint_global(Node::Sign(self));
        let a = mint_global(Node::Abs(self));
        let p = mint_global(Node::Pow(a, float_global(1.0 / 3.0)));
        mint_global(Node::Mul(s, p))
    }
    #[inline]
    fn pow2(self) -> NodeId {
        mint_global(Node::Mul(self, self))
    }
    #[inline]
    fn pow3(self) -> NodeId {
        let x2 = mint_global(Node::Mul(self, self));
        mint_global(Node::Mul(x2, self))
    }
    #[inline]
    fn pow4(self) -> NodeId {
        let x2 = mint_global(Node::Mul(self, self));
        mint_global(Node::Mul(x2, x2))
    }
    #[inline]
    fn asinh(self) -> NodeId {
        let x2 = mint_global(Node::Mul(self, self));
        let s = mint_global(Node::Sqrt(mint_global(Node::Add(x2, float_global(1.0)))));
        mint_global(Node::Log(mint_global(Node::Add(self, s))))
    }
    #[inline]
    fn acosh(self) -> NodeId {
        let x2 = mint_global(Node::Mul(self, self));
        let s = mint_global(Node::Sqrt(mint_global(Node::Sub(x2, float_global(1.0)))));
        mint_global(Node::Log(mint_global(Node::Add(self, s))))
    }
    #[inline]
    fn atanh(self) -> NodeId {
        let num = mint_global(Node::Add(float_global(1.0), self));
        let den = mint_global(Node::Sub(float_global(1.0), self));
        let q = mint_global(Node::Log(mint_global(Node::Div(num, den))));
        mint_global(Node::Mul(float_global(0.5), q))
    }
    #[inline]
    fn transpose(self) -> NodeId {
        mint_global(Node::TransposeMat4(self))
    }
    #[inline]
    fn determinant(self) -> NodeId {
        mint_global(Node::DeterminantMat4(self))
    }
    #[inline]
    fn inverse(self) -> NodeId {
        mint_global(Node::InverseMat4(self))
    }
    #[inline]
    fn dot(self, rhs: NodeId) -> NodeId {
        mint_global(Node::Dot(self, rhs))
    }
    #[inline]
    fn cross(self, rhs: NodeId) -> NodeId {
        mint_global(Node::Cross(self, rhs))
    }
    #[inline]
    fn distance(self, rhs: NodeId) -> NodeId {
        mint_global(Node::Distance(self, rhs))
    }
    #[inline]
    fn reflect(self, rhs: NodeId) -> NodeId {
        mint_global(Node::Reflect(self, rhs))
    }
    #[inline]
    fn pow(self, rhs: NodeId) -> NodeId {
        mint_global(Node::Pow(self, rhs))
    }
    #[inline]
    fn min(self, rhs: NodeId) -> NodeId {
        mint_global(Node::Min(self, rhs))
    }
    #[inline]
    fn max(self, rhs: NodeId) -> NodeId {
        mint_global(Node::Max(self, rhs))
    }
    #[inline]
    fn step(self, rhs: NodeId) -> NodeId {
        mint_global(Node::Step(self, rhs))
    }
    #[inline]
    fn mix(self, rhs: NodeId, t: NodeId) -> NodeId {
        let d = mint_global(Node::Sub(rhs, self));
        let dt = mint_global(Node::Mul(d, t));
        mint_global(Node::Add(self, dt))
    }
    #[inline]
    fn clamp(self, low: NodeId, high: NodeId) -> NodeId {
        let m = mint_global(Node::Max(self, low));
        mint_global(Node::Min(m, high))
    }
    #[inline]
    fn smoothstep(self, rhs: NodeId, x: NodeId) -> NodeId {
        mint_global(Node::SmoothStep {
            edge0: self,
            edge1: rhs,
            x,
        })
    }
    #[inline]
    fn add(self, rhs: NodeId) -> NodeId {
        mint_global(Node::Add(self, rhs))
    }
    #[inline]
    fn sub(self, rhs: NodeId) -> NodeId {
        mint_global(Node::Sub(self, rhs))
    }
    #[inline]
    fn mul(self, rhs: NodeId) -> NodeId {
        mint_global(Node::Mul(self, rhs))
    }
    #[inline]
    fn div(self, rhs: NodeId) -> NodeId {
        mint_global(Node::Div(self, rhs))
    }
    #[inline]
    fn rem(self, rhs: NodeId) -> NodeId {
        mint_global(Node::Mod(self, rhs))
    }
}

// ============================================================================
// Tests
// ============================================================================
//
// The tests evaluate the generated node graphs on the CPU with a small
// interpreter (`eval`) and compare against independent reference
// implementations of the same algorithms (`ref_snoise`, `ref_perlin`,
// `ref_pcg_hash`, matrix helpers).  This proves the node graphs are faithful
// transcriptions of the upstream algorithms without needing a GPU.

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node::{Node, NodeArena, NodeId};
    use crate::types::SwizzleMask;
    use three_math::Color;

    // ------------------------------------------------------------------------
    // CPU value type
    // ------------------------------------------------------------------------

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Val {
        F(f32),
        I(i32),
        U(u32),
        B(bool),
        V2([f32; 2]),
        V3([f32; 3]),
        V4([f32; 4]),
        M3([f32; 9]),
        M4([f32; 16]),
    }

    impl Val {
        fn f(self) -> f32 {
            match self {
                Val::F(v) => v,
                other => panic!("expected f32, got {other:?}"),
            }
        }

        fn v3(self) -> [f32; 3] {
            match self {
                Val::V3(v) => v,
                other => panic!("expected vec3, got {other:?}"),
            }
        }

        fn v4(self) -> [f32; 4] {
            match self {
                Val::V4(v) => v,
                other => panic!("expected vec4, got {other:?}"),
            }
        }

        fn m4(self) -> [f32; 16] {
            match self {
                Val::M4(v) => v,
                other => panic!("expected mat4, got {other:?}"),
            }
        }

        fn m3(self) -> [f32; 9] {
            match self {
                Val::M3(v) => v,
                other => panic!("expected mat3, got {other:?}"),
            }
        }
    }

    fn comps(v: Val) -> ([f32; 4], usize) {
        match v {
            Val::F(x) => ([x, 0.0, 0.0, 0.0], 1),
            Val::V2(x) => ([x[0], x[1], 0.0, 0.0], 2),
            Val::V3(x) => ([x[0], x[1], x[2], 0.0], 3),
            Val::V4(x) => (x, 4),
            other => panic!("not a float vector: {other:?}"),
        }
    }

    fn from_comps(a: [f32; 4], len: usize) -> Val {
        match len {
            1 => Val::F(a[0]),
            2 => Val::V2([a[0], a[1]]),
            3 => Val::V3([a[0], a[1], a[2]]),
            4 => Val::V4(a),
            _ => panic!("bad length {len}"),
        }
    }

    fn bin_f<F>(a: Val, b: Val, f: F) -> Val
    where
        F: Fn(f32, f32) -> f32,
    {
        let (x, lx) = comps(a);
        let (y, ly) = comps(b);
        let len = lx.max(ly);
        let mut out = [0.0f32; 4];
        for i in 0..len {
            let xi = if lx == 1 { x[0] } else { x[i] };
            let yi = if ly == 1 { y[0] } else { y[i] };
            out[i] = f(xi, yi);
        }
        from_comps(out, len)
    }

    /// Converts a scalar `Val` (including integer / bool) to `f32`.
    fn scalar_f32(v: Val) -> f32 {
        match v {
            Val::F(x) => x,
            Val::I(x) => x as f32,
            Val::U(x) => x as f32,
            Val::B(x) => {
                if x {
                    1.0
                } else {
                    0.0
                }
            }
            other => panic!("expected scalar, got {other:?}"),
        }
    }

    fn bin_add(a: Val, b: Val) -> Val {
        match (a, b) {
            (Val::I(x), Val::I(y)) => Val::I(x.wrapping_add(y)),
            (Val::U(x), Val::U(y)) => Val::U(x.wrapping_add(y)),
            (a, b) => bin_f(a, b, |x, y| x + y),
        }
    }

    fn bin_sub(a: Val, b: Val) -> Val {
        match (a, b) {
            (Val::I(x), Val::I(y)) => Val::I(x.wrapping_sub(y)),
            (Val::U(x), Val::U(y)) => Val::U(x.wrapping_sub(y)),
            (a, b) => bin_f(a, b, |x, y| x - y),
        }
    }

    fn bin_div(a: Val, b: Val) -> Val {
        match (a, b) {
            (Val::I(x), Val::I(y)) => Val::I(x / y),
            (Val::U(x), Val::U(y)) => Val::U(x / y),
            (a, b) => bin_f(a, b, |x, y| x / y),
        }
    }

    fn bin_mod(a: Val, b: Val) -> Val {
        match (a, b) {
            (Val::I(x), Val::I(y)) => Val::I(x % y),
            (Val::U(x), Val::U(y)) => Val::U(x % y),
            (a, b) => bin_f(a, b, |x, y| {
                let r = x % y;
                if r != 0.0 && (r < 0.0) != (y < 0.0) {
                    r + y
                } else {
                    r
                }
            }),
        }
    }

    fn bin_pow(a: Val, b: Val) -> Val {
        match (a, b) {
            (Val::I(x), Val::I(y)) => Val::I(x.pow(y as u32)),
            (a, b) => bin_f(a, b, f32::powf),
        }
    }

    fn bin_min(a: Val, b: Val) -> Val {
        match (a, b) {
            (Val::I(x), Val::I(y)) => Val::I(x.min(y)),
            (Val::U(x), Val::U(y)) => Val::U(x.min(y)),
            (a, b) => bin_f(a, b, f32::min),
        }
    }

    fn bin_max(a: Val, b: Val) -> Val {
        match (a, b) {
            (Val::I(x), Val::I(y)) => Val::I(x.max(y)),
            (Val::U(x), Val::U(y)) => Val::U(x.max(y)),
            (a, b) => bin_f(a, b, f32::max),
        }
    }

    // ------------------------------------------------------------------------
    // Matrix reference helpers (column-major, matching WGSL / Three.js)
    // ------------------------------------------------------------------------

    fn m3_mul_v3(m: &[f32; 9], v: &[f32; 3]) -> [f32; 3] {
        [
            m[0] * v[0] + m[3] * v[1] + m[6] * v[2],
            m[1] * v[0] + m[4] * v[1] + m[7] * v[2],
            m[2] * v[0] + m[5] * v[1] + m[8] * v[2],
        ]
    }

    fn m4_mul_v4(m: &[f32; 16], v: &[f32; 4]) -> [f32; 4] {
        [
            m[0] * v[0] + m[4] * v[1] + m[8] * v[2] + m[12] * v[3],
            m[1] * v[0] + m[5] * v[1] + m[9] * v[2] + m[13] * v[3],
            m[2] * v[0] + m[6] * v[1] + m[10] * v[2] + m[14] * v[3],
            m[3] * v[0] + m[7] * v[1] + m[11] * v[2] + m[15] * v[3],
        ]
    }

    fn m4_mul_m4(a: &[f32; 16], b: &[f32; 16]) -> [f32; 16] {
        let mut out = [0.0f32; 16];
        for col in 0..4 {
            for row in 0..4 {
                let mut sum = 0.0;
                for k in 0..4 {
                    sum += a[k * 4 + row] * b[col * 4 + k];
                }
                out[col * 4 + row] = sum;
            }
        }
        out
    }

    fn m3_mul_m3(a: &[f32; 9], b: &[f32; 9]) -> [f32; 9] {
        let mut out = [0.0f32; 9];
        for col in 0..3 {
            for row in 0..3 {
                let mut sum = 0.0;
                for k in 0..3 {
                    sum += a[k * 3 + row] * b[col * 3 + k];
                }
                out[col * 3 + row] = sum;
            }
        }
        out
    }

    fn m4_mul_m3(a: &[f32; 16], b: &[f32; 9]) -> [f32; 16] {
        let mut out = [0.0f32; 16];
        for col in 0..3 {
            for row in 0..4 {
                let mut sum = 0.0;
                for k in 0..3 {
                    sum += a[k * 4 + row] * b[col * 3 + k];
                }
                out[col * 4 + row] = sum;
            }
        }
        out[12] = a[12];
        out[13] = a[13];
        out[14] = a[14];
        out[15] = a[15];
        out
    }

    fn m4_transpose(m: &[f32; 16]) -> [f32; 16] {
        let mut out = [0.0f32; 16];
        for col in 0..4 {
            for row in 0..4 {
                out[row * 4 + col] = m[col * 4 + row];
            }
        }
        out
    }

    fn m4_det(m: &[f32; 16]) -> f32 {
        // Co factor expansion along the first row (column-major input).
        let a00 = m[0];
        let a01 = m[4];
        let a02 = m[8];
        let a03 = m[12];
        let a10 = m[1];
        let a11 = m[5];
        let a12 = m[9];
        let a13 = m[13];
        let a20 = m[2];
        let a21 = m[6];
        let a22 = m[10];
        let a23 = m[14];
        let a30 = m[3];
        let a31 = m[7];
        let a32 = m[11];
        let a33 = m[15];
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
        b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06
    }

    fn m4_inv(m: &[f32; 16]) -> [f32; 16] {
        // Gauss-Jordan elimination on [M | I] (column-major input).
        let mut aug = [[0.0f32; 8]; 4];
        for col in 0..4 {
            for row in 0..4 {
                aug[row][col] = m[col * 4 + row];
            }
            aug[col][4 + col] = 1.0;
        }
        for col in 0..4 {
            // Find the pivot row.
            let mut pivot = col;
            for row in (col + 1)..4 {
                if aug[row][col].abs() > aug[pivot][col].abs() {
                    pivot = row;
                }
            }
            assert!(aug[pivot][col].abs() > 1e-12, "singular matrix");
            if pivot != col {
                aug.swap(pivot, col);
            }
            let piv = aug[col][col];
            for v in &mut aug[col] {
                *v /= piv;
            }
            for row in 0..4 {
                if row != col {
                    let factor = aug[row][col];
                    for k in 0..8 {
                        aug[row][k] -= factor * aug[col][k];
                    }
                }
            }
        }
        let mut out = [0.0f32; 16];
        for col in 0..4 {
            for row in 0..4 {
                out[col * 4 + row] = aug[row][4 + col];
            }
        }
        out
    }

    fn m4_to_m3(m: &[f32; 16]) -> [f32; 9] {
        [m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]]
    }

    // ------------------------------------------------------------------------
    // CPU interpreter for the node graph (memoised: the graph is a DAG with
    // shared subexpressions, so a naive recursive walk is exponential)
    // ------------------------------------------------------------------------

    thread_local! {
        /// Memoisation cache: `NodeId -> (generation, value)`.
        static EVAL_CACHE: RefCell<std::collections::HashMap<NodeId, (u64, Val)>> =
            RefCell::new(std::collections::HashMap::new());
        /// Bumped at every top-level evaluation so stale cache entries are ignored.
        static EVAL_GEN: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    }

    fn bump_eval_gen() {
        EVAL_GEN.with(|g| g.set(g.get().wrapping_add(1)));
    }

    fn eval(arena: &NodeArena, id: NodeId) -> Val {
        let generation = EVAL_GEN.with(std::cell::Cell::get);
        if let Some((cached_gen, v)) = EVAL_CACHE.with(|c| c.borrow().get(&id).copied())
            && cached_gen == generation
        {
            return v;
        }
        let v = eval_uncached(arena, id);
        EVAL_CACHE.with(|c| c.borrow_mut().insert(id, (generation, v)));
        v
    }

    fn eval_uncached(arena: &NodeArena, id: NodeId) -> Val {
        let node = arena
            .get(id)
            .unwrap_or_else(|| panic!("node {id:?} is out of bounds"));
        match *node {
            Node::Float(v) => Val::F(v),
            Node::Int(v) => Val::I(v),
            Node::UInt(v) => Val::U(v),
            Node::Bool(v) => Val::B(v),
            Node::Vec2(v) => Val::V2(v),
            Node::Vec3(v) => Val::V3(v),
            Node::Vec4(v) => Val::V4(v),
            Node::Color(c) => Val::V3([c.r, c.g, c.b]),
            Node::Mat3(v) => Val::M3(v),
            Node::Mat4(v) => Val::M4(v),

            Node::Swizzle { input, mask } => {
                let v = eval(arena, input);
                let (c, _) = comps(v);
                let comps_sel = mask.components();
                let len = mask.len();
                let mut out = [0.0f32; 4];
                for i in 0..len {
                    out[i] = c[comps_sel[i] as usize];
                }
                from_comps(out, len)
            }
            Node::ConstructVec2 { x, y } => {
                let x = scalar_f32(eval(arena, x));
                let y = scalar_f32(eval(arena, y));
                Val::V2([x, y])
            }
            Node::ConstructVec3 { x, y, z } => {
                let x = scalar_f32(eval(arena, x));
                let y = scalar_f32(eval(arena, y));
                let z = scalar_f32(eval(arena, z));
                Val::V3([x, y, z])
            }
            Node::ConstructVec4 { x, y, z, w } => {
                let x = scalar_f32(eval(arena, x));
                let y = scalar_f32(eval(arena, y));
                let z = scalar_f32(eval(arena, z));
                let w = scalar_f32(eval(arena, w));
                Val::V4([x, y, z, w])
            }
            Node::ConstructMat3 { columns } => {
                let c0 = eval(arena, columns[0]).v3();
                let c1 = eval(arena, columns[1]).v3();
                let c2 = eval(arena, columns[2]).v3();
                Val::M3([
                    c0[0], c0[1], c0[2], c1[0], c1[1], c1[2], c2[0], c2[1], c2[2],
                ])
            }
            Node::ConstructMat4 { columns } => {
                let c0 = eval(arena, columns[0]).v4();
                let c1 = eval(arena, columns[1]).v4();
                let c2 = eval(arena, columns[2]).v4();
                let c3 = eval(arena, columns[3]).v4();
                Val::M4([
                    c0[0], c0[1], c0[2], c0[3], c1[0], c1[1], c1[2], c1[3], c2[0], c2[1], c2[2],
                    c2[3], c3[0], c3[1], c3[2], c3[3],
                ])
            }

            Node::Add(a, b) => bin_add(eval(arena, a), eval(arena, b)),
            Node::Sub(a, b) => bin_sub(eval(arena, a), eval(arena, b)),
            Node::Mul(a, b) => {
                let va = eval(arena, a);
                let vb = eval(arena, b);
                match (va, vb) {
                    (Val::M3(m), Val::V3(v)) => Val::V3(m3_mul_v3(&m, &v)),
                    (Val::M4(m), Val::V4(v)) => Val::V4(m4_mul_v4(&m, &v)),
                    (Val::M4(a), Val::M4(b)) => Val::M4(m4_mul_m4(&a, &b)),
                    (Val::M3(a), Val::M3(b)) => Val::M3(m3_mul_m3(&a, &b)),
                    (Val::M4(a), Val::M3(b)) => Val::M4(m4_mul_m3(&a, &b)),
                    (Val::I(x), Val::I(y)) => Val::I(x.wrapping_mul(y)),
                    (Val::U(x), Val::U(y)) => Val::U(x.wrapping_mul(y)),
                    (a, b) => bin_f(a, b, |x, y| x * y),
                }
            }
            Node::Div(a, b) => bin_div(eval(arena, a), eval(arena, b)),
            Node::Mod(a, b) => bin_mod(eval(arena, a), eval(arena, b)),
            Node::Pow(a, b) => bin_pow(eval(arena, a), eval(arena, b)),
            Node::Min(a, b) => bin_min(eval(arena, a), eval(arena, b)),
            Node::Max(a, b) => bin_max(eval(arena, a), eval(arena, b)),
            Node::Step(edge, x) => bin_f(eval(arena, edge), eval(arena, x), |e, v| {
                if v < e { 0.0 } else { 1.0 }
            }),
            Node::SmoothStep { edge0, edge1, x } => {
                let e0 = eval(arena, edge0);
                let e1 = eval(arena, edge1);
                let x = eval(arena, x);
                let (e0c, l0) = comps(e0);
                let (e1c, l1) = comps(e1);
                let (xc, lx) = comps(x);
                let len = l0.max(l1).max(lx);
                let mut out = [0.0f32; 4];
                for i in 0..len {
                    let e0v = if l0 == 1 { e0c[0] } else { e0c[i] };
                    let e1v = if l1 == 1 { e1c[0] } else { e1c[i] };
                    let xv = if lx == 1 { xc[0] } else { xc[i] };
                    let t = ((xv - e0v) / (e1v - e0v)).clamp(0.0, 1.0);
                    out[i] = t * t * (3.0 - 2.0 * t);
                }
                from_comps(out, len)
            }

            Node::Abs(a) => map_f(eval(arena, a), f32::abs),
            Node::Sign(a) => map_f(eval(arena, a), |x| {
                if x > 0.0 {
                    1.0
                } else if x < 0.0 {
                    -1.0
                } else {
                    0.0
                }
            }),
            Node::Floor(a) => map_f(eval(arena, a), f32::floor),
            Node::Ceil(a) => map_f(eval(arena, a), f32::ceil),
            Node::Fract(a) => map_f(eval(arena, a), |x| x - x.floor()),
            Node::Round(a) => map_f(eval(arena, a), f32::round),
            Node::Sin(a) => map_f(eval(arena, a), f32::sin),
            Node::Cos(a) => map_f(eval(arena, a), f32::cos),
            Node::Tan(a) => map_f(eval(arena, a), f32::tan),
            Node::Asin(a) => map_f(eval(arena, a), f32::asin),
            Node::Acos(a) => map_f(eval(arena, a), f32::acos),
            Node::Atan(a) => map_f(eval(arena, a), f32::atan),
            Node::Atan2(a, b) => bin_f(eval(arena, a), eval(arena, b), f32::atan2),
            Node::Sinh(a) => map_f(eval(arena, a), f32::sinh),
            Node::Cosh(a) => map_f(eval(arena, a), f32::cosh),
            Node::Tanh(a) => map_f(eval(arena, a), f32::tanh),
            Node::Exp(a) => map_f(eval(arena, a), f32::exp),
            Node::Exp2(a) => map_f(eval(arena, a), f32::exp2),
            Node::Log(a) => map_f(eval(arena, a), f32::ln),
            Node::Log2(a) => map_f(eval(arena, a), f32::log2),
            Node::Sqrt(a) => map_f(eval(arena, a), f32::sqrt),
            Node::Inversesqrt(a) => map_f(eval(arena, a), |x| 1.0 / x.sqrt()),
            Node::Normalize(a) => {
                let v = eval(arena, a);
                let (c, len) = comps(v);
                let mut sum = 0.0;
                for v in c.iter().take(len) {
                    sum += v * v;
                }
                let inv = 1.0 / sum.sqrt();
                let mut out = [0.0f32; 4];
                for i in 0..len {
                    out[i] = c[i] * inv;
                }
                from_comps(out, len)
            }
            Node::Length(a) => {
                let v = eval(arena, a);
                let (c, len) = comps(v);
                let mut sum = 0.0;
                for v in c.iter().take(len) {
                    sum += v * v;
                }
                Val::F(sum.sqrt())
            }
            Node::Dot(a, b) => {
                let (x, lx) = comps(eval(arena, a));
                let (y, ly) = comps(eval(arena, b));
                let len = lx.max(ly);
                let mut sum = 0.0;
                for i in 0..len {
                    let xi = if lx == 1 { x[0] } else { x[i] };
                    let yi = if ly == 1 { y[0] } else { y[i] };
                    sum += xi * yi;
                }
                Val::F(sum)
            }
            Node::Cross(a, b) => {
                let x = eval(arena, a).v3();
                let y = eval(arena, b).v3();
                Val::V3([
                    x[1] * y[2] - x[2] * y[1],
                    x[2] * y[0] - x[0] * y[2],
                    x[0] * y[1] - x[1] * y[0],
                ])
            }
            Node::Distance(a, b) => {
                let va = eval(arena, a);
                let vb = eval(arena, b);
                let (x, lx) = comps(va);
                let (y, ly) = comps(vb);
                let len = lx.max(ly);
                let mut sum = 0.0;
                for i in 0..len {
                    let xi = if lx == 1 { x[0] } else { x[i] };
                    let yi = if ly == 1 { y[0] } else { y[i] };
                    let d = xi - yi;
                    sum += d * d;
                }
                Val::F(sum.sqrt())
            }
            Node::Reflect(i, n) => {
                let vi = eval(arena, i).v3();
                let vn = eval(arena, n).v3();
                let d = vi[0] * vn[0] + vi[1] * vn[1] + vi[2] * vn[2];
                Val::V3([
                    vi[0] - 2.0 * d * vn[0],
                    vi[1] - 2.0 * d * vn[1],
                    vi[2] - 2.0 * d * vn[2],
                ])
            }
            Node::Refract { input, normal, eta } => {
                let vi = eval(arena, input).v3();
                let vn = eval(arena, normal).v3();
                let eta = eval(arena, eta).f();
                let d = vi[0] * vn[0] + vi[1] * vn[1] + vi[2] * vn[2];
                let k = 1.0 - eta * eta * (1.0 - d * d);
                if k < 0.0 {
                    Val::V3([0.0, 0.0, 0.0])
                } else {
                    let s = k.sqrt();
                    Val::V3([
                        eta * vi[0] - (eta * d + s) * vn[0],
                        eta * vi[1] - (eta * d + s) * vn[1],
                        eta * vi[2] - (eta * d + s) * vn[2],
                    ])
                }
            }

            Node::Mat3MulVec3 { m, v } => {
                let m = eval(arena, m).m3();
                let v = eval(arena, v).v3();
                Val::V3(m3_mul_v3(&m, &v))
            }
            Node::Mat4MulVec4 { m, v } => {
                let m = eval(arena, m).m4();
                let v = eval(arena, v).v4();
                Val::V4(m4_mul_v4(&m, &v))
            }
            Node::Mat4MulMat4 { a, b } => {
                let a = eval(arena, a).m4();
                let b = eval(arena, b).m4();
                Val::M4(m4_mul_m4(&a, &b))
            }
            Node::Mat3MulMat3 { a, b } => {
                let a = eval(arena, a).m3();
                let b = eval(arena, b).m3();
                Val::M3(m3_mul_m3(&a, &b))
            }
            Node::Mat4MulMat3 { a, b } => {
                let a = eval(arena, a).m4();
                let b = eval(arena, b).m3();
                Val::M4(m4_mul_m3(&a, &b))
            }
            Node::InverseMat4(m) => {
                let m = eval(arena, m).m4();
                Val::M4(m4_inv(&m))
            }
            Node::TransposeMat4(m) => {
                let m = eval(arena, m).m4();
                Val::M4(m4_transpose(&m))
            }
            Node::DeterminantMat4(m) => Val::F(m4_det(&eval(arena, m).m4())),
            Node::Mat4ToMat3(m) => Val::M3(m4_to_m3(&eval(arena, m).m4())),

            Node::ToFloat(a) => Val::F(match eval(arena, a) {
                Val::F(v) => v,
                Val::I(v) => v as f32,
                Val::U(v) => v as f32,
                Val::B(v) => {
                    if v {
                        1.0
                    } else {
                        0.0
                    }
                }
                other => panic!("ToFloat on {other:?}"),
            }),
            Node::ToInt(a) => Val::I(match eval(arena, a) {
                Val::F(v) => v as i32,
                Val::I(v) => v,
                Val::U(v) => v as i32,
                other => panic!("ToInt on {other:?}"),
            }),
            Node::ToUInt(a) => Val::U(match eval(arena, a) {
                Val::F(v) => v as u32,
                Val::I(v) => v as u32,
                Val::U(v) => v,
                other => panic!("ToUInt on {other:?}"),
            }),
            Node::ToBool(a) => Val::B(match eval(arena, a) {
                Val::B(v) => v,
                Val::F(v) => v != 0.0,
                Val::I(v) => v != 0,
                Val::U(v) => v != 0,
                other => panic!("ToBool on {other:?}"),
            }),
            Node::ToVec2(a) => {
                let v = eval(arena, a);
                let (c, _) = comps(v);
                Val::V2([c[0], c[1]])
            }
            Node::ToVec3(a) => {
                let v = eval(arena, a);
                let (c, _) = comps(v);
                Val::V3([c[0], c[1], c[2]])
            }
            Node::ToVec4(a) => {
                let v = eval(arena, a);
                let (c, _) = comps(v);
                Val::V4(c)
            }
            Node::ToColor(a) => {
                let v = eval(arena, a);
                let (c, _) = comps(v);
                Val::V3([c[0], c[1], c[2]])
            }

            Node::Select {
                cond,
                if_true,
                if_false,
            } => {
                let c = eval(arena, cond);
                let t = eval(arena, if_true);
                let f = eval(arena, if_false);
                match c {
                    Val::F(cv) => {
                        if cv == 0.0 {
                            f
                        } else {
                            t
                        }
                    }
                    Val::B(cb) => {
                        if cb {
                            t
                        } else {
                            f
                        }
                    }
                    _ => {
                        // Per-component select (vector condition).
                        let (cc, lc) = comps(c);
                        let (tc, lt) = comps(t);
                        let (fc, lf) = comps(f);
                        let len = lc.max(lt).max(lf);
                        let mut out = [0.0f32; 4];
                        for i in 0..len {
                            let cvi = if lc == 1 { cc[0] } else { cc[i] };
                            let tv = if lt == 1 { tc[0] } else { tc[i] };
                            let fv = if lf == 1 { fc[0] } else { fc[i] };
                            out[i] = if cvi == 0.0 { fv } else { tv };
                        }
                        from_comps(out, len)
                    }
                }
            }
            Node::If { cond, then, else_ } => {
                let truthy = match eval(arena, cond) {
                    Val::B(b) => b,
                    Val::F(f) => f != 0.0,
                    Val::I(i) => i != 0,
                    Val::U(u) => u != 0,
                    other => panic!("If condition must be scalar: {other:?}"),
                };
                if truthy {
                    eval(arena, then)
                } else {
                    match else_ {
                        Some(e) => eval(arena, e),
                        None => Val::F(0.0),
                    }
                }
            }

            // Accessors: deterministic defaults for CPU evaluation.
            Node::Uv { .. } | Node::Uv2 | Node::Uv3 => Val::V2([0.0, 0.0]),
            Node::Position
            | Node::PositionWorld
            | Node::PositionLocal
            | Node::Normal
            | Node::NormalWorld
            | Node::NormalLocal
            | Node::NormalView
            | Node::ViewDirection
            | Node::ViewPosition
            | Node::CameraPosition
            | Node::ColorConvert { .. } => Val::V3([0.0, 0.0, 0.0]),
            Node::Alpha => Val::F(0.0),
            Node::VertexColor => Val::V4([0.0, 0.0, 0.0, 0.0]),
            Node::ModelViewMatrix
            | Node::ProjectionMatrix
            | Node::ModelMatrix
            | Node::ViewMatrix => Val::M4([
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ]),
            Node::NormalMatrix => Val::M3([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
            Node::Time | Node::Timer => Val::F(0.0),
            Node::FrameId | Node::InstanceIndex | Node::DrawId => Val::U(0),
            Node::FrontFacing => Val::B(true),

            Node::Var(_)
            | Node::Call { .. }
            | Node::TextureSample { .. }
            | Node::TextureSampleLevel { .. }
            | Node::TextureSampleBias { .. }
            | Node::TextureLoad { .. }
            | Node::Lighting { .. }
            | Node::Pbr { .. }
            | Node::Fog { .. }
            | Node::ToneMapping { .. }
            | Node::Skinning { .. }
            | Node::Morph { .. } => panic!("unsupported node in CPU evaluator: {node:?}"),
        }
    }

    fn map_f<F>(v: Val, f: F) -> Val
    where
        F: Fn(f32) -> f32,
    {
        let (c, len) = comps(v);
        let mut out = [0.0f32; 4];
        for i in 0..len {
            out[i] = f(c[i]);
        }
        from_comps(out, len)
    }

    fn eval_arena(arena: &NodeArena, id: NodeId) -> Val {
        bump_eval_gen();
        eval(arena, id)
    }

    fn eval_global(id: NodeId) -> Val {
        with_global_arena(|arena| {
            bump_eval_gen();
            eval(arena, id)
        })
    }

    // ------------------------------------------------------------------------
    // Independent reference implementations
    // ------------------------------------------------------------------------

    /// Direct transcription of the Ashima simplex algorithm (the same one
    /// `snoise` ports), written with plain arrays so it is independent of the
    /// node graph.
    fn ref_snoise(v: [f32; 3]) -> f32 {
        let dot3 = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let dot4 = |a: [f32; 4], b: [f32; 4]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
        let c = [1.0f32 / 6.0, 1.0 / 3.0];
        let d = [0.0f32, 0.5, 1.0, 2.0];
        let cyyy = [c[1]; 3];
        let cxxx = [c[0]; 3];
        let i = [
            (v[0] + dot3(v, cyyy)).floor(),
            (v[1] + dot3(v, cyyy)).floor(),
            (v[2] + dot3(v, cyyy)).floor(),
        ];
        let x0 = [
            v[0] - i[0] + dot3(i, cxxx),
            v[1] - i[1] + dot3(i, cxxx),
            v[2] - i[2] + dot3(i, cxxx),
        ];
        let g: [f32; 3] = [
            if x0[0] >= x0[1] { 1.0 } else { 0.0 },
            if x0[1] >= x0[2] { 1.0 } else { 0.0 },
            if x0[2] >= x0[0] { 1.0 } else { 0.0 },
        ];
        let l = [1.0 - g[0], 1.0 - g[1], 1.0 - g[2]];
        let i1 = [g[0].min(l[2]), g[1].min(l[0]), g[2].min(l[1])];
        let i2 = [g[0].max(l[2]), g[1].max(l[0]), g[2].max(l[1])];
        let x1 = [
            x0[0] - i1[0] + c[0],
            x0[1] - i1[1] + c[0],
            x0[2] - i1[2] + c[0],
        ];
        let x2 = [
            x0[0] - i2[0] + c[1],
            x0[1] - i2[1] + c[1],
            x0[2] - i2[2] + c[1],
        ];
        let x3 = [x0[0] - d[1], x0[1] - d[1], x0[2] - d[1]];
        let i289 = [i[0] % 289.0, i[1] % 289.0, i[2] % 289.0];
        let permute = |x: [f32; 4]| {
            x.map(|v| {
                let t = ((v * 34.0) + 1.0) * v;
                t - (t / 289.0).floor() * 289.0
            })
        };
        let t0 = [i289[2], i289[2] + i1[2], i289[2] + i2[2], i289[2] + 1.0];
        let p0 = permute(t0);
        let t1 = [
            p0[0] + i289[1],
            p0[1] + i289[1] + i1[1],
            p0[2] + i289[1] + i2[1],
            p0[3] + i289[1] + 1.0,
        ];
        let p1 = permute(t1);
        let t2 = [
            p1[0] + i289[0],
            p1[1] + i289[0] + i1[0],
            p1[2] + i289[0] + i2[0],
            p1[3] + i289[0] + 1.0,
        ];
        let p = permute(t2);
        let n_ = 1.0f32 / 7.0;
        let ns = [n_ * d[3] - d[0], n_ * d[1] - d[2], n_ * d[2] - d[0]];
        let j = p.map(|v| v - 49.0 * (v * ns[2] * ns[2]).floor());
        let x_ = j.map(|v| (v * ns[2]).floor());
        let x = x_.map(|v| v * ns[0] + ns[1]);
        let y = [
            (j[0] - 7.0 * x_[0]).floor() * ns[0] + ns[1],
            (j[1] - 7.0 * x_[1]).floor() * ns[0] + ns[1],
            (j[2] - 7.0 * x_[2]).floor() * ns[0] + ns[1],
            (j[3] - 7.0 * x_[3]).floor() * ns[0] + ns[1],
        ];
        let h = [
            1.0 - x[0].abs() - y[0].abs(),
            1.0 - x[1].abs() - y[1].abs(),
            1.0 - x[2].abs() - y[2].abs(),
            1.0 - x[3].abs() - y[3].abs(),
        ];
        let b0 = [x[0], x[1], y[0], y[1]];
        let b1 = [x[2], x[3], y[2], y[3]];
        let s0 = b0.map(|v| v.floor() * 2.0 + 1.0);
        let s1 = b1.map(|v| v.floor() * 2.0 + 1.0);
        let sh = h.map(|v| if v > 0.0 { 0.0 } else { -1.0 });
        let a0 = [
            b0[0] + s0[0] * sh[0],
            b0[2] + s0[2] * sh[0],
            b0[1] + s0[1] * sh[1],
            b0[3] + s0[3] * sh[1],
        ];
        let a1 = [
            b1[0] + s1[0] * sh[2],
            b1[2] + s1[2] * sh[2],
            b1[1] + s1[1] * sh[3],
            b1[3] + s1[3] * sh[3],
        ];
        let p0v = [a0[0], a0[1], h[0]];
        let p1v = [a0[2], a0[3], h[1]];
        let p2v = [a1[0], a1[1], h[2]];
        let p3v = [a1[2], a1[3], h[3]];
        let norm = [
            1.0 / p0v.map(|v| v * v).iter().sum::<f32>().sqrt(),
            1.0 / p1v.map(|v| v * v).iter().sum::<f32>().sqrt(),
            1.0 / p2v.map(|v| v * v).iter().sum::<f32>().sqrt(),
            1.0 / p3v.map(|v| v * v).iter().sum::<f32>().sqrt(),
        ];
        let p0n = p0v.map(|v| v * norm[0]);
        let p1n = p1v.map(|v| v * norm[1]);
        let p2n = p2v.map(|v| v * norm[2]);
        let p3n = p3v.map(|v| v * norm[3]);
        let m = [
            (0.6 - dot3(x0, x0)).max(0.0),
            (0.6 - dot3(x1, x1)).max(0.0),
            (0.6 - dot3(x2, x2)).max(0.0),
            (0.6 - dot3(x3, x3)).max(0.0),
        ];
        let m3 = m.map(|v| v * v * v);
        let dots = [dot3(p0n, x0), dot3(p1n, x1), dot3(p2n, x2), dot3(p3n, x3)];
        0.5 + 12.0 * dot4(m3, dots)
    }

    /// Direct transcription of the continuous-gradient Perlin noise.
    fn ref_perlin(p: [f32; 3]) -> f32 {
        let cell = p.map(f32::floor);
        let f = p.map(|v| v - v.floor());
        let u = f.map(|v| v * v * (3.0 - 2.0 * v));
        let corner = |offset: [f32; 3]| {
            let c = cell.map(|v| v + offset[0]);
            let c = [c[0], c[1], c[2]];
            let _ = c;
            let cell = [
                cell[0] + offset[0],
                cell[1] + offset[1],
                cell[2] + offset[2],
            ];
            let d = cell[0] * 127.1 + cell[1] * 311.7 + cell[2] * 74.7;
            let h = (d.sin() * 43_758.547_f32).fract();
            let theta = h * std::f32::consts::TAU;
            let g = [theta.sin(), theta.cos(), (theta * 2.0).sin()];
            let df = [f[0] - offset[0], f[1] - offset[1], f[2] - offset[2]];
            g[0] * df[0] + g[1] * df[1] + g[2] * df[2]
        };
        let n000 = corner([0.0, 0.0, 0.0]);
        let n100 = corner([1.0, 0.0, 0.0]);
        let n010 = corner([0.0, 1.0, 0.0]);
        let n110 = corner([1.0, 1.0, 0.0]);
        let n001 = corner([0.0, 0.0, 1.0]);
        let n101 = corner([1.0, 0.0, 1.0]);
        let n011 = corner([0.0, 1.0, 1.0]);
        let n111 = corner([1.0, 1.0, 1.0]);
        let x00 = n000 + (n100 - n000) * u[0];
        let x10 = n010 + (n110 - n010) * u[0];
        let x01 = n001 + (n101 - n001) * u[0];
        let x11 = n011 + (n111 - n011) * u[0];
        let y0 = x00 + (x10 - x00) * u[1];
        let y1 = x01 + (x11 - x01) * u[1];
        y0 + (y1 - y0) * u[2]
    }

    /// Exact PCG hash from `Hash.js`.
    fn ref_pcg_hash(seed: u32) -> f32 {
        let state = seed.wrapping_mul(747796405).wrapping_add(2891336453);
        let word = state.wrapping_shr((state >> 28) + 4) ^ state;
        let word = word.wrapping_mul(277803737);
        let result = (word >> 22) ^ word;
        (result as f32) * (1.0 / 4294967296.0)
    }

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() <= 1e-5 * a.abs().max(b.abs()).max(1.0)
    }

    fn assert_v3_close(a: [f32; 3], b: [f32; 3], eps: f32) {
        for i in 0..3 {
            assert!((a[i] - b[i]).abs() <= eps, "component {i}: {a:?} != {b:?}");
        }
    }

    // ------------------------------------------------------------------------
    // Acceptance tests
    // ------------------------------------------------------------------------

    #[test]
    fn math_add_sub_mul_div() {
        let mut arena = NodeArena::new();
        let a = vec3(&mut arena, 1.0, 2.0, 3.0);
        let b = vec3(&mut arena, 4.0, 5.0, 6.0);
        let sum = add(&mut arena, a, b);
        let diff = sub(&mut arena, a, b);
        let prod = mul(&mut arena, a, b);
        let quot = div(&mut arena, a, b);
        assert_v3_close(eval_arena(&arena, sum).v3(), [5.0, 7.0, 9.0], 1e-6);
        assert_v3_close(eval_arena(&arena, diff).v3(), [-3.0, -3.0, -3.0], 1e-6);
        assert_v3_close(eval_arena(&arena, prod).v3(), [4.0, 10.0, 18.0], 1e-6);
        assert_v3_close(eval_arena(&arena, quot).v3(), [0.25, 0.4, 0.5], 1e-6);
        // scalar broadcasting
        let ten = float(&mut arena, 10.0);
        let s = add(&mut arena, a, ten);
        assert_v3_close(eval_arena(&arena, s).v3(), [11.0, 12.0, 13.0], 1e-6);
    }

    #[test]
    fn math_pow_sqrt_exp_log() {
        let mut arena = NodeArena::new();
        let x = float(&mut arena, 2.0);
        let two = float(&mut arena, 2.0);
        let four_lit = float(&mut arena, 4.0);
        let four = pow(&mut arena, x, two);
        let two_r = sqrt(&mut arena, four_lit);
        let e2 = exp(&mut arena, x);
        let e = float(&mut arena, std::f32::consts::E);
        let l = log(&mut arena, e);
        let three = float(&mut arena, 3.0);
        let e2b = exp2(&mut arena, three);
        let eight = float(&mut arena, 8.0);
        let l2 = log2(&mut arena, eight);
        let inv = inversesqrt(&mut arena, four_lit);
        assert!(close(eval_arena(&arena, four).f(), 4.0));
        assert!(close(eval_arena(&arena, two_r).f(), 2.0));
        assert!(close(
            eval_arena(&arena, e2).f(),
            std::f32::consts::E.powi(2)
        ));
        assert!(close(eval_arena(&arena, l).f(), 1.0));
        assert!(close(eval_arena(&arena, e2b).f(), 8.0));
        assert!(close(eval_arena(&arena, l2).f(), 3.0));
        assert!(close(eval_arena(&arena, inv).f(), 0.5));
    }

    #[test]
    fn math_sin_cos_tan() {
        let mut arena = NodeArena::new();
        let half = float(&mut arena, std::f32::consts::FRAC_PI_2);
        let quarter = float(&mut arena, std::f32::consts::FRAC_PI_4);
        let zero = float(&mut arena, 0.0);
        let one = float(&mut arena, 1.0);
        let s = sin(&mut arena, half);
        let c = cos(&mut arena, zero);
        let t = tan(&mut arena, quarter);
        let asin = asin(&mut arena, one);
        let acos = acos(&mut arena, zero);
        let atan = atan(&mut arena, one);
        let atan2 = atan2(&mut arena, one, one);
        let sinh = sinh(&mut arena, zero);
        let cosh = cosh(&mut arena, zero);
        let tanh = tanh(&mut arena, zero);
        assert!(close(eval_arena(&arena, s).f(), 1.0));
        assert!(close(eval_arena(&arena, c).f(), 1.0));
        assert!(close(eval_arena(&arena, t).f(), 1.0));
        assert!(close(
            eval_arena(&arena, asin).f(),
            std::f32::consts::FRAC_PI_2
        ));
        assert!(close(
            eval_arena(&arena, acos).f(),
            std::f32::consts::FRAC_PI_2
        ));
        assert!(close(
            eval_arena(&arena, atan).f(),
            std::f32::consts::FRAC_PI_4
        ));
        assert!(close(
            eval_arena(&arena, atan2).f(),
            std::f32::consts::FRAC_PI_4
        ));
        assert!(close(eval_arena(&arena, sinh).f(), 0.0));
        assert!(close(eval_arena(&arena, cosh).f(), 1.0));
        assert!(close(eval_arena(&arena, tanh).f(), 0.0));
    }

    #[test]
    fn math_dot_cross_normalize() {
        let mut arena = NodeArena::new();
        let a = vec3(&mut arena, 1.0, 2.0, 3.0);
        let b = vec3(&mut arena, 4.0, 5.0, 6.0);
        let d = dot(&mut arena, a, b);
        let c = cross(&mut arena, a, b);
        let n34 = vec3(&mut arena, 3.0, 4.0, 0.0);
        let n = normalize(&mut arena, n34);
        let l = length(&mut arena, n34);
        let dist = distance(&mut arena, a, b);
        let incident = vec3(&mut arena, 1.0, -1.0, 0.0);
        let normal = vec3(&mut arena, 0.0, 1.0, 0.0);
        let r = reflect(&mut arena, incident, normal);
        assert!(close(eval_arena(&arena, d).f(), 32.0));
        assert_v3_close(eval_arena(&arena, c).v3(), [-3.0, 6.0, -3.0], 1e-6);
        assert_v3_close(eval_arena(&arena, n).v3(), [0.6, 0.8, 0.0], 1e-6);
        assert!(close(eval_arena(&arena, l).f(), 5.0));
        assert!(close(eval_arena(&arena, dist).f(), 27.0f32.sqrt()));
        assert_v3_close(eval_arena(&arena, r).v3(), [1.0, 1.0, 0.0], 1e-6);
    }

    #[test]
    fn math_matrix_mul() {
        let mut arena = NodeArena::new();
        // Column-major mat4: columns (1,0,0,0),(0,2,0,0),(0,0,3,0),(0,0,0,1)
        let m = mat4(
            &mut arena,
            [
                1.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
        );
        let v = vec4(&mut arena, 1.0, 1.0, 1.0, 1.0);
        let r = mat4_mul_vec4(&mut arena, m, v);
        let rv = eval_arena(&arena, r).v4();
        assert_v3_close([rv[0], rv[1], rv[2]], [1.0, 2.0, 3.0], 1e-6);
        // mat3 * vec3
        let m3 = mat3(&mut arena, [1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0]);
        let v3 = vec3(&mut arena, 1.0, 1.0, 1.0);
        let r3 = mat3_mul_vec3_node(&mut arena, m3, v3);
        assert_v3_close(eval_arena(&arena, r3).v3(), [1.0, 2.0, 3.0], 1e-6);
        // mat4 * mat4
        let ident = mat4(
            &mut arena,
            [
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
        );
        let mm = mat4_mul_mat4(&mut arena, m, ident);
        assert_eq!(eval_arena(&arena, mm).m4(), eval_arena(&arena, m).m4());
        // mat3 * mat3
        let m3b = mat3(&mut arena, [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
        let mm3 = mat3_mul_mat3(&mut arena, m3, m3b);
        assert_eq!(eval_arena(&arena, mm3).m3(), eval_arena(&arena, m3).m3());
    }

    #[test]
    fn math_matrix_inverse_transpose() {
        let mut arena = NodeArena::new();
        // Non-singular column-major mat4.
        let m = mat4(
            &mut arena,
            [
                2.0, 0.0, 1.0, 0.0, 0.0, 3.0, -1.0, 0.0, 1.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
        );
        let inv = inverse_mat4(&mut arena, m);
        let det = determinant_mat4(&mut arena, m);
        let tr = transpose_mat4(&mut arena, m);
        let m3 = mat4_to_mat3(&mut arena, m);
        let inv_v = eval_arena(&arena, inv).m4();
        let det_v = eval_arena(&arena, det).f();
        let tr_v = eval_arena(&arena, tr).m4();
        let m3_v = eval_arena(&arena, m3).m3();
        let mv = eval_arena(&arena, m).m4();
        // inverse * m == identity
        let prod = m4_mul_m4(&inv_v, &mv);
        let ident = [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        for i in 0..16 {
            assert!(
                (prod[i] - ident[i]).abs() < 1e-4,
                "inv*m[{i}] = {}",
                prod[i]
            );
        }
        assert!(close(det_v, m4_det(&mv)));
        assert_eq!(tr_v, m4_transpose(&mv));
        assert_eq!(m3_v, m4_to_m3(&mv));
    }

    #[test]
    fn math_noise_perlin() {
        let mut arena = NodeArena::new();
        let pts = [
            [0.0, 0.0, 0.0],
            [1.0, 2.0, 3.0],
            [0.5, 0.5, 0.5],
            [1.5, -0.7, 2.3],
            [-4.1, 0.9, -1.2],
            [10.0, 10.0, 10.0],
            [0.1, 0.2, 0.3],
            [3.7, 1.2, 9.9],
        ];
        for p in pts {
            let v = vec3(&mut arena, p[0], p[1], p[2]);
            let node = perlin_noise(&mut arena, v);
            let got = eval_arena(&arena, node).f();
            let want = ref_perlin(p);
            assert!(close(got, want), "perlin({p:?}) = {got}, want {want}");
        }
        // Lattice points vanish (all corner offsets are zero).
        for p in [[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [-2.0, 5.0, 1.0]] {
            let v = vec3(&mut arena, p[0], p[1], p[2]);
            let node = perlin_noise(&mut arena, v);
            assert!(
                eval_arena(&arena, node).f().abs() < 1e-5,
                "perlin at lattice {p:?} should be 0"
            );
        }
        // Determinism + range.
        let v1 = vec3(&mut arena, 1.5, -0.7, 2.3);
        let n1 = perlin_noise(&mut arena, v1);
        let n2 = perlin_noise(&mut arena, v1);
        assert_eq!(eval_arena(&arena, n1).f(), eval_arena(&arena, n2).f());
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        for k in 0..200 {
            let p = [
                (k as f32) * 0.37 - 5.0,
                (k as f32) * 0.11 - 2.0,
                (k as f32) * 0.53 - 7.0,
            ];
            let v = vec3(&mut arena, p[0], p[1], p[2]);
            let node = perlin_noise(&mut arena, v);
            let val = eval_arena(&arena, node).f();
            min = min.min(val);
            max = max.max(val);
        }
        assert!(min > -1.5 && max < 1.5, "perlin range [{min}, {max}]");
    }

    #[test]
    fn math_noise_simplex() {
        let mut arena = NodeArena::new();
        let pts = [
            [0.0, 0.0, 0.0],
            [1.0, 2.0, 3.0],
            [0.5, 0.5, 0.5],
            [1.5, -0.7, 2.3],
            [-4.1, 0.9, -1.2],
            [10.0, 10.0, 10.0],
            [0.1, 0.2, 0.3],
            [3.7, 1.2, 9.9],
            [-1.0, -1.0, -1.0],
            [100.0, 0.0, 0.0],
        ];
        for p in pts {
            let v = vec3(&mut arena, p[0], p[1], p[2]);
            let node = snoise(&mut arena, v);
            let got = eval_arena(&arena, node).f();
            let want = ref_snoise(p);
            assert!(close(got, want), "snoise({p:?}) = {got}, want {want}");
        }
        // Determinism.
        let v = vec3(&mut arena, 1.5, -0.7, 2.3);
        let n1 = snoise(&mut arena, v);
        let n2 = snoise(&mut arena, v);
        assert_eq!(eval_arena(&arena, n1).f(), eval_arena(&arena, n2).f());
        // Range over a deterministic sweep.
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        for k in 0..300 {
            let p = [
                (k as f32) * 0.37 - 5.0,
                (k as f32) * 0.11 - 2.0,
                (k as f32) * 0.53 - 7.0,
            ];
            let v = vec3(&mut arena, p[0], p[1], p[2]);
            let node = snoise(&mut arena, v);
            let val = eval_arena(&arena, node).f();
            min = min.min(val);
            max = max.max(val);
        }
        assert!(min > -1.5 && max < 1.5, "snoise range [{min}, {max}]");
        // snoise_vec3 returns three independent samples.
        let v = vec3(&mut arena, 1.0, 2.0, 3.0);
        let sv = snoise_vec3(&mut arena, v);
        let out = eval_arena(&arena, sv).v3();
        assert!(out.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn math_hash() {
        let mut arena = NodeArena::new();
        for seed in [0u32, 1, 2, 42, 12345, 0xFFFF_FFFF, 0xDEAD_BEEF, 0x1234_5678] {
            let s = uint(&mut arena, seed);
            let node = hash(&mut arena, s);
            let got = eval_arena(&arena, node).f();
            let want = ref_pcg_hash(seed);
            assert!(close(got, want), "hash({seed}) = {got}, want {want}");
            assert!(
                (0.0..1.0).contains(&got),
                "hash({seed}) out of range: {got}"
            );
        }
        // Distinct seeds produce distinct values (no trivial collisions).
        let s1 = uint(&mut arena, 1);
        let s2 = uint(&mut arena, 2);
        let a = hash(&mut arena, s1);
        let b = hash(&mut arena, s2);
        assert_ne!(eval_arena(&arena, a).f(), eval_arena(&arena, b).f());
    }

    #[test]
    fn math_conditional_select() {
        let mut arena = NodeArena::new();
        let cond = bool_node(&mut arena, true);
        let cond_f = bool_node(&mut arena, false);
        let a = float(&mut arena, 10.0);
        let b = float(&mut arena, 20.0);
        let s = select(&mut arena, cond, a, b);
        assert!(close(eval_arena(&arena, s).f(), 10.0));
        let s2 = select(&mut arena, cond_f, a, b);
        assert!(close(eval_arena(&arena, s2).f(), 20.0));
        // if_ statement form
        let i = if_(&mut arena, cond, a, Some(b));
        assert!(close(eval_arena(&arena, i).f(), 10.0));
        let i2 = if_(&mut arena, cond_f, a, Some(b));
        assert!(close(eval_arena(&arena, i2).f(), 20.0));
        // per-component select on vectors
        let cv = vec3(&mut arena, 1.0, 0.0, 1.0);
        let tv = vec3(&mut arena, 1.0, 1.0, 1.0);
        let fv = vec3(&mut arena, 0.0, 0.0, 0.0);
        let half = float(&mut arena, 0.5);
        let mask = step(&mut arena, half, cv);
        let sv = select(&mut arena, mask, tv, fv);
        assert_v3_close(eval_arena(&arena, sv).v3(), [1.0, 0.0, 1.0], 1e-6);
    }

    #[test]
    fn math_operator_overloading() {
        let _ = drain_global_arena();
        let a = float_global(3.0);
        let b = float_global(4.0);
        let sum = a + b;
        let diff = a - b;
        let prod = a * b;
        let quot = a / b;
        let neg = -a;
        assert!(close(eval_global(sum).f(), 7.0));
        assert!(close(eval_global(diff).f(), -1.0));
        assert!(close(eval_global(prod).f(), 12.0));
        assert!(close(eval_global(quot).f(), 0.75));
        assert!(close(eval_global(neg).f(), -3.0));
        // mixed scalar ops
        let m1 = a + 1.0;
        let m2 = 1.0 + a;
        let m3 = a - 1.0;
        let m4 = 1.0 - a;
        let m5 = a * 2.0;
        let m6 = 2.0 * a;
        let m7 = a / 2.0;
        let m8 = 2.0 / a;
        assert!(close(eval_global(m1).f(), 4.0));
        assert!(close(eval_global(m2).f(), 4.0));
        assert!(close(eval_global(m3).f(), 2.0));
        assert!(close(eval_global(m4).f(), -2.0));
        assert!(close(eval_global(m5).f(), 6.0));
        assert!(close(eval_global(m6).f(), 6.0));
        assert!(close(eval_global(m7).f(), 1.5));
        assert!(close(eval_global(m8).f(), 2.0 / 3.0));
        // Rem
        let two = float_global(2.0);
        let r = a % two;
        assert!(close(eval_global(r).f(), 1.0));
    }

    #[test]
    fn math_node_math_trait() {
        let _ = drain_global_arena();
        let x = float_global(2.0);
        assert!(close(eval_global(x.sin().sin()).f(), 2.0f32.sin().sin()));
        assert!(close(eval_global(x.cos()).f(), 2.0f32.cos()));
        assert!(close(eval_global(x.tan()).f(), 2.0f32.tan()));
        assert!(close(eval_global(x.sqrt()).f(), 2.0f32.sqrt()));
        assert!(close(eval_global(x.exp()).f(), 2.0f32.exp()));
        assert!(close(eval_global(x.log()).f(), 2.0f32.ln()));
        assert!(close(eval_global(x.abs()).f(), 2.0));
        assert!(close(eval_global(x.pow2()).f(), 4.0));
        assert!(close(eval_global(x.pow3()).f(), 8.0));
        assert!(close(eval_global(x.pow4()).f(), 16.0));
        assert!(close(eval_global(x.reciprocal()).f(), 0.5));
        assert!(close(eval_global(x.one_minus()).f(), -1.0));
        assert!(close(eval_global(x.negate()).f(), -2.0));
        assert!(close(eval_global(x.saturate()).f(), 1.0));
        let y = float_global(0.5);
        assert!(close(eval_global(NodeMath::min(x, y)).f(), 0.5));
        assert!(close(eval_global(NodeMath::max(x, y)).f(), 2.0));
        let three = float_global(3.0);
        assert!(close(eval_global(x.pow(three)).f(), 8.0));
        let v = vec3_global(3.0, 4.0, 0.0);
        assert_v3_close(eval_global(v.normalize()).v3(), [0.6, 0.8, 0.0], 1e-5);
        assert!(close(eval_global(v.length()).f(), 5.0));
        assert!(close(eval_global(v.length_sq()).f(), 25.0));
        let w = vec3_global(1.0, 0.0, 0.0);
        assert!(close(eval_global(v.dot(w)).f(), 3.0));
        assert!(close(eval_global(v.distance(w)).f(), 20.0f32.sqrt()));
        // add/sub/mul/div methods
        assert!(close(eval_global(x.add(y)).f(), 2.5));
        assert!(close(eval_global(x.sub(y)).f(), 1.5));
        assert!(close(eval_global(x.mul(y)).f(), 1.0));
        assert!(close(eval_global(x.div(y)).f(), 4.0));
    }

    // ------------------------------------------------------------------------
    // Extra coverage
    // ------------------------------------------------------------------------

    fn vec3_global(x: f32, y: f32, z: f32) -> NodeId {
        // Build directly in the global arena so child references stay valid.
        with_global_arena(|arena| {
            let x = float(arena, x);
            let y = float(arena, y);
            let z = float(arena, z);
            vec3(arena, x, y, z)
        })
    }

    #[test]
    fn math_literals_and_constructors() {
        let mut arena = NodeArena::new();
        let f15 = float(&mut arena, 1.5);
        assert_eq!(eval_arena(&arena, f15), Val::F(1.5));
        let i2 = int(&mut arena, -2);
        assert_eq!(eval_arena(&arena, i2), Val::I(-2));
        let u3 = uint(&mut arena, 3);
        assert_eq!(eval_arena(&arena, u3), Val::U(3));
        let bt = bool_node(&mut arena, true);
        assert_eq!(eval_arena(&arena, bt), Val::B(true));
        let v2 = vec2(&mut arena, 1.0, 2.0);
        assert_eq!(eval_arena(&arena, v2), Val::V2([1.0, 2.0]));
        let v3 = vec3(&mut arena, 1.0, 2.0, 3.0);
        assert_eq!(eval_arena(&arena, v3), Val::V3([1.0, 2.0, 3.0]));
        let v4 = vec4(&mut arena, 1.0, 2.0, 3.0, 4.0);
        assert_eq!(eval_arena(&arena, v4), Val::V4([1.0, 2.0, 3.0, 4.0]));
        // mixed literal / handle constructor
        let s = float(&mut arena, 1.0);
        let mixed = vec3(&mut arena, s, 4.0, 5.0);
        assert_eq!(eval_arena(&arena, mixed), Val::V3([1.0, 4.0, 5.0]));
        // color literal
        let c = color_rgb(&mut arena, 0.5, 0.25, 0.125);
        assert_eq!(eval_arena(&arena, c), Val::V3([0.5, 0.25, 0.125]));
        // mat3 / mat4 literals
        let m3 = mat3(&mut arena, [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
        assert_eq!(
            eval_arena(&arena, m3),
            Val::M3([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
        );
    }

    #[test]
    fn math_swizzle() {
        let mut arena = NodeArena::new();
        let v = vec4(&mut arena, 1.0, 2.0, 3.0, 4.0);
        let xyz = swizzle(&mut arena, v, SwizzleMask::XYZ);
        assert_eq!(eval_arena(&arena, xyz), Val::V3([1.0, 2.0, 3.0]));
        let x = swz(&mut arena, v, 0);
        assert_eq!(eval_arena(&arena, x), Val::F(1.0));
        let yz = swz2(&mut arena, v, 1, 2);
        assert_eq!(eval_arena(&arena, yz), Val::V2([2.0, 3.0]));
        let xzyw = swz4(&mut arena, v, 0, 2, 1, 3);
        assert_eq!(eval_arena(&arena, xzyw), Val::V4([1.0, 3.0, 2.0, 4.0]));
        let v3 = vec3(&mut arena, 1.0, 2.0, 3.0);
        let nine = float(&mut arena, 9.0);
        let v4 = vec4_from_vec3(&mut arena, v3, nine);
        assert_eq!(eval_arena(&arena, v4), Val::V4([1.0, 2.0, 3.0, 9.0]));
        let v2 = vec2(&mut arena, 1.0, 2.0);
        let seven = float(&mut arena, 7.0);
        let v3b = vec3_from_vec2(&mut arena, v2, seven);
        assert_eq!(eval_arena(&arena, v3b), Val::V3([1.0, 2.0, 7.0]));
    }

    #[test]
    fn math_composed_helpers() {
        let mut arena = NodeArena::new();
        let x = float(&mut arena, 0.25);
        let zero = float(&mut arena, 0.0);
        let one = float(&mut arena, 1.0);
        let half = float(&mut arena, 0.5);
        let two = float(&mut arena, 2.0);
        let five = float(&mut arena, 5.0);
        let ten = float(&mut arena, 10.0);
        // clamp / mix / saturate
        let cl = clamp(&mut arena, x, zero, half);
        assert!(close(eval_arena(&arena, cl).f(), 0.25));
        let mx = mix(&mut arena, zero, ten, x);
        assert!(close(eval_arena(&arena, mx).f(), 2.5));
        let sat = saturate(&mut arena, two);
        assert!(close(eval_arena(&arena, sat).f(), 1.0));
        // trunc / radians / degrees / cbrt
        let neg1_7 = float(&mut arena, -1.7);
        let tr = trunc(&mut arena, neg1_7);
        assert!(close(eval_arena(&arena, tr).f(), -1.0));
        let deg180 = float(&mut arena, 180.0);
        let rad = radians(&mut arena, deg180);
        assert!(close(eval_arena(&arena, rad).f(), std::f32::consts::PI));
        let pi = float(&mut arena, std::f32::consts::PI);
        let deg = degrees(&mut arena, pi);
        assert!(close(eval_arena(&arena, deg).f(), 180.0));
        let c27 = float(&mut arena, 27.0);
        let cb = cbrt(&mut arena, c27);
        assert!(close(eval_arena(&arena, cb).f(), 3.0));
        // asinh / acosh / atanh
        let ash = asinh(&mut arena, zero);
        assert!(close(eval_arena(&arena, ash).f(), 0.0));
        let ach = acosh(&mut arena, one);
        assert!(close(eval_arena(&arena, ach).f(), 0.0));
        let ath = atanh(&mut arena, zero);
        assert!(close(eval_arena(&arena, ath).f(), 0.0));
        // difference / faceforward / refract
        let three = float(&mut arena, 3.0);
        let dif = difference(&mut arena, three, five);
        assert!(close(eval_arena(&arena, dif).f(), 2.0));
        let up = vec3(&mut arena, 0.0, 1.0, 0.0);
        let down = vec3(&mut arena, 0.0, -1.0, 0.0);
        let ff = faceforward(&mut arena, up, down, up);
        assert_v3_close(eval_arena(&arena, ff).v3(), [0.0, 1.0, 0.0], 1e-6);
        let eta = float(&mut arena, 0.5);
        let rf = refract(&mut arena, down, up, eta);
        let rv = eval_arena(&arena, rf).v3();
        assert!(rv[1] < 0.0, "refracted y should be negative: {rv:?}");
        // orthonormal basis: columns are orthonormal
        let n3 = vec3(&mut arena, 1.0, 2.0, 3.0);
        let n = normalize(&mut arena, n3);
        let basis = orthonormal_basis(&mut arena, n);
        let b = eval_arena(&arena, basis).m3();
        let t = [b[0], b[1], b[2]];
        let bt = [b[3], b[4], b[5]];
        let nn = [b[6], b[7], b[8]];
        let dot = |a: [f32; 3], c: [f32; 3]| a[0] * c[0] + a[1] * c[1] + a[2] * c[2];
        assert!((dot(t, t) - 1.0).abs() < 1e-4);
        assert!((dot(bt, bt) - 1.0).abs() < 1e-4);
        assert!((dot(nn, nn) - 1.0).abs() < 1e-4);
        assert!(dot(t, bt).abs() < 1e-4);
        assert!(dot(t, nn).abs() < 1e-4);
        assert!(dot(bt, nn).abs() < 1e-4);
        // bitangent
        let tan = vec4(&mut arena, 1.0, 0.0, 0.0, 1.0);
        let bit = bitangent(&mut arena, up, tan);
        assert_v3_close(eval_arena(&arena, bit).v3(), [0.0, 0.0, -1.0], 1e-5);
        // transform_direction
        let scale = mat4(
            &mut arena,
            [
                2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
        );
        let dir = transform_direction(&mut arena, up, scale);
        assert_v3_close(eval_arena(&arena, dir).v3(), [0.0, 1.0, 0.0], 1e-5);
        // parabola / gain / pcurve / sinc
        let pb = parabola(&mut arena, half, one);
        assert!(close(eval_arena(&arena, pb).f(), 1.0));
        let gn = gain(&mut arena, half, one);
        assert!(close(eval_arena(&arena, gn).f(), 0.5));
        let pc = pcurve(&mut arena, half, one, one);
        assert!(close(eval_arena(&arena, pc).f(), 0.5));
        let sc = sinc(&mut arena, one, one);
        assert!(eval_arena(&arena, sc).f().is_finite());
    }

    #[test]
    fn math_tri_noise_and_rand() {
        let mut arena = NodeArena::new();
        let pos = vec3(&mut arena, 1.5, -0.7, 2.3);
        let speed = float(&mut arena, 0.5);
        let time = float(&mut arena, 3.0);
        let n1 = tri_noise_3d(&mut arena, pos, speed, time);
        let n2 = tri_noise_3d(&mut arena, pos, speed, time);
        let v1 = eval_arena(&arena, n1).f();
        let v2 = eval_arena(&arena, n2).f();
        assert_eq!(v1, v2, "triNoise3D must be deterministic");
        assert!(v1 >= 0.0, "triNoise3D must be non-negative: {v1}");
        let upper = 0.5 * (1.0 / 2.1 + 1.0 / 3.15 + 1.0 / 4.725 + 1.0 / 7.0875);
        assert!(v1 <= upper, "triNoise3D {v1} > upper bound {upper}");
        // rand in [0,1)
        let uv = vec2(&mut arena, 0.5, 0.5);
        let r = rand(&mut arena, uv);
        let rv = eval_arena(&arena, r).f();
        assert!((0.0..1.0).contains(&rv), "rand out of range: {rv}");
    }

    #[test]
    fn math_conversions() {
        let mut arena = NodeArena::new();
        let i3 = int(&mut arena, 3);
        let f39 = float(&mut arena, 3.9);
        let f1 = float(&mut arena, 1.0);
        let tf = to_float(&mut arena, i3);
        assert!(close(eval_arena(&arena, tf).f(), 3.0));
        let ti = to_int(&mut arena, f39);
        assert_eq!(eval_arena(&arena, ti), Val::I(3));
        let tu = to_uint(&mut arena, i3);
        assert_eq!(eval_arena(&arena, tu), Val::U(3));
        let tb = to_bool(&mut arena, f1);
        assert_eq!(eval_arena(&arena, tb), Val::B(true));
        let v2 = vec2(&mut arena, 1.0, 2.0);
        let tv3 = to_vec3(&mut arena, v2);
        assert_eq!(eval_arena(&arena, tv3), Val::V3([1.0, 2.0, 0.0]));
        let v3 = vec3(&mut arena, 1.0, 2.0, 3.0);
        let tv4 = to_vec4(&mut arena, v3);
        assert_eq!(eval_arena(&arena, tv4), Val::V4([1.0, 2.0, 3.0, 0.0]));
    }

    #[test]
    fn math_variadic_min_max() {
        let mut arena = NodeArena::new();
        let a = float(&mut arena, 3.0);
        let b = float(&mut arena, 1.0);
        let c = float(&mut arena, 2.0);
        let vals = [a, b, c];
        let mn = min_many(&mut arena, &vals);
        let mx = max_many(&mut arena, &vals);
        assert!(close(eval_arena(&arena, mn).f(), 1.0));
        assert!(close(eval_arena(&arena, mx).f(), 3.0));
    }

    #[test]
    fn math_global_arena_helpers() {
        let _ = drain_global_arena();
        let a = float_global(1.0);
        let b = float_global(2.0);
        let c = a + b;
        assert!(global_arena_len() > 0);
        let arena = drain_global_arena();
        assert!(arena.get(c).is_some());
        assert_eq!(global_arena_len(), 0);
        let _ = eval_arena(&arena, c);
    }

    #[test]
    fn math_node_value_trait() {
        let mut arena = NodeArena::new();
        // NodeValue is implemented for the scalar literal types.
        let one = float(&mut arena, 1.0);
        let v = vec4(&mut arena, one, 2.0f32, 3i32, 4u32);
        assert_eq!(eval_arena(&arena, v), Val::V4([1.0, 2.0, 3.0, 4.0]));
        let _ = Color::WHITE; // silence unused import if only used in docs
    }
}
