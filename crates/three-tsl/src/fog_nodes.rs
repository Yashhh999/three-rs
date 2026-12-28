//! Fog nodes — 1:1 port of Three.js r188
//! [`src/nodes/fog/Fog.js`](https://github.com/mrdoob/three.js/blob/dev/src/nodes/fog/Fog.js).
//!
//! r188 ships a single TSL fog module. There is **no**
//! `src/nodes/fog/FogExp2.js` (the v2 task JSON's second `upstream_ref` is
//! stale): exponential-squared fog is the `densityFogFactor` function in
//! `Fog.js`, and the scene-level `Fog` / `FogExp2` classes live in
//! `src/scenes/`.
//!
//! | Upstream (r188)                                        | Rust                                                          |
//! | ------------------------------------------------------ | ------------------------------------------------------------- |
//! | `getViewZNode(builder)`                                | [`view_z_node`]                                                |
//! | `rangeFogFactor(near, far)`                            | [`range_fog_factor_node`], [`fog_linear_factor`]              |
//! | `densityFogFactor(density)`                            | [`density_fog_factor_node`], [`fog_exp2_factor`]              |
//! | `exponentialHeightFogFactor(density, height)`          | [`exponential_height_fog_factor_node`], [`exponential_height_fog_factor`] |
//! | `fog(color, factor)`                                   | [`fog_rgba_node`], [`fog_mix`], [`fog`] (builder)             |
//! | `Fog(color, near = 1, far = 1000)` (`src/scenes/Fog.js`) | [`FOG_NEAR_DEFAULT`], [`FOG_FAR_DEFAULT`]                    |
//! | `FogExp2(color, density = 0.00025)` (`src/scenes/FogExp2.js`) | [`FOG_EXP2_DENSITY_DEFAULT`]                            |
//!
//! # Two emission paths
//!
//! 1. **AST path** — the `*_node` builders materialise the upstream expression
//!    into a [`NodeArena`]; the frozen WGSL emitter ([`crate::wgsl`]) compiles
//!    it. This is the path used by [`crate::context::Shader`] /
//!    [`crate::context::NodeBuilder`] and by the crate-level integration tests
//!    (`tests/parity.rs`, `tests/wgsl_validation.rs`).
//! 2. **Standalone path** — [`fog_linear_wgsl`] / [`fog_exp2_wgsl`] (and
//!    [`FogNode::emit_wgsl`] / [`FogExp2Node::emit_wgsl`]) emit a complete,
//!    self-contained WGSL module that uses the frozen CONTRACTS.md §9.4
//!    uniform block (`camera` @binding(0), `object` @binding(1), `fog`
//!    @binding(4), all `@group(0)`). Every emitted module is validated with
//!    naga in the unit tests below (`fog_validates`, `fog_exp2_validates`).
//!
//! # Coordinate convention
//!
//! `viewZ` is the negated view-space `z` coordinate (`-positionView.z`), so it
//! is **positive** in front of the camera and grows with distance. This
//! matches `getViewZNode` in the upstream source. Upstream also supports a
//! `builder.context.getViewZ` override hook; the Rust AST has no builder
//! context, so the override is not ported (the always-on `-positionView.z`
//! fallback is used).
//!
//! # Node construction
//!
//! The node builders only depend on the frozen `Node` variants from
//! CONTRACTS.md §9.1 (`Float`, `Vec3`, `Vec4`, `Color`, `Swizzle`,
//! `ConstructVec4`, `Add`, `Sub`, `Mul`, `Max`, `Exp`, `SmoothStep`,
//! `ViewPosition`, `PositionWorld`). They deliberately do **not** use the
//! `Node::Fog` variant: the frozen emitter ([`crate::wgsl`]) returns
//! [`crate::context::TslError::UnsupportedNode`] for the underspecified
//! compound nodes, so the emitted expression is kept self-contained and does
//! not depend on the exact field layout of that variant.
//!
//! # Example
//!
//! ```ignore
//! let factor = range_fog_factor_node(&mut arena, near, far);
//! let color = FogNode::new(fog_color, near, far).build(&mut arena, input)?;
//! ```

#![allow(clippy::float_cmp)] // 1:1 JS parity requires exact `== 0.0` comparisons.

use crate::node::{Node, NodeArena, NodeId};
use crate::types::SwizzleMask;
use crate::validate::{NagaError, ValidatedShader, validate_wgsl};
use three_math::smoothstep;

// ============================================================================
// Upstream defaults (r188 `src/scenes/Fog.js` / `src/scenes/FogExp2.js`)
// ============================================================================

/// Default `near` distance of the linear scene fog
/// (`Fog(color, near = 1, far = 1000)`).
pub const FOG_NEAR_DEFAULT: f32 = 1.0;

/// Default `far` distance of the linear scene fog
/// (`Fog(color, near = 1, far = 1000)`).
pub const FOG_FAR_DEFAULT: f32 = 1000.0;

/// Default density of the exponential-squared scene fog
/// (`FogExp2(color, density = 0.00025)`).
pub const FOG_EXP2_DENSITY_DEFAULT: f32 = 0.00025;

/// Bind group of the frozen fog uniform (CONTRACTS.md §9.4).
pub const FOG_UNIFORM_GROUP: u32 = 0;

/// Binding of the frozen fog uniform (CONTRACTS.md §9.4: `@binding(4) @group(0)`).
pub const FOG_UNIFORM_BINDING: u32 = 4;

// ============================================================================
// Node-construction macros
// ============================================================================
//
// `&mut NodeArena` is not `Copy`, so `n_add(arena, n_add(arena, a, b), c)`
// would borrow the arena twice. Each macro below binds its operands to locals
// *before* touching the arena, which makes arbitrarily deep nesting legal.

/// Constructs a unary node, evaluating the operand first.
macro_rules! n_unary {
    ($arena:ident, $variant:ident, $a:expr $(,)?) => {{
        let a = $a;
        $arena.insert(Node::$variant(a))
    }};
}

/// Constructs a binary node, evaluating both operands first.
macro_rules! n_binary {
    ($arena:ident, $variant:ident, $a:expr, $b:expr $(,)?) => {{
        let a = $a;
        let b = $b;
        $arena.insert(Node::$variant(a, b))
    }};
}

/// Constructs a [`Node::Swizzle`], evaluating the input first.
macro_rules! n_swizzle {
    ($arena:ident, $input:expr, $mask:expr $(,)?) => {{
        let input = $input;
        let mask = $mask;
        $arena.insert(Node::Swizzle { input, mask })
    }};
}

/// Constructs a [`Node::SmoothStep`], evaluating the edges first.
macro_rules! n_smoothstep {
    ($arena:ident, $edge0:expr, $edge1:expr, $x:expr $(,)?) => {{
        let edge0 = $edge0;
        let edge1 = $edge1;
        let x = $x;
        $arena.insert(Node::SmoothStep { edge0, edge1, x })
    }};
}

/// Constructs a [`Node::ConstructVec4`], evaluating the components first.
macro_rules! n_construct_vec4 {
    ($arena:ident, $x:expr, $y:expr, $z:expr, $w:expr $(,)?) => {{
        let x = $x;
        let y = $y;
        let z = $z;
        let w = $w;
        $arena.insert(Node::ConstructVec4 { x, y, z, w })
    }};
}

// ============================================================================
// CPU reference math
// ============================================================================

/// Computes the linear (range) fog factor `smoothstep(near, far, depth)`.
///
/// `depth` is the positive view-space distance (`-positionView.z`). The result
/// is clamped to `[0, 1]`: `0` at or below `near`, `1` at or above `far`.
///
/// # Example
///
/// ```
/// use three_tsl::fog_nodes::fog_linear_factor;
/// assert!((fog_linear_factor(1.0, 10.0, 5.5) - 0.5).abs() < 1e-6);
/// ```
#[must_use]
pub fn fog_linear_factor(near: f32, far: f32, depth: f32) -> f32 {
    // `three_math::smoothstep(x, min, max)` is the GLSL `smoothstep(min, max, x)`.
    smoothstep(depth, near, far)
}

/// Computes the exponential-squared fog factor `1 - exp(-density² · depth²)`.
///
/// This is the TSL `densityFogFactor` (`density.mul(density, viewZ, viewZ)
/// .negate().exp().oneMinus()`). The multiplication is associated
/// left-to-right exactly like the JavaScript source (`mul` is variadic and
/// left-associative in r188 `OperatorNode.js`).
///
/// # Example
///
/// ```
/// use three_tsl::fog_nodes::fog_exp2_factor;
/// assert!((fog_exp2_factor(1.0, 1.0) - 0.632_120_6).abs() < 1e-6);
/// ```
#[must_use]
pub fn fog_exp2_factor(density: f32, depth: f32) -> f32 {
    let product = ((density * density) * depth) * depth;
    1.0 - (-product).exp()
}

/// Computes the height fog factor `1 - exp(-density² · m²)`.
///
/// `m = max(height - world_y, 0) · depth`, where `height` is the world-space
/// height threshold and `world_y` the fragment's world-space `y`. Everything
/// below the threshold is affected; at or above it the factor is `0`.
///
/// # Example
///
/// ```
/// use three_tsl::fog_nodes::exponential_height_fog_factor;
/// assert_eq!(exponential_height_fog_factor(0.1, 0.0, 10.0, 5.0), 0.0);
/// ```
#[must_use]
pub fn exponential_height_fog_factor(density: f32, height: f32, world_y: f32, depth: f32) -> f32 {
    let distance = (height - world_y).max(0.0);
    let m = distance * depth;
    let product = ((density * density) * m) * m;
    1.0 - (-product).exp()
}

/// Composites `fog_color` over `color` with `factor`: `mix(color, fog_color, factor)`.
///
/// `factor` is **not** clamped; callers are expected to pass a value in
/// `[0, 1]` (as produced by the factor functions above). This matches the
/// upstream `factor.toFloat().mix(output.rgb, color.toVec3())`, which also
/// extrapolates for factors outside `[0, 1]`.
///
/// # Example
///
/// ```
/// use three_tsl::fog_nodes::fog_mix;
/// assert_eq!(fog_mix([1.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.5), [0.5, 0.0, 0.5]);
/// ```
#[must_use]
pub fn fog_mix(color: [f32; 3], fog_color: [f32; 3], factor: f32) -> [f32; 3] {
    let inv = 1.0 - factor;
    [
        color[0] * inv + fog_color[0] * factor,
        color[1] * inv + fog_color[1] * factor,
        color[2] * inv + fog_color[2] * factor,
    ]
}

/// RGBA variant of [`fog_mix`] that preserves the input alpha channel.
///
/// # Example
///
/// ```
/// use three_tsl::fog_nodes::fog_mix_rgba;
/// let out = fog_mix_rgba([1.0, 0.0, 0.0, 0.25], [0.0, 0.0, 1.0], 1.0);
/// assert_eq!(out, [0.0, 0.0, 1.0, 0.25]);
/// ```
#[must_use]
pub fn fog_mix_rgba(color: [f32; 4], fog_color: [f32; 3], factor: f32) -> [f32; 4] {
    let rgb = fog_mix([color[0], color[1], color[2]], fog_color, factor);
    [rgb[0], rgb[1], rgb[2], color[3]]
}

// ============================================================================
// Internal node-building helpers
// ============================================================================

/// Inserts a [`Node::Float`] literal.
fn n_float(arena: &mut NodeArena, value: f32) -> NodeId {
    arena.insert(Node::Float(value))
}

/// `1 - value`, hoisting the operand before borrowing the arena.
macro_rules! n_one_minus {
    ($arena:ident, $value:expr $(,)?) => {{
        let value = $value;
        n_binary!($arena, Sub, n_float($arena, 1.0), value)
    }};
}

/// `-value`, hoisting the operand before borrowing the arena.
macro_rules! n_negate {
    ($arena:ident, $value:expr $(,)?) => {{
        let value = $value;
        n_binary!($arena, Sub, n_float($arena, 0.0), value)
    }};
}

/// `mix(a, b, t) = a * (1 - t) + b * t`, matching TSL's `mix`.
macro_rules! n_mix {
    ($arena:ident, $a:expr, $b:expr, $t:expr $(,)?) => {{
        let a = $a;
        let b = $b;
        let t = $t;
        let inv = n_one_minus!($arena, t);
        n_binary!(
            $arena,
            Add,
            n_binary!($arena, Mul, a, inv),
            n_binary!($arena, Mul, b, t)
        )
    }};
}

/// Formats an `f32` as a WGSL float literal.
///
/// `Debug` formatting of finite `f32` values always produces a valid WGSL
/// literal (`1.0`, `0.1`, `1e-10`, `-0.0`). WGSL has no `inf`/`NaN` literals,
/// so those clamp to `±f32::MAX` / `0.0` to keep the emitted module valid.
fn wgsl_f32(value: f32) -> String {
    if value.is_nan() {
        return "0.0".to_owned();
    }
    if value.is_infinite() {
        return if value > 0.0 {
            "3.4028235e38".to_owned()
        } else {
            "-3.4028235e38".to_owned()
        };
    }
    format!("{value:?}")
}

/// Formats a vec3 literal as a WGSL constructor expression.
fn wgsl_vec3(values: [f32; 3]) -> String {
    format!(
        "vec3<f32>( {}, {}, {} )",
        wgsl_f32(values[0]),
        wgsl_f32(values[1]),
        wgsl_f32(values[2])
    )
}

/// Extracts a scalar literal from `node`, if it is one.
///
/// Used by the standalone emitters to bake fog parameters into the module.
fn const_f32(arena: &NodeArena, node: NodeId) -> Option<f32> {
    match arena.get(node)? {
        Node::Float(value) => Some(*value),
        _ => None,
    }
}

/// Extracts a vec3 literal from `node`, if it is one.
///
/// Accepts [`Node::Vec3`], [`Node::Color`] and the RGB of [`Node::Vec4`].
fn const_vec3(arena: &NodeArena, node: NodeId) -> Option<[f32; 3]> {
    match arena.get(node)? {
        Node::Vec3(values) => Some(*values),
        Node::Color(color) => Some([color.r, color.g, color.b]),
        Node::Vec4(values) => Some([values[0], values[1], values[2]]),
        _ => None,
    }
}

// ============================================================================
// Node factories
// ============================================================================

/// Emits the positive view-space depth node `-positionView.z`.
///
/// This is the `getViewZNode` helper from the upstream source. Every fog
/// factor function is expressed in terms of it.
///
/// # Example
///
/// ```ignore
/// let depth = view_z_node(&mut arena);
/// ```
#[must_use]
pub fn view_z_node(arena: &mut NodeArena) -> NodeId {
    let view_position = arena.insert(Node::ViewPosition);
    let z = n_swizzle!(arena, view_position, SwizzleMask::Z);
    n_negate!(arena, z)
}

/// Emits `smoothstep(near, far, -positionView.z)`.
///
/// Upstream `rangeFogFactor(near, far)`.
#[must_use]
pub fn range_fog_factor_node(arena: &mut NodeArena, near: NodeId, far: NodeId) -> NodeId {
    let view_z = view_z_node(arena);
    n_smoothstep!(arena, near, far, view_z)
}

/// Emits `1 - exp(-density² · viewZ²)`.
///
/// Upstream `densityFogFactor(density)`.
#[must_use]
pub fn density_fog_factor_node(arena: &mut NodeArena, density: NodeId) -> NodeId {
    let view_z = view_z_node(arena);
    // `density.mul(density, viewZ, viewZ)` is left-associated in JS.
    let product = n_binary!(
        arena,
        Mul,
        n_binary!(arena, Mul, n_binary!(arena, Mul, density, density), view_z),
        view_z
    );
    let negated = n_negate!(arena, product);
    n_one_minus!(arena, n_unary!(arena, Exp, negated))
}

/// Emits `1 - exp(-density² · m²)` with `m = max(height - positionWorld.y, 0) · viewZ`.
///
/// Upstream `exponentialHeightFogFactor(density, height)`.
#[must_use]
pub fn exponential_height_fog_factor_node(
    arena: &mut NodeArena,
    density: NodeId,
    height: NodeId,
) -> NodeId {
    let view_z = view_z_node(arena);
    let world_y = n_swizzle!(arena, arena.insert(Node::PositionWorld), SwizzleMask::Y);
    let distance = n_binary!(
        arena,
        Max,
        n_binary!(arena, Sub, height, world_y),
        n_float(arena, 0.0)
    );
    let m = n_binary!(arena, Mul, distance, view_z);
    let product = n_binary!(
        arena,
        Mul,
        n_binary!(arena, Mul, n_binary!(arena, Mul, density, density), m),
        m
    );
    let negated = n_negate!(arena, product);
    n_one_minus!(arena, n_unary!(arena, Exp, negated))
}

/// Emits `mix(input.rgb, fog_color, factor)` and returns a **vec3** node.
///
/// This is the RGB-only core of the upstream `fog(color, factor)` function.
#[must_use]
pub fn fog_mix_node(
    arena: &mut NodeArena,
    input: NodeId,
    fog_color: NodeId,
    factor: NodeId,
) -> NodeId {
    let rgb = n_swizzle!(arena, input, SwizzleMask::RGB);
    n_mix!(arena, rgb, fog_color, factor)
}

/// Emits `vec4(mix(input.rgb, fog_color, factor), input.a)`.
///
/// This is the upstream `fog(color, factor)` function: the alpha channel of
/// `input` is preserved. `input` **must** be a vec4 node.
#[must_use]
pub fn fog_rgba_node(
    arena: &mut NodeArena,
    input: NodeId,
    fog_color: NodeId,
    factor: NodeId,
) -> NodeId {
    let rgb = n_swizzle!(arena, input, SwizzleMask::RGB);
    let mixed = n_mix!(arena, rgb, fog_color, factor);
    let alpha = n_swizzle!(arena, input, SwizzleMask::W);
    let x = n_swizzle!(arena, mixed, SwizzleMask::X);
    let y = n_swizzle!(arena, mixed, SwizzleMask::Y);
    let z = n_swizzle!(arena, mixed, SwizzleMask::Z);
    n_construct_vec4!(arena, x, y, z, alpha)
}

// ============================================================================
// Fog nodes
// ============================================================================

/// A linear (range) fog node: `mix(input, color, smoothstep(near, far, viewZ))`.
///
/// Mirrors the upstream `fog(color, factor)` factory with
/// `factor = rangeFogFactor(near, far)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FogNode {
    /// Fog colour (vec3).
    pub color: NodeId,
    /// Near plane distance (float).
    pub near: NodeId,
    /// Far plane distance (float).
    pub far: NodeId,
}

impl FogNode {
    /// Creates a linear fog node.
    #[must_use]
    pub const fn new(color: NodeId, near: NodeId, far: NodeId) -> Self {
        Self { color, near, far }
    }

    /// Emits the fog factor `smoothstep(near, far, -positionView.z)`.
    #[must_use]
    pub fn factor(&self, arena: &mut NodeArena) -> NodeId {
        range_fog_factor_node(arena, self.near, self.far)
    }

    /// Emits `vec4(mix(input.rgb, color, factor), input.a)`.
    ///
    /// `input` must be a vec4 node.
    #[must_use]
    pub fn build(&self, arena: &mut NodeArena, input: NodeId) -> NodeId {
        let factor = self.factor(arena);
        fog_rgba_node(arena, input, self.color, factor)
    }

    /// Emits `mix(input.rgb, color, factor)` and returns a **vec3** node.
    #[must_use]
    pub fn build_rgb(&self, arena: &mut NodeArena, input: NodeId) -> NodeId {
        let factor = self.factor(arena);
        fog_mix_node(arena, input, self.color, factor)
    }

    /// Emits a standalone, naga-validated WGSL module implementing this node.
    ///
    /// The module is a complete two-stage shader (vertex + fragment) that uses
    /// the frozen CONTRACTS.md §9.4 uniform block (`camera` @binding(0),
    /// `object` @binding(1), `fog` @binding(4), all `@group(0)`). Literal
    /// parameters are baked into the module as constants; non-literal
    /// parameters (expressions, uniforms) are read from `FogUniform` at
    /// runtime. The node's [`NodeId`]s are resolved against `arena`.
    ///
    /// # Example
    ///
    /// ```
    /// use three_tsl::fog_nodes::{FogNode, FOG_NEAR_DEFAULT, FOG_FAR_DEFAULT};
    /// use three_tsl::node::NodeArena;
    /// use three_tsl::validate::validate_wgsl;
    ///
    /// let mut arena = NodeArena::new();
    /// let color = arena.insert(three_tsl::node::Node::Vec3([0.5; 3]));
    /// let near = arena.insert(three_tsl::node::Node::Float(FOG_NEAR_DEFAULT));
    /// let far = arena.insert(three_tsl::node::Node::Float(FOG_FAR_DEFAULT));
    /// let node = FogNode::new(color, near, far);
    /// let wgsl = node.emit_wgsl(&arena);
    /// let shader = validate_wgsl(&wgsl).expect("fog WGSL must validate");
    /// assert_eq!(shader.entry_point_count(), 2);
    /// ```
    #[must_use]
    pub fn emit_wgsl(&self, arena: &NodeArena) -> String {
        let color = const_vec3(arena, self.color)
            .map_or_else(|| "fog.color".to_owned(), wgsl_vec3);
        let near = const_f32(arena, self.near)
            .map_or_else(|| "fog.near".to_owned(), wgsl_f32);
        let far = const_f32(arena, self.far)
            .map_or_else(|| "fog.far".to_owned(), wgsl_f32);
        fog_linear_module(&color, &near, &far)
    }

    /// Emits the standalone WGSL module and validates it with naga.
    ///
    /// # Errors
    ///
    /// Returns [`NagaError`] when the emitted module fails to parse or
    /// validate.
    pub fn validate(&self, arena: &NodeArena) -> Result<ValidatedShader, NagaError> {
        validate_wgsl(&self.emit_wgsl(arena))
    }
}

/// An exponential-squared fog node: `mix(input, color, 1 - exp(-density² · viewZ²))`.
///
/// Mirrors the upstream `fog(color, densityFogFactor(density))` composition.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FogExp2Node {
    /// Fog colour (vec3).
    pub color: NodeId,
    /// Fog density (float).
    pub density: NodeId,
}

impl FogExp2Node {
    /// Creates an exponential-squared fog node.
    #[must_use]
    pub const fn new(color: NodeId, density: NodeId) -> Self {
        Self { color, density }
    }

    /// Emits the fog factor `1 - exp(-density² · viewZ²)`.
    #[must_use]
    pub fn factor(&self, arena: &mut NodeArena) -> NodeId {
        density_fog_factor_node(arena, self.density)
    }

    /// Emits `vec4(mix(input.rgb, color, factor), input.a)`.
    ///
    /// `input` must be a vec4 node.
    #[must_use]
    pub fn build(&self, arena: &mut NodeArena, input: NodeId) -> NodeId {
        let factor = self.factor(arena);
        fog_rgba_node(arena, input, self.color, factor)
    }

    /// Emits `mix(input.rgb, color, factor)` and returns a **vec3** node.
    #[must_use]
    pub fn build_rgb(&self, arena: &mut NodeArena, input: NodeId) -> NodeId {
        let factor = self.factor(arena);
        fog_mix_node(arena, input, self.color, factor)
    }

    /// Emits a standalone, naga-validated WGSL module implementing this node.
    ///
    /// The module is a complete two-stage shader (vertex + fragment) that uses
    /// the frozen CONTRACTS.md §9.4 uniform block (`camera` @binding(0),
    /// `object` @binding(1), `fog` @binding(4), all `@group(0)`). Literal
    /// parameters are baked into the module as constants; non-literal
    /// parameters (expressions, uniforms) are read from `FogUniform` at
    /// runtime. The node's [`NodeId`]s are resolved against `arena`.
    ///
    /// # Example
    ///
    /// ```
    /// use three_tsl::fog_nodes::{FogExp2Node, FOG_EXP2_DENSITY_DEFAULT};
    /// use three_tsl::node::NodeArena;
    /// use three_tsl::validate::validate_wgsl;
    ///
    /// let mut arena = NodeArena::new();
    /// let color = arena.insert(three_tsl::node::Node::Vec3([0.5; 3]));
    /// let density = arena.insert(three_tsl::node::Node::Float(FOG_EXP2_DENSITY_DEFAULT));
    /// let node = FogExp2Node::new(color, density);
    /// let wgsl = node.emit_wgsl(&arena);
    /// let shader = validate_wgsl(&wgsl).expect("fog WGSL must validate");
    /// assert_eq!(shader.entry_point_count(), 2);
    /// ```
    #[must_use]
    pub fn emit_wgsl(&self, arena: &NodeArena) -> String {
        let color = const_vec3(arena, self.color)
            .map_or_else(|| "fog.color".to_owned(), wgsl_vec3);
        let density = const_f32(arena, self.density)
            .map_or_else(|| "fog.density".to_owned(), wgsl_f32);
        fog_exp2_module(&color, &density)
    }

    /// Emits the standalone WGSL module and validates it with naga.
    ///
    /// # Errors
    ///
    /// Returns [`NagaError`] when the emitted module fails to parse or
    /// validate.
    pub fn validate(&self, arena: &NodeArena) -> Result<ValidatedShader, NagaError> {
        validate_wgsl(&self.emit_wgsl(arena))
    }
}

/// Error returned by [`FogBuilder::build`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum FogError {
    /// The builder has no fog colour.
    #[error("FogBuilder requires a fog color (call .color(...))")]
    MissingColor,
    /// Neither `(near, far)` nor `density` was supplied.
    #[error("FogBuilder requires either .near()/.far() (linear) or .density() (exponential)")]
    MissingParameters,
    /// Both `(near, far)` and `density` were supplied.
    #[error("FogBuilder received both .near()/.far() and .density(); choose one fog model")]
    AmbiguousParameters,
}

/// Builder for [`FogNode`] / [`FogExp2Node`].
///
/// Mirrors the TSL `fog()` factory. `.color()` sets the fog colour; exactly
/// one of `.near()/.far()` (linear) or `.density()` (exponential) selects the
/// fog model.
///
/// # Example
///
/// ```ignore
/// let node = fog().color(fog_color).near(near).far(far).build(&mut arena, input)?;
/// ```
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FogBuilder {
    color: Option<NodeId>,
    near: Option<NodeId>,
    far: Option<NodeId>,
    density: Option<NodeId>,
}

impl FogBuilder {
    /// Creates an empty builder.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            color: None,
            near: None,
            far: None,
            density: None,
        }
    }

    /// Sets the fog colour (vec3).
    #[must_use]
    pub const fn color(mut self, color: NodeId) -> Self {
        self.color = Some(color);
        self
    }

    /// Sets the near plane distance (linear fog).
    #[must_use]
    pub const fn near(mut self, near: NodeId) -> Self {
        self.near = Some(near);
        self
    }

    /// Sets the far plane distance (linear fog).
    #[must_use]
    pub const fn far(mut self, far: NodeId) -> Self {
        self.far = Some(far);
        self
    }

    /// Sets the fog density (exponential fog).
    #[must_use]
    pub const fn density(mut self, density: NodeId) -> Self {
        self.density = Some(density);
        self
    }

    /// Builds the fog node.
    ///
    /// # Errors
    ///
    /// * [`FogError::MissingColor`] when `.color(...)` was never called.
    /// * [`FogError::MissingParameters`] when neither `.near()/.far()` nor
    ///   `.density()` was supplied (including a half-specified range).
    /// * [`FogError::AmbiguousParameters`] when both models were supplied.
    pub fn build(self, arena: &mut NodeArena, input: NodeId) -> Result<NodeId, FogError> {
        let color = self.color.ok_or(FogError::MissingColor)?;
        match (self.near, self.far) {
            (Some(near), Some(far)) => {
                if self.density.is_some() {
                    return Err(FogError::AmbiguousParameters);
                }
                Ok(FogNode::new(color, near, far).build(arena, input))
            }
            (None, None) => {
                let density = self.density.ok_or(FogError::MissingParameters)?;
                Ok(FogExp2Node::new(color, density).build(arena, input))
            }
            // A half-specified linear range is a configuration error.
            _ => Err(FogError::MissingParameters),
        }
    }
}

/// Creates a [`FogBuilder`] (TSL `fog()`).
///
/// # Example
///
/// ```ignore
/// let node = fog().color(c).density(d).build(&mut arena, input)?;
/// ```
#[must_use]
pub fn fog() -> FogBuilder {
    FogBuilder::new()
}

/// Convenience wrapper for a linear fog node.
///
/// Equivalent to `FogNode::new(fog_color, near, far).build(arena, input)`.
#[must_use]
pub fn fog_linear(
    arena: &mut NodeArena,
    input: NodeId,
    fog_color: NodeId,
    near: NodeId,
    far: NodeId,
) -> NodeId {
    FogNode::new(fog_color, near, far).build(arena, input)
}

/// Convenience wrapper for an exponential-squared fog node.
///
/// Equivalent to `FogExp2Node::new(fog_color, density).build(arena, input)`.
#[must_use]
pub fn fog_exp2(
    arena: &mut NodeArena,
    input: NodeId,
    fog_color: NodeId,
    density: NodeId,
) -> NodeId {
    FogExp2Node::new(fog_color, density).build(arena, input)
}

// ============================================================================
// Standalone WGSL emitters
// ============================================================================
//
// These emit complete, self-contained WGSL modules (the same shape as
// `skinning_nodes.rs`): a vertex stage that computes the view-space position
// from the frozen `ObjectUniform.model_view` / `CameraUniform.view_proj`, and a
// fragment stage that applies the upstream fog formula. The fog parameters are
// read from the frozen `FogUniform` unless they were baked as literals.

/// The frozen CONTRACTS.md §9.4 uniform-block subset used by the standalone
/// fog modules: `camera` (@binding(0)), `object` (@binding(1)) and `fog`
/// (@binding(4)), all in `@group(0)`.
const FROZEN_UNIFORM_BLOCK: &str = r#"struct CameraUniform {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    position: vec4<f32>,
    near_far: vec2<f32>,
    _pad: vec2<f32>,
};
struct ObjectUniform {
    model: mat4x4<f32>,
    model_view: mat4x4<f32>,
    normal: mat4x4<f32>,
    color: vec4<f32>,
    _pad: vec2<f32>,
    pad2: vec2<f32>,
};
struct FogUniform {
    color: vec3<f32>,
    near: f32,
    far: f32,
    density: f32,
    _pad: f32,
};
@group(0) @binding(0) var<uniform> camera: CameraUniform;
@group(0) @binding(1) var<uniform> object: ObjectUniform;
@group(0) @binding(4) var<uniform> fog: FogUniform;
"#;

/// The shared vertex-output struct of the standalone fog modules.
const VERTEX_OUT_WGSL: &str = r#"struct VertexOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) view_position: vec3<f32>,
    @location(1) color: vec4<f32>,
};
"#;

/// The shared vertex entry point of the standalone fog modules.
const VERTEX_MAIN_WGSL: &str = r#"@vertex
fn vertex_main(@location(0) position: vec3<f32>, @location(1) color: vec4<f32>) -> VertexOut {
    let view_position = object.model_view * vec4<f32>(position, 1.0);
    var out: VertexOut;
    out.clip_position = camera.view_proj * view_position;
    out.view_position = view_position.xyz;
    out.color = color;
    return out;
}
"#;

/// Emits the standalone linear-fog module.
///
/// `color`, `near` and `far` are WGSL *expressions*: either baked literals
/// (`vec3<f32>( 0.5, 0.5, 0.5 )`, `1.0`) or reads from the frozen fog uniform
/// (`fog.color`, `fog.near`, `fog.far`).
#[allow(clippy::format_push_string)]
fn fog_linear_module(color: &str, near: &str, far: &str) -> String {
    let mut wgsl = String::new();
    wgsl.push_str("// Three.js r188 - Fog node (linear)\n");
    wgsl.push_str("// 1:1 port of src/nodes/fog/Fog.js: rangeFogFactor + fog.\n");
    wgsl.push_str("// CONTRACTS.md §9.4 frozen uniform block (subset).\n\n");
    wgsl.push_str(FROZEN_UNIFORM_BLOCK);
    wgsl.push('\n');
    wgsl.push_str(VERTEX_OUT_WGSL);
    wgsl.push('\n');
    wgsl.push_str("// getViewZNode: -positionView.z (positive in front of the camera).\n");
    wgsl.push_str("fn fog_view_z(view_position: vec3<f32>) -> f32 {\n    return -view_position.z;\n}\n\n");
    wgsl.push_str("// rangeFogFactor: smoothstep(near, far, viewZ).\n");
    wgsl.push_str("fn fog_factor_linear(near: f32, far: f32, view_z: f32) -> f32 {\n    return smoothstep(near, far, view_z);\n}\n\n");
    wgsl.push_str("// fog(color, factor): vec4(mix(output.rgb, color, factor), output.a).\n");
    wgsl.push_str("fn fog_apply(input: vec4<f32>, fog_color: vec3<f32>, factor: f32) -> vec4<f32> {\n    return vec4<f32>(mix(input.rgb, fog_color, factor), input.a);\n}\n\n");
    wgsl.push_str(VERTEX_MAIN_WGSL);
    wgsl.push('\n');
    wgsl.push_str("@fragment\nfn fragment_main(@location(0) view_position: vec3<f32>, @location(1) color: vec4<f32>) -> @location(0) vec4<f32> {\n    let view_z = fog_view_z(view_position);\n");
    wgsl.push_str(&format!("    let factor = fog_factor_linear({near}, {far}, view_z);\n"));
    wgsl.push_str(&format!("    return fog_apply(color, {color}, factor);\n}}\n"));
    wgsl
}

/// Emits the standalone exponential-squared fog module.
///
/// `color` and `density` are WGSL *expressions*: either baked literals or
/// reads from the frozen fog uniform (`fog.color`, `fog.density`).
#[allow(clippy::format_push_string)]
fn fog_exp2_module(color: &str, density: &str) -> String {
    let mut wgsl = String::new();
    wgsl.push_str("// Three.js r188 - Fog node (exponential squared)\n");
    wgsl.push_str("// 1:1 port of src/nodes/fog/Fog.js: densityFogFactor + fog.\n");
    wgsl.push_str("// CONTRACTS.md §9.4 frozen uniform block (subset).\n\n");
    wgsl.push_str(FROZEN_UNIFORM_BLOCK);
    wgsl.push('\n');
    wgsl.push_str(VERTEX_OUT_WGSL);
    wgsl.push('\n');
    wgsl.push_str("// getViewZNode: -positionView.z (positive in front of the camera).\n");
    wgsl.push_str("fn fog_view_z(view_position: vec3<f32>) -> f32 {\n    return -view_position.z;\n}\n\n");
    wgsl.push_str("// densityFogFactor: 1 - exp(-density^2 * viewZ^2), left-associated like the JS mul.\n");
    wgsl.push_str("fn fog_factor_exp2(density: f32, view_z: f32) -> f32 {\n    let product = density * density * view_z * view_z;\n    return 1.0 - exp(-product);\n}\n\n");
    wgsl.push_str("// fog(color, factor): vec4(mix(output.rgb, color, factor), output.a).\n");
    wgsl.push_str("fn fog_apply(input: vec4<f32>, fog_color: vec3<f32>, factor: f32) -> vec4<f32> {\n    return vec4<f32>(mix(input.rgb, fog_color, factor), input.a);\n}\n\n");
    wgsl.push_str(VERTEX_MAIN_WGSL);
    wgsl.push('\n');
    wgsl.push_str("@fragment\nfn fragment_main(@location(0) view_position: vec3<f32>, @location(1) color: vec4<f32>) -> @location(0) vec4<f32> {\n    let view_z = fog_view_z(view_position);\n");
    wgsl.push_str(&format!("    let factor = fog_factor_exp2({density}, view_z);\n"));
    wgsl.push_str(&format!("    return fog_apply(color, {color}, factor);\n}}\n"));
    wgsl
}

/// Emits a standalone linear-fog WGSL module with the parameters baked in.
///
/// The module is a complete two-stage shader (vertex + fragment) using the
/// frozen CONTRACTS.md §9.4 uniform block. It is validated with naga by
/// [`FogNode::validate`] and by the `fog_validates` unit test.
///
/// # Example
///
/// ```
/// use three_tsl::fog_nodes::fog_linear_wgsl;
/// use three_tsl::validate::validate_wgsl;
///
/// let wgsl = fog_linear_wgsl([0.5, 0.5, 0.5], 1.0, 100.0);
/// let shader = validate_wgsl(&wgsl).expect("fog WGSL must validate");
/// assert_eq!(shader.entry_point_count(), 2);
/// ```
#[must_use]
pub fn fog_linear_wgsl(color: [f32; 3], near: f32, far: f32) -> String {
    fog_linear_module(&wgsl_vec3(color), &wgsl_f32(near), &wgsl_f32(far))
}

/// Emits a standalone exponential-squared fog WGSL module with the parameters
/// baked in.
///
/// The module is a complete two-stage shader (vertex + fragment) using the
/// frozen CONTRACTS.md §9.4 uniform block. It is validated with naga by
/// [`FogExp2Node::validate`] and by the `fog_exp2_validates` unit test.
///
/// # Example
///
/// ```
/// use three_tsl::fog_nodes::{fog_exp2_wgsl, FOG_EXP2_DENSITY_DEFAULT};
/// use three_tsl::validate::validate_wgsl;
///
/// let wgsl = fog_exp2_wgsl([0.5, 0.5, 0.5], FOG_EXP2_DENSITY_DEFAULT);
/// let shader = validate_wgsl(&wgsl).expect("fog WGSL must validate");
/// assert_eq!(shader.entry_point_count(), 2);
/// ```
#[must_use]
pub fn fog_exp2_wgsl(color: [f32; 3], density: f32) -> String {
    fog_exp2_module(&wgsl_vec3(color), &wgsl_f32(density))
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::Shader;
    use std::collections::HashSet;

    fn arena() -> NodeArena {
        NodeArena::new()
    }

    fn f(arena: &mut NodeArena, value: f32) -> NodeId {
        arena.insert(Node::Float(value))
    }

    fn v3(arena: &mut NodeArena, value: [f32; 3]) -> NodeId {
        arena.insert(Node::Vec3(value))
    }

    fn v4(arena: &mut NodeArena, value: [f32; 4]) -> NodeId {
        arena.insert(Node::Vec4(value))
    }

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-6
    }

    /// Asserts that `wgsl` parses and validates with naga, panicking with the
    /// full source on failure.
    fn assert_valid_wgsl(wgsl: &str) {
        validate_wgsl(wgsl).unwrap_or_else(|error| {
            panic!("naga rejected the emitted fog WGSL: {error:?}\n--- source ---\n{wgsl}");
        });
    }

    /// Compiles `fragment` as the fragment stage of a test shader whose vertex
    /// stage is the `position` accessor, then naga-validates the module.
    fn compile_fragment_shader(name: &str, fragment: NodeId, mut arena: NodeArena) -> String {
        let vertex = arena.insert(Node::Position);
        let shader = Shader::new(name.to_owned(), vertex, fragment, arena);
        let wgsl = shader
            .compile_to_wgsl()
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_valid_wgsl(&wgsl);
        wgsl
    }

    // ---- fog_linear_factor ------------------------------------------------

    #[test]
    fn fog_linear_factor_midpoint_is_half() {
        assert!(close(fog_linear_factor(1.0, 10.0, 5.5), 0.5));
    }

    #[test]
    fn fog_linear_factor_clamps() {
        assert_eq!(fog_linear_factor(1.0, 10.0, 0.0), 0.0);
        assert_eq!(fog_linear_factor(1.0, 10.0, 1.0), 0.0);
        assert_eq!(fog_linear_factor(1.0, 10.0, 10.0), 1.0);
        assert_eq!(fog_linear_factor(1.0, 10.0, 100.0), 1.0);
    }

    #[test]
    fn fog_linear_factor_is_monotonic() {
        let mut previous = 0.0;
        for i in 0..=100 {
            let depth = 1.0 + (9.0 * i as f32) / 100.0;
            let value = fog_linear_factor(1.0, 10.0, depth);
            assert!(value >= previous, "depth {depth} broke monotonicity");
            previous = value;
        }
    }

    #[test]
    fn fog_linear_factor_matches_smoothstep() {
        // t = (5 - 2) / (8 - 2) = 0.5 -> 0.5
        assert!(close(fog_linear_factor(2.0, 8.0, 5.0), 0.5));
        // t = 0.25 -> 0.25^2 * (3 - 0.5) = 0.15625
        assert!(close(fog_linear_factor(2.0, 8.0, 3.5), 0.156_25));
    }

    #[test]
    fn fog_linear_factor_scene_defaults() {
        // Upstream Fog defaults: near = 1, far = 1000.
        assert_eq!(
            fog_linear_factor(FOG_NEAR_DEFAULT, FOG_FAR_DEFAULT, 0.0),
            0.0
        );
        assert_eq!(
            fog_linear_factor(FOG_NEAR_DEFAULT, FOG_FAR_DEFAULT, FOG_NEAR_DEFAULT),
            0.0
        );
        assert_eq!(
            fog_linear_factor(FOG_NEAR_DEFAULT, FOG_FAR_DEFAULT, FOG_FAR_DEFAULT),
            1.0
        );
        // Midpoint: t = (500.5 - 1) / (1000 - 1) = 0.5 -> 0.5.
        assert!(close(
            fog_linear_factor(FOG_NEAR_DEFAULT, FOG_FAR_DEFAULT, 500.5),
            0.5
        ));
    }

    #[test]
    fn fog_linear_factor_near_equals_far() {
        // Degenerate range: smoothstep clamps to a step. `x <= min` is checked
        // first, so the breakpoint itself maps to 0 (JS MathUtils parity).
        assert_eq!(fog_linear_factor(5.0, 5.0, 4.0), 0.0);
        assert_eq!(fog_linear_factor(5.0, 5.0, 5.0), 0.0);
        assert_eq!(fog_linear_factor(5.0, 5.0, 6.0), 1.0);
    }

    #[test]
    fn fog_linear_factor_nan_propagates() {
        assert!(fog_linear_factor(1.0, 10.0, f32::NAN).is_nan());
    }

    // ---- fog_exp2_factor --------------------------------------------------

    #[test]
    fn fog_exp2_factor_zero_density() {
        assert_eq!(fog_exp2_factor(0.0, 5.0), 0.0);
    }

    #[test]
    fn fog_exp2_factor_zero_depth() {
        assert_eq!(fog_exp2_factor(1.0, 0.0), 0.0);
    }

    #[test]
    fn fog_exp2_factor_known_values() {
        // 1 - exp(-1)
        assert!(close(fog_exp2_factor(1.0, 1.0), 0.632_120_6));
        // 1 - exp(-(0.5^2 * 2^2)) = 1 - exp(-1)
        assert!(close(fog_exp2_factor(0.5, 2.0), 0.632_120_6));
        // 1 - exp(-4)
        assert!(close(fog_exp2_factor(2.0, 1.0), 0.981_684_4));
    }

    #[test]
    fn fog_exp2_factor_saturates() {
        assert!(fog_exp2_factor(10.0, 10.0) > 0.999_999);
    }

    #[test]
    fn fog_exp2_factor_scene_default_density() {
        // Upstream FogExp2 default: density = 0.00025. At depth 1000:
        // 1 - exp(-(0.00025^2 * 1000^2)) = 1 - exp(-0.0625).
        let expected = 1.0 - (-0.0625_f32).exp();
        assert!(close(
            fog_exp2_factor(FOG_EXP2_DENSITY_DEFAULT, 1000.0),
            expected
        ));
        assert_eq!(fog_exp2_factor(FOG_EXP2_DENSITY_DEFAULT, 0.0), 0.0);
    }

    #[test]
    fn fog_exp2_factor_negative_depth() {
        // viewZ is squared, so the sign of the depth does not matter.
        assert!(close(fog_exp2_factor(0.1, -5.0), fog_exp2_factor(0.1, 5.0)));
    }

    #[test]
    fn fog_exp2_factor_nan_propagates() {
        assert!(fog_exp2_factor(f32::NAN, 1.0).is_nan());
        assert!(fog_exp2_factor(1.0, f32::NAN).is_nan());
    }

    // ---- exponential_height_fog_factor ------------------------------------

    #[test]
    fn height_fog_below_threshold_is_zero() {
        assert_eq!(exponential_height_fog_factor(0.1, 0.0, 10.0, 5.0), 0.0);
        assert_eq!(exponential_height_fog_factor(0.1, 10.0, 10.0, 5.0), 0.0);
    }

    #[test]
    fn height_fog_above_threshold() {
        // distance = 10, depth = 5 -> m = 50, density^2 * m^2 = 2500
        let value = exponential_height_fog_factor(0.1, 10.0, 0.0, 5.0);
        assert!(value > 0.999_999);
    }

    #[test]
    fn height_fog_matches_closed_form() {
        // distance = 2, depth = 3 -> m = 6, density^2 * m^2 = 0.04 * 36 = 1.44
        let value = exponential_height_fog_factor(0.2, 2.0, 0.0, 3.0);
        assert!(close(value, 1.0 - (-1.44_f32).exp()));
    }

    // ---- fog_mix ----------------------------------------------------------

    #[test]
    fn fog_mix_endpoints() {
        let color = [1.0, 0.5, 0.25];
        let fog = [0.0, 0.0, 1.0];
        assert_eq!(fog_mix(color, fog, 0.0), color);
        assert_eq!(fog_mix(color, fog, 1.0), fog);
    }

    #[test]
    fn fog_mix_midpoint() {
        assert_eq!(
            fog_mix([1.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.5),
            [0.5, 0.0, 0.5]
        );
    }

    #[test]
    fn fog_mix_is_linear_in_factor() {
        let color = [0.2, 0.4, 0.6];
        let fog = [0.8, 0.6, 0.4];
        let a = fog_mix(color, fog, 0.25);
        let b = fog_mix(color, fog, 0.75);
        for i in 0..3 {
            let expected = color[i] * 0.75 + fog[i] * 0.25;
            assert!(close(a[i], expected));
            let expected = color[i] * 0.25 + fog[i] * 0.75;
            assert!(close(b[i], expected));
        }
    }

    #[test]
    fn fog_mix_rgba_preserves_alpha() {
        let out = fog_mix_rgba([1.0, 0.0, 0.0, 0.25], [0.0, 0.0, 1.0], 1.0);
        assert_eq!(out, [0.0, 0.0, 1.0, 0.25]);
        let out = fog_mix_rgba([1.0, 0.0, 0.0, 0.75], [0.0, 0.0, 1.0], 0.0);
        assert_eq!(out, [1.0, 0.0, 0.0, 0.75]);
    }

    #[test]
    fn fog_mix_extrapolates_outside_unit_interval() {
        // The factor is NOT clamped (upstream quirk): factor = 2 extrapolates.
        let color = [1.0, 0.0, 0.0];
        let fog = [0.0, 0.0, 1.0];
        assert_eq!(fog_mix(color, fog, 2.0), [-1.0, 0.0, 2.0]);
        assert_eq!(fog_mix(color, fog, -1.0), [2.0, 0.0, -1.0]);
    }

    #[test]
    fn fog_mix_round_trip() {
        let color = [0.2, 0.4, 0.6];
        let fog = [0.8, 0.6, 0.4];
        // factor 0 -> color, factor 1 -> fog; composing both returns fog.
        assert_eq!(fog_mix(color, fog, 0.0), color);
        assert_eq!(fog_mix(fog_mix(color, fog, 0.0), fog, 1.0), fog);
    }

    #[test]
    fn fog_mix_nan_propagates() {
        let out = fog_mix([1.0, 2.0, 3.0], [4.0, 5.0, 6.0], f32::NAN);
        for component in out {
            assert!(component.is_nan());
        }
    }

    // ---- node structure ---------------------------------------------------

    #[test]
    fn view_z_node_is_negated_swizzle() {
        let mut a = arena();
        let id = view_z_node(&mut a);
        let Node::Sub(zero, swizzle) = *a.get(id).expect("root must exist") else {
            panic!("view_z_node root must be Sub");
        };
        assert!(matches!(*a.get(zero).expect("zero"), Node::Float(0.0)));
        let Node::Swizzle { input, mask } = *a.get(swizzle).expect("swizzle") else {
            panic!("view_z_node operand must be Swizzle");
        };
        assert_eq!(mask, SwizzleMask::Z);
        assert!(matches!(
            *a.get(input).expect("view position"),
            Node::ViewPosition
        ));
    }

    #[test]
    fn range_fog_factor_node_is_smoothstep() {
        let mut a = arena();
        let near = f(&mut a, 1.0);
        let far = f(&mut a, 10.0);
        let id = range_fog_factor_node(&mut a, near, far);
        let Node::SmoothStep { edge0, edge1, x } = *a.get(id).expect("root") else {
            panic!("range_fog_factor_node root must be SmoothStep");
        };
        assert_eq!(edge0, near);
        assert_eq!(edge1, far);
        // x is the negated view Z (a Sub node).
        assert!(matches!(*a.get(x).expect("x"), Node::Sub(_, _)));
    }

    #[test]
    fn density_fog_factor_node_is_one_minus_exp() {
        let mut a = arena();
        let density = f(&mut a, 0.5);
        let id = density_fog_factor_node(&mut a, density);
        // root = 1 - exp(...)
        let Node::Sub(one, exp) = *a.get(id).expect("root") else {
            panic!("density root must be Sub");
        };
        assert!(matches!(*a.get(one).expect("one"), Node::Float(1.0)));
        assert!(matches!(*a.get(exp).expect("exp"), Node::Exp(_)));
    }

    #[test]
    fn exponential_height_fog_factor_node_structure() {
        let mut a = arena();
        let density = f(&mut a, 0.1);
        let height = f(&mut a, 10.0);
        let id = exponential_height_fog_factor_node(&mut a, density, height);
        let Node::Sub(one, exp) = *a.get(id).expect("root") else {
            panic!("height fog root must be Sub");
        };
        assert!(matches!(*a.get(one).expect("one"), Node::Float(1.0)));
        assert!(matches!(*a.get(exp).expect("exp"), Node::Exp(_)));
    }

    #[test]
    fn fog_node_build_returns_vec4() {
        let mut a = arena();
        let input = v4(&mut a, [1.0, 0.0, 0.0, 1.0]);
        let color = v3(&mut a, [0.0, 0.0, 1.0]);
        let near = f(&mut a, 1.0);
        let far = f(&mut a, 10.0);
        let id = FogNode::new(color, near, far).build(&mut a, input);
        assert!(matches!(
            *a.get(id).expect("root"),
            Node::ConstructVec4 { .. }
        ));
    }

    #[test]
    fn fog_node_build_rgb_returns_vec3_mix() {
        let mut a = arena();
        let input = v4(&mut a, [1.0, 0.0, 0.0, 1.0]);
        let color = v3(&mut a, [0.0, 0.0, 1.0]);
        let near = f(&mut a, 1.0);
        let far = f(&mut a, 10.0);
        let id = FogNode::new(color, near, far).build_rgb(&mut a, input);
        // mix(a, b, t) = a*(1-t) + b*t -> root is Add.
        assert!(matches!(*a.get(id).expect("root"), Node::Add(_, _)));
    }

    #[test]
    fn fog_exp2_node_build_returns_vec4() {
        let mut a = arena();
        let input = v4(&mut a, [1.0, 0.0, 0.0, 1.0]);
        let color = v3(&mut a, [0.0, 0.0, 1.0]);
        let density = f(&mut a, 0.5);
        let id = FogExp2Node::new(color, density).build(&mut a, input);
        assert!(matches!(
            *a.get(id).expect("root"),
            Node::ConstructVec4 { .. }
        ));
    }

    #[test]
    fn fog_rgba_node_preserves_alpha_structure() {
        let mut a = arena();
        let input = v4(&mut a, [1.0, 0.0, 0.0, 0.25]);
        let color = v3(&mut a, [0.0, 0.0, 1.0]);
        let factor = f(&mut a, 0.5);
        let id = fog_rgba_node(&mut a, input, color, factor);
        let Node::ConstructVec4 { x, y, z, w } = *a.get(id).expect("root") else {
            panic!("fog_rgba_node root must be ConstructVec4");
        };
        // alpha is the W swizzle of the input.
        let Node::Swizzle {
            input: alpha_input,
            mask,
        } = *a.get(w).expect("w")
        else {
            panic!("alpha must be a Swizzle");
        };
        assert_eq!(mask, SwizzleMask::W);
        assert_eq!(alpha_input, input);
        // rgb components are swizzles of the mixed value.
        for component in [x, y, z] {
            assert!(matches!(
                *a.get(component).expect("component"),
                Node::Swizzle { .. }
            ));
        }
    }

    #[test]
    fn fog_mix_node_returns_vec3_mix() {
        let mut a = arena();
        let input = v4(&mut a, [1.0; 4]);
        let color = v3(&mut a, [0.0; 3]);
        let factor = f(&mut a, 0.5);
        let id = fog_mix_node(&mut a, input, color, factor);
        // mix(a, b, t) = a*(1-t) + b*t -> root is Add.
        assert!(matches!(*a.get(id).expect("root"), Node::Add(_, _)));
    }

    #[test]
    fn fog_node_equality() {
        let mut a = arena();
        let c = f(&mut a, 1.0);
        let n = f(&mut a, 2.0);
        let fa = f(&mut a, 3.0);
        assert_eq!(FogNode::new(c, n, fa), FogNode::new(c, n, fa));
        assert_ne!(FogNode::new(c, n, fa), FogNode::new(c, fa, n));
        assert_eq!(FogExp2Node::new(c, n), FogExp2Node::new(c, n));
    }

    #[test]
    fn fog_node_construction() {
        let mut a = arena();
        let color = v3(&mut a, [1.0, 0.0, 0.0]);
        let near = f(&mut a, 1.0);
        let far = f(&mut a, 100.0);
        let node = FogNode::new(color, near, far);
        assert_eq!(node.color, color);
        assert_eq!(node.near, near);
        assert_eq!(node.far, far);
        assert_eq!(node, FogNode { color, near, far });
    }

    #[test]
    fn fog_exp2_node_construction() {
        let mut a = arena();
        let color = v3(&mut a, [1.0, 0.0, 0.0]);
        let density = f(&mut a, 0.05);
        let node = FogExp2Node::new(color, density);
        assert_eq!(node.color, color);
        assert_eq!(node.density, density);
        assert_eq!(node, FogExp2Node { color, density });
    }

    // ---- builder ----------------------------------------------------------

    #[test]
    fn builder_linear() {
        let mut a = arena();
        let input = v4(&mut a, [1.0, 1.0, 1.0, 1.0]);
        let color = v3(&mut a, [0.5, 0.5, 0.5]);
        let near = f(&mut a, 1.0);
        let far = f(&mut a, 10.0);
        let id = fog()
            .color(color)
            .near(near)
            .far(far)
            .build(&mut a, input)
            .expect("linear fog");
        assert!(matches!(
            *a.get(id).expect("root"),
            Node::ConstructVec4 { .. }
        ));
    }

    #[test]
    fn builder_exp2() {
        let mut a = arena();
        let input = v4(&mut a, [1.0, 1.0, 1.0, 1.0]);
        let color = v3(&mut a, [0.5, 0.5, 0.5]);
        let density = f(&mut a, 0.5);
        let id = fog()
            .color(color)
            .density(density)
            .build(&mut a, input)
            .expect("exp2 fog");
        assert!(matches!(
            *a.get(id).expect("root"),
            Node::ConstructVec4 { .. }
        ));
    }

    #[test]
    fn builder_defaults() {
        let builder = FogBuilder::new();
        assert_eq!(builder, FogBuilder::default());
        assert_eq!(builder, fog());
        // An empty builder reports the missing colour first.
        let mut a = arena();
        let input = v4(&mut a, [1.0; 4]);
        assert_eq!(
            builder.build(&mut a, input),
            Err(FogError::MissingColor)
        );
    }

    #[test]
    fn builder_missing_color() {
        let mut a = arena();
        let input = v4(&mut a, [1.0, 1.0, 1.0, 1.0]);
        let near = f(&mut a, 1.0);
        let far = f(&mut a, 10.0);
        assert_eq!(
            fog().near(near).far(far).build(&mut a, input),
            Err(FogError::MissingColor)
        );
    }

    #[test]
    fn builder_missing_parameters() {
        let mut a = arena();
        let input = v4(&mut a, [1.0, 1.0, 1.0, 1.0]);
        let color = v3(&mut a, [0.5, 0.5, 0.5]);
        assert_eq!(
            fog().color(color).build(&mut a, input),
            Err(FogError::MissingParameters)
        );
        // half-specified range
        let near = f(&mut a, 1.0);
        assert_eq!(
            fog().color(color).near(near).build(&mut a, input),
            Err(FogError::MissingParameters)
        );
    }

    #[test]
    fn builder_far_without_near() {
        let mut a = arena();
        let input = v4(&mut a, [1.0; 4]);
        let color = v3(&mut a, [0.5; 3]);
        let far = f(&mut a, 100.0);
        assert_eq!(
            fog().color(color).far(far).build(&mut a, input),
            Err(FogError::MissingParameters)
        );
    }

    #[test]
    fn builder_ambiguous_parameters() {
        let mut a = arena();
        let input = v4(&mut a, [1.0, 1.0, 1.0, 1.0]);
        let color = v3(&mut a, [0.5, 0.5, 0.5]);
        let near = f(&mut a, 1.0);
        let far = f(&mut a, 10.0);
        let density = f(&mut a, 0.5);
        assert_eq!(
            fog()
                .color(color)
                .near(near)
                .far(far)
                .density(density)
                .build(&mut a, input),
            Err(FogError::AmbiguousParameters)
        );
    }

    #[test]
    fn builder_round_trip_matches_direct_node() {
        // fog().color(c).near(n).far(f).build(...) must insert exactly the
        // same node sequence as FogNode::new(c, n, f).build(...).
        fn build_via_builder() -> (NodeArena, NodeId) {
            let mut a = arena();
            let input = v4(&mut a, [1.0; 4]);
            let color = v3(&mut a, [0.5; 3]);
            let near = f(&mut a, 1.0);
            let far = f(&mut a, 100.0);
            let root = fog()
                .color(color)
                .near(near)
                .far(far)
                .build(&mut a, input)
                .expect("linear");
            (a, root)
        }
        fn build_via_node() -> (NodeArena, NodeId) {
            let mut a = arena();
            let input = v4(&mut a, [1.0; 4]);
            let color = v3(&mut a, [0.5; 3]);
            let near = f(&mut a, 1.0);
            let far = f(&mut a, 100.0);
            let root = FogNode::new(color, near, far).build(&mut a, input);
            (a, root)
        }
        let (a1, root1) = build_via_builder();
        let (a2, root2) = build_via_node();
        assert_eq!(a1.len(), a2.len());
        assert_eq!(root1, root2);
        let nodes1: Vec<&Node> = a1.iter().map(|(_, node)| node).collect();
        let nodes2: Vec<&Node> = a2.iter().map(|(_, node)| node).collect();
        assert_eq!(nodes1, nodes2);
    }

    #[test]
    fn convenience_wrappers() {
        let mut a = arena();
        let input = v4(&mut a, [1.0, 1.0, 1.0, 1.0]);
        let color = v3(&mut a, [0.5, 0.5, 0.5]);
        let near = f(&mut a, 1.0);
        let far = f(&mut a, 10.0);
        let density = f(&mut a, 0.5);
        let linear = fog_linear(&mut a, input, color, near, far);
        let exp2 = fog_exp2(&mut a, input, color, density);
        assert!(matches!(
            *a.get(linear).expect("linear"),
            Node::ConstructVec4 { .. }
        ));
        assert!(matches!(
            *a.get(exp2).expect("exp2"),
            Node::ConstructVec4 { .. }
        ));
    }

    // ---- standalone WGSL emitters -----------------------------------------

    // -----------------------------------------------------------------------
    // Acceptance: fog_validates
    // -----------------------------------------------------------------------

    #[test]
    fn fog_validates() {
        // 1. Standalone emitter with baked parameters.
        let wgsl = fog_linear_wgsl([0.5, 0.5, 0.5], FOG_NEAR_DEFAULT, FOG_FAR_DEFAULT);
        assert_valid_wgsl(&wgsl);
        let validated = validate_wgsl(&wgsl).expect("linear fog module must validate");
        assert_eq!(validated.entry_point_count(), 2);
        assert!(validated.has_entry_point("vertex_main", naga::ShaderStage::Vertex));
        assert!(validated.has_entry_point(
            "fragment_main",
            naga::ShaderStage::Fragment
        ));
        // The upstream formula is inlined: smoothstep(near, far, viewZ) + mix.
        // Literal parameters are baked, so the uniform fields do not appear.
        assert!(wgsl.contains("smoothstep("), "{wgsl}");
        assert!(wgsl.contains("mix("), "{wgsl}");
        assert!(
            wgsl.contains("fog_factor_linear(1.0, 1000.0, view_z)"),
            "{wgsl}"
        );

        // 2. Node-driven emitter: literal nodes are baked into the module.
        let mut a = arena();
        let color = v3(&mut a, [0.5, 0.5, 0.5]);
        let near = f(&mut a, FOG_NEAR_DEFAULT);
        let far = f(&mut a, FOG_FAR_DEFAULT);
        let node = FogNode::new(color, near, far);
        let wgsl = node.emit_wgsl(&a);
        assert_valid_wgsl(&wgsl);
        assert!(
            wgsl.contains("vec3<f32>( 0.5, 0.5, 0.5 )"),
            "{wgsl}"
        );
        let validated = node.validate(&a).expect("FogNode::validate");
        assert_eq!(validated.entry_point_count(), 2);

        // 3. AST path through the frozen WGSL emitter.
        let mut a = arena();
        let input = v4(&mut a, [0.5, 0.5, 0.5, 1.0]);
        let color = v3(&mut a, [0.5, 0.5, 0.5]);
        let near = f(&mut a, FOG_NEAR_DEFAULT);
        let far = f(&mut a, FOG_FAR_DEFAULT);
        let root = FogNode::new(color, near, far).build(&mut a, input);
        let wgsl = compile_fragment_shader("fog", root, a);
        assert!(wgsl.contains("smoothstep"), "{wgsl}");
    }

    // -----------------------------------------------------------------------
    // Acceptance: fog_exp2_validates
    // -----------------------------------------------------------------------

    #[test]
    fn fog_exp2_validates() {
        // 1. Standalone emitter with baked parameters.
        let wgsl = fog_exp2_wgsl([0.0, 0.0, 0.0], 0.05);
        assert_valid_wgsl(&wgsl);
        let validated = validate_wgsl(&wgsl).expect("exp2 fog module must validate");
        assert_eq!(validated.entry_point_count(), 2);
        assert!(validated.has_entry_point("vertex_main", naga::ShaderStage::Vertex));
        assert!(validated.has_entry_point(
            "fragment_main",
            naga::ShaderStage::Fragment
        ));
        // The upstream formula is inlined: 1 - exp(-density^2 * viewZ^2).
        assert!(
            wgsl.contains("let product = density * density * view_z * view_z;"),
            "{wgsl}"
        );
        assert!(wgsl.contains("return 1.0 - exp(-product);"), "{wgsl}");
        assert!(wgsl.contains("mix("), "{wgsl}");

        // 2. Node-driven emitter: literal nodes are baked into the module.
        let mut a = arena();
        let color = v3(&mut a, [0.0, 0.0, 0.0]);
        let density = f(&mut a, 0.05);
        let node = FogExp2Node::new(color, density);
        let wgsl = node.emit_wgsl(&a);
        assert_valid_wgsl(&wgsl);
        assert!(wgsl.contains("0.05"), "{wgsl}");
        let validated = node.validate(&a).expect("FogExp2Node::validate");
        assert_eq!(validated.entry_point_count(), 2);

        // 3. AST path through the frozen WGSL emitter.
        let mut a = arena();
        let input = v4(&mut a, [0.5, 0.5, 0.5, 1.0]);
        let color = v3(&mut a, [0.0, 0.0, 0.0]);
        let density = f(&mut a, 0.05);
        let root = FogExp2Node::new(color, density).build(&mut a, input);
        let wgsl = compile_fragment_shader("fog_exp2", root, a);
        assert!(wgsl.contains("exp("), "{wgsl}");
    }

    #[test]
    fn fog_wgsl_uses_frozen_bind_group_layout() {
        for wgsl in [
            fog_linear_wgsl([0.5; 3], 1.0, 100.0),
            fog_exp2_wgsl([0.5; 3], 0.05),
        ] {
            let module = naga::front::wgsl::parse_str(&wgsl).expect("fog module must parse");
            let mut bindings = HashSet::new();
            for (_, variable) in module.global_variables.iter() {
                if let Some(binding) = variable.binding {
                    bindings.insert((binding.group, binding.binding));
                }
            }
            assert!(
                bindings.contains(&(FOG_UNIFORM_GROUP, 0)),
                "camera @binding(0) missing: {bindings:?}"
            );
            assert!(
                bindings.contains(&(FOG_UNIFORM_GROUP, 1)),
                "object @binding(1) missing: {bindings:?}"
            );
            assert!(
                bindings.contains(&(FOG_UNIFORM_GROUP, FOG_UNIFORM_BINDING)),
                "fog @binding(4) missing: {bindings:?}"
            );
            // No binding outside the frozen uniform group.
            assert!(
                bindings
                    .iter()
                    .all(|(group, _)| *group == FOG_UNIFORM_GROUP),
                "unexpected bind group: {bindings:?}"
            );
        }
    }

    #[test]
    fn fog_wgsl_is_deterministic() {
        let first = fog_linear_wgsl([0.5, 0.5, 0.5], 1.0, 100.0);
        for iteration in 0..5 {
            assert_eq!(
                first,
                fog_linear_wgsl([0.5, 0.5, 0.5], 1.0, 100.0),
                "iteration {iteration}"
            );
        }
        let mut a = arena();
        let node = FogNode::new(v3(&mut a, [0.5; 3]), f(&mut a, 1.0), f(&mut a, 100.0));
        let first = node.emit_wgsl(&a);
        for iteration in 0..5 {
            assert_eq!(first, node.emit_wgsl(&a), "iteration {iteration}");
        }
    }

    #[test]
    fn fog_exp2_wgsl_is_deterministic() {
        let first = fog_exp2_wgsl([0.0, 0.0, 0.0], 0.05);
        for iteration in 0..5 {
            assert_eq!(
                first,
                fog_exp2_wgsl([0.0, 0.0, 0.0], 0.05),
                "iteration {iteration}"
            );
        }
        let mut a = arena();
        let node = FogExp2Node::new(v3(&mut a, [0.0; 3]), f(&mut a, 0.05));
        let first = node.emit_wgsl(&a);
        for iteration in 0..5 {
            assert_eq!(first, node.emit_wgsl(&a), "iteration {iteration}");
        }
    }

    #[test]
    fn fog_node_emit_wgsl_falls_back_to_uniform() {
        // Non-literal parameters: the emitter reads the frozen FogUniform.
        let mut a = arena();
        let color = a.insert(Node::Uv { channel: 0 });
        let near = a.insert(Node::Uv { channel: 0 });
        let far = a.insert(Node::Uv { channel: 0 });
        let node = FogNode::new(color, near, far);
        let wgsl = node.emit_wgsl(&a);
        assert_valid_wgsl(&wgsl);
        assert!(wgsl.contains("fog.color"), "{wgsl}");
        assert!(wgsl.contains("fog.near"), "{wgsl}");
        assert!(wgsl.contains("fog.far"), "{wgsl}");
    }

    #[test]
    fn fog_exp2_node_emit_wgsl_falls_back_to_uniform() {
        let mut a = arena();
        let color = a.insert(Node::Uv { channel: 0 });
        let density = a.insert(Node::Uv { channel: 0 });
        let node = FogExp2Node::new(color, density);
        let wgsl = node.emit_wgsl(&a);
        assert_valid_wgsl(&wgsl);
        assert!(wgsl.contains("fog.color"), "{wgsl}");
        assert!(wgsl.contains("fog.density"), "{wgsl}");
    }

    #[test]
    fn fog_node_emit_wgsl_accepts_color_and_vec4_literals() {
        // Node::Color and Node::Vec4 are accepted as vec3 fog colours;
        // Node::Vec4's RGB is used and its W is ignored.
        let mut a = arena();
        let color = a.insert(Node::Color(three_math::Color::new_rgb(1.0, 0.0, 0.0)));
        let near = f(&mut a, 1.0);
        let far = f(&mut a, 100.0);
        let node = FogNode::new(color, near, far);
        let wgsl = node.emit_wgsl(&a);
        assert_valid_wgsl(&wgsl);
        assert!(
            wgsl.contains("vec3<f32>( 1.0, 0.0, 0.0 )"),
            "{wgsl}"
        );

        let mut a = arena();
        let color = a.insert(Node::Vec4([0.0, 1.0, 0.0, 0.5]));
        let near = f(&mut a, 1.0);
        let far = f(&mut a, 100.0);
        let node = FogNode::new(color, near, far);
        let wgsl = node.emit_wgsl(&a);
        assert_valid_wgsl(&wgsl);
        assert!(
            wgsl.contains("vec3<f32>( 0.0, 1.0, 0.0 )"),
            "{wgsl}"
        );
    }

    #[test]
    fn fog_linear_wgsl_contains_formula() {
        let wgsl = fog_linear_wgsl([0.5; 3], 1.0, 100.0);
        assert!(
            wgsl.contains("smoothstep(near, far, view_z)"),
            "{wgsl}"
        );
        assert!(
            wgsl.contains("mix(input.rgb, fog_color, factor)"),
            "{wgsl}"
        );
        assert!(wgsl.contains("return -view_position.z;"), "{wgsl}");
        assert!(
            wgsl.contains("@group(0) @binding(4) var<uniform> fog: FogUniform;"),
            "{wgsl}"
        );
    }

    #[test]
    fn fog_exp2_wgsl_contains_formula() {
        let wgsl = fog_exp2_wgsl([0.0; 3], 0.05);
        assert!(
            wgsl.contains("let product = density * density * view_z * view_z;"),
            "{wgsl}"
        );
        assert!(wgsl.contains("return 1.0 - exp(-product);"), "{wgsl}");
        assert!(wgsl.contains("0.05"), "{wgsl}");
    }

    #[test]
    fn fog_ast_shader_validates() {
        // Builder path (fog().color().near().far().build) through the emitter.
        let mut a = arena();
        let input = v4(&mut a, [0.5, 0.5, 0.5, 1.0]);
        let color = v3(&mut a, [0.5; 3]);
        let near = f(&mut a, 1.0);
        let far = f(&mut a, 100.0);
        let root = fog()
            .color(color)
            .near(near)
            .far(far)
            .build(&mut a, input)
            .expect("fog");
        let wgsl = compile_fragment_shader("fog_ast", root, a);
        assert!(wgsl.contains("smoothstep"), "{wgsl}");
    }

    #[test]
    fn fog_exp2_ast_shader_validates() {
        let mut a = arena();
        let input = v4(&mut a, [0.5, 0.5, 0.5, 1.0]);
        let color = v3(&mut a, [0.0; 3]);
        let density = f(&mut a, 0.05);
        let root = fog()
            .color(color)
            .density(density)
            .build(&mut a, input)
            .expect("exp2 fog");
        let wgsl = compile_fragment_shader("fog_exp2_ast", root, a);
        assert!(wgsl.contains("exp("), "{wgsl}");
    }

    #[test]
    fn fog_wgsl_rejects_nothing_naga_round_trip() {
        // The emitted module must survive a full parse + validate + re-emit
        // round trip: ValidatedShader owns the parsed module.
        let wgsl = fog_linear_wgsl([0.5; 3], 1.0, 100.0);
        let mut shader = validate_wgsl(&wgsl).expect("parse + validate");
        assert!(shader.revalidate().is_ok());
        assert_eq!(shader.source, wgsl);
        // fog_view_z + fog_factor_linear + fog_apply + 2 entry points.
        assert_eq!(shader.function_count(), 5);
    }
}
