//! Fog nodes â€” 1:1 port of Three.js r188 [`src/nodes/fog/Fog.js`](https://github.com/mrdoob/three.js/blob/dev/src/nodes/fog/Fog.js).
//!
//! Three.js exposes three fog *factor* functions and a `fog` compositor:
//!
//! * [`range_fog_factor`] â€” linear fog, `smoothstep(near, far, viewZ)`.
//! * [`density_fog_factor`] â€” exponential-squared fog,
//!   `1 - exp(-densityÂ² Â· viewZÂ²)`.
//! * [`exponential_height_fog_factor`] â€” height fog,
//!   `1 - exp(-densityÂ² Â· mÂ²)` with `m = max(height - worldY, 0) Â· viewZ`.
//! * [`fog_mix`] â€” `mix(color, fogColor, factor)`.
//!
//! The CPU-side functions are the numerical reference used by the unit tests;
//! the `*_node` functions emit the *same* expression into a [`NodeArena`] for
//! the WGSL emitter.
//!
//! # Coordinate convention
//!
//! `viewZ` is the negated view-space `z` coordinate (`-positionView.z`), so it
//! is **positive** in front of the camera and grows with distance. This
//! matches `getViewZNode` in the upstream source.
//!
//! # Node construction
//!
//! The node builders only depend on the frozen `Node` variants from
//! `CONTRACTS.md` Â§9.1 (`Float`, `Vec3`, `Vec4`, `Swizzle`, `ConstructVec*`,
//! `Add`, `Sub`, `Mul`, `Div`, `Min`, `Max`, `Pow`, `Exp`, `Log2`,
//! `SmoothStep`, `ViewPosition`, `PositionWorld`). They deliberately do **not**
//! use the `Node::Fog` variant, so the emitted expression is self-contained and
//! does not depend on the exact field layout of that variant.
//!
//! # Example
//!
//! ```ignore
//! let factor = range_fog_factor_node(&mut arena, near, far);
//! let color = FogNode::new(fog_color, near, far).build(&mut arena, input)?;
//! ```

use crate::node::{Node, NodeArena, NodeId};
use crate::types::SwizzleMask;
use three_math::smoothstep;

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

/// Computes the exponential-squared fog factor `1 - exp(-densityÂ² Â· depthÂ²)`.
///
/// This is the TSL `densityFogFactor` (`density.mul(density, viewZ, viewZ)
/// .negate().exp().oneMinus()`). The multiplication is associated
/// left-to-right exactly like the JavaScript source.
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

/// Computes the height fog factor `1 - exp(-densityÂ² Â· mÂ²)`.
///
/// `m = max(height - world_y, 0) Â· depth`, where `height` is the world-space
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
/// `[0, 1]` (as produced by the factor functions above).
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

/// Emits `1 - exp(-densityÂ² Â· viewZÂ²)`.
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

/// Emits `1 - exp(-densityÂ² Â· mÂ²)` with `m = max(height - positionWorld.y, 0) Â· viewZ`.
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
}

/// An exponential-squared fog node: `mix(input, color, 1 - exp(-densityÂ² Â· viewZÂ²))`.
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

    /// Emits the fog factor `1 - exp(-densityÂ² Â· viewZÂ²)`.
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
#[derive(Clone, Debug, Default)]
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
    ///   `.density()` was supplied.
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
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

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
    fn fog_node_equality() {
        let mut a = arena();
        let c = f(&mut a, 1.0);
        let n = f(&mut a, 2.0);
        let fa = f(&mut a, 3.0);
        assert_eq!(FogNode::new(c, n, fa), FogNode::new(c, n, fa));
        assert_ne!(FogNode::new(c, n, fa), FogNode::new(c, fa, n));
        assert_eq!(FogExp2Node::new(c, n), FogExp2Node::new(c, n));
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
}
