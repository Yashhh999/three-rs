//! Tone mapping, colour-space conversion and display blend nodes.
//!
//! 1:1 port of the Three.js r188 display-node family:
//!
//! * [`src/nodes/display/ToneMappingNode.js`](https://github.com/mrdoob/three.js/blob/dev/src/nodes/display/ToneMappingNode.js)
//! * [`src/nodes/display/ToneMappingFunctions.js`](https://github.com/mrdoob/three.js/blob/dev/src/nodes/display/ToneMappingFunctions.js)
//! * [`src/nodes/display/ColorSpaceNode.js`](https://github.com/mrdoob/three.js/blob/dev/src/nodes/display/ColorSpaceNode.js)
//! * [`src/nodes/display/ColorSpaceFunctions.js`](https://github.com/mrdoob/three.js/blob/dev/src/nodes/display/ColorSpaceFunctions.js)
//! * [`src/nodes/display/BlendModes.js`](https://github.com/mrdoob/three.js/blob/dev/src/nodes/display/BlendModes.js)
//!
//! # Tone mapping modes
//!
//! [`ToneMappingMode`] mirrors the upstream `NoToneMapping`,
//! `LinearToneMapping`, `ReinhardToneMapping`, `CineonToneMapping`,
//! `ACESFilmicToneMapping`, `AgXToneMapping` and `NeutralToneMapping`
//! constants. `from_three_js` / `to_three_js` bridge the numeric constants.
//!
//! # CPU reference vs. node emission
//!
//! Every operator has a CPU-side `[f32; 3]` implementation (the numerical
//! reference, heavily unit-tested) and a `*_node` counterpart that emits the
//! identical expression into a [`NodeArena`]. The node builders only use the
//! frozen `Node` variants from `CONTRACTS.md` Â§9.1.
//!
//! # Matrix layout
//!
//! All matrices are stored **row-major** (the order in which the upstream
//! `mat3(...)` arguments are written). Matrix-vector products are expanded
//! into component-wise `ConstructVec3` / `Mul` / `Add` expressions rather than
//! `Mat3MulVec3`, so the emitted WGSL is independent of the element-ordering
//! convention chosen for `Node::Mat3` (the contract does not pin it down).
//!
//! # Boolean selects
//!
//! The upstream `select(cond, a, b)` and `If(cond, ...)` are emitted as
//! `Node::Select` with a `Node::ToBool` condition derived from `Node::Step`.
//! This is a real select (not arithmetic `mix`), which matters for NaN safety:
//! an unused branch that evaluates to `NaN` must not poison the result.

#![allow(
    clippy::unreadable_literal,
    clippy::excessive_precision,
    clippy::float_cmp
)]

use std::fmt::Write as _;

use crate::node::{Node, NodeArena, NodeId};
use crate::types::SwizzleMask;
use crate::validate::{NagaError, ValidatedShader, validate_wgsl};
use three_math::{ColorManagement, ColorSpace, TransferFunction};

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

/// Constructs a [`Node::Select`], evaluating the condition first.
macro_rules! n_select {
    ($arena:ident, $cond:expr, $if_true:expr, $if_false:expr $(,)?) => {{
        let cond = $cond;
        let if_true = $if_true;
        let if_false = $if_false;
        $arena.insert(Node::Select {
            cond,
            if_true,
            if_false,
        })
    }};
}

/// Constructs a [`Node::ConstructVec3`], evaluating the components first.
macro_rules! n_construct_vec3 {
    ($arena:ident, $x:expr, $y:expr, $z:expr $(,)?) => {{
        let x = $x;
        let y = $y;
        let z = $z;
        $arena.insert(Node::ConstructVec3 { x, y, z })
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
// Tone mapping modes
// ============================================================================

/// Tone mapping operator, mirroring the upstream `ToneMapping` constants.
///
/// The numeric discriminants match Three.js `constants.js`:
/// `NoToneMapping = 0`, `LinearToneMapping = 1`, `ReinhardToneMapping = 2`,
/// `CineonToneMapping = 3`, `ACESFilmicToneMapping = 4`,
/// `CustomToneMapping = 5` (unsupported), `AgXToneMapping = 6`,
/// `NeutralToneMapping = 7`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ToneMappingMode {
    /// No tone mapping (`NoToneMapping = 0`). The colour is passed through.
    #[default]
    None,
    /// Exposure only, clamped to `[0, 1]` (`LinearToneMapping = 1`).
    Linear,
    /// `c / (c + 1)`, clamped (`ReinhardToneMapping = 2`).
    Reinhard,
    /// Jim Hejl / Richard Burgess-Dawson filmic operator (`CineonToneMapping = 3`).
    Cineon,
    /// ACES RRT/ODT fit (`ACESFilmicToneMapping = 4`).
    AcesFilmic,
    /// AgX logarithmic tone mapper (`AgXToneMapping = 6`).
    AgX,
    /// Khronos PBR neutral tone mapper (`NeutralToneMapping = 7`).
    Neutral,
}

impl ToneMappingMode {
    /// Converts a Three.js numeric `ToneMapping` constant to a mode.
    ///
    /// Returns `None` for unknown values and for `CustomToneMapping = 5`
    /// (there is no generic custom operator in this port).
    ///
    /// # Example
    ///
    /// ```
    /// use three_tsl::tonemapping_nodes::ToneMappingMode;
    /// assert_eq!(ToneMappingMode::from_three_js(4), Some(ToneMappingMode::AcesFilmic));
    /// assert_eq!(ToneMappingMode::from_three_js(5), None);
    /// ```
    #[must_use]
    pub fn from_three_js(value: u32) -> Option<Self> {
        match value {
            0 => Some(Self::None),
            1 => Some(Self::Linear),
            2 => Some(Self::Reinhard),
            3 => Some(Self::Cineon),
            4 => Some(Self::AcesFilmic),
            6 => Some(Self::AgX),
            7 => Some(Self::Neutral),
            _ => None,
        }
    }

    /// Converts a mode to its Three.js numeric `ToneMapping` constant.
    ///
    /// # Example
    ///
    /// ```
    /// use three_tsl::tonemapping_nodes::ToneMappingMode;
    /// assert_eq!(ToneMappingMode::AgX.to_three_js(), 6);
    /// ```
    #[must_use]
    pub const fn to_three_js(self) -> u32 {
        match self {
            Self::None => 0,
            Self::Linear => 1,
            Self::Reinhard => 2,
            Self::Cineon => 3,
            Self::AcesFilmic => 4,
            Self::AgX => 6,
            Self::Neutral => 7,
        }
    }

    /// Returns the upstream constant name (`"NoToneMapping"`, ...).
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "NoToneMapping",
            Self::Linear => "LinearToneMapping",
            Self::Reinhard => "ReinhardToneMapping",
            Self::Cineon => "CineonToneMapping",
            Self::AcesFilmic => "ACESFilmicToneMapping",
            Self::AgX => "AgXToneMapping",
            Self::Neutral => "NeutralToneMapping",
        }
    }

    /// Returns `true` for [`None`](Self::None) (pass-through).
    #[must_use]
    pub const fn is_none(self) -> bool {
        matches!(self, Self::None)
    }
}

// ============================================================================
// Internal helpers
// ============================================================================

/// Applies `f` component-wise to a vec3.
fn map3(value: [f32; 3], f: impl Fn(f32) -> f32) -> [f32; 3] {
    [f(value[0]), f(value[1]), f(value[2])]
}

/// Applies `f` to each component pair of two vec3s.
fn zip3(a: [f32; 3], b: [f32; 3], f: impl Fn(f32, f32) -> f32) -> [f32; 3] {
    [f(a[0], b[0]), f(a[1], b[1]), f(a[2], b[2])]
}

/// Multiplies a **row-major** 3Ã—3 matrix by a vec3.
///
/// ```text
/// | m[0] m[1] m[2] |   | v[0] |
/// | m[3] m[4] m[5] | Ã— | v[1] |
/// | m[6] m[7] m[8] |   | v[2] |
/// ```
#[must_use]
pub fn mat3_mul_vec3(matrix: &[f32; 9], vector: [f32; 3]) -> [f32; 3] {
    [
        matrix[0] * vector[0] + matrix[1] * vector[1] + matrix[2] * vector[2],
        matrix[3] * vector[0] + matrix[4] * vector[1] + matrix[5] * vector[2],
        matrix[6] * vector[0] + matrix[7] * vector[1] + matrix[8] * vector[2],
    ]
}

fn n_float(arena: &mut NodeArena, value: f32) -> NodeId {
    arena.insert(Node::Float(value))
}

fn n_vec3(arena: &mut NodeArena, value: [f32; 3]) -> NodeId {
    arena.insert(Node::Vec3(value))
}

/// `1 - value`, hoisting the operand before borrowing the arena.
macro_rules! n_one_minus {
    ($arena:ident, $value:expr $(,)?) => {{
        let value = $value;
        n_binary!($arena, Sub, n_float($arena, 1.0), value)
    }};
}

/// `value * scalar`, hoisting the operand before borrowing the arena.
macro_rules! n_mul_scalar {
    ($arena:ident, $value:expr, $scalar:expr $(,)?) => {{
        let value = $value;
        let scalar = $scalar;
        n_binary!($arena, Mul, value, n_float($arena, scalar))
    }};
}

/// `value + scalar`, hoisting the operand before borrowing the arena.
macro_rules! n_add_scalar {
    ($arena:ident, $value:expr, $scalar:expr $(,)?) => {{
        let value = $value;
        let scalar = $scalar;
        n_binary!($arena, Add, value, n_float($arena, scalar))
    }};
}

/// `value - scalar`, hoisting the operand before borrowing the arena.
macro_rules! n_sub_scalar {
    ($arena:ident, $value:expr, $scalar:expr $(,)?) => {{
        let value = $value;
        let scalar = $scalar;
        n_binary!($arena, Sub, value, n_float($arena, scalar))
    }};
}

/// `value / scalar`, hoisting the operand before borrowing the arena.
macro_rules! n_div_scalar {
    ($arena:ident, $value:expr, $scalar:expr $(,)?) => {{
        let value = $value;
        let scalar = $scalar;
        n_binary!($arena, Div, value, n_float($arena, scalar))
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

/// Clamps a node to `[0, 1]`.
macro_rules! n_clamp01 {
    ($arena:ident, $value:expr $(,)?) => {{
        let value = $value;
        n_binary!(
            $arena,
            Min,
            n_binary!($arena, Max, value, n_float($arena, 0.0)),
            n_float($arena, 1.0)
        )
    }};
}

/// Boolean select driven by a `step()` result (non-zero = true).
///
/// `step` is `Node::Step(edge, x)` = `x < edge ? 0 : 1`, so a value of `1`
/// selects `if_true` and `0` selects `if_false`.
macro_rules! n_select_step {
    ($arena:ident, $step:expr, $if_true:expr, $if_false:expr $(,)?) => {{
        let step = $step;
        let if_true = $if_true;
        let if_false = $if_false;
        let cond = n_unary!($arena, ToBool, step);
        n_select!($arena, cond, if_true, if_false)
    }};
}

/// Multiplies a row-major 3Ã—3 matrix by a vec3 node.
///
/// Expanded into component-wise `ConstructVec3` / `Mul` / `Add` expressions so
/// the result does not depend on the `Node::Mat3` element-ordering convention.
macro_rules! mat3_mul_vec3_node {
    ($arena:ident, $matrix:expr, $vector:expr $(,)?) => {{
        let matrix = $matrix;
        let vector = $vector;
        let x = n_swizzle!($arena, vector, SwizzleMask::X);
        let y = n_swizzle!($arena, vector, SwizzleMask::Y);
        let z = n_swizzle!($arena, vector, SwizzleMask::Z);
        let r = n_binary!(
            $arena,
            Add,
            n_binary!(
                $arena,
                Add,
                n_mul_scalar!($arena, x, matrix[0]),
                n_mul_scalar!($arena, y, matrix[1])
            ),
            n_mul_scalar!($arena, z, matrix[2])
        );
        let g = n_binary!(
            $arena,
            Add,
            n_binary!(
                $arena,
                Add,
                n_mul_scalar!($arena, x, matrix[3]),
                n_mul_scalar!($arena, y, matrix[4])
            ),
            n_mul_scalar!($arena, z, matrix[5])
        );
        let b = n_binary!(
            $arena,
            Add,
            n_binary!(
                $arena,
                Add,
                n_mul_scalar!($arena, x, matrix[6]),
                n_mul_scalar!($arena, y, matrix[7])
            ),
            n_mul_scalar!($arena, z, matrix[8])
        );
        n_construct_vec3!($arena, r, g, b)
    }};
}

// ============================================================================
// CPU tone mapping operators
// ============================================================================

/// Linear tone mapping: `clamp(color * exposure, 0, 1)`.
///
/// Upstream `linearToneMapping`.
#[must_use]
pub fn linear_tone_mapping(color: [f32; 3], exposure: f32) -> [f32; 3] {
    map3(color, |c| (c * exposure).clamp(0.0, 1.0))
}

/// Reinhard tone mapping: `clamp(c / (c + 1), 0, 1)` with `c = color * exposure`.
///
/// Upstream `reinhardToneMapping`.
#[must_use]
pub fn reinhard_tone_mapping(color: [f32; 3], exposure: f32) -> [f32; 3] {
    map3(color, |c| {
        let c = c * exposure;
        (c / (c + 1.0)).clamp(0.0, 1.0)
    })
}

/// Cineon tone mapping (Hejl / Burgess-Dawson filmic operator).
///
/// Upstream `cineonToneMapping`.
#[must_use]
pub fn cineon_tone_mapping(color: [f32; 3], exposure: f32) -> [f32; 3] {
    map3(color, |c| {
        let c = (c * exposure - 0.004).max(0.0);
        let a = c * (c * 6.2 + 0.5);
        let b = c * (c * 6.2 + 1.7) + 0.06;
        (a / b).powf(2.2)
    })
}

/// The ACES RRT/ODT fit, applied after the ACES input matrix.
///
/// Upstream `RRTAndODTFit`.
#[must_use]
pub fn rrt_and_odt_fit(color: [f32; 3]) -> [f32; 3] {
    map3(color, |c| {
        let a = c * (c + 0.024_578_6) - 0.000_090_537;
        let b = c * (c * 0.983_729 + 0.432_951_0) + 0.238_081;
        a / b
    })
}

/// ACES input matrix (sRGB â†’ XYZ D65 â†’ D60 â†’ AP1 â†’ RRT_SAT), row-major.
const ACES_INPUT_MATRIX: [f32; 9] = [
    0.597_19, 0.354_58, 0.048_23, 0.076_00, 0.908_34, 0.015_66, 0.028_40, 0.133_83, 0.837_77,
];

/// ACES output matrix (ODT_SAT â†’ XYZ â†’ D60 â†’ D65 â†’ sRGB), row-major.
const ACES_OUTPUT_MATRIX: [f32; 9] = [
    1.604_75, -0.531_08, -0.073_67, -0.102_08, 1.108_13, -0.006_05, -0.003_27, -0.072_76, 1.076_02,
];

/// ACES Filmic tone mapping (Three.js RRT/ODT fit).
///
/// Upstream `acesFilmicToneMapping`.
#[must_use]
pub fn aces_filmic_tone_mapping(color: [f32; 3], exposure: f32) -> [f32; 3] {
    let scaled = map3(color, |c| c * exposure / 0.6);
    let input = mat3_mul_vec3(&ACES_INPUT_MATRIX, scaled);
    let fitted = rrt_and_odt_fit(input);
    let output = mat3_mul_vec3(&ACES_OUTPUT_MATRIX, fitted);
    map3(output, |c| c.clamp(0.0, 1.0))
}

/// AgX inset matrix (linear sRGB â†’ AgX log space), row-major.
///
/// The upstream `mat3(vec3, vec3, vec3)` arguments are columns; they are
/// transposed here into row-major storage.
const AGX_INSET_MATRIX: [f32; 9] = [
    0.856_627_153_315_983,
    0.095_121_240_538_158_8,
    0.048_251_606_145_858_3,
    0.137_318_972_929_847,
    0.761_241_990_602_591,
    0.101_439_036_467_562,
    0.111_898_212_999_95,
    0.076_799_418_603_190_3,
    0.811_302_368_396_859,
];

/// AgX outset matrix (AgX log space â†’ linear sRGB), row-major.
const AGX_OUTSET_MATRIX: [f32; 9] = [
    1.127_100_581_814_436_8,
    -0.110_606_643_096_603_23,
    -0.016_493_938_717_834_573,
    -0.141_329_763_498_438_3,
    1.157_823_702_216_272,
    -0.016_493_938_717_834_257,
    -0.141_329_763_498_438_26,
    -0.110_606_643_096_602_94,
    1.251_936_406_595_040_5,
];

/// Linear REC2020 â†’ linear sRGB, row-major.
const LINEAR_REC2020_TO_LINEAR_SRGB: [f32; 9] = [
    1.660_5, -0.587_6, -0.072_8, -0.124_6, 1.132_9, -0.008_3, -0.018_2, -0.100_6, 1.118_7,
];

/// Linear sRGB â†’ linear REC2020, row-major.
const LINEAR_SRGB_TO_LINEAR_REC2020: [f32; 9] = [
    0.627_4, 0.329_3, 0.043_3, 0.069_1, 0.919_5, 0.011_3, 0.016_4, 0.088_0, 0.895_6,
];

/// AgX minimum EV (`AgxMinEv`).
const AGX_MIN_EV: f32 = -12.473_93;

/// AgX maximum EV (`AgxMaxEv`).
const AGX_MAX_EV: f32 = 4.026_069;

/// AgX default contrast approximation, applied in the `[0, 1]` log-EV domain.
///
/// Upstream `agxDefaultContrastApprox`.
#[must_use]
pub fn agx_default_contrast_approx(x: [f32; 3]) -> [f32; 3] {
    map3(x, |v| {
        let x2 = v * v;
        let x4 = x2 * x2;
        15.5 * (x4 * x2) - 40.14 * (x4 * v)
            + (31.96 * x4 - 6.868 * (x2 * v) + (0.429_8 * x2 + (0.119_1 * v - 0.002_32)))
    })
}

/// AgX tone mapping.
///
/// Upstream `agxToneMapping`.
#[must_use]
pub fn agx_tone_mapping(color: [f32; 3], exposure: f32) -> [f32; 3] {
    let mut c = map3(color, |v| v * exposure);
    c = mat3_mul_vec3(&LINEAR_SRGB_TO_LINEAR_REC2020, c);
    c = mat3_mul_vec3(&AGX_INSET_MATRIX, c);
    c = map3(c, |v| v.max(1e-10));
    c = map3(c, f32::log2);
    c = map3(c, |v| (v - AGX_MIN_EV) / (AGX_MAX_EV - AGX_MIN_EV));
    c = map3(c, |v| v.clamp(0.0, 1.0));
    c = agx_default_contrast_approx(c);
    c = mat3_mul_vec3(&AGX_OUTSET_MATRIX, c);
    c = map3(c, |v| v.max(0.0).powf(2.2));
    c = mat3_mul_vec3(&LINEAR_REC2020_TO_LINEAR_SRGB, c);
    map3(c, |v| v.clamp(0.0, 1.0))
}

/// Neutral tone mapping start compression (`0.8 - 0.04`).
const NEUTRAL_START_COMPRESSION: f32 = 0.8 - 0.04;

/// Neutral tone mapping desaturation (`0.15`).
const NEUTRAL_DESATURATION: f32 = 0.15;

/// Neutral tone mapping (Khronos PBR neutral).
///
/// Upstream `neutralToneMapping`.
#[must_use]
pub fn neutral_tone_mapping(color: [f32; 3], exposure: f32) -> [f32; 3] {
    let mut c = map3(color, |v| v * exposure);
    let x = c[0].min(c[1]).min(c[2]);
    let offset = if x < 0.08 { x - 6.25 * x * x } else { 0.04 };
    c = map3(c, |v| v - offset);
    let peak = c[0].max(c[1]).max(c[2]);
    if peak < NEUTRAL_START_COMPRESSION {
        return c;
    }
    let d = 1.0 - NEUTRAL_START_COMPRESSION;
    let new_peak = 1.0 - (d * d) / (peak + d - NEUTRAL_START_COMPRESSION);
    let scale = new_peak / peak;
    c = map3(c, |v| v * scale);
    let g = 1.0 - 1.0 / (NEUTRAL_DESATURATION * (peak - new_peak) + 1.0);
    map3(c, |v| v * (1.0 - g) + new_peak * g)
}

/// Dispatches to the operator selected by `mode`.
///
/// [`ToneMappingMode::None`] is a pass-through.
#[must_use]
pub fn apply_tone_mapping(color: [f32; 3], exposure: f32, mode: ToneMappingMode) -> [f32; 3] {
    match mode {
        ToneMappingMode::None => color,
        ToneMappingMode::Linear => linear_tone_mapping(color, exposure),
        ToneMappingMode::Reinhard => reinhard_tone_mapping(color, exposure),
        ToneMappingMode::Cineon => cineon_tone_mapping(color, exposure),
        ToneMappingMode::AcesFilmic => aces_filmic_tone_mapping(color, exposure),
        ToneMappingMode::AgX => agx_tone_mapping(color, exposure),
        ToneMappingMode::Neutral => neutral_tone_mapping(color, exposure),
    }
}

// ============================================================================
// Node tone mapping operators
// ============================================================================

/// Emits the ACES RRT/ODT fit.
fn rrt_and_odt_fit_node(arena: &mut NodeArena, color: NodeId) -> NodeId {
    let a = n_sub_scalar!(
        arena,
        n_binary!(arena, Mul, color, n_add_scalar!(arena, color, 0.024_578_6)),
        0.000_090_537,
    );
    let b = n_add_scalar!(
        arena,
        n_binary!(
            arena,
            Mul,
            color,
            n_add_scalar!(arena, n_mul_scalar!(arena, color, 0.983_729), 0.432_951_0)
        ),
        0.238_081,
    );
    n_binary!(arena, Div, a, b)
}

/// Emits the AgX default contrast approximation.
fn agx_default_contrast_approx_node(arena: &mut NodeArena, x: NodeId) -> NodeId {
    let x2 = n_binary!(arena, Mul, x, x);
    let x4 = n_binary!(arena, Mul, x2, x2);
    let term1 = n_mul_scalar!(arena, n_binary!(arena, Mul, x4, x2), 15.5);
    let term2 = n_mul_scalar!(arena, n_binary!(arena, Mul, x4, x), 40.14);
    let term3a = n_mul_scalar!(arena, x4, 31.96);
    let term3b = n_mul_scalar!(arena, n_binary!(arena, Mul, x2, x), 6.868);
    let term3c = n_mul_scalar!(arena, x2, 0.429_8);
    let term3d = n_sub_scalar!(arena, n_mul_scalar!(arena, x, 0.119_1), 0.002_32);
    let inner = n_binary!(arena, Add, term3c, term3d);
    let term3 = n_binary!(arena, Add, n_binary!(arena, Sub, term3a, term3b), inner);
    n_binary!(arena, Add, n_binary!(arena, Sub, term1, term2), term3)
}

/// Emits the AgX tone mapping expression.
fn agx_tone_mapping_node(arena: &mut NodeArena, color: NodeId, exposure: NodeId) -> NodeId {
    let mut c = n_binary!(arena, Mul, color, exposure);
    c = mat3_mul_vec3_node!(arena, LINEAR_SRGB_TO_LINEAR_REC2020, c);
    c = mat3_mul_vec3_node!(arena, AGX_INSET_MATRIX, c);
    c = n_binary!(arena, Max, c, n_float(arena, 1e-10));
    c = n_unary!(arena, Log2, c);
    c = n_binary!(
        arena,
        Div,
        n_sub_scalar!(arena, c, AGX_MIN_EV),
        n_float(arena, AGX_MAX_EV - AGX_MIN_EV)
    );
    c = n_clamp01!(arena, c);
    c = agx_default_contrast_approx_node(arena, c);
    c = mat3_mul_vec3_node!(arena, AGX_OUTSET_MATRIX, c);
    c = n_binary!(
        arena,
        Pow,
        n_binary!(arena, Max, n_vec3(arena, [0.0, 0.0, 0.0]), c),
        n_vec3(arena, [2.2, 2.2, 2.2])
    );
    c = mat3_mul_vec3_node!(arena, LINEAR_REC2020_TO_LINEAR_SRGB, c);
    n_clamp01!(arena, c)
}

/// Emits the Neutral tone mapping expression.
fn neutral_tone_mapping_node(arena: &mut NodeArena, color: NodeId, exposure: NodeId) -> NodeId {
    let c = n_binary!(arena, Mul, color, exposure);
    let x = n_binary!(
        arena,
        Min,
        n_swizzle!(arena, c, SwizzleMask::X),
        n_binary!(
            arena,
            Min,
            n_swizzle!(arena, c, SwizzleMask::Y),
            n_swizzle!(arena, c, SwizzleMask::Z)
        )
    );
    let offset_true = n_binary!(
        arena,
        Sub,
        x,
        n_mul_scalar!(arena, n_binary!(arena, Mul, x, x), 6.25)
    );
    let offset_false = n_float(arena, 0.04);
    // step(0.08, x) == 1 when x >= 0.08.
    let offset_step = n_binary!(arena, Step, n_float(arena, 0.08), x);
    let offset = n_select_step!(arena, offset_step, offset_false, offset_true);
    let c = n_binary!(arena, Sub, c, offset);

    let peak = n_binary!(
        arena,
        Max,
        n_swizzle!(arena, c, SwizzleMask::X),
        n_binary!(
            arena,
            Max,
            n_swizzle!(arena, c, SwizzleMask::Y),
            n_swizzle!(arena, c, SwizzleMask::Z)
        )
    );

    let d = n_float(arena, 1.0 - NEUTRAL_START_COMPRESSION);
    let denominator = n_binary!(
        arena,
        Add,
        peak,
        n_binary!(arena, Sub, d, n_float(arena, NEUTRAL_START_COMPRESSION))
    );
    let new_peak = n_binary!(
        arena,
        Sub,
        n_float(arena, 1.0),
        n_binary!(arena, Div, n_binary!(arena, Mul, d, d), denominator)
    );
    let scale = n_binary!(arena, Div, new_peak, peak);
    let scaled = n_binary!(arena, Mul, c, scale);
    let g = n_binary!(
        arena,
        Sub,
        n_float(arena, 1.0),
        n_binary!(
            arena,
            Div,
            n_float(arena, 1.0),
            n_add_scalar!(
                arena,
                n_mul_scalar!(
                    arena,
                    n_binary!(arena, Sub, peak, new_peak),
                    NEUTRAL_DESATURATION
                ),
                1.0
            )
        )
    );
    let new_peak_vec = n_construct_vec3!(arena, new_peak, new_peak, new_peak);
    let compressed = n_mix!(arena, scaled, new_peak_vec, g);

    // step(StartCompression, peak) == 1 when peak >= StartCompression.
    let compression_step = n_binary!(arena, Step, n_float(arena, NEUTRAL_START_COMPRESSION), peak);
    n_select_step!(arena, compression_step, compressed, c)
}

/// Emits the tone mapping expression for `mode` (vec3 in, vec3 out).
///
/// [`ToneMappingMode::None`] returns `color` unchanged.
#[must_use]
pub fn tone_mapping_node_expr(
    arena: &mut NodeArena,
    color: NodeId,
    exposure: NodeId,
    mode: ToneMappingMode,
) -> NodeId {
    match mode {
        ToneMappingMode::None => color,
        ToneMappingMode::Linear => n_clamp01!(arena, n_binary!(arena, Mul, color, exposure)),
        ToneMappingMode::Reinhard => {
            let c = n_binary!(arena, Mul, color, exposure);
            let denominator = n_add_scalar!(arena, c, 1.0);
            n_clamp01!(arena, n_binary!(arena, Div, c, denominator))
        }
        ToneMappingMode::Cineon => {
            let c = n_binary!(
                arena,
                Max,
                n_sub_scalar!(arena, n_binary!(arena, Mul, color, exposure), 0.004),
                n_float(arena, 0.0)
            );
            let a = n_binary!(
                arena,
                Mul,
                c,
                n_add_scalar!(arena, n_mul_scalar!(arena, c, 6.2), 0.5)
            );
            let b = n_add_scalar!(
                arena,
                n_binary!(
                    arena,
                    Mul,
                    c,
                    n_add_scalar!(arena, n_mul_scalar!(arena, c, 6.2), 1.7)
                ),
                0.06,
            );
            n_binary!(arena, Pow, n_binary!(arena, Div, a, b), n_float(arena, 2.2))
        }
        ToneMappingMode::AcesFilmic => {
            let scaled = n_div_scalar!(arena, n_binary!(arena, Mul, color, exposure), 0.6);
            let input = mat3_mul_vec3_node!(arena, ACES_INPUT_MATRIX, scaled);
            let fitted = rrt_and_odt_fit_node(arena, input);
            let output = mat3_mul_vec3_node!(arena, ACES_OUTPUT_MATRIX, fitted);
            n_clamp01!(arena, output)
        }
        ToneMappingMode::AgX => agx_tone_mapping_node(arena, color, exposure),
        ToneMappingMode::Neutral => neutral_tone_mapping_node(arena, color, exposure),
    }
}

// ============================================================================
// ToneMappingNode / ToneMappingBuilder
// ============================================================================

/// Error returned by [`ToneMappingBuilder::build`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ToneMappingError {
    /// The builder has no exposure node.
    #[error("ToneMappingBuilder requires an exposure node (call .exposure(...))")]
    MissingExposure,
}

/// A tone mapping node (upstream `ToneMappingNode`).
///
/// `build` returns a **vec4** node: the tone-mapped RGB with the input alpha
/// preserved. `color` defaults to the context colour when `None`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ToneMappingNode {
    /// Tone mapping operator.
    pub mode: ToneMappingMode,
    /// Exposure (float).
    pub exposure: NodeId,
    /// Optional explicit colour (vec4). `None` means "use the context colour".
    pub color: Option<NodeId>,
}

impl ToneMappingNode {
    /// Creates a tone mapping node that reads its colour from the context.
    #[must_use]
    pub const fn new(mode: ToneMappingMode, exposure: NodeId) -> Self {
        Self {
            mode,
            exposure,
            color: None,
        }
    }

    /// Creates a tone mapping node with an explicit colour.
    #[must_use]
    pub const fn with_color(mode: ToneMappingMode, exposure: NodeId, color: NodeId) -> Self {
        Self {
            mode,
            exposure,
            color: Some(color),
        }
    }

    /// Sets the tone mapping operator (upstream `setToneMapping`).
    pub fn set_tone_mapping(&mut self, mode: ToneMappingMode) -> &mut Self {
        self.mode = mode;
        self
    }

    /// Returns the tone mapping operator (upstream `getToneMapping`).
    #[must_use]
    pub const fn tone_mapping(&self) -> ToneMappingMode {
        self.mode
    }

    /// Emits `vec4(toneMapping(input.rgb, exposure), input.a)`.
    ///
    /// `context_color` is used when [`color`](Self::color) is `None`.
    #[must_use]
    pub fn build(&self, arena: &mut NodeArena, context_color: NodeId) -> NodeId {
        let color = self.color.unwrap_or(context_color);
        if self.mode.is_none() {
            return color;
        }
        let rgb = n_swizzle!(arena, color, SwizzleMask::RGB);
        let mapped = tone_mapping_node_expr(arena, rgb, self.exposure, self.mode);
        let alpha = n_swizzle!(arena, color, SwizzleMask::W);
        let x = n_swizzle!(arena, mapped, SwizzleMask::X);
        let y = n_swizzle!(arena, mapped, SwizzleMask::Y);
        let z = n_swizzle!(arena, mapped, SwizzleMask::Z);
        n_construct_vec4!(arena, x, y, z, alpha)
    }
}

/// Builder for [`ToneMappingNode`] (TSL `toneMapping()`).
///
/// # Example
///
/// ```ignore
/// let node = tone_mapping().mode(ToneMappingMode::AcesFilmic).exposure(e).build(&mut arena, input)?;
/// ```
#[derive(Clone, Debug, Default)]
pub struct ToneMappingBuilder {
    mode: Option<ToneMappingMode>,
    exposure: Option<NodeId>,
    color: Option<NodeId>,
}

impl ToneMappingBuilder {
    /// Creates an empty builder.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            mode: None,
            exposure: None,
            color: None,
        }
    }

    /// Sets the tone mapping operator (defaults to [`ToneMappingMode::None`]).
    #[must_use]
    pub const fn mode(mut self, mode: ToneMappingMode) -> Self {
        self.mode = Some(mode);
        self
    }

    /// Sets the exposure node (required).
    #[must_use]
    pub const fn exposure(mut self, exposure: NodeId) -> Self {
        self.exposure = Some(exposure);
        self
    }

    /// Sets an explicit colour node (optional).
    #[must_use]
    pub const fn color(mut self, color: NodeId) -> Self {
        self.color = Some(color);
        self
    }

    /// Builds the tone mapping node.
    ///
    /// # Errors
    ///
    /// * [`ToneMappingError::MissingExposure`] when `.exposure(...)` was never called.
    pub fn build(
        self,
        arena: &mut NodeArena,
        context_color: NodeId,
    ) -> Result<NodeId, ToneMappingError> {
        let mode = self.mode.unwrap_or_default();
        let exposure = self.exposure.ok_or(ToneMappingError::MissingExposure)?;
        let node = ToneMappingNode {
            mode,
            exposure,
            color: self.color,
        };
        Ok(node.build(arena, context_color))
    }
}

/// Creates a [`ToneMappingBuilder`] (TSL `toneMapping()`).
#[must_use]
pub fn tone_mapping() -> ToneMappingBuilder {
    ToneMappingBuilder::new()
}

/// Convenience wrapper for an explicit-colour tone mapping node.
#[must_use]
pub fn tone_mapping_node(
    arena: &mut NodeArena,
    mode: ToneMappingMode,
    exposure: NodeId,
    color: NodeId,
) -> NodeId {
    ToneMappingNode::with_color(mode, exposure, color).build(arena, color)
}

// ============================================================================
// Standalone WGSL emission (v0.2.0)
// ============================================================================
//
// The AST emitter (`crate::wgsl`) inlines every operator into a single
// expression. That is fine for the cheap operators, but AgX's shared
// sub-expression DAG expands exponentially without WGSL-level `let` hoisting
// (see `tests/parity.rs`). This section therefore emits a *standalone* WGSL
// module: one hand-written function per operator, a mode dispatcher, and a
// `@fragment` smoke-test entry point. The module is self-contained (no
// dependency on `node.rs` / `context.rs` / `wgsl.rs`) and is validated with
// naga in the unit tests below, mirroring the `skinning_nodes.rs` pattern.
//
// The exposure is read from a `@binding(0) @group(0)` uniform, matching the
// CONTRACTS.md §9.4 convention that every uniform lives in group 0.

/// Formats an `f32` as a WGSL float literal.
///
/// `Debug` formatting of finite `f32` values always produces a valid WGSL
/// literal (`1.0`, `0.1`, `1e-10`, `-0.0`). WGSL has no `inf`/`NaN` literals,
/// so those clamp to `±f32::MAX` / `0.0` to keep the emitted module valid.
#[inline]
fn wgsl_float(value: f32) -> String {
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

/// Formats a **row-major** 3×3 matrix as a WGSL `const mat3x3<f32>` declaration.
///
/// WGSL `mat3x3` constructors are column-major, so the row-major storage used
/// by the CPU reference is transposed into columns. This is what makes the
/// emitted shader numerically identical to the CPU reference.
#[inline]
fn wgsl_mat3_const(name: &str, matrix: &[f32; 9]) -> String {
    let column = |j: usize| {
        format!(
            "vec3<f32>( {}, {}, {} )",
            wgsl_float(matrix[j]),
            wgsl_float(matrix[3 + j]),
            wgsl_float(matrix[6 + j])
        )
    };
    format!(
        "const {name} : mat3x3<f32> = mat3x3<f32>( {}, {}, {} );\n",
        column(0),
        column(1),
        column(2)
    )
}

/// Linear tone mapping (upstream `linearToneMapping`).
const TSL_LINEAR_TONE_MAPPING_WGSL: &str = r"fn tsl_linear_tone_mapping( color : vec3<f32>, exposure : f32 ) -> vec3<f32> {
    return clamp( color * exposure, vec3<f32>( 0.0 ), vec3<f32>( 1.0 ) );
}
";

/// Reinhard tone mapping (upstream `reinhardToneMapping`).
const TSL_REINHARD_TONE_MAPPING_WGSL: &str = r"fn tsl_reinhard_tone_mapping( color : vec3<f32>, exposure : f32 ) -> vec3<f32> {
    let c = color * exposure;
    return clamp( c / ( c + vec3<f32>( 1.0 ) ), vec3<f32>( 0.0 ), vec3<f32>( 1.0 ) );
}
";

/// Cineon tone mapping (upstream `cineonToneMapping`, Hejl / Burgess-Dawson).
const TSL_CINEON_TONE_MAPPING_WGSL: &str = r"fn tsl_cineon_tone_mapping( color : vec3<f32>, exposure : f32 ) -> vec3<f32> {
    let c = max( color * exposure - vec3<f32>( 0.004 ), vec3<f32>( 0.0 ) );
    let a = c * ( c * 6.2 + vec3<f32>( 0.5 ) );
    let b = c * ( c * 6.2 + vec3<f32>( 1.7 ) ) + vec3<f32>( 0.06 );
    return pow( a / b, vec3<f32>( 2.2 ) );
}
";

/// ACES Filmic tone mapping (upstream `acesFilmicToneMapping`, RRT / ODT fit).
const TSL_ACES_FILMIC_TONE_MAPPING_WGSL: &str = r"fn tsl_aces_filmic_tone_mapping( color : vec3<f32>, exposure : f32 ) -> vec3<f32> {
    let c = color * exposure / 0.6;
    let input = ACES_INPUT_MAT * c;
    let a = input * ( input + vec3<f32>( 0.0245786 ) ) - vec3<f32>( 0.000090537 );
    let b = input * ( input * 0.983729 + vec3<f32>( 0.432951 ) ) + vec3<f32>( 0.238081 );
    let fitted = a / b;
    let output = ACES_OUTPUT_MAT * fitted;
    return clamp( output, vec3<f32>( 0.0 ), vec3<f32>( 1.0 ) );
}
";

/// AgX default contrast approximation (upstream `agxDefaultContrastApprox`).
const TSL_AGX_CONTRAST_APPROX_WGSL: &str = r"fn tsl_agx_contrast_approx( x : vec3<f32> ) -> vec3<f32> {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * ( x4 * x2 ) - 40.14 * ( x4 * x )
        + ( 31.96 * x4 - 6.868 * ( x2 * x )
        + ( 0.4298 * x2 + ( 0.1191 * x - vec3<f32>( 0.00232 ) ) ) );
}
";

/// AgX tone mapping (upstream `agxToneMapping`).
const TSL_AGX_TONE_MAPPING_WGSL: &str = r"fn tsl_agx_tone_mapping( color : vec3<f32>, exposure : f32 ) -> vec3<f32> {
    var c = color * exposure;
    c = LINEAR_SRGB_TO_LINEAR_REC2020_MAT * c;
    c = AGX_INSET_MAT * c;
    c = max( c, vec3<f32>( 1e-10 ) );
    c = log2( c );
    c = ( c - vec3<f32>( -12.47393 ) ) / ( 4.026069 - ( -12.47393 ) );
    c = clamp( c, vec3<f32>( 0.0 ), vec3<f32>( 1.0 ) );
    c = tsl_agx_contrast_approx( c );
    c = AGX_OUTSET_MAT * c;
    c = pow( max( vec3<f32>( 0.0 ), c ), vec3<f32>( 2.2 ) );
    c = LINEAR_REC2020_TO_LINEAR_SRGB_MAT * c;
    return clamp( c, vec3<f32>( 0.0 ), vec3<f32>( 1.0 ) );
}
";

/// Neutral tone mapping (upstream `neutralToneMapping`, Khronos PBR neutral).
const TSL_NEUTRAL_TONE_MAPPING_WGSL: &str = r"fn tsl_neutral_tone_mapping( color : vec3<f32>, exposure : f32 ) -> vec3<f32> {
    let c0 = color * exposure;
    let x = min( c0.r, min( c0.g, c0.b ) );
    let offset = select( x - 6.25 * x * x, 0.04, x >= 0.08 );
    var c = c0 - vec3<f32>( offset );
    let peak = max( c.r, max( c.g, c.b ) );
    if ( peak < TONE_MAPPING_START_COMPRESSION ) {
        return c;
    }
    let d = 1.0 - TONE_MAPPING_START_COMPRESSION;
    let new_peak = 1.0 - ( d * d ) / ( peak + d - TONE_MAPPING_START_COMPRESSION );
    c = c * ( new_peak / peak );
    let g = 1.0 - 1.0 / ( TONE_MAPPING_DESATURATION * ( peak - new_peak ) + 1.0 );
    return mix( c, vec3<f32>( new_peak ), g );
}
";

/// Mode dispatcher (upstream `ToneMappingNode.setup`).
///
/// The numeric `case` labels are the Three.js `ToneMapping` constants
/// (`NoToneMapping = 0`, `LinearToneMapping = 1`, `ReinhardToneMapping = 2`,
/// `CineonToneMapping = 3`, `ACESFilmicToneMapping = 4`, `AgXToneMapping = 6`,
/// `NeutralToneMapping = 7`). `CustomToneMapping = 5` and any unknown mode fall
/// through to the pass-through `default`.
const TSL_TONE_MAPPING_DISPATCH_WGSL: &str = r"fn tsl_tone_mapping_dispatch( mode : u32, color : vec3<f32>, exposure : f32 ) -> vec3<f32> {
    switch ( mode ) {
        case 0u: { return color; }
        case 1u: { return tsl_linear_tone_mapping( color, exposure ); }
        case 2u: { return tsl_reinhard_tone_mapping( color, exposure ); }
        case 3u: { return tsl_cineon_tone_mapping( color, exposure ); }
        case 4u: { return tsl_aces_filmic_tone_mapping( color, exposure ); }
        case 6u: { return tsl_agx_tone_mapping( color, exposure ); }
        case 7u: { return tsl_neutral_tone_mapping( color, exposure ); }
        default: { return color; }
    }
}
";

/// Emits the standalone WGSL operator library: one function per tone-mapping
/// operator plus the mode dispatcher.
///
/// The library is a self-contained WGSL snippet (no entry point) that can be
/// embedded in a larger module. Every function is a 1:1 transcription of the
/// corresponding upstream r188 TSL function:
///
/// | WGSL function                  | Upstream                     |
/// | ------------------------------ | ---------------------------- |
/// | `tsl_linear_tone_mapping`      | `linearToneMapping`          |
/// | `tsl_reinhard_tone_mapping`    | `reinhardToneMapping`        |
/// | `tsl_cineon_tone_mapping`      | `cineonToneMapping`          |
/// | `tsl_aces_filmic_tone_mapping` | `acesFilmicToneMapping`      |
/// | `tsl_agx_tone_mapping`         | `agxToneMapping`             |
/// | `tsl_neutral_tone_mapping`     | `neutralToneMapping`         |
/// | `tsl_tone_mapping_dispatch`    | `ToneMappingNode.setup`      |
///
/// The six matrices are emitted as `const mat3x3<f32>` declarations with the
/// row-major CPU storage transposed into WGSL column-major constructors, so
/// the shader is numerically identical to the CPU reference.
#[must_use]
pub fn tone_mapping_wgsl_library() -> String {
    let mut wgsl = String::new();
    wgsl.push_str("// three-tsl tone mapping operator library\n");
    wgsl.push_str("// 1:1 port of Three.js r188 src/nodes/display/ToneMappingFunctions.js\n\n");
    wgsl.push_str(&wgsl_mat3_const("ACES_INPUT_MAT", &ACES_INPUT_MATRIX));
    wgsl.push_str(&wgsl_mat3_const("ACES_OUTPUT_MAT", &ACES_OUTPUT_MATRIX));
    wgsl.push_str(&wgsl_mat3_const("AGX_INSET_MAT", &AGX_INSET_MATRIX));
    wgsl.push_str(&wgsl_mat3_const("AGX_OUTSET_MAT", &AGX_OUTSET_MATRIX));
    wgsl.push_str(&wgsl_mat3_const(
        "LINEAR_SRGB_TO_LINEAR_REC2020_MAT",
        &LINEAR_SRGB_TO_LINEAR_REC2020,
    ));
    wgsl.push_str(&wgsl_mat3_const(
        "LINEAR_REC2020_TO_LINEAR_SRGB_MAT",
        &LINEAR_REC2020_TO_LINEAR_SRGB,
    ));
    wgsl.push_str("const TONE_MAPPING_START_COMPRESSION : f32 = 0.8 - 0.04;\n");
    wgsl.push_str("const TONE_MAPPING_DESATURATION : f32 = 0.15;\n\n");
    wgsl.push_str(TSL_LINEAR_TONE_MAPPING_WGSL);
    wgsl.push('\n');
    wgsl.push_str(TSL_REINHARD_TONE_MAPPING_WGSL);
    wgsl.push('\n');
    wgsl.push_str(TSL_CINEON_TONE_MAPPING_WGSL);
    wgsl.push('\n');
    wgsl.push_str(TSL_ACES_FILMIC_TONE_MAPPING_WGSL);
    wgsl.push('\n');
    wgsl.push_str(TSL_AGX_CONTRAST_APPROX_WGSL);
    wgsl.push('\n');
    wgsl.push_str(TSL_AGX_TONE_MAPPING_WGSL);
    wgsl.push('\n');
    wgsl.push_str(TSL_NEUTRAL_TONE_MAPPING_WGSL);
    wgsl.push('\n');
    wgsl.push_str(TSL_TONE_MAPPING_DISPATCH_WGSL);
    wgsl
}

/// Emits a standalone, naga-validatable WGSL module for `mode`.
///
/// The module contains the full [`tone_mapping_wgsl_library`] plus a
/// `@fragment` entry point that reads the exposure from a
/// `@binding(0) @group(0)` uniform and applies `mode` to a `@location(0)`
/// vec4 colour, preserving alpha (upstream
/// `vec4(toneMappingFn(colorNode.rgb, exposureNode), colorNode.a)`).
///
/// # Example
///
/// ```ignore
/// let source = tone_mapping_wgsl(ToneMappingMode::AcesFilmic);
/// let shader = validate_wgsl(&source).expect("naga must accept the module");
/// ```
#[must_use]
pub fn tone_mapping_wgsl(mode: ToneMappingMode) -> String {
    let mut wgsl = tone_mapping_wgsl_library();
    wgsl.push_str("\n@binding(0) @group(0) var<uniform> tone_mapping_exposure : f32;\n\n");
    wgsl.push_str(
        "@fragment\nfn main( @location(0) color : vec4<f32> ) -> @location(0) vec4<f32> {\n",
    );
    write!(
        wgsl,
        "    let rgb = tsl_tone_mapping_dispatch( {}u, color.rgb, tone_mapping_exposure );\n",
        mode.to_three_js()
    )
    .expect("writing to a String is infallible");
    wgsl.push_str("    return vec4<f32>( rgb, color.a );\n}\n");
    wgsl
}

impl ToneMappingNode {
    /// Emits a standalone, naga-validatable WGSL module implementing this node.
    ///
    /// See [`tone_mapping_wgsl`]. The node's [`exposure`](Self::exposure)
    /// [`NodeId`] is not used (the standalone module reads the exposure from a
    /// uniform); only [`mode`](Self::mode) selects the operator.
    #[must_use]
    pub fn emit_wgsl(&self) -> String {
        tone_mapping_wgsl(self.mode)
    }

    /// Emits the WGSL and validates it with naga.
    ///
    /// # Errors
    ///
    /// Returns [`NagaError`] when the emitted module fails to parse or validate.
    pub fn validate(&self) -> Result<ValidatedShader, NagaError> {
        validate_wgsl(&self.emit_wgsl())
    }
}

/// Method-chaining surface for [`NodeId`], mirroring the upstream
/// `addMethodChaining('toneMapping', ...)` (r188 `ToneMappingNode.js`).
///
/// ```ignore
/// let mapped = color.tone_mapping(ToneMappingMode::AcesFilmic, exposure);
/// ```
pub trait NodeToneMapping {
    /// Tone maps `self` (a vec4 colour) with `mode` and `exposure`.
    ///
    /// Allocates into the thread-local global arena (see
    /// [`crate::math_nodes::with_global_arena`]), so `self` and `exposure`
    /// must be [`NodeId`]s of that same arena.
    #[must_use]
    fn tone_mapping(self, mode: ToneMappingMode, exposure: NodeId) -> NodeId;
}

impl NodeToneMapping for NodeId {
    #[inline]
    fn tone_mapping(self, mode: ToneMappingMode, exposure: NodeId) -> NodeId {
        crate::math_nodes::with_global_arena(|arena| {
            ToneMappingNode::with_color(mode, exposure, self).build(arena, self)
        })
    }
}

// ============================================================================
// sRGB transfer functions
// ============================================================================

/// sRGB â†’ linear sRGB (upstream `sRGBTransferEOTF`).
///
/// Uses `c <= 0.04045` (inclusive) exactly like the upstream
/// `color.lessThanEqual(0.04045)`.
#[must_use]
pub fn srgb_transfer_eotf(color: [f32; 3]) -> [f32; 3] {
    map3(color, |c| {
        let a = (c * 0.947_867_298_6 + 0.052_132_701_4).powf(2.4);
        let b = c * 0.077_399_380_8;
        if c <= 0.040_45 { b } else { a }
    })
}

/// Linear sRGB â†’ sRGB (upstream `sRGBTransferOETF`).
///
/// Uses `c <= 0.0031308` (inclusive) exactly like the upstream
/// `color.lessThanEqual(0.0031308)`.
#[must_use]
pub fn srgb_transfer_oetf(color: [f32; 3]) -> [f32; 3] {
    map3(color, |c| {
        let a = c.powf(0.416_66) * 1.055 - 0.055;
        let b = c * 12.92;
        if c <= 0.003_130_8 { b } else { a }
    })
}

/// Emits the sRGB â†’ linear sRGB transfer.
fn srgb_transfer_eotf_node(arena: &mut NodeArena, color: NodeId) -> NodeId {
    let a = n_binary!(
        arena,
        Pow,
        n_add_scalar!(
            arena,
            n_mul_scalar!(arena, color, 0.947_867_298_6),
            0.052_132_701_4
        ),
        n_float(arena, 2.4)
    );
    let b = n_mul_scalar!(arena, color, 0.077_399_380_8);
    // step(color, 0.04045) == 1 when color <= 0.04045.
    let factor = n_binary!(arena, Step, color, n_float(arena, 0.040_45));
    n_select_step!(arena, factor, b, a)
}

/// Emits the linear sRGB â†’ sRGB transfer.
fn srgb_transfer_oetf_node(arena: &mut NodeArena, color: NodeId) -> NodeId {
    let a = n_sub_scalar!(
        arena,
        n_mul_scalar!(
            arena,
            n_binary!(arena, Pow, color, n_float(arena, 0.416_66)),
            1.055
        ),
        0.055,
    );
    let b = n_mul_scalar!(arena, color, 12.92);
    // step(color, 0.0031308) == 1 when color <= 0.0031308.
    let factor = n_binary!(arena, Step, color, n_float(arena, 0.003_130_8));
    n_select_step!(arena, factor, b, a)
}

// ============================================================================
// Colour-space conversion
// ============================================================================

/// A colour-space reference that may be resolved at build time.
///
/// Mirrors the upstream sentinel strings `'WorkingColorSpace'` and
/// `'OutputColorSpace'`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ColorSpaceRef {
    /// The current working colour space (`ColorManagement.workingColorSpace`).
    #[default]
    Working,
    /// The renderer output colour space.
    Output,
    /// A concrete colour space.
    Space(ColorSpace),
}

impl From<ColorSpace> for ColorSpaceRef {
    fn from(space: ColorSpace) -> Self {
        Self::Space(space)
    }
}

impl ColorSpaceRef {
    /// Resolves the reference to a concrete [`ColorSpace`].
    #[must_use]
    pub fn resolve(self, output_color_space: ColorSpace) -> ColorSpace {
        match self {
            Self::Working => ColorManagement::working_color_space(),
            Self::Output => output_color_space,
            Self::Space(space) => space,
        }
    }

    /// Returns `true` for [`Working`](Self::Working).
    #[must_use]
    pub const fn is_working(self) -> bool {
        matches!(self, Self::Working)
    }

    /// Returns `true` for [`Output`](Self::Output).
    #[must_use]
    pub const fn is_output(self) -> bool {
        matches!(self, Self::Output)
    }
}

/// Converts an RGB triple from `source` to `target` using the global
/// [`ColorManagement`] state.
///
/// Mirrors the upstream `ColorSpaceNode::setup` sequence: source transfer
/// (sRGB â†’ linear), gamut matrix (when the gamuts differ), target transfer
/// (linear â†’ sRGB). Returns `color` unchanged when colour management is
/// disabled, the spaces are equal, or either space is
/// [`NoColorSpace`](ColorSpace::NoColorSpace).
#[must_use]
pub fn convert_color_space_rgb(
    color: [f32; 3],
    source: ColorSpace,
    target: ColorSpace,
) -> [f32; 3] {
    if !ColorManagement::enabled()
        || source == target
        || source.is_no_color_space()
        || target.is_no_color_space()
    {
        return color;
    }
    let mut out = color;
    if ColorManagement::get_transfer(source) == TransferFunction::Srgb {
        out = srgb_transfer_eotf(out);
    }
    if !ColorManagement::equals_gamut(source, target)
        && let Some(matrix) = ColorManagement::get_matrix(source, target)
    {
        out = mat3_mul_vec3(&matrix, out);
    }
    if ColorManagement::get_transfer(target) == TransferFunction::Srgb {
        out = srgb_transfer_oetf(out);
    }
    out
}

/// A colour-space conversion node (upstream `ColorSpaceNode`).
///
/// `build` returns a **vec4** node (RGB converted, alpha preserved).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ColorSpaceNode {
    /// Input colour (vec4).
    pub color_node: NodeId,
    /// Source colour space.
    pub source: ColorSpaceRef,
    /// Target colour space.
    pub target: ColorSpaceRef,
}

impl ColorSpaceNode {
    /// Creates a colour-space conversion node.
    #[must_use]
    pub const fn new(color_node: NodeId, source: ColorSpaceRef, target: ColorSpaceRef) -> Self {
        Self {
            color_node,
            source,
            target,
        }
    }

    /// Resolves a [`ColorSpaceRef`] against the renderer output colour space.
    #[must_use]
    pub fn resolve_color_space(
        &self,
        space: ColorSpaceRef,
        output_color_space: ColorSpace,
    ) -> ColorSpace {
        space.resolve(output_color_space)
    }

    /// Emits the conversion expression.
    ///
    /// Returns `self.color_node` unchanged when colour management is disabled,
    /// the resolved spaces are equal, or either is
    /// [`NoColorSpace`](ColorSpace::NoColorSpace).
    #[must_use]
    pub fn build(&self, arena: &mut NodeArena, output_color_space: ColorSpace) -> NodeId {
        let source = self.source.resolve(output_color_space);
        let target = self.target.resolve(output_color_space);
        if !ColorManagement::enabled()
            || source == target
            || source.is_no_color_space()
            || target.is_no_color_space()
        {
            return self.color_node;
        }
        let alpha = n_swizzle!(arena, self.color_node, SwizzleMask::W);
        let mut rgb = n_swizzle!(arena, self.color_node, SwizzleMask::RGB);
        if ColorManagement::get_transfer(source) == TransferFunction::Srgb {
            rgb = srgb_transfer_eotf_node(arena, rgb);
        }
        if !ColorManagement::equals_gamut(source, target)
            && let Some(matrix) = ColorManagement::get_matrix(source, target)
        {
            rgb = mat3_mul_vec3_node!(arena, matrix, rgb);
        }
        if ColorManagement::get_transfer(target) == TransferFunction::Srgb {
            rgb = srgb_transfer_oetf_node(arena, rgb);
        }
        let x = n_swizzle!(arena, rgb, SwizzleMask::X);
        let y = n_swizzle!(arena, rgb, SwizzleMask::Y);
        let z = n_swizzle!(arena, rgb, SwizzleMask::Z);
        n_construct_vec4!(arena, x, y, z, alpha)
    }
}

/// Converts `node` from the working colour space to `target`
/// (upstream `workingToColorSpace`).
#[must_use]
pub fn working_to_color_space(node: NodeId, target: ColorSpace) -> ColorSpaceNode {
    ColorSpaceNode::new(node, ColorSpaceRef::Working, ColorSpaceRef::Space(target))
}

/// Converts `node` from `source` to the working colour space
/// (upstream `colorSpaceToWorking`).
#[must_use]
pub fn color_space_to_working(node: NodeId, source: ColorSpace) -> ColorSpaceNode {
    ColorSpaceNode::new(node, ColorSpaceRef::Space(source), ColorSpaceRef::Working)
}

/// Converts `node` from `source` to `target` (upstream `convertColorSpace`).
#[must_use]
pub fn convert_color_space_node(
    node: NodeId,
    source: ColorSpace,
    target: ColorSpace,
) -> ColorSpaceNode {
    ColorSpaceNode::new(
        node,
        ColorSpaceRef::Space(source),
        ColorSpaceRef::Space(target),
    )
}

// ============================================================================
// Blend modes
// ============================================================================

/// "Color Burn" blend mode (upstream `blendBurn`).
#[must_use]
pub fn blend_burn(base: [f32; 3], blend: [f32; 3]) -> [f32; 3] {
    zip3(base, blend, |b, l| 1.0 - ((1.0 - b) / l).min(1.0))
}

/// "Color Dodge" blend mode (upstream `blendDodge`).
#[must_use]
pub fn blend_dodge(base: [f32; 3], blend: [f32; 3]) -> [f32; 3] {
    zip3(base, blend, |b, l| (b / (1.0 - l)).min(1.0))
}

/// "Screen" blend mode (upstream `blendScreen`).
#[must_use]
pub fn blend_screen(base: [f32; 3], blend: [f32; 3]) -> [f32; 3] {
    zip3(base, blend, |b, l| 1.0 - (1.0 - b) * (1.0 - l))
}

/// "Overlay" blend mode (upstream `blendOverlay`).
#[must_use]
pub fn blend_overlay(base: [f32; 3], blend: [f32; 3]) -> [f32; 3] {
    zip3(base, blend, |b, l| {
        let darken = b * 2.0 * l;
        let lighten = 1.0 - (1.0 - b) * 2.0 * (1.0 - l);
        if b >= 0.5 { lighten } else { darken }
    })
}

/// Alpha-composites `blend` over `base` (upstream `blendColor`).
///
/// Both inputs are non-premultiplied RGBA.
#[must_use]
pub fn blend_color(base: [f32; 4], blend: [f32; 4]) -> [f32; 4] {
    let out_alpha = blend[3] + base[3] * (1.0 - blend[3]);
    let r = (blend[0] * blend[3] + base[0] * base[3] * (1.0 - blend[3])) / out_alpha;
    let g = (blend[1] * blend[3] + base[1] * base[3] * (1.0 - blend[3])) / out_alpha;
    let b = (blend[2] * blend[3] + base[2] * base[3] * (1.0 - blend[3])) / out_alpha;
    [r, g, b, out_alpha]
}

/// Emits the "Color Burn" blend expression.
#[must_use]
pub fn blend_burn_node(arena: &mut NodeArena, base: NodeId, blend: NodeId) -> NodeId {
    let numerator = n_binary!(arena, Div, n_one_minus!(arena, base), blend);
    n_one_minus!(arena, n_binary!(arena, Min, n_float(arena, 1.0), numerator))
}

/// Emits the "Color Dodge" blend expression.
#[must_use]
pub fn blend_dodge_node(arena: &mut NodeArena, base: NodeId, blend: NodeId) -> NodeId {
    n_binary!(
        arena,
        Min,
        n_binary!(arena, Div, base, n_one_minus!(arena, blend)),
        n_float(arena, 1.0)
    )
}

/// Emits the "Screen" blend expression.
#[must_use]
pub fn blend_screen_node(arena: &mut NodeArena, base: NodeId, blend: NodeId) -> NodeId {
    let a = n_one_minus!(arena, base);
    let b = n_one_minus!(arena, blend);
    n_one_minus!(arena, n_binary!(arena, Mul, a, b))
}

/// Emits the "Overlay" blend expression.
#[must_use]
pub fn blend_overlay_node(arena: &mut NodeArena, base: NodeId, blend: NodeId) -> NodeId {
    let darken = n_binary!(arena, Mul, n_mul_scalar!(arena, base, 2.0), blend);
    let lighten = n_one_minus!(
        arena,
        n_binary!(
            arena,
            Mul,
            n_mul_scalar!(arena, n_one_minus!(arena, base), 2.0),
            n_one_minus!(arena, blend)
        )
    );
    // step(0.5, base) == 1 when base >= 0.5.
    let factor = n_binary!(arena, Step, n_float(arena, 0.5), base);
    n_select_step!(arena, factor, lighten, darken)
}

/// Emits the alpha-composite blend expression.
#[must_use]
pub fn blend_color_node(arena: &mut NodeArena, base: NodeId, blend: NodeId) -> NodeId {
    let base_a = n_swizzle!(arena, base, SwizzleMask::W);
    let blend_a = n_swizzle!(arena, blend, SwizzleMask::W);
    let out_alpha = n_binary!(
        arena,
        Add,
        blend_a,
        n_binary!(arena, Mul, base_a, n_one_minus!(arena, blend_a))
    );
    let base_rgb = n_swizzle!(arena, base, SwizzleMask::RGB);
    let blend_rgb = n_swizzle!(arena, blend, SwizzleMask::RGB);
    let numerator = n_binary!(
        arena,
        Add,
        n_binary!(arena, Mul, blend_rgb, blend_a),
        n_binary!(
            arena,
            Mul,
            n_binary!(arena, Mul, base_rgb, base_a),
            n_one_minus!(arena, blend_a)
        )
    );
    let rgb = n_binary!(arena, Div, numerator, out_alpha);
    let x = n_swizzle!(arena, rgb, SwizzleMask::X);
    let y = n_swizzle!(arena, rgb, SwizzleMask::Y);
    let z = n_swizzle!(arena, rgb, SwizzleMask::Z);
    n_construct_vec4!(arena, x, y, z, out_alpha)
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
        (a - b).abs() < 1e-5
    }

    fn close3(a: [f32; 3], b: [f32; 3]) -> bool {
        close(a[0], b[0]) && close(a[1], b[1]) && close(a[2], b[2])
    }

    fn close3_tol(a: [f32; 3], b: [f32; 3], tol: f32) -> bool {
        (a[0] - b[0]).abs() < tol && (a[1] - b[1]).abs() < tol && (a[2] - b[2]).abs() < tol
    }

    // ---- ToneMappingMode --------------------------------------------------

    #[test]
    fn tone_mapping_mode_round_trip() {
        for mode in [
            ToneMappingMode::None,
            ToneMappingMode::Linear,
            ToneMappingMode::Reinhard,
            ToneMappingMode::Cineon,
            ToneMappingMode::AcesFilmic,
            ToneMappingMode::AgX,
            ToneMappingMode::Neutral,
        ] {
            assert_eq!(
                ToneMappingMode::from_three_js(mode.to_three_js()),
                Some(mode)
            );
        }
    }

    #[test]
    fn tone_mapping_mode_three_js_values() {
        assert_eq!(ToneMappingMode::None.to_three_js(), 0);
        assert_eq!(ToneMappingMode::Linear.to_three_js(), 1);
        assert_eq!(ToneMappingMode::Reinhard.to_three_js(), 2);
        assert_eq!(ToneMappingMode::Cineon.to_three_js(), 3);
        assert_eq!(ToneMappingMode::AcesFilmic.to_three_js(), 4);
        assert_eq!(ToneMappingMode::AgX.to_three_js(), 6);
        assert_eq!(ToneMappingMode::Neutral.to_three_js(), 7);
        assert_eq!(ToneMappingMode::from_three_js(5), None);
        assert_eq!(ToneMappingMode::from_three_js(99), None);
    }

    #[test]
    fn tone_mapping_mode_names() {
        assert_eq!(ToneMappingMode::AcesFilmic.name(), "ACESFilmicToneMapping");
        assert_eq!(ToneMappingMode::AgX.name(), "AgXToneMapping");
        assert!(ToneMappingMode::None.is_none());
        assert!(!ToneMappingMode::Linear.is_none());
    }

    // ---- linear -----------------------------------------------------------

    #[test]
    fn linear_tone_mapping_clamps() {
        assert_eq!(linear_tone_mapping([0.5, 1.0, 2.0], 1.0), [0.5, 1.0, 1.0]);
        assert_eq!(linear_tone_mapping([0.5, 1.0, 2.0], 2.0), [1.0, 1.0, 1.0]);
        assert_eq!(linear_tone_mapping([0.0, 0.0, 0.0], 1.0), [0.0, 0.0, 0.0]);
    }

    #[test]
    fn linear_tone_mapping_exposure() {
        assert!(close3(
            linear_tone_mapping([0.25, 0.5, 0.75], 2.0),
            [0.5, 1.0, 1.0]
        ));
    }

    // ---- reinhard ---------------------------------------------------------

    #[test]
    fn reinhard_tone_mapping_known_values() {
        let out = reinhard_tone_mapping([0.5, 1.0, 2.0], 1.0);
        assert!(close3(out, [1.0 / 3.0, 0.5, 2.0 / 3.0]));
        let out = reinhard_tone_mapping([0.5, 1.0, 2.0], 2.0);
        assert!(close3(out, [0.5, 2.0 / 3.0, 0.8]));
    }

    #[test]
    fn reinhard_tone_mapping_saturates() {
        let out = reinhard_tone_mapping([100.0, 100.0, 100.0], 1.0);
        assert!(out[0] > 0.99 && out[0] <= 1.0);
    }

    // ---- cineon -----------------------------------------------------------

    #[test]
    fn cineon_tone_mapping_known_values() {
        let out = cineon_tone_mapping([0.5, 1.0, 2.0], 1.0);
        assert!(close3(out, [0.500_699_2, 0.683_541_8, 0.818_126_3]));
        let out = cineon_tone_mapping([1.0, 1.0, 1.0], 1.0);
        assert!(close3(out, [0.683_541_8; 3]));
    }

    #[test]
    fn cineon_tone_mapping_black() {
        assert_eq!(cineon_tone_mapping([0.0, 0.0, 0.0], 1.0), [0.0, 0.0, 0.0]);
    }

    #[test]
    fn cineon_tone_mapping_negative_clamps() {
        // (x * exposure - 0.004).max(0) -> 0 for negative input.
        assert_eq!(
            cineon_tone_mapping([-1.0, -1.0, -1.0], 1.0),
            [0.0, 0.0, 0.0]
        );
    }

    // ---- ACES -------------------------------------------------------------

    #[test]
    fn aces_filmic_known_values() {
        let out = aces_filmic_tone_mapping([1.0, 1.0, 1.0], 1.0);
        assert!(close3(out, [0.763_397_4, 0.763_397_4, 0.763_389_8]));
        let out = aces_filmic_tone_mapping([0.18, 0.18, 0.18], 1.0);
        assert!(close3(out, [0.213_105_4, 0.213_105_4, 0.213_103_3]));
        let out = aces_filmic_tone_mapping([1.0, 0.0, 0.0], 1.0);
        assert!(close3(out, [0.957_333_4, 0.005_323_7, 0.007_157_7]));
    }

    #[test]
    fn aces_filmic_black_and_clamp() {
        assert_eq!(
            aces_filmic_tone_mapping([0.0, 0.0, 0.0], 1.0),
            [0.0, 0.0, 0.0]
        );
        let out = aces_filmic_tone_mapping([2.0, 2.0, 2.0], 1.0);
        assert!(out[0] <= 1.0 && out[1] <= 1.0 && out[2] <= 1.0);
    }

    #[test]
    fn rrt_and_odt_fit_mid_gray() {
        // The rational fit has a small negative offset at 0 (~-3.8e-4); the
        // final ACES clamp is what maps it to exactly 0.
        let out = rrt_and_odt_fit([0.0, 0.0, 0.0]);
        assert!(close3_tol(out, [0.0, 0.0, 0.0], 1e-3));
    }

    #[test]
    fn aces_input_matrix_preserves_white() {
        // The upstream constants are rounded to 5 decimals, so the row sums
        // are only approximately 1.0 (the output matrix is off by ~1e-5).
        let white = mat3_mul_vec3(&ACES_INPUT_MATRIX, [1.0, 1.0, 1.0]);
        assert!(close3_tol(white, [1.0, 1.0, 1.0], 2e-5));
        let white = mat3_mul_vec3(&ACES_OUTPUT_MATRIX, [1.0, 1.0, 1.0]);
        assert!(close3_tol(white, [1.0, 1.0, 1.0], 2e-5));
    }

    // ---- AgX --------------------------------------------------------------

    #[test]
    fn agx_known_values() {
        let out = agx_tone_mapping([1.0, 1.0, 1.0], 1.0);
        assert!(close3(out, [0.590_229_4, 0.590_136_1, 0.590_102_3]));
        let out = agx_tone_mapping([0.18, 0.18, 0.18], 1.0);
        assert!(close3(out, [0.214_548_6, 0.214_502_4, 0.214_499_2]));
        let out = agx_tone_mapping([1.0, 0.0, 0.0], 1.0);
        assert!(close3(out, [0.723_275_7, 0.105_847_2, 0.066_735_6]));
    }

    #[test]
    fn agx_black_and_range() {
        assert_eq!(agx_tone_mapping([0.0, 0.0, 0.0], 1.0), [0.0, 0.0, 0.0]);
        let out = agx_tone_mapping([2.0, 2.0, 2.0], 1.0);
        assert!(out[0] <= 1.0 && out[1] <= 1.0 && out[2] <= 1.0);
    }

    #[test]
    fn agx_contrast_approx_endpoints() {
        // The polynomial is the default AgX contrast curve; it must be
        // finite and monotonic over [0, 1].
        let mut previous = f32::NEG_INFINITY;
        for i in 0..=100 {
            let x = i as f32 / 100.0;
            let out = agx_default_contrast_approx([x, x, x]);
            assert!(out[0].is_finite());
            assert!(out[0] >= previous, "contrast curve not monotonic at {x}");
            previous = out[0];
        }
    }

    #[test]
    fn agx_matrices_preserve_white() {
        // The REC2020 matrices are rounded to 4 decimals upstream, so they
        // only approximately preserve white (row sums differ by ~1e-4).
        for matrix in [
            &AGX_INSET_MATRIX,
            &AGX_OUTSET_MATRIX,
            &LINEAR_REC2020_TO_LINEAR_SRGB,
            &LINEAR_SRGB_TO_LINEAR_REC2020,
        ] {
            let white = mat3_mul_vec3(matrix, [1.0, 1.0, 1.0]);
            assert!(
                close3_tol(white, [1.0, 1.0, 1.0], 5e-4),
                "matrix {matrix:?}"
            );
        }
    }

    // ---- Neutral ----------------------------------------------------------

    #[test]
    fn neutral_known_values() {
        assert!(close3(
            neutral_tone_mapping([0.18, 0.18, 0.18], 1.0),
            [0.14, 0.14, 0.14]
        ));
        assert!(close3(
            neutral_tone_mapping([1.0, 1.0, 1.0], 1.0),
            [0.869_090_9; 3]
        ));
        assert!(close3(
            neutral_tone_mapping([0.5, 0.5, 0.5], 1.0),
            [0.46, 0.46, 0.46]
        ));
        assert!(close3(
            neutral_tone_mapping([0.1, 0.1, 0.1], 1.0),
            [0.06, 0.06, 0.06]
        ));
        assert!(close3(
            neutral_tone_mapping([0.04, 0.04, 0.04], 1.0),
            [0.01, 0.01, 0.01]
        ));
        assert!(close3(
            neutral_tone_mapping([0.08, 0.08, 0.08], 1.0),
            [0.04, 0.04, 0.04]
        ));
        assert!(close3(
            neutral_tone_mapping([0.76, 0.76, 0.76], 1.0),
            [0.72, 0.72, 0.72]
        ));
        assert!(close3(
            neutral_tone_mapping([0.9, 0.9, 0.9], 1.0),
            [0.830_588_2; 3]
        ));
        assert!(close3(
            neutral_tone_mapping([2.0, 2.0, 2.0], 1.0),
            [0.96, 0.96, 0.96]
        ));
    }

    #[test]
    fn neutral_below_start_compression_is_linear() {
        // peak < 0.76 -> colour - offset only.
        let out = neutral_tone_mapping([0.2, 0.2, 0.2], 1.0);
        assert!(close3(out, [0.16, 0.16, 0.16]));
    }

    #[test]
    fn neutral_desaturates_highlights() {
        // A saturated red at high intensity must move toward the new peak.
        let out = neutral_tone_mapping([10.0, 0.0, 0.0], 1.0);
        assert!(out[0] > out[1]);
        assert!(out[1] > 0.0, "desaturation must lift the other channels");
    }

    // ---- dispatch ---------------------------------------------------------

    #[test]
    fn apply_tone_mapping_dispatch_none_is_identity() {
        let color = [0.3, 0.6, 0.9];
        assert_eq!(apply_tone_mapping(color, 2.0, ToneMappingMode::None), color);
    }

    #[test]
    fn apply_tone_mapping_dispatch_matches_operators() {
        let color = [0.4, 0.8, 1.6];
        assert!(close3(
            apply_tone_mapping(color, 1.0, ToneMappingMode::Linear),
            linear_tone_mapping(color, 1.0)
        ));
        assert!(close3(
            apply_tone_mapping(color, 1.0, ToneMappingMode::Reinhard),
            reinhard_tone_mapping(color, 1.0)
        ));
        assert!(close3(
            apply_tone_mapping(color, 1.0, ToneMappingMode::Cineon),
            cineon_tone_mapping(color, 1.0)
        ));
        assert!(close3(
            apply_tone_mapping(color, 1.0, ToneMappingMode::AcesFilmic),
            aces_filmic_tone_mapping(color, 1.0)
        ));
        assert!(close3(
            apply_tone_mapping(color, 1.0, ToneMappingMode::AgX),
            agx_tone_mapping(color, 1.0)
        ));
        assert!(close3(
            apply_tone_mapping(color, 1.0, ToneMappingMode::Neutral),
            neutral_tone_mapping(color, 1.0)
        ));
    }

    // ---- sRGB transfer ----------------------------------------------------

    #[test]
    fn srgb_transfer_eotf_known_values() {
        let out = srgb_transfer_eotf([0.5, 0.040_45, 0.04]);
        assert!(close3(out, [0.214_041_1, 0.003_130_8, 0.003_096_0]));
        assert_eq!(srgb_transfer_eotf([0.0, 0.0, 0.0]), [0.0, 0.0, 0.0]);
        assert_eq!(srgb_transfer_eotf([1.0, 1.0, 1.0]), [1.0, 1.0, 1.0]);
    }

    #[test]
    fn srgb_transfer_oetf_known_values() {
        let out = srgb_transfer_oetf([0.5, 0.003_130_8, 0.003]);
        assert!(close3(out, [0.735_360_6, 0.040_449_9, 0.038_76]));
        assert_eq!(srgb_transfer_oetf([0.0, 0.0, 0.0]), [0.0, 0.0, 0.0]);
        // 1.055 - 0.055 is 0.99999994 in f32, not exactly 1.0.
        assert!(close3(srgb_transfer_oetf([1.0, 1.0, 1.0]), [1.0, 1.0, 1.0]));
    }

    #[test]
    fn srgb_transfer_round_trip() {
        for value in [0.0, 0.003, 0.040_45, 0.18, 0.5, 0.9, 1.0] {
            let out = srgb_transfer_oetf(srgb_transfer_eotf([value; 3]));
            assert!(close3(out, [value; 3]), "round trip failed for {value}");
        }
    }

    #[test]
    fn srgb_transfer_eotf_is_monotonic() {
        let mut previous = f32::NEG_INFINITY;
        for i in 0..=100 {
            let x = i as f32 / 100.0;
            let out = srgb_transfer_eotf([x; 3])[0];
            assert!(out >= previous);
            previous = out;
        }
    }

    // ---- colour space -----------------------------------------------------

    #[test]
    fn color_space_ref_resolve() {
        assert_eq!(
            ColorSpaceRef::Working.resolve(ColorSpace::Srgb),
            ColorManagement::working_color_space()
        );
        assert_eq!(
            ColorSpaceRef::Output.resolve(ColorSpace::Srgb),
            ColorSpace::Srgb
        );
        assert_eq!(
            ColorSpaceRef::Space(ColorSpace::LinearSrgb).resolve(ColorSpace::Srgb),
            ColorSpace::LinearSrgb
        );
        assert!(ColorSpaceRef::Working.is_working());
        assert!(ColorSpaceRef::Output.is_output());
        assert!(!ColorSpaceRef::Space(ColorSpace::Srgb).is_working());
    }

    #[test]
    fn color_space_from_impl() {
        let reference: ColorSpaceRef = ColorSpace::Srgb.into();
        assert_eq!(reference, ColorSpaceRef::Space(ColorSpace::Srgb));
    }

    #[test]
    fn convert_color_space_identity() {
        let color = [0.2, 0.4, 0.6];
        assert_eq!(
            convert_color_space_rgb(color, ColorSpace::LinearSrgb, ColorSpace::LinearSrgb),
            color
        );
        assert_eq!(
            convert_color_space_rgb(color, ColorSpace::Srgb, ColorSpace::Srgb),
            color
        );
    }

    #[test]
    fn convert_color_space_no_color_space_is_identity() {
        let color = [0.2, 0.4, 0.6];
        assert_eq!(
            convert_color_space_rgb(color, ColorSpace::NoColorSpace, ColorSpace::Srgb),
            color
        );
        assert_eq!(
            convert_color_space_rgb(color, ColorSpace::Srgb, ColorSpace::NoColorSpace),
            color
        );
    }

    #[test]
    fn convert_color_space_srgb_to_linear() {
        let out =
            convert_color_space_rgb([0.5, 0.5, 0.5], ColorSpace::Srgb, ColorSpace::LinearSrgb);
        assert!(close3(out, [0.214_041_1; 3]));
    }

    #[test]
    fn convert_color_space_linear_to_srgb() {
        let out =
            convert_color_space_rgb([0.5, 0.5, 0.5], ColorSpace::LinearSrgb, ColorSpace::Srgb);
        assert!(close3(out, [0.735_360_6; 3]));
    }

    #[test]
    fn convert_color_space_round_trip() {
        for value in [0.0, 0.003, 0.040_45, 0.18, 0.5, 0.9, 1.0] {
            let out = convert_color_space_rgb(
                convert_color_space_rgb([value; 3], ColorSpace::Srgb, ColorSpace::LinearSrgb),
                ColorSpace::LinearSrgb,
                ColorSpace::Srgb,
            );
            assert!(close3(out, [value; 3]), "round trip failed for {value}");
        }
    }

    #[test]
    fn color_space_node_build_identity() {
        let mut a = arena();
        let input = v4(&mut a, [0.5, 0.5, 0.5, 1.0]);
        let node = ColorSpaceNode::new(
            input,
            ColorSpaceRef::Space(ColorSpace::LinearSrgb),
            ColorSpaceRef::Space(ColorSpace::LinearSrgb),
        );
        let out = node.build(&mut a, ColorSpace::Srgb);
        assert_eq!(out, input, "identity conversion must return the input node");
    }

    #[test]
    fn color_space_node_build_srgb_to_linear() {
        let mut a = arena();
        let input = v4(&mut a, [0.5, 0.5, 0.5, 1.0]);
        let node = ColorSpaceNode::new(
            input,
            ColorSpaceRef::Space(ColorSpace::Srgb),
            ColorSpaceRef::Space(ColorSpace::LinearSrgb),
        );
        let out = node.build(&mut a, ColorSpace::Srgb);
        assert!(matches!(
            *a.get(out).expect("root"),
            Node::ConstructVec4 { .. }
        ));
    }

    #[test]
    fn color_space_node_build_output_ref() {
        let mut a = arena();
        let input = v4(&mut a, [0.5, 0.5, 0.5, 1.0]);
        let node = ColorSpaceNode::new(input, ColorSpaceRef::Working, ColorSpaceRef::Output);
        let out = node.build(&mut a, ColorSpace::Srgb);
        // working = linear sRGB, output = sRGB -> conversion happens.
        assert!(matches!(
            *a.get(out).expect("root"),
            Node::ConstructVec4 { .. }
        ));
    }

    #[test]
    fn color_space_helpers() {
        let mut a = arena();
        let input = v4(&mut a, [0.5, 0.5, 0.5, 1.0]);
        let to = working_to_color_space(input, ColorSpace::Srgb);
        assert_eq!(to.source, ColorSpaceRef::Working);
        assert_eq!(to.target, ColorSpaceRef::Space(ColorSpace::Srgb));
        let from = color_space_to_working(input, ColorSpace::Srgb);
        assert_eq!(from.source, ColorSpaceRef::Space(ColorSpace::Srgb));
        assert_eq!(from.target, ColorSpaceRef::Working);
        let both = convert_color_space_node(input, ColorSpace::Srgb, ColorSpace::LinearSrgb);
        assert_eq!(both.source, ColorSpaceRef::Space(ColorSpace::Srgb));
        assert_eq!(both.target, ColorSpaceRef::Space(ColorSpace::LinearSrgb));
    }

    // ---- ToneMappingNode --------------------------------------------------

    #[test]
    fn tone_mapping_node_none_is_identity() {
        let mut a = arena();
        let input = v4(&mut a, [0.5, 0.5, 0.5, 1.0]);
        let exposure = f(&mut a, 1.0);
        let node = ToneMappingNode::new(ToneMappingMode::None, exposure);
        assert_eq!(node.build(&mut a, input), input);
    }

    #[test]
    fn tone_mapping_node_none_with_explicit_color() {
        let mut a = arena();
        let context = v4(&mut a, [0.5, 0.5, 0.5, 1.0]);
        let explicit = v4(&mut a, [0.1, 0.2, 0.3, 1.0]);
        let exposure = f(&mut a, 1.0);
        let node = ToneMappingNode::with_color(ToneMappingMode::None, exposure, explicit);
        assert_eq!(node.build(&mut a, context), explicit);
    }

    #[test]
    fn tone_mapping_node_aces_returns_vec4() {
        let mut a = arena();
        let input = v4(&mut a, [0.5, 0.5, 0.5, 1.0]);
        let exposure = f(&mut a, 1.0);
        let node = ToneMappingNode::new(ToneMappingMode::AcesFilmic, exposure);
        let out = node.build(&mut a, input);
        assert!(matches!(
            *a.get(out).expect("root"),
            Node::ConstructVec4 { .. }
        ));
    }

    #[test]
    fn tone_mapping_node_setters() {
        let mut a = arena();
        let exposure = f(&mut a, 1.0);
        let mut node = ToneMappingNode::new(ToneMappingMode::Linear, exposure);
        assert_eq!(node.tone_mapping(), ToneMappingMode::Linear);
        let returned = node.set_tone_mapping(ToneMappingMode::AgX);
        assert_eq!(returned.tone_mapping(), ToneMappingMode::AgX);
        assert_eq!(node.mode, ToneMappingMode::AgX);
    }

    #[test]
    fn tone_mapping_node_equality() {
        let mut a = arena();
        let exposure = f(&mut a, 1.0);
        let color = v4(&mut a, [0.5, 0.5, 0.5, 1.0]);
        assert_eq!(
            ToneMappingNode::with_color(ToneMappingMode::AgX, exposure, color),
            ToneMappingNode::with_color(ToneMappingMode::AgX, exposure, color)
        );
        assert_ne!(
            ToneMappingNode::with_color(ToneMappingMode::AgX, exposure, color),
            ToneMappingNode::with_color(ToneMappingMode::Neutral, exposure, color)
        );
    }

    #[test]
    fn tone_mapping_builder_missing_exposure() {
        let mut a = arena();
        let context = v4(&mut a, [0.5, 0.5, 0.5, 1.0]);
        assert_eq!(
            tone_mapping()
                .mode(ToneMappingMode::AgX)
                .build(&mut a, context),
            Err(ToneMappingError::MissingExposure)
        );
    }

    #[test]
    fn tone_mapping_builder_defaults_to_none() {
        let mut a = arena();
        let context = v4(&mut a, [0.5, 0.5, 0.5, 1.0]);
        let exposure = f(&mut a, 1.0);
        let out = tone_mapping()
            .exposure(exposure)
            .build(&mut a, context)
            .expect("build");
        assert_eq!(out, context);
    }

    #[test]
    fn tone_mapping_builder_aces() {
        let mut a = arena();
        let context = v4(&mut a, [0.5, 0.5, 0.5, 1.0]);
        let exposure = f(&mut a, 1.0);
        let out = tone_mapping()
            .mode(ToneMappingMode::AcesFilmic)
            .exposure(exposure)
            .build(&mut a, context)
            .expect("build");
        assert!(matches!(
            *a.get(out).expect("root"),
            Node::ConstructVec4 { .. }
        ));
    }

    #[test]
    fn tone_mapping_builder_explicit_color() {
        let mut a = arena();
        let context = v4(&mut a, [0.5, 0.5, 0.5, 1.0]);
        let explicit = v4(&mut a, [0.1, 0.2, 0.3, 1.0]);
        let exposure = f(&mut a, 1.0);
        let out = tone_mapping()
            .mode(ToneMappingMode::None)
            .exposure(exposure)
            .color(explicit)
            .build(&mut a, context)
            .expect("build");
        assert_eq!(out, explicit);
    }

    #[test]
    fn tone_mapping_node_convenience() {
        let mut a = arena();
        let color = v4(&mut a, [0.5, 0.5, 0.5, 1.0]);
        let exposure = f(&mut a, 1.0);
        let out = tone_mapping_node(&mut a, ToneMappingMode::Neutral, exposure, color);
        assert!(matches!(
            *a.get(out).expect("root"),
            Node::ConstructVec4 { .. }
        ));
    }

    // ---- node expression structure ---------------------------------------

    #[test]
    fn tone_mapping_node_expr_none_returns_input() {
        let mut a = arena();
        let color = v3(&mut a, [0.5, 0.5, 0.5]);
        let exposure = f(&mut a, 1.0);
        let out = tone_mapping_node_expr(&mut a, color, exposure, ToneMappingMode::None);
        assert_eq!(out, color);
    }

    #[test]
    fn tone_mapping_node_expr_linear_is_clamp() {
        let mut a = arena();
        let color = v3(&mut a, [0.5, 0.5, 0.5]);
        let exposure = f(&mut a, 1.0);
        let out = tone_mapping_node_expr(&mut a, color, exposure, ToneMappingMode::Linear);
        // clamp(x) = min(max(x, 0), 1)
        let Node::Min(_, _) = *a.get(out).expect("root") else {
            panic!("linear root must be Min");
        };
    }

    #[test]
    fn tone_mapping_node_expr_aces_is_clamp() {
        let mut a = arena();
        let color = v3(&mut a, [0.5, 0.5, 0.5]);
        let exposure = f(&mut a, 1.0);
        let out = tone_mapping_node_expr(&mut a, color, exposure, ToneMappingMode::AcesFilmic);
        let Node::Min(_, _) = *a.get(out).expect("root") else {
            panic!("aces root must be Min");
        };
    }

    #[test]
    fn tone_mapping_node_expr_agx_is_clamp() {
        let mut a = arena();
        let color = v3(&mut a, [0.5, 0.5, 0.5]);
        let exposure = f(&mut a, 1.0);
        let out = tone_mapping_node_expr(&mut a, color, exposure, ToneMappingMode::AgX);
        let Node::Min(_, _) = *a.get(out).expect("root") else {
            panic!("agx root must be Min");
        };
    }

    #[test]
    fn tone_mapping_node_expr_neutral_is_select() {
        let mut a = arena();
        let color = v3(&mut a, [0.5, 0.5, 0.5]);
        let exposure = f(&mut a, 1.0);
        let out = tone_mapping_node_expr(&mut a, color, exposure, ToneMappingMode::Neutral);
        let Node::Select { .. } = *a.get(out).expect("root") else {
            panic!("neutral root must be Select");
        };
    }

    #[test]
    fn srgb_transfer_eotf_node_is_select() {
        let mut a = arena();
        let color = v3(&mut a, [0.5, 0.5, 0.5]);
        let out = srgb_transfer_eotf_node(&mut a, color);
        let Node::Select { .. } = *a.get(out).expect("root") else {
            panic!("eotf root must be Select");
        };
    }

    #[test]
    fn srgb_transfer_oetf_node_is_select() {
        let mut a = arena();
        let color = v3(&mut a, [0.5, 0.5, 0.5]);
        let out = srgb_transfer_oetf_node(&mut a, color);
        let Node::Select { .. } = *a.get(out).expect("root") else {
            panic!("oetf root must be Select");
        };
    }

    #[test]
    fn mat3_mul_vec3_node_is_construct_vec3() {
        let mut a = arena();
        let vector = v3(&mut a, [1.0, 2.0, 3.0]);
        let out = {
            let arena = &mut a;
            mat3_mul_vec3_node!(arena, [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], vector)
        };
        let Node::ConstructVec3 { .. } = *a.get(out).expect("root") else {
            panic!("mat3_mul_vec3_node root must be ConstructVec3");
        };
    }

    // ---- blend modes ------------------------------------------------------

    #[test]
    fn blend_burn_known_values() {
        // 1 - min(1, (1 - base) / blend)
        assert!(close(blend_burn([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])[0], 0.0));
        assert!(close(blend_burn([0.0, 0.0, 0.0], [0.5, 0.5, 0.5])[0], 0.0));
        assert!(close(blend_burn([1.0, 1.0, 1.0], [0.5, 0.5, 0.5])[0], 1.0));
    }

    #[test]
    fn blend_dodge_known_values() {
        assert!(close(blend_dodge([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])[0], 1.0));
        assert!(close(blend_dodge([0.0, 0.0, 0.0], [0.5, 0.5, 0.5])[0], 0.0));
        assert!(close(blend_dodge([1.0, 1.0, 1.0], [0.5, 0.5, 0.5])[0], 1.0));
    }

    #[test]
    fn blend_screen_known_values() {
        assert!(close(
            blend_screen([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])[0],
            0.75
        ));
        assert!(close(
            blend_screen([0.0, 0.0, 0.0], [0.5, 0.5, 0.5])[0],
            0.5
        ));
        assert!(close(
            blend_screen([1.0, 1.0, 1.0], [0.5, 0.5, 0.5])[0],
            1.0
        ));
    }

    #[test]
    fn blend_overlay_known_values() {
        assert!(close(
            blend_overlay([0.25, 0.25, 0.25], [0.5, 0.5, 0.5])[0],
            0.25
        ));
        assert!(close(
            blend_overlay([0.75, 0.75, 0.75], [0.5, 0.5, 0.5])[0],
            0.75
        ));
        assert!(close(
            blend_overlay([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])[0],
            0.5
        ));
    }

    #[test]
    fn blend_color_known_values() {
        let out = blend_color([0.5, 0.5, 0.5, 0.5], [1.0, 1.0, 1.0, 0.5]);
        assert!(close3([out[0], out[1], out[2]], [0.833_333_3; 3]));
        assert!(close(out[3], 0.75));
    }

    #[test]
    fn blend_nodes_are_expressions() {
        let mut a = arena();
        let base = v3(&mut a, [0.5, 0.5, 0.5]);
        let blend = v3(&mut a, [0.5, 0.5, 0.5]);
        let burn = blend_burn_node(&mut a, base, blend);
        let dodge = blend_dodge_node(&mut a, base, blend);
        let screen = blend_screen_node(&mut a, base, blend);
        let overlay = blend_overlay_node(&mut a, base, blend);
        assert!(a.get(burn).is_some());
        assert!(a.get(dodge).is_some());
        assert!(a.get(screen).is_some());
        let Node::Select { .. } = *a.get(overlay).expect("overlay root") else {
            panic!("overlay root must be Select");
        };
    }

    #[test]
    fn blend_color_node_is_construct_vec4() {
        let mut a = arena();
        let base = v4(&mut a, [0.5, 0.5, 0.5, 0.5]);
        let blend = v4(&mut a, [1.0, 1.0, 1.0, 0.5]);
        let out = blend_color_node(&mut a, base, blend);
        assert!(matches!(
            *a.get(out).expect("root"),
            Node::ConstructVec4 { .. }
        ));
    }

    // ---- standalone WGSL emission ---------------------------------------

    #[test]
    fn wgsl_float_formats_valid_literals() {
        assert_eq!(wgsl_float(0.5), "0.5");
        assert_eq!(wgsl_float(1.0), "1.0");
        assert_eq!(wgsl_float(-0.0), "-0.0");
        assert_eq!(wgsl_float(f32::NAN), "0.0");
        assert_eq!(wgsl_float(f32::INFINITY), "3.4028235e38");
        assert_eq!(wgsl_float(f32::NEG_INFINITY), "-3.4028235e38");
        assert_eq!(wgsl_float(1e-10), "1e-10");
    }

    #[test]
    fn wgsl_mat3_const_transposes_row_major_storage() {
        let matrix = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let decl = wgsl_mat3_const("M", &matrix);
        assert!(
            decl.starts_with("const M : mat3x3<f32> = mat3x3<f32>("),
            "{decl}"
        );
        // Row-major storage -> column-major WGSL constructor.
        assert!(decl.contains("vec3<f32>( 1.0, 4.0, 7.0 )"), "{decl}");
        assert!(decl.contains("vec3<f32>( 2.0, 5.0, 8.0 )"), "{decl}");
        assert!(decl.contains("vec3<f32>( 3.0, 6.0, 9.0 )"), "{decl}");
    }

    #[test]
    fn tone_mapping_wgsl_library_contains_all_operators() {
        let library = tone_mapping_wgsl_library();
        for name in [
            "tsl_linear_tone_mapping",
            "tsl_reinhard_tone_mapping",
            "tsl_cineon_tone_mapping",
            "tsl_aces_filmic_tone_mapping",
            "tsl_agx_contrast_approx",
            "tsl_agx_tone_mapping",
            "tsl_neutral_tone_mapping",
            "tsl_tone_mapping_dispatch",
        ] {
            assert!(
                library.contains(&format!("fn {name}(")),
                "missing {name}:\n{library}"
            );
        }
        // The matrices are emitted as column-major constructors. ACES input
        // column 0 is (m[0], m[3], m[6]) = (0.59719, 0.076, 0.0284).
        assert!(
            library.contains("const ACES_INPUT_MAT : mat3x3<f32>"),
            "{library}"
        );
        assert!(
            library.contains("vec3<f32>( 0.59719, 0.076, 0.0284 )"),
            "{library}"
        );
        assert!(
            library.contains("const AGX_INSET_MAT : mat3x3<f32>"),
            "{library}"
        );
        assert!(
            library.contains("const TONE_MAPPING_START_COMPRESSION : f32 = 0.8 - 0.04;"),
            "{library}"
        );
    }

    /// Acceptance: `tonemapping_aces_validates`.
    #[test]
    fn tonemapping_aces_validates() {
        let source = tone_mapping_wgsl(ToneMappingMode::AcesFilmic);
        assert!(
            source.contains("fn tsl_aces_filmic_tone_mapping("),
            "{source}"
        );
        assert!(source.contains("0.59719"), "{source}");
        assert!(
            source.contains("tsl_tone_mapping_dispatch( 4u,"),
            "{source}"
        );
        assert!(
            source.contains("@binding(0) @group(0) var<uniform> tone_mapping_exposure"),
            "{source}"
        );
        let shader = validate_wgsl(&source).expect("ACES WGSL must validate");
        assert!(
            shader.has_entry_point("main", naga::ShaderStage::Fragment),
            "{source}"
        );
        assert_eq!(shader.entry_point_count(), 1);
        // The exposure uniform is a real global variable.
        let globals: Vec<&str> = shader
            .module
            .global_variables
            .iter()
            .filter_map(|(_, variable)| variable.name.as_deref())
            .collect();
        assert!(globals.contains(&"tone_mapping_exposure"), "{globals:?}");
    }

    /// Acceptance: `tonemapping_agx_validates`.
    #[test]
    fn tonemapping_agx_validates() {
        let source = tone_mapping_wgsl(ToneMappingMode::AgX);
        assert!(source.contains("fn tsl_agx_tone_mapping("), "{source}");
        assert!(
            source.contains("fn tsl_agx_contrast_approx("),
            "{source}"
        );
        assert!(
            source.contains("tsl_tone_mapping_dispatch( 6u,"),
            "{source}"
        );
        let shader = validate_wgsl(&source).expect("AgX WGSL must validate");
        assert!(
            shader.has_entry_point("main", naga::ShaderStage::Fragment),
            "{source}"
        );
    }

    #[test]
    fn tonemapping_all_modes_validate() {
        for mode in [
            ToneMappingMode::None,
            ToneMappingMode::Linear,
            ToneMappingMode::Reinhard,
            ToneMappingMode::Cineon,
            ToneMappingMode::AcesFilmic,
            ToneMappingMode::AgX,
            ToneMappingMode::Neutral,
        ] {
            let source = tone_mapping_wgsl(mode);
            validate_wgsl(&source).unwrap_or_else(|error| {
                panic!("{mode:?}: {error}\n--- source ---\n{source}")
            });
            // Emission is deterministic.
            assert_eq!(source, tone_mapping_wgsl(mode), "{mode:?}");
        }
    }

    #[test]
    fn tonemapping_node_emit_wgsl_uses_mode() {
        let mut a = arena();
        let exposure = f(&mut a, 1.0);
        let node = ToneMappingNode::new(ToneMappingMode::Neutral, exposure);
        let source = node.emit_wgsl();
        assert!(
            source.contains("tsl_tone_mapping_dispatch( 7u,"),
            "{source}"
        );
        assert!(node.validate().is_ok());
    }

    #[test]
    fn node_tone_mapping_chaining() {
        // The chained method allocates into the thread-local global arena, so
        // the colour and exposure must be built there too.
        let _ = crate::math_nodes::drain_global_arena();
        let (color, exposure) = crate::math_nodes::with_global_arena(|arena| {
            let color = v4(arena, [0.5, 0.5, 0.5, 1.0]);
            let exposure = f(arena, 1.0);
            (color, exposure)
        });
        let mapped = color.tone_mapping(ToneMappingMode::AcesFilmic, exposure);
        let global = crate::math_nodes::drain_global_arena();
        assert!(global.len() > 0);
        assert!(matches!(
            *global.get(mapped).expect("root"),
            Node::ConstructVec4 { .. }
        ));
    }
}
