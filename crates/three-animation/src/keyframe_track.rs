//! Keyframe tracks: timed sequences of keyframes used to animate a property.
//!
//! 1:1 Rust port of Three.js r188's
//! [`KeyframeTrack.js`](https://github.com/mrdoob/three.js/blob/dev/src/animation/KeyframeTrack.js),
//! its six track subclasses (`tracks/*.js`) and the track-name parser from
//! [`PropertyBinding.js`](https://github.com/mrdoob/three.js/blob/dev/src/animation/PropertyBinding.js).
//!
//! # Design
//!
//! Three.js models a track as a base class with six subclasses. Rust has no
//! inheritance, so this module uses:
//!
//! * one concrete struct per value type ([`NumberKeyframeTrack`],
//!   [`QuaternionKeyframeTrack`], [`VectorKeyframeTrack`],
//!   [`ColorKeyframeTrack`], [`BooleanKeyframeTrack`], [`StringKeyframeTrack`]);
//! * a [`KeyframeTrack`] enum that dispatches the shared operations
//!   (`shift`, `scale`, `trim`, `optimize`, `validate`, `create_interpolant`,
//!   `evaluate`, ...) to the concrete track;
//! * a [`KeyframeInterpolant`] enum that wraps the generic interpolants from
//!   [`three_math::interpolant`] plus discrete boolean/string evaluators.
//!
//! # Numerical parity
//!
//! Every algorithm mirrors the JavaScript source operation-for-operation,
//! including its quirks (exact `==` comparisons, `NaN` propagation, the
//! `1e-6`-free slerp threshold of `0.9995`, zero-curvature cubic endings).
//!
//! # Extensions
//!
//! * [`InterpolateMode`] is a typed Rust enum instead of the upstream numeric
//!   constants (`InterpolateLinear = 2301`, ...). [`InterpolateMode::as_upstream`]
//!   and [`InterpolateMode::from_upstream`] bridge the two representations.
//!   [`InterpolateMode`] is the **canonical** name: the historical
//!   [`crate::interpolant::InterpolationMode`] is a type alias for it, so both
//!   names denote the same type.
//! * Each track stores its [`InterpolateMode`] in a public `interpolation`
//!   field (upstream stores a `createInterpolant` function pointer).
//! * [`KeyframeTrack::sort_keyframes`] and [`AnimationClip::optimize`] sort
//!   keyframes by time; upstream leaves sorting to the loaders.

#![allow(clippy::trivially_copy_pass_by_ref)] // JS-style API: `&self` on Copy types is idiomatic.
#![allow(clippy::missing_const_for_fn)] // Most accessors could be `const`, but parity is the goal.
#![allow(clippy::float_cmp)] // 1:1 JS parity requires exact `== 0.0` comparisons.
#![allow(clippy::imprecise_flops)] // `sqrt(x*x + y*y)` must match JS bit-for-bit.
#![allow(clippy::suboptimal_flops)] // `2.0 * x` etc. mirror the JS source.
#![allow(clippy::op_ref)] // Reference operator overloads are intentional.
#![allow(clippy::approx_constant)] // Upstream literals such as `0.9995`.
#![allow(clippy::unnecessary_wraps)] // Some `Option`/`Result` returns mirror upstream's `undefined`.
#![allow(unused_results)] // Builder-style `&mut self -> &mut Self` results are often discarded.

use std::cmp::Ordering;
use std::fmt;

use thiserror::Error;
use three_core::ObjectHandle;
use three_math::interpolant::{
    CubicInterpolant, DiscreteInterpolant, Interpolant, InterpolantSettings, LinearInterpolant,
    QuaternionLinearInterpolant,
};

/// The interpolation mode of a [`KeyframeTrack`].
///
/// This is a typed Rust version of the upstream numeric constants
/// (`InterpolateDiscrete = 2300`, `InterpolateLinear = 2301`,
/// `InterpolateSmooth = 2302`, `InterpolateBezier = 2303`). The four cubic
/// variants all map to [`CubicInterpolant`] (uniform Catmull-Rom with
/// zero-curvature endings), matching upstream's single smooth interpolant.
///
/// This is the canonical name: [`crate::interpolant::InterpolationMode`] is a
/// type alias for this enum, so both names denote the same type.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum InterpolateMode {
    /// Linear interpolation (upstream `InterpolateLinear`, `2301`).
    #[default]
    Linear,
    /// Step / discrete interpolation (upstream `InterpolateDiscrete`, `2300`).
    Discrete,
    /// Catmull-Rom cubic interpolation (upstream `InterpolateSmooth`, `2302`).
    Cubic,
    /// Centripetal Catmull-Rom cubic interpolation.
    CubicCentripetal,
    /// Chordal Catmull-Rom cubic interpolation.
    CubicChordal,
    /// Uniform Catmull-Rom cubic interpolation.
    CubicCatmullRom,
    /// Cubic Bezier interpolation (upstream `InterpolateBezier`, `2303`).
    ///
    /// Upstream's `BezierInterpolant` requires explicit tangent data and is
    /// not part of the frozen contract; tracks using this mode fall back to
    /// linear interpolation (see [`InterpolateMode::create_interpolant`]).
    Bezier,
}

impl InterpolateMode {
    /// Upstream `InterpolateDiscrete` (`2300`).
    pub const INTERPOLATE_DISCRETE: u32 = 2300;
    /// Upstream `InterpolateLinear` (`2301`).
    pub const INTERPOLATE_LINEAR: u32 = 2301;
    /// Upstream `InterpolateSmooth` (`2302`).
    pub const INTERPOLATE_SMOOTH: u32 = 2302;
    /// Upstream `InterpolateBezier` (`2303`).
    pub const INTERPOLATE_BEZIER: u32 = 2303;

    /// Returns `true` for the cubic (smooth) interpolation modes.
    ///
    /// Upstream treats `InterpolateSmooth` specially in [`KeyframeTrack::optimize`]:
    /// smooth tracks keep every keyframe because the spline passes through all
    /// of them.
    #[must_use]
    pub fn is_cubic(self) -> bool {
        matches!(
            self,
            Self::Cubic | Self::CubicCentripetal | Self::CubicChordal | Self::CubicCatmullRom
        )
    }

    /// Returns the upstream numeric constant for this mode.
    ///
    /// The cubic variants all map to `InterpolateSmooth` (`2302`).
    #[must_use]
    pub const fn as_upstream(self) -> i32 {
        match self {
            Self::Discrete => 2300,
            Self::Linear => 2301,
            Self::Cubic | Self::CubicCentripetal | Self::CubicChordal | Self::CubicCatmullRom => {
                2302
            }
            Self::Bezier => 2303,
        }
    }

    /// Parses an upstream numeric constant into a mode.
    ///
    /// Returns `None` for unknown values.
    #[must_use]
    pub const fn from_upstream(value: i32) -> Option<Self> {
        match value {
            2300 => Some(Self::Discrete),
            2301 => Some(Self::Linear),
            2302 => Some(Self::Cubic),
            2303 => Some(Self::Bezier),
            _ => None,
        }
    }

    /// Returns the upstream numeric constant as a `u32`.
    ///
    /// Equivalent to [`as_upstream`](Self::as_upstream) for the (non-negative)
    /// upstream constants.
    #[must_use]
    pub const fn to_u32(self) -> u32 {
        self.as_upstream() as u32
    }

    /// Parses an upstream numeric constant (as a `u32`) into a mode.
    ///
    /// Returns `None` for unknown values.
    #[must_use]
    pub const fn from_u32(value: u32) -> Option<Self> {
        Self::from_upstream(value as i32)
    }

    /// Returns the mode name used in error messages.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Linear => "Linear",
            Self::Discrete => "Discrete",
            Self::Cubic => "Cubic",
            Self::CubicCentripetal => "CubicCentripetal",
            Self::CubicChordal => "CubicChordal",
            Self::CubicCatmullRom => "CubicCatmullRom",
            Self::Bezier => "Bezier",
        }
    }

    /// Builds the interpolant for this mode.
    ///
    /// `parameter_positions` are the ascending keyframe times, `sample_values`
    /// the flat sample buffer and `value_size` the per-sample stride.
    ///
    /// The cubic variants build a [`CubicInterpolant`]; [`InterpolateMode::Bezier`]
    /// falls back to a [`LinearInterpolant`] because upstream's
    /// `BezierInterpolant` (which requires explicit tangent data) is not part
    /// of the frozen contract.
    #[must_use]
    pub fn create_interpolant(
        self,
        parameter_positions: Vec<f32>,
        sample_values: Vec<f32>,
        value_size: usize,
    ) -> Box<dyn Interpolant> {
        match self {
            Self::Discrete => Box::new(DiscreteInterpolant::new(
                parameter_positions,
                sample_values,
                value_size,
            )),
            Self::Cubic
            | Self::CubicCentripetal
            | Self::CubicChordal
            | Self::CubicCatmullRom => Box::new(CubicInterpolant::new(
                parameter_positions,
                sample_values,
                value_size,
            )),
            Self::Linear | Self::Bezier => Box::new(LinearInterpolant::new(
                parameter_positions,
                sample_values,
                value_size,
            )),
        }
    }
}

impl fmt::Display for InterpolateMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Errors produced by keyframe-track construction and evaluation.
///
/// The messages mirror the upstream `THREE.KeyframeTrack:` errors.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum KeyframeTrackError {
    /// Upstream: `THREE.KeyframeTrack: track name is undefined`.
    #[error("THREE.KeyframeTrack: track name is undefined")]
    UndefinedName,
    /// Upstream: `THREE.KeyframeTrack: no keyframes in track named {0}`.
    #[error("THREE.KeyframeTrack: no keyframes in track named {0}")]
    NoKeyframes(String),
    /// Upstream: `times.length * valueSize !== values.length`.
    #[error(
        "THREE.KeyframeTrack: times.len() * value_size ({0}) != values.len() ({1}) in track named {2}"
    )]
    ValueSizeMismatch(usize, usize, String),
    /// Upstream: `unsupported interpolation for {0} keyframe track named {1}`.
    #[error("THREE.KeyframeTrack: unsupported interpolation for {0} keyframe track named {1}")]
    UnsupportedInterpolation(&'static str, String),
    /// Upstream: `KeyframeTrack: Invalid value size in track.`.
    #[error("THREE.KeyframeTrack: invalid value size in track named {0}")]
    InvalidValueSize(String),
    /// Upstream: `KeyframeTrack: Time is not a valid number.`.
    #[error("THREE.KeyframeTrack: time is not a valid number in track named {0}")]
    InvalidTime(String),
    /// Upstream: `KeyframeTrack: Out of order keys.`.
    #[error("THREE.KeyframeTrack: out of order keys in track named {0}")]
    OutOfOrderKeys(String),
    /// Upstream: `KeyframeTrack: Value is not a valid number.`.
    #[error("THREE.KeyframeTrack: value is not a valid number in track named {0}")]
    InvalidValue(String),
    /// Upstream: `KeyframeTrack: Track is empty.`.
    #[error("THREE.KeyframeTrack: track is empty")]
    EmptyTrack,
    /// The caller-provided result buffer is too small.
    #[error("THREE.KeyframeTrack: result buffer too small (expected {expected}, got {got})")]
    ResultBufferTooSmall {
        /// The number of floats the track needs.
        expected: usize,
        /// The number of floats the caller provided.
        got: usize,
    },
    /// The track does not hold numeric values.
    #[error("THREE.KeyframeTrack: track of type {0} is not numeric")]
    NonNumericTrack(&'static str),
}

/// An interpolant created by [`KeyframeTrack::create_interpolant`].
///
/// Numeric tracks wrap the generic interpolants from
/// [`three_math::interpolant`]; boolean and string tracks evaluate discretely
/// (upstream `BooleanKeyframeTrack` / `StringKeyframeTrack` only support
/// `InterpolateDiscrete`).
#[derive(Clone, Debug)]
pub struct KeyframeInterpolant {
    inner: KeyframeInterpolantInner,
    settings: InterpolantSettings,
}

#[derive(Clone, Debug)]
enum KeyframeInterpolantInner {
    Linear(LinearInterpolant),
    Cubic(CubicInterpolant),
    Discrete(DiscreteInterpolant),
    QuaternionLinear(QuaternionLinearInterpolant),
    Boolean(BooleanInterpolant),
    String(StringInterpolant),
}

/// Discrete evaluator for [`BooleanKeyframeTrack`].
#[derive(Clone, Debug)]
struct BooleanInterpolant {
    times: Vec<f32>,
    values: Vec<bool>,
    cached_index: usize,
}

/// Discrete evaluator for [`StringKeyframeTrack`].
#[derive(Clone, Debug)]
struct StringInterpolant {
    times: Vec<f32>,
    values: Vec<String>,
    cached_index: usize,
}

impl KeyframeInterpolant {
    /// Returns the mutable interpolation settings (upstream
    /// `interpolant.settings`).
    ///
    /// The settings are applied to the underlying interpolant on the next
    /// [`evaluate`](Self::evaluate) / [`evaluate_bool`](Self::evaluate_bool) /
    /// [`evaluate_string`](Self::evaluate_string) call.
    #[must_use]
    pub fn settings_mut(&mut self) -> &mut InterpolantSettings {
        &mut self.settings
    }

    /// Returns the interpolation settings.
    #[must_use]
    pub fn settings(&self) -> InterpolantSettings {
        self.settings
    }

    /// Resets the cached interval index (upstream `interpolant.resetCache`).
    pub fn reset_cache(&mut self) {
        match &mut self.inner {
            KeyframeInterpolantInner::Linear(i) => {
                Interpolant::base_mut(i).set_cached_index(0);
            }
            KeyframeInterpolantInner::Cubic(i) => {
                Interpolant::base_mut(i).set_cached_index(0);
            }
            KeyframeInterpolantInner::Discrete(i) => {
                Interpolant::base_mut(i).set_cached_index(0);
            }
            KeyframeInterpolantInner::QuaternionLinear(i) => {
                Interpolant::base_mut(i).set_cached_index(0);
            }
            KeyframeInterpolantInner::Boolean(i) => i.cached_index = 0,
            KeyframeInterpolantInner::String(i) => i.cached_index = 0,
        }
    }

    /// Applies the current settings to the underlying interpolant.
    fn apply_settings(&mut self) {
        let settings = self.settings;
        match &mut self.inner {
            KeyframeInterpolantInner::Linear(i) => i.set_settings(Some(settings)),
            KeyframeInterpolantInner::Cubic(i) => i.set_settings(Some(settings)),
            KeyframeInterpolantInner::Discrete(i) => i.set_settings(Some(settings)),
            KeyframeInterpolantInner::QuaternionLinear(i) => i.set_settings(Some(settings)),
            KeyframeInterpolantInner::Boolean(_) | KeyframeInterpolantInner::String(_) => {}
        }
    }

    /// Returns the number of floats per keyframe (`1` for boolean/string).
    #[must_use]
    pub fn value_size(&self) -> usize {
        match &self.inner {
            KeyframeInterpolantInner::Linear(i) => i.value_size(),
            KeyframeInterpolantInner::Cubic(i) => i.value_size(),
            KeyframeInterpolantInner::Discrete(i) => i.value_size(),
            KeyframeInterpolantInner::QuaternionLinear(i) => i.value_size(),
            KeyframeInterpolantInner::Boolean(_) | KeyframeInterpolantInner::String(_) => 1,
        }
    }

    /// Returns `true` when the interpolant produces numeric values.
    #[must_use]
    pub fn is_numeric(&self) -> bool {
        matches!(
            self.inner,
            KeyframeInterpolantInner::Linear(_)
                | KeyframeInterpolantInner::Cubic(_)
                | KeyframeInterpolantInner::Discrete(_)
                | KeyframeInterpolantInner::QuaternionLinear(_)
        )
    }

    /// Returns `true` when the interpolant produces booleans.
    #[must_use]
    pub fn is_boolean(&self) -> bool {
        matches!(self.inner, KeyframeInterpolantInner::Boolean(_))
    }

    /// Returns `true` when the interpolant produces strings.
    #[must_use]
    pub fn is_string(&self) -> bool {
        matches!(self.inner, KeyframeInterpolantInner::String(_))
    }

    /// Evaluates the interpolant at `t` and returns the numeric result buffer.
    ///
    /// Returns `None` for boolean/string interpolants; use
    /// [`evaluate_bool`](Self::evaluate_bool) or
    /// [`evaluate_string`](Self::evaluate_string) instead.
    #[must_use]
    pub fn evaluate(&mut self, t: f32) -> Option<&[f32]> {
        self.apply_settings();
        match &mut self.inner {
            KeyframeInterpolantInner::Linear(i) => Some(i.evaluate(t)),
            KeyframeInterpolantInner::Cubic(i) => Some(i.evaluate(t)),
            KeyframeInterpolantInner::Discrete(i) => Some(i.evaluate(t)),
            KeyframeInterpolantInner::QuaternionLinear(i) => Some(i.evaluate(t)),
            KeyframeInterpolantInner::Boolean(_) | KeyframeInterpolantInner::String(_) => None,
        }
    }

    /// Evaluates a boolean interpolant at `t`.
    ///
    /// Returns `None` for non-boolean interpolants.
    #[must_use]
    pub fn evaluate_bool(&mut self, t: f32) -> Option<bool> {
        self.apply_settings();
        match &mut self.inner {
            KeyframeInterpolantInner::Boolean(i) => Some(i.evaluate(t)),
            _ => None,
        }
    }

    /// Evaluates a string interpolant at `t`.
    ///
    /// Returns `None` for non-string interpolants.
    #[must_use]
    pub fn evaluate_string(&mut self, t: f32) -> Option<&str> {
        self.apply_settings();
        match &mut self.inner {
            KeyframeInterpolantInner::String(i) => Some(i.evaluate(t)),
            _ => None,
        }
    }
}

impl BooleanInterpolant {
    fn new(times: Vec<f32>, values: Vec<bool>) -> Self {
        Self {
            times,
            values,
            cached_index: 0,
        }
    }

    fn evaluate(&mut self, t: f32) -> bool {
        let index = discrete_index(&self.times, t, &mut self.cached_index);
        self.values.get(index).copied().unwrap_or(false)
    }
}

impl StringInterpolant {
    fn new(times: Vec<f32>, values: Vec<String>) -> Self {
        Self {
            times,
            values,
            cached_index: 0,
        }
    }

    fn evaluate(&mut self, t: f32) -> &str {
        let index = discrete_index(&self.times, t, &mut self.cached_index);
        self.values.get(index).map_or("", String::as_str)
    }
}

/// Returns the index of the sample preceding `t` (upstream
/// `DiscreteInterpolant::interpolate_`).
///
/// This is the simplified form of the upstream interval seek: samples before
/// the first keyframe clamp to index `0`, samples at or after the last
/// keyframe clamp to the last index, and everything in between uses the first
/// keyframe whose time is strictly greater than `t`.
fn discrete_index(times: &[f32], t: f32, cached_index: &mut usize) -> usize {
    let n = times.len();
    if n == 0 {
        return 0;
    }
    let i1 = if t < times[0] {
        0
    } else if t >= times[n - 1] {
        n
    } else {
        times.partition_point(|&x| x <= t)
    };
    *cached_index = i1;
    if i1 == 0 { 0 } else { i1 - 1 }
}

/// Upstream `KeyframeTrack.optimize`: removes equivalent sequential keys.
///
/// The `(0,0,0,0,1,1,1,0,0,0,0,0,0,0) -> (0,0,1,1,0,0)` compaction is
/// reproduced exactly, including the look-ahead that always keeps the last
/// keyframe.
fn optimize_slice<T: PartialEq + Clone>(
    times: &mut Vec<f32>,
    values: &mut Vec<T>,
    stride: usize,
    smooth: bool,
) {
    let n = times.len();
    if n == 0 || stride == 0 {
        return;
    }
    let last_index = n - 1;
    let mut write_index = 1usize;

    for i in 1..last_index {
        let mut keep = false;
        let time = times[i];
        let time_next = times[i + 1];

        // Remove adjacent keyframes scheduled at the same time.
        if time != time_next && (i != 1 || time != times[0]) {
            if smooth {
                keep = true;
            } else {
                // Remove unnecessary keyframes same as their neighbors.
                let offset = i * stride;
                for j in 0..stride {
                    let value = &values[offset + j];
                    if *value != values[offset - stride + j]
                        || *value != values[offset + stride + j]
                    {
                        keep = true;
                        break;
                    }
                }
            }
        }

        // In-place compaction.
        if keep {
            if i != write_index {
                times[write_index] = times[i];
                let read_offset = i * stride;
                let write_offset = write_index * stride;
                for j in 0..stride {
                    values[write_offset + j] = values[read_offset + j].clone();
                }
            }
            write_index += 1;
        }
    }

    // Flush last keyframe (compaction looks ahead).
    if last_index > 0 {
        times[write_index] = times[last_index];
        let read_offset = last_index * stride;
        let write_offset = write_index * stride;
        for j in 0..stride {
            values[write_offset + j] = values[read_offset + j].clone();
        }
        write_index += 1;
    }

    if write_index != n {
        times.truncate(write_index);
        values.truncate(write_index * stride);
    }
}

/// Upstream `AnimationUtils.getKeyframeOrder` + `sortedArray`, fused.
///
/// Sorts `times` ascending (stable, like ES2019 `Array.prototype.sort`) and
/// reorders `values` with the same permutation. `NaN` times compare equal.
fn sort_keyframes_generic<T: Clone>(times: &mut [f32], values: &mut [T], stride: usize) {
    let n = times.len();
    if n < 2 || stride == 0 {
        return;
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| times[a].partial_cmp(&times[b]).unwrap_or(Ordering::Equal));
    let old_times = times.to_vec();
    let old_values = values.to_vec();
    for (dst, &src) in order.iter().enumerate() {
        times[dst] = old_times[src];
        for j in 0..stride {
            values[dst * stride + j] = old_values[src * stride + j].clone();
        }
    }
}

/// Upstream `KeyframeTrack.trim`: removes keyframes outside `[start, end]`.
///
/// Keeps at least one keyframe (empty tracks are forbidden).
fn trim_times<T: Clone>(
    times: &mut Vec<f32>,
    values: &mut Vec<T>,
    stride: usize,
    start_time: f32,
    end_time: f32,
) {
    let n_keys = times.len();
    if n_keys == 0 || stride == 0 {
        return;
    }
    let mut from = 0usize;
    let mut to: isize = n_keys as isize - 1;

    while from != n_keys && times[from] < start_time {
        from += 1;
    }
    while to != -1 && times[to as usize] > end_time {
        to -= 1;
    }
    // inclusive -> exclusive bound
    let to = (to + 1) as usize;

    if from != 0 || to != n_keys {
        // Empty tracks are forbidden, so keep at least one keyframe.
        let (to, from) = if from >= to {
            let to = to.max(1);
            (to, to - 1)
        } else {
            (to, from)
        };
        let new_times = times[from..to].to_vec();
        let new_values = values[from * stride..to * stride].to_vec();
        *times = new_times;
        *values = new_values;
    }
}

/// Upstream `KeyframeTrack.validate` for numeric tracks.
fn validate_times_and_values(times: &[f32], values: &[f32]) -> bool {
    if times.is_empty() {
        return false;
    }
    let mut prev_time: Option<f32> = None;
    for &time in times {
        if time.is_nan() {
            return false;
        }
        if let Some(prev) = prev_time {
            if prev > time {
                return false;
            }
        }
        prev_time = Some(time);
    }
    values.iter().all(|value| !value.is_nan())
}

/// Generates one of the four `f32`-valued track structs and its implementation.
macro_rules! define_f32_track {
    (
        $(#[$struct_doc:meta])*
        $track:ident,
        value_type_name = $value_type_name:literal,
        default_interpolation = $default_interpolation:expr,
        expected_value_size = $expected_value_size:expr,
        quaternion = $quaternion:expr,
    ) => {
        $(#[$struct_doc])*
        #[derive(Clone, Debug, PartialEq)]
        pub struct $track {
            /// The track's name: a [`PropertyBinding`] path such as
            /// `".rotation[y]"` or `"node.position"`.
            pub name: String,
            /// The keyframe times in seconds.
            pub times: Vec<f32>,
            /// The keyframe values: `times.len() * value_size` floats.
            pub values: Vec<f32>,
            /// The interpolation mode.
            pub interpolation: InterpolateMode,
        }

        impl $track {
            /// Creates a new track, panicking on invalid input (upstream throws).
            ///
            /// # Panics
            /// Panics when `times` is empty or when
            /// `times.len() * value_size != values.len()`.
            pub fn new(name: &str, times: Vec<f32>, values: Vec<f32>) -> Self {
                Self::try_new(name, times, values).unwrap_or_else(|error| panic!("{error}"))
            }

            /// Creates a new track.
            ///
            /// # Errors
            /// Returns [`KeyframeTrackError::NoKeyframes`] when `times` is
            /// empty and [`KeyframeTrackError::ValueSizeMismatch`] when
            /// `times.len() * value_size != values.len()`.
            pub fn try_new(name: &str, times: Vec<f32>, values: Vec<f32>) -> Result<Self, KeyframeTrackError> {
                let track = Self {
                    name: name.to_string(),
                    times,
                    values,
                    interpolation: $default_interpolation,
                };
                track.validate_construction()?;
                Ok(track)
            }

            /// Creates a new track with the given interpolation mode.
            #[must_use]
            pub fn with_interpolation(mut self, interpolation: InterpolateMode) -> Self {
                self.interpolation = interpolation;
                self
            }

            /// The value type name (upstream `ValueTypeName`).
            #[must_use]
            pub const fn value_type_name() -> &'static str {
                $value_type_name
            }

            /// The default interpolation mode (upstream `DefaultInterpolation`).
            #[must_use]
            pub const fn default_interpolation() -> InterpolateMode {
                $default_interpolation
            }

            /// The expected number of floats per keyframe, or `None` for
            /// variable-size vector tracks.
            #[must_use]
            pub const fn expected_value_size() -> Option<usize> {
                $expected_value_size
            }

            /// Returns the track's name.
            #[must_use]
            pub fn name(&self) -> &str {
                &self.name
            }

            /// Returns the keyframe times.
            #[must_use]
            pub fn times(&self) -> &[f32] {
                &self.times
            }

            /// Returns the keyframe values.
            #[must_use]
            pub fn values(&self) -> &[f32] {
                &self.values
            }

            /// Returns the number of floats per keyframe.
            #[must_use]
            pub fn value_size(&self) -> usize {
                if self.times.is_empty() {
                    0
                } else {
                    self.values.len() / self.times.len()
                }
            }

            /// Returns the interpolation mode.
            #[must_use]
            pub fn get_interpolation(&self) -> InterpolateMode {
                self.interpolation
            }

            /// Sets the interpolation mode.
            pub fn set_interpolation(&mut self, interpolation: InterpolateMode) {
                self.interpolation = interpolation;
            }

            /// Returns `true` if the track has no keyframes.
            #[must_use]
            pub fn is_empty(&self) -> bool {
                self.times.is_empty()
            }

            /// Returns the number of keyframes.
            #[must_use]
            pub fn len(&self) -> usize {
                self.times.len()
            }

            /// Moves all keyframes forward or backward in time.
            pub fn shift(&mut self, time_offset: f32) -> &mut Self {
                if time_offset != 0.0 {
                    for time in &mut self.times {
                        *time += time_offset;
                    }
                }
                self
            }

            /// Scales all keyframe times by `time_scale`.
            pub fn scale(&mut self, time_scale: f32) -> &mut Self {
                if time_scale != 1.0 {
                    for time in &mut self.times {
                        *time *= time_scale;
                    }
                }
                self
            }

            /// Removes keyframes outside `[start_time, end_time]`.
            pub fn trim(&mut self, start_time: f32, end_time: f32) -> &mut Self {
                let stride = self.value_size();
                trim_times(&mut self.times, &mut self.values, stride, start_time, end_time);
                self
            }

            /// Validates the track (upstream `KeyframeTrack.validate`).
            #[must_use]
            pub fn validate(&self) -> bool {
                self.validate_construction().is_ok() && validate_times_and_values(&self.times, &self.values)
            }

            /// Optimizes the track by removing equivalent sequential keys.
            pub fn optimize(&mut self) -> &mut Self {
                let stride = self.value_size();
                let smooth = self.interpolation.is_cubic();
                optimize_slice(&mut self.times, &mut self.values, stride, smooth);
                self
            }

            /// Sorts keyframes by time, reordering values to match.
            pub fn sort_keyframes(&mut self) {
                let stride = self.value_size();
                sort_keyframes_generic(&mut self.times, &mut self.values, stride);
            }

            /// Creates an interpolant over this track's keyframes.
            #[must_use]
            pub fn create_interpolant(&self) -> KeyframeInterpolant {
                let times = self.times.clone();
                let values = self.values.clone();
                let value_size = self.value_size();
                let inner = if $quaternion {
                    // Upstream `QuaternionKeyframeTrack` only supports Linear
                    // and Discrete; Smooth (and Bezier) fall back to Linear
                    // (spherical interpolation) with a warning.
                    match self.interpolation {
                        InterpolateMode::Discrete => {
                            KeyframeInterpolantInner::Discrete(DiscreteInterpolant::new(times, values, value_size))
                        }
                        _ => KeyframeInterpolantInner::QuaternionLinear(QuaternionLinearInterpolant::new(
                            times, values, value_size,
                        )),
                    }
                } else {
                    match self.interpolation {
                        InterpolateMode::Discrete => {
                            KeyframeInterpolantInner::Discrete(DiscreteInterpolant::new(times, values, value_size))
                        }
                        InterpolateMode::Linear | InterpolateMode::Bezier => {
                            KeyframeInterpolantInner::Linear(LinearInterpolant::new(times, values, value_size))
                        }
                        InterpolateMode::Cubic
                        | InterpolateMode::CubicCentripetal
                        | InterpolateMode::CubicChordal
                        | InterpolateMode::CubicCatmullRom => {
                            KeyframeInterpolantInner::Cubic(CubicInterpolant::new(times, values, value_size))
                        }
                    }
                };
                KeyframeInterpolant {
                    inner,
                    settings: InterpolantSettings::default(),
                }
            }

            /// Evaluates the track at `time` into `result`.
            ///
            /// # Errors
            /// Returns [`KeyframeTrackError::ResultBufferTooSmall`] when
            /// `result` is shorter than [`value_size`](Self::value_size).
            pub fn evaluate(&self, time: f32, result: &mut [f32]) -> Result<usize, KeyframeTrackError> {
                let value_size = self.value_size();
                if result.len() < value_size {
                    return Err(KeyframeTrackError::ResultBufferTooSmall {
                        expected: value_size,
                        got: result.len(),
                    });
                }
                let mut interpolant = self.create_interpolant();
                if let Some(values) = interpolant.evaluate(time) {
                    result[..value_size].copy_from_slice(values);
                    Ok(value_size)
                } else {
                    Err(KeyframeTrackError::NonNumericTrack(Self::value_type_name()))
                }
            }

            /// Returns the sub-clip of this track between `start_frame`
            /// (inclusive) and `end_frame` (exclusive), or `None` when no
            /// keyframe survives.
            pub fn subclip(&self, start_frame: f32, end_frame: f32, fps: f32) -> Option<Self> {
                let stride = self.value_size();
                let mut times = Vec::new();
                let mut values = Vec::new();
                for (index, &time) in self.times.iter().enumerate() {
                    let frame = time * fps;
                    if frame < start_frame || frame >= end_frame {
                        continue;
                    }
                    times.push(time);
                    values.extend_from_slice(&self.values[index * stride..index * stride + stride]);
                }
                if times.is_empty() {
                    return None;
                }
                Some(Self {
                    name: self.name.clone(),
                    times,
                    values,
                    interpolation: self.interpolation,
                })
            }

            /// Validates construction invariants (keyframe count, value size).
            fn validate_construction(&self) -> Result<(), KeyframeTrackError> {
                if self.times.is_empty() {
                    return Err(KeyframeTrackError::NoKeyframes(self.name.clone()));
                }
                let expected: Option<usize> = $expected_value_size;
                if let Some(expected) = expected {
                    if self.times.len() * expected != self.values.len() {
                        return Err(KeyframeTrackError::ValueSizeMismatch(
                            self.times.len() * expected,
                            self.values.len(),
                            self.name.clone(),
                        ));
                    }
                } else if self.values.len() % self.times.len() != 0 {
                    return Err(KeyframeTrackError::ValueSizeMismatch(
                        self.values.len() / self.times.len() * self.times.len(),
                        self.values.len(),
                        self.name.clone(),
                    ));
                }
                Ok(())
            }
        }
    };
}

define_f32_track! {
    /// A track for numeric keyframe values (upstream `NumberKeyframeTrack`).
    ///
    /// `value_size == 1`.
    NumberKeyframeTrack,
    value_type_name = "number",
    default_interpolation = InterpolateMode::Linear,
    expected_value_size = Some(1),
    quaternion = false,
}

define_f32_track! {
    /// A track for quaternion keyframe values (upstream `QuaternionKeyframeTrack`).
    ///
    /// `value_size == 4`; linear evaluation uses spherical interpolation
    /// (upstream `QuaternionLinearInterpolant`).
    QuaternionKeyframeTrack,
    value_type_name = "quaternion",
    default_interpolation = InterpolateMode::Linear,
    expected_value_size = Some(4),
    quaternion = true,
}

define_f32_track! {
    /// A track for vector keyframe values (upstream `VectorKeyframeTrack`).
    ///
    /// The value size is inferred from `values.len() / times.len()` and may be
    /// 2, 3 or 4 (or any other positive stride).
    VectorKeyframeTrack,
    value_type_name = "vector",
    default_interpolation = InterpolateMode::Linear,
    expected_value_size = None,
    quaternion = false,
}

define_f32_track! {
    /// A track for color keyframe values (upstream `ColorKeyframeTrack`).
    ///
    /// `value_size == 3` (linear RGB components).
    ColorKeyframeTrack,
    value_type_name = "color",
    default_interpolation = InterpolateMode::Linear,
    expected_value_size = Some(3),
    quaternion = false,
}

/// A track for boolean keyframe values (upstream `BooleanKeyframeTrack`).
///
/// Boolean tracks are always discrete: upstream sets
/// `InterpolantFactoryMethodLinear = undefined` and
/// `InterpolantFactoryMethodSmooth = undefined`, so only
/// `InterpolateDiscrete` is supported.
#[derive(Clone, Debug, PartialEq)]
pub struct BooleanKeyframeTrack {
    /// The track's name: a [`PropertyBinding`] path.
    pub name: String,
    /// The keyframe times in seconds.
    pub times: Vec<f32>,
    /// The keyframe values: one boolean per keyframe.
    pub values: Vec<bool>,
    /// The interpolation mode (always [`InterpolateMode::Discrete`]).
    pub interpolation: InterpolateMode,
}

impl BooleanKeyframeTrack {
    /// Creates a new boolean track, panicking on invalid input (upstream throws).
    ///
    /// # Panics
    /// Panics when `times` is empty or when `times.len() != values.len()`.
    pub fn new(name: &str, times: Vec<f32>, values: Vec<bool>) -> Self {
        Self::try_new(name, times, values).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Creates a new boolean track.
    ///
    /// # Errors
    /// Returns [`KeyframeTrackError::NoKeyframes`] when `times` is empty and
    /// [`KeyframeTrackError::ValueSizeMismatch`] when `times.len() != values.len()`.
    pub fn try_new(
        name: &str,
        times: Vec<f32>,
        values: Vec<bool>,
    ) -> Result<Self, KeyframeTrackError> {
        let track = Self {
            name: name.to_string(),
            times,
            values,
            interpolation: InterpolateMode::Discrete,
        };
        track.validate_construction()?;
        Ok(track)
    }

    /// The value type name (upstream `ValueTypeName = 'bool'`).
    #[must_use]
    pub const fn value_type_name() -> &'static str {
        "bool"
    }

    /// The default interpolation mode (upstream `InterpolateDiscrete`).
    #[must_use]
    pub const fn default_interpolation() -> InterpolateMode {
        InterpolateMode::Discrete
    }

    /// Returns the track's name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the keyframe times.
    #[must_use]
    pub fn times(&self) -> &[f32] {
        &self.times
    }

    /// Returns the keyframe values.
    #[must_use]
    pub fn values(&self) -> &[bool] {
        &self.values
    }

    /// Returns the number of values per keyframe (`1`).
    #[must_use]
    pub fn value_size(&self) -> usize {
        if self.times.is_empty() {
            0
        } else {
            self.values.len() / self.times.len()
        }
    }

    /// Returns the interpolation mode (always [`InterpolateMode::Discrete`]).
    #[must_use]
    pub fn get_interpolation(&self) -> InterpolateMode {
        self.interpolation
    }

    /// Boolean tracks are always discrete; this is a no-op.
    pub fn set_interpolation(&mut self, _interpolation: InterpolateMode) {}

    /// Returns `true` if the track has no keyframes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.times.is_empty()
    }

    /// Returns the number of keyframes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.times.len()
    }

    /// Moves all keyframes forward or backward in time.
    pub fn shift(&mut self, time_offset: f32) -> &mut Self {
        if time_offset != 0.0 {
            for time in &mut self.times {
                *time += time_offset;
            }
        }
        self
    }

    /// Scales all keyframe times by `time_scale`.
    pub fn scale(&mut self, time_scale: f32) -> &mut Self {
        if time_scale != 1.0 {
            for time in &mut self.times {
                *time *= time_scale;
            }
        }
        self
    }

    /// Removes keyframes outside `[start_time, end_time]`.
    pub fn trim(&mut self, start_time: f32, end_time: f32) -> &mut Self {
        let stride = self.value_size();
        trim_times(
            &mut self.times,
            &mut self.values,
            stride,
            start_time,
            end_time,
        );
        self
    }

    /// Validates the track.
    #[must_use]
    pub fn validate(&self) -> bool {
        self.validate_construction().is_ok() && validate_times(&self.times)
    }

    /// Optimizes the track by removing equivalent sequential keys.
    pub fn optimize(&mut self) -> &mut Self {
        let stride = self.value_size();
        optimize_slice(&mut self.times, &mut self.values, stride, false);
        self
    }

    /// Sorts keyframes by time, reordering values to match.
    pub fn sort_keyframes(&mut self) {
        let stride = self.value_size();
        sort_keyframes_generic(&mut self.times, &mut self.values, stride);
    }

    /// Creates a discrete interpolant over this track's keyframes.
    #[must_use]
    pub fn create_interpolant(&self) -> KeyframeInterpolant {
        KeyframeInterpolant {
            inner: KeyframeInterpolantInner::Boolean(BooleanInterpolant::new(
                self.times.clone(),
                self.values.clone(),
            )),
            settings: InterpolantSettings::default(),
        }
    }

    /// Evaluates the track at `time`.
    #[must_use]
    pub fn evaluate(&self, time: f32) -> bool {
        let mut interpolant = self.create_interpolant();
        interpolant.evaluate_bool(time).unwrap_or(false)
    }

    /// Returns the sub-clip of this track between `start_frame` (inclusive)
    /// and `end_frame` (exclusive), or `None` when no keyframe survives.
    pub fn subclip(&self, start_frame: f32, end_frame: f32, fps: f32) -> Option<Self> {
        let mut times = Vec::new();
        let mut values = Vec::new();
        for (index, &time) in self.times.iter().enumerate() {
            let frame = time * fps;
            if frame < start_frame || frame >= end_frame {
                continue;
            }
            times.push(time);
            values.push(self.values[index]);
        }
        if times.is_empty() {
            return None;
        }
        Some(Self {
            name: self.name.clone(),
            times,
            values,
            interpolation: self.interpolation,
        })
    }

    /// Validates construction invariants.
    fn validate_construction(&self) -> Result<(), KeyframeTrackError> {
        if self.times.is_empty() {
            return Err(KeyframeTrackError::NoKeyframes(self.name.clone()));
        }
        if self.times.len() != self.values.len() {
            return Err(KeyframeTrackError::ValueSizeMismatch(
                self.times.len(),
                self.values.len(),
                self.name.clone(),
            ));
        }
        Ok(())
    }
}

/// A track for string keyframe values (upstream `StringKeyframeTrack`).
///
/// String tracks are always discrete, like [`BooleanKeyframeTrack`].
#[derive(Clone, Debug, PartialEq)]
pub struct StringKeyframeTrack {
    /// The track's name: a [`PropertyBinding`] path.
    pub name: String,
    /// The keyframe times in seconds.
    pub times: Vec<f32>,
    /// The keyframe values: one string per keyframe.
    pub values: Vec<String>,
    /// The interpolation mode (always [`InterpolateMode::Discrete`]).
    pub interpolation: InterpolateMode,
}

impl StringKeyframeTrack {
    /// Creates a new string track, panicking on invalid input (upstream throws).
    ///
    /// # Panics
    /// Panics when `times` is empty or when `times.len() != values.len()`.
    pub fn new(name: &str, times: Vec<f32>, values: Vec<String>) -> Self {
        Self::try_new(name, times, values).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Creates a new string track.
    ///
    /// # Errors
    /// Returns [`KeyframeTrackError::NoKeyframes`] when `times` is empty and
    /// [`KeyframeTrackError::ValueSizeMismatch`] when `times.len() != values.len()`.
    pub fn try_new(
        name: &str,
        times: Vec<f32>,
        values: Vec<String>,
    ) -> Result<Self, KeyframeTrackError> {
        let track = Self {
            name: name.to_string(),
            times,
            values,
            interpolation: InterpolateMode::Discrete,
        };
        track.validate_construction()?;
        Ok(track)
    }

    /// The value type name (upstream `ValueTypeName = 'string'`).
    #[must_use]
    pub const fn value_type_name() -> &'static str {
        "string"
    }

    /// The default interpolation mode (upstream `InterpolateDiscrete`).
    #[must_use]
    pub const fn default_interpolation() -> InterpolateMode {
        InterpolateMode::Discrete
    }

    /// Returns the track's name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the keyframe times.
    #[must_use]
    pub fn times(&self) -> &[f32] {
        &self.times
    }

    /// Returns the keyframe values.
    #[must_use]
    pub fn values(&self) -> &[String] {
        &self.values
    }

    /// Returns the number of values per keyframe (`1`).
    #[must_use]
    pub fn value_size(&self) -> usize {
        if self.times.is_empty() {
            0
        } else {
            self.values.len() / self.times.len()
        }
    }

    /// Returns the interpolation mode (always [`InterpolateMode::Discrete`]).
    #[must_use]
    pub fn get_interpolation(&self) -> InterpolateMode {
        self.interpolation
    }

    /// String tracks are always discrete; this is a no-op.
    pub fn set_interpolation(&mut self, _interpolation: InterpolateMode) {}

    /// Returns `true` if the track has no keyframes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.times.is_empty()
    }

    /// Returns the number of keyframes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.times.len()
    }

    /// Moves all keyframes forward or backward in time.
    pub fn shift(&mut self, time_offset: f32) -> &mut Self {
        if time_offset != 0.0 {
            for time in &mut self.times {
                *time += time_offset;
            }
        }
        self
    }

    /// Scales all keyframe times by `time_scale`.
    pub fn scale(&mut self, time_scale: f32) -> &mut Self {
        if time_scale != 1.0 {
            for time in &mut self.times {
                *time *= time_scale;
            }
        }
        self
    }

    /// Removes keyframes outside `[start_time, end_time]`.
    pub fn trim(&mut self, start_time: f32, end_time: f32) -> &mut Self {
        let stride = self.value_size();
        trim_times(
            &mut self.times,
            &mut self.values,
            stride,
            start_time,
            end_time,
        );
        self
    }

    /// Validates the track.
    #[must_use]
    pub fn validate(&self) -> bool {
        self.validate_construction().is_ok() && validate_times(&self.times)
    }

    /// Optimizes the track by removing equivalent sequential keys.
    pub fn optimize(&mut self) -> &mut Self {
        let stride = self.value_size();
        optimize_slice(&mut self.times, &mut self.values, stride, false);
        self
    }

    /// Sorts keyframes by time, reordering values to match.
    pub fn sort_keyframes(&mut self) {
        let stride = self.value_size();
        sort_keyframes_generic(&mut self.times, &mut self.values, stride);
    }

    /// Creates a discrete interpolant over this track's keyframes.
    #[must_use]
    pub fn create_interpolant(&self) -> KeyframeInterpolant {
        KeyframeInterpolant {
            inner: KeyframeInterpolantInner::String(StringInterpolant::new(
                self.times.clone(),
                self.values.clone(),
            )),
            settings: InterpolantSettings::default(),
        }
    }

    /// Evaluates the track at `time`.
    #[must_use]
    pub fn evaluate(&self, time: f32) -> String {
        let mut interpolant = self.create_interpolant();
        interpolant.evaluate_string(time).unwrap_or("").to_string()
    }

    /// Returns the sub-clip of this track between `start_frame` (inclusive)
    /// and `end_frame` (exclusive), or `None` when no keyframe survives.
    pub fn subclip(&self, start_frame: f32, end_frame: f32, fps: f32) -> Option<Self> {
        let mut times = Vec::new();
        let mut values = Vec::new();
        for (index, &time) in self.times.iter().enumerate() {
            let frame = time * fps;
            if frame < start_frame || frame >= end_frame {
                continue;
            }
            times.push(time);
            values.push(self.values[index].clone());
        }
        if times.is_empty() {
            return None;
        }
        Some(Self {
            name: self.name.clone(),
            times,
            values,
            interpolation: self.interpolation,
        })
    }

    /// Validates construction invariants.
    fn validate_construction(&self) -> Result<(), KeyframeTrackError> {
        if self.times.is_empty() {
            return Err(KeyframeTrackError::NoKeyframes(self.name.clone()));
        }
        if self.times.len() != self.values.len() {
            return Err(KeyframeTrackError::ValueSizeMismatch(
                self.times.len(),
                self.values.len(),
                self.name.clone(),
            ));
        }
        Ok(())
    }
}

/// Upstream `KeyframeTrack.validate` for non-numeric tracks.
fn validate_times(times: &[f32]) -> bool {
    if times.is_empty() {
        return false;
    }
    let mut prev_time: Option<f32> = None;
    for &time in times {
        if time.is_nan() {
            return false;
        }
        if let Some(prev) = prev_time {
            if prev > time {
                return false;
            }
        }
        prev_time = Some(time);
    }
    true
}

/// A timed sequence of keyframes, which are composed of lists of times and
/// related values, used to animate a specific property of an object.
///
/// This enum is the Rust replacement for Three.js's `KeyframeTrack` base class
/// plus its six subclasses. Use the [`KeyframeTrack::new`] constructor or the
/// individual track structs to build one.
#[derive(Clone, Debug, PartialEq)]
pub enum KeyframeTrack {
    /// A boolean track ([`BooleanKeyframeTrack`]).
    Boolean(BooleanKeyframeTrack),
    /// A quaternion track ([`QuaternionKeyframeTrack`]).
    Quaternion(QuaternionKeyframeTrack),
    /// A string track ([`StringKeyframeTrack`]).
    String(StringKeyframeTrack),
    /// A numeric track ([`NumberKeyframeTrack`]).
    Number(NumberKeyframeTrack),
    /// A vector track ([`VectorKeyframeTrack`]).
    Vector(VectorKeyframeTrack),
    /// A color track ([`ColorKeyframeTrack`]).
    Color(ColorKeyframeTrack),
}

impl KeyframeTrack {
    /// Creates a track from flat `f32` values, inferring the variant from
    /// `value_size`, panicking on invalid input (upstream throws).
    ///
    /// `value_size` maps as follows: `1` -> [`Number`](Self::Number),
    /// `4` -> [`Quaternion`](Self::Quaternion), `3` -> [`Color`](Self::Color),
    /// anything else -> [`Vector`](Self::Vector).
    ///
    /// # Panics
    /// Panics when `times` is empty or when
    /// `times.len() * value_size != values.len()`.
    pub fn new(
        name: &str,
        times: Vec<f32>,
        values: Vec<f32>,
        value_size: usize,
        interpolation: InterpolateMode,
    ) -> Self {
        Self::try_new(name, times, values, value_size, interpolation)
            .unwrap_or_else(|error| panic!("{error}"))
    }

    /// Creates a track from flat `f32` values, inferring the variant from
    /// `value_size`.
    ///
    /// `value_size` maps as follows: `1` -> [`Number`](Self::Number),
    /// `4` -> [`Quaternion`](Self::Quaternion), `3` -> [`Color`](Self::Color),
    /// anything else -> [`Vector`](Self::Vector).
    ///
    /// # Errors
    /// Returns [`KeyframeTrackError::NoKeyframes`] when `times` is empty and
    /// [`KeyframeTrackError::ValueSizeMismatch`] when
    /// `times.len() * value_size != values.len()`.
    pub fn try_new(
        name: &str,
        times: Vec<f32>,
        values: Vec<f32>,
        value_size: usize,
        interpolation: InterpolateMode,
    ) -> Result<Self, KeyframeTrackError> {
        if times.is_empty() {
            return Err(KeyframeTrackError::NoKeyframes(name.to_string()));
        }
        if times.len() * value_size != values.len() {
            return Err(KeyframeTrackError::ValueSizeMismatch(
                times.len() * value_size,
                values.len(),
                name.to_string(),
            ));
        }
        let track = match value_size {
            1 => Self::Number(NumberKeyframeTrack {
                name: name.to_string(),
                times,
                values,
                interpolation,
            }),
            4 => Self::Quaternion(QuaternionKeyframeTrack {
                name: name.to_string(),
                times,
                values,
                interpolation,
            }),
            3 => Self::Color(ColorKeyframeTrack {
                name: name.to_string(),
                times,
                values,
                interpolation,
            }),
            _ => Self::Vector(VectorKeyframeTrack {
                name: name.to_string(),
                times,
                values,
                interpolation,
            }),
        };
        Ok(track)
    }

    /// Returns the track's name.
    #[must_use]
    pub fn name(&self) -> &str {
        match self {
            Self::Boolean(t) => &t.name,
            Self::Quaternion(t) => &t.name,
            Self::String(t) => &t.name,
            Self::Number(t) => &t.name,
            Self::Vector(t) => &t.name,
            Self::Color(t) => &t.name,
        }
    }

    /// Returns the keyframe times.
    #[must_use]
    pub fn times(&self) -> &[f32] {
        match self {
            Self::Boolean(t) => &t.times,
            Self::Quaternion(t) => &t.times,
            Self::String(t) => &t.times,
            Self::Number(t) => &t.times,
            Self::Vector(t) => &t.times,
            Self::Color(t) => &t.times,
        }
    }

    /// Returns the keyframe times mutably.
    pub fn times_mut(&mut self) -> &mut [f32] {
        match self {
            Self::Boolean(t) => &mut t.times,
            Self::Quaternion(t) => &mut t.times,
            Self::String(t) => &mut t.times,
            Self::Number(t) => &mut t.times,
            Self::Vector(t) => &mut t.times,
            Self::Color(t) => &mut t.times,
        }
    }

    /// Returns the number of keyframes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.times().len()
    }

    /// Returns `true` if the track has no keyframes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.times().is_empty()
    }

    /// Returns the number of floats per keyframe.
    #[must_use]
    pub fn value_size(&self) -> usize {
        match self {
            Self::Boolean(t) => t.value_size(),
            Self::Quaternion(t) => t.value_size(),
            Self::String(t) => t.value_size(),
            Self::Number(t) => t.value_size(),
            Self::Vector(t) => t.value_size(),
            Self::Color(t) => t.value_size(),
        }
    }

    /// Alias of [`KeyframeTrack::value_size`] (upstream `getValueSize`).
    #[must_use]
    pub fn get_value_size(&self) -> usize {
        self.value_size()
    }

    /// Returns the flat keyframe values.
    ///
    /// Numeric, quaternion, vector and color tracks return their `f32` values;
    /// boolean and string tracks return an empty slice (use
    /// [`values_bool`](Self::values_bool) / [`values_string`](Self::values_string)).
    #[must_use]
    pub fn values(&self) -> &[f32] {
        match self {
            Self::Boolean(_) | Self::String(_) => &[],
            Self::Quaternion(t) => &t.values,
            Self::Number(t) => &t.values,
            Self::Vector(t) => &t.values,
            Self::Color(t) => &t.values,
        }
    }

    /// Returns the flat keyframe values mutably.
    ///
    /// Numeric, quaternion, vector and color tracks return their `f32` values;
    /// boolean and string tracks return an empty slice.
    pub fn values_mut(&mut self) -> &mut [f32] {
        match self {
            Self::Boolean(_) | Self::String(_) => &mut [],
            Self::Quaternion(t) => &mut t.values,
            Self::Number(t) => &mut t.values,
            Self::Vector(t) => &mut t.values,
            Self::Color(t) => &mut t.values,
        }
    }

    /// Replaces the keyframe times.
    pub fn set_times(&mut self, times: Vec<f32>) {
        match self {
            Self::Boolean(t) => t.times = times,
            Self::Quaternion(t) => t.times = times,
            Self::String(t) => t.times = times,
            Self::Number(t) => t.times = times,
            Self::Vector(t) => t.times = times,
            Self::Color(t) => t.times = times,
        }
    }

    /// Replaces the flat `f32` keyframe values.
    ///
    /// Boolean and string tracks ignore the call (use the typed structs
    /// directly to set their values).
    pub fn set_values(&mut self, values: Vec<f32>) {
        match self {
            Self::Boolean(_) | Self::String(_) => {}
            Self::Quaternion(t) => t.values = values,
            Self::Number(t) => t.values = values,
            Self::Vector(t) => t.values = values,
            Self::Color(t) => t.values = values,
        }
    }

    /// The value type name (upstream `ValueTypeName`).
    #[must_use]
    pub fn value_type_name(&self) -> &'static str {
        match self {
            Self::Boolean(_) => BooleanKeyframeTrack::value_type_name(),
            Self::Quaternion(_) => QuaternionKeyframeTrack::value_type_name(),
            Self::String(_) => StringKeyframeTrack::value_type_name(),
            Self::Number(_) => NumberKeyframeTrack::value_type_name(),
            Self::Vector(_) => VectorKeyframeTrack::value_type_name(),
            Self::Color(_) => ColorKeyframeTrack::value_type_name(),
        }
    }

    /// Returns the interpolation mode.
    #[must_use]
    pub fn interpolation(&self) -> InterpolateMode {
        match self {
            Self::Boolean(t) => t.get_interpolation(),
            Self::Quaternion(t) => t.get_interpolation(),
            Self::String(t) => t.get_interpolation(),
            Self::Number(t) => t.get_interpolation(),
            Self::Vector(t) => t.get_interpolation(),
            Self::Color(t) => t.get_interpolation(),
        }
    }

    /// Alias of [`KeyframeTrack::interpolation`] (upstream `getInterpolation`).
    #[must_use]
    pub fn get_interpolation(&self) -> InterpolateMode {
        self.interpolation()
    }

    /// Sets the interpolation mode (upstream `setInterpolation`).
    ///
    /// Boolean and string tracks ignore the argument (they are always
    /// discrete, matching upstream).
    pub fn set_interpolation(&mut self, interpolation: InterpolateMode) {
        match self {
            Self::Boolean(t) => t.set_interpolation(interpolation),
            Self::Quaternion(t) => t.set_interpolation(interpolation),
            Self::String(t) => t.set_interpolation(interpolation),
            Self::Number(t) => t.set_interpolation(interpolation),
            Self::Vector(t) => t.set_interpolation(interpolation),
            Self::Color(t) => t.set_interpolation(interpolation),
        }
    }

    /// Returns `true` for numeric, quaternion, vector and color tracks.
    #[must_use]
    pub fn is_numeric(&self) -> bool {
        !matches!(self, Self::Boolean(_) | Self::String(_))
    }

    /// Returns the numeric values, or `None` for boolean/string tracks.
    #[must_use]
    pub fn values_f32(&self) -> Option<&[f32]> {
        match self {
            Self::Boolean(_) | Self::String(_) => None,
            Self::Quaternion(t) => Some(&t.values),
            Self::Number(t) => Some(&t.values),
            Self::Vector(t) => Some(&t.values),
            Self::Color(t) => Some(&t.values),
        }
    }

    /// Returns the boolean values, or `None` for non-boolean tracks.
    #[must_use]
    pub fn values_bool(&self) -> Option<&[bool]> {
        match self {
            Self::Boolean(t) => Some(&t.values),
            _ => None,
        }
    }

    /// Returns the string values, or `None` for non-string tracks.
    #[must_use]
    pub fn values_string(&self) -> Option<&[String]> {
        match self {
            Self::String(t) => Some(&t.values),
            _ => None,
        }
    }

    /// Moves all keyframes forward or backward in time.
    pub fn shift(&mut self, time_offset: f32) -> &mut Self {
        match self {
            Self::Boolean(t) => {
                t.shift(time_offset);
            }
            Self::Quaternion(t) => {
                t.shift(time_offset);
            }
            Self::String(t) => {
                t.shift(time_offset);
            }
            Self::Number(t) => {
                t.shift(time_offset);
            }
            Self::Vector(t) => {
                t.shift(time_offset);
            }
            Self::Color(t) => {
                t.shift(time_offset);
            }
        }
        self
    }

    /// Scales all keyframe times by `time_scale`.
    pub fn scale(&mut self, time_scale: f32) -> &mut Self {
        match self {
            Self::Boolean(t) => {
                t.scale(time_scale);
            }
            Self::Quaternion(t) => {
                t.scale(time_scale);
            }
            Self::String(t) => {
                t.scale(time_scale);
            }
            Self::Number(t) => {
                t.scale(time_scale);
            }
            Self::Vector(t) => {
                t.scale(time_scale);
            }
            Self::Color(t) => {
                t.scale(time_scale);
            }
        }
        self
    }

    /// Removes keyframes outside `[start_time, end_time]`.
    pub fn trim(&mut self, start_time: f32, end_time: f32) -> &mut Self {
        match self {
            Self::Boolean(t) => {
                t.trim(start_time, end_time);
            }
            Self::Quaternion(t) => {
                t.trim(start_time, end_time);
            }
            Self::String(t) => {
                t.trim(start_time, end_time);
            }
            Self::Number(t) => {
                t.trim(start_time, end_time);
            }
            Self::Vector(t) => {
                t.trim(start_time, end_time);
            }
            Self::Color(t) => {
                t.trim(start_time, end_time);
            }
        }
        self
    }

    /// Validates the track (upstream `KeyframeTrack.validate`).
    #[must_use]
    pub fn validate(&self) -> bool {
        match self {
            Self::Boolean(t) => t.validate(),
            Self::Quaternion(t) => t.validate(),
            Self::String(t) => t.validate(),
            Self::Number(t) => t.validate(),
            Self::Vector(t) => t.validate(),
            Self::Color(t) => t.validate(),
        }
    }

    /// Optimizes the track by removing equivalent sequential keys.
    pub fn optimize(&mut self) -> &mut Self {
        match self {
            Self::Boolean(t) => {
                t.optimize();
            }
            Self::Quaternion(t) => {
                t.optimize();
            }
            Self::String(t) => {
                t.optimize();
            }
            Self::Number(t) => {
                t.optimize();
            }
            Self::Vector(t) => {
                t.optimize();
            }
            Self::Color(t) => {
                t.optimize();
            }
        }
        self
    }

    /// Sorts keyframes by time, reordering values to match.
    pub fn sort_keyframes(&mut self) {
        match self {
            Self::Boolean(t) => t.sort_keyframes(),
            Self::Quaternion(t) => t.sort_keyframes(),
            Self::String(t) => t.sort_keyframes(),
            Self::Number(t) => t.sort_keyframes(),
            Self::Vector(t) => t.sort_keyframes(),
            Self::Color(t) => t.sort_keyframes(),
        }
    }

    /// Creates an interpolant over this track's keyframes.
    #[must_use]
    pub fn create_interpolant(&self) -> KeyframeInterpolant {
        match self {
            Self::Boolean(t) => t.create_interpolant(),
            Self::Quaternion(t) => t.create_interpolant(),
            Self::String(t) => t.create_interpolant(),
            Self::Number(t) => t.create_interpolant(),
            Self::Vector(t) => t.create_interpolant(),
            Self::Color(t) => t.create_interpolant(),
        }
    }

    /// Evaluates the track at `time` into `result`.
    ///
    /// # Errors
    /// Returns [`KeyframeTrackError::NonNumericTrack`] for boolean/string
    /// tracks (use [`evaluate_bool`](Self::evaluate_bool) or
    /// [`evaluate_string`](Self::evaluate_string)) and
    /// [`KeyframeTrackError::ResultBufferTooSmall`] when `result` is too short.
    pub fn evaluate(&self, time: f32, result: &mut [f32]) -> Result<usize, KeyframeTrackError> {
        match self {
            Self::Boolean(_) | Self::String(_) => {
                Err(KeyframeTrackError::NonNumericTrack(self.value_type_name()))
            }
            Self::Quaternion(t) => t.evaluate(time, result),
            Self::Number(t) => t.evaluate(time, result),
            Self::Vector(t) => t.evaluate(time, result),
            Self::Color(t) => t.evaluate(time, result),
        }
    }

    /// Evaluates a boolean track at `time`.
    #[must_use]
    pub fn evaluate_bool(&self, time: f32) -> Option<bool> {
        match self {
            Self::Boolean(t) => Some(t.evaluate(time)),
            _ => None,
        }
    }

    /// Evaluates a string track at `time`.
    #[must_use]
    pub fn evaluate_string(&self, time: f32) -> Option<String> {
        match self {
            Self::String(t) => Some(t.evaluate(time)),
            _ => None,
        }
    }

    /// Returns the sub-clip of this track between `start_frame` (inclusive)
    /// and `end_frame` (exclusive), or `None` when no keyframe survives.
    pub fn subclip(&self, start_frame: f32, end_frame: f32, fps: f32) -> Option<Self> {
        match self {
            Self::Boolean(t) => t.subclip(start_frame, end_frame, fps).map(Self::Boolean),
            Self::Quaternion(t) => t.subclip(start_frame, end_frame, fps).map(Self::Quaternion),
            Self::String(t) => t.subclip(start_frame, end_frame, fps).map(Self::String),
            Self::Number(t) => t.subclip(start_frame, end_frame, fps).map(Self::Number),
            Self::Vector(t) => t.subclip(start_frame, end_frame, fps).map(Self::Vector),
            Self::Color(t) => t.subclip(start_frame, end_frame, fps).map(Self::Color),
        }
    }

    /// Returns the track as a [`NumberKeyframeTrack`], if it is one.
    #[must_use]
    pub fn as_number(&self) -> Option<&NumberKeyframeTrack> {
        match self {
            Self::Number(t) => Some(t),
            _ => None,
        }
    }

    /// Returns the track as a [`QuaternionKeyframeTrack`], if it is one.
    #[must_use]
    pub fn as_quaternion(&self) -> Option<&QuaternionKeyframeTrack> {
        match self {
            Self::Quaternion(t) => Some(t),
            _ => None,
        }
    }

    /// Returns the track as a [`VectorKeyframeTrack`], if it is one.
    #[must_use]
    pub fn as_vector(&self) -> Option<&VectorKeyframeTrack> {
        match self {
            Self::Vector(t) => Some(t),
            _ => None,
        }
    }

    /// Returns the track as a [`ColorKeyframeTrack`], if it is one.
    #[must_use]
    pub fn as_color(&self) -> Option<&ColorKeyframeTrack> {
        match self {
            Self::Color(t) => Some(t),
            _ => None,
        }
    }

    /// Returns the track as a [`BooleanKeyframeTrack`], if it is one.
    #[must_use]
    pub fn as_boolean(&self) -> Option<&BooleanKeyframeTrack> {
        match self {
            Self::Boolean(t) => Some(t),
            _ => None,
        }
    }

    /// Returns the track as a [`StringKeyframeTrack`], if it is one.
    #[must_use]
    pub fn as_string(&self) -> Option<&StringKeyframeTrack> {
        match self {
            Self::String(t) => Some(t),
            _ => None,
        }
    }
}

/// The type of a property binding (upstream `PropertyBinding.BindingType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub enum BindingType {
    /// A scalar property (`targetObject[propertyName]`).
    #[default]
    Direct,
    /// An entire array property.
    EntireArray,
    /// A single element of an array property.
    ArrayElement,
    /// A property with `fromArray` / `toArray` (e.g. `Vector3`, `Quaternion`).
    HasFromToArray,
}

/// The versioning scheme of a bound property (upstream `PropertyBinding.Versioning`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub enum Versioning {
    /// No version bump.
    #[default]
    None,
    /// `targetObject.needsUpdate = true` (materials).
    NeedsUpdate,
    /// `targetObject.matrixWorldNeedsUpdate = true` (Object3D).
    MatrixWorldNeedsUpdate,
}

/// Errors produced by [`PropertyBinding`] track-name parsing.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum PropertyBindingError {
    /// Upstream: `THREE.PropertyBinding: Cannot parse trackName: {0}`.
    #[error("THREE.PropertyBinding: Cannot parse trackName: {0}")]
    UnparsableTrackName(String),
    /// Upstream: `THREE.PropertyBinding: can not parse propertyName from trackName: {0}`.
    #[error("THREE.PropertyBinding: can not parse propertyName from trackName: {0}")]
    MissingPropertyName(String),
}

/// The parsed form of a track name (upstream `PropertyBinding.parseTrackName`).
///
/// Matches strings in the following forms:
///
/// - `nodeName.property`
/// - `nodeName.property[accessor]`
/// - `nodeName.material.property[accessor]`
/// - `uuid.property[accessor]`
/// - `uuid.objectName[objectIndex].propertyName[propertyIndex]`
/// - `parentName/nodeName.property`
/// - `parentName/parentName/nodeName.property[index]`
/// - `.bones[Armature.DEF_cog].position`
/// - `scene:helium_balloon_model:helium_balloon_model.position`
///
/// Note: a bare property name such as `"position"` is **not** a valid track
/// name upstream (the property segment requires a leading dot); use
/// `".position"` or `"node.position"`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ParsedTrackName {
    /// The target node name, or `None` for the root node.
    pub node_name: Option<String>,
    /// The object name (`material`, `materials`, `bones`, `map`), if any.
    pub object_name: Option<String>,
    /// The object index accessor, if any.
    pub object_index: Option<String>,
    /// The property name (always present).
    pub property_name: String,
    /// The property index accessor, if any.
    pub property_index: Option<String>,
}

/// A binding between a track-name path and a scene-graph node.
///
/// This holds the parsed path plus the binding metadata. Resolving the node
/// against a [`three_core::World`] and reading/writing the property is
/// performed by `AnimationMixer` / `PropertyMixer` (see upstream
/// `PropertyBinding.bind`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PropertyBinding {
    /// The object path to the animated property.
    pub path: String,
    /// The parsed path.
    pub parsed_path: ParsedTrackName,
    /// The root node the path is resolved against.
    pub root_node: Option<ObjectHandle>,
    /// The resolved target node.
    pub node: Option<ObjectHandle>,
    /// The binding type.
    pub binding_type: BindingType,
    /// The versioning scheme.
    pub versioning: Versioning,
    /// The resolved property name (set by `bind`).
    pub property_name: Option<String>,
    /// The resolved property index (set by `bind`).
    pub property_index: Option<String>,
}

impl PropertyBinding {
    /// Parses `path` into a new binding.
    ///
    /// # Errors
    /// Returns [`PropertyBindingError::UnparsableTrackName`] when the path does
    /// not match the upstream track-name grammar.
    pub fn new(path: &str) -> Result<Self, PropertyBindingError> {
        let parsed_path = Self::try_parse_track_name(path)?;
        Ok(Self {
            path: path.to_string(),
            parsed_path,
            root_node: None,
            node: None,
            binding_type: BindingType::Direct,
            versioning: Versioning::None,
            property_name: None,
            property_index: None,
        })
    }

    /// Parses `path` into a new binding rooted at `root_node`.
    ///
    /// # Errors
    /// Returns [`PropertyBindingError::UnparsableTrackName`] when the path does
    /// not match the upstream track-name grammar.
    pub fn create(
        root_node: Option<ObjectHandle>,
        path: &str,
    ) -> Result<Self, PropertyBindingError> {
        let mut binding = Self::new(path)?;
        binding.root_node = root_node;
        Ok(binding)
    }

    /// Parses `path`, panicking with the upstream error message on failure.
    ///
    /// # Panics
    /// Panics when `path` is not a valid track name.
    pub fn parse(path: &str) -> Self {
        Self::new(path).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Parses a track name into its components.
    ///
    /// # Errors
    /// Returns [`PropertyBindingError::UnparsableTrackName`] when the path does
    /// not match the upstream track-name grammar.
    pub fn try_parse_track_name(track_name: &str) -> Result<ParsedTrackName, PropertyBindingError> {
        parse_track_name_inner(track_name)
    }

    /// Parses a track name, panicking with the upstream error message on failure.
    ///
    /// # Panics
    /// Panics when `track_name` is not a valid track name.
    pub fn parse_track_name(track_name: &str) -> ParsedTrackName {
        Self::try_parse_track_name(track_name).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Replaces spaces with underscores and removes unsupported characters
    /// from node names (upstream `PropertyBinding.sanitizeNodeName`).
    #[must_use]
    pub fn sanitize_node_name(name: &str) -> String {
        let mut result = String::with_capacity(name.len());
        for c in name.chars() {
            if is_js_whitespace(c) {
                result.push('_');
            } else if !is_reserved_char(c) {
                result.push(c);
            }
        }
        result
    }

    /// Binds the binding to `node`.
    #[must_use]
    pub fn bind(&mut self, node: ObjectHandle) -> &mut Self {
        self.node = Some(node);
        self
    }

    /// Unbinds the binding (upstream `PropertyBinding.unbind`).
    pub fn unbind(&mut self) {
        self.node = None;
    }

    /// Returns `true` when the binding has a target node.
    #[must_use]
    pub fn is_bound(&self) -> bool {
        self.node.is_some()
    }

    /// Reads the bound property into `buffer` at `offset` (upstream `getValue`).
    ///
    /// The default implementation is a no-op: resolving the property against a
    /// [`three_core::World`] is performed by `AnimationMixer` / `PropertyMixer`
    /// once the scene-graph binding lands.
    pub fn get_value(&mut self, _buffer: &mut [f32], _offset: usize) {}

    /// Writes `buffer[offset..]` into the bound property (upstream `setValue`).
    ///
    /// The default implementation is a no-op: resolving the property against a
    /// [`three_core::World`] is performed by `AnimationMixer` / `PropertyMixer`
    /// once the scene-graph binding lands.
    pub fn set_value(&mut self, _buffer: &[f32], _offset: usize) {}
}

/// Object names that may be split off a dotted node name (upstream
/// `_supportedObjectNames`).
const SUPPORTED_OBJECT_NAMES: [&str; 4] = ["material", "materials", "bones", "map"];

/// Characters reserved by the track-binding syntax: `[ ] . : /`.
const fn is_reserved_char(c: char) -> bool {
    matches!(c, '[' | ']' | '.' | ':' | '/')
}

/// A "word" character: anything except the reserved characters.
const fn is_word_char(c: char) -> bool {
    !is_reserved_char(c)
}

/// A "word or dot" character: anything except `[ ] : /` (dots allowed).
const fn is_word_char_or_dot(c: char) -> bool {
    !matches!(c, '[' | ']' | ':' | '/')
}

/// JavaScript `.` does not match line terminators.
const fn is_js_line_terminator(c: char) -> bool {
    matches!(c, '\n' | '\r' | '\u{2028}' | '\u{2029}')
}

/// JavaScript `\s` character class.
const fn is_js_whitespace(c: char) -> bool {
    matches!(
        c,
        ' ' | '\t' | '\n' | '\r' | '\u{000B}' | '\u{000C}' | '\u{00A0}' | '\u{1680}' | '\u{2000}'
            ..='\u{200A}'
                | '\u{2028}'
                | '\u{2029}'
                | '\u{202F}'
                | '\u{205F}'
                | '\u{3000}'
                | '\u{FEFF}'
    )
}

/// End positions of the `directoryRe` group `((?:WC+[\/:])*)`, in the
/// greedy backtracking order of the JavaScript regex engine (longest first,
/// zero repetitions last).
fn directory_ends(chars: &[char]) -> Vec<usize> {
    let n = chars.len();
    let mut ends = Vec::new();
    let mut p = 0usize;
    loop {
        let start = p;
        while p < n && is_word_char(chars[p]) {
            p += 1;
        }
        if p == start {
            break;
        }
        if p < n && (chars[p] == '/' || chars[p] == ':') {
            p += 1;
            ends.push(p);
        } else {
            break;
        }
    }
    ends.reverse();
    ends.push(0);
    ends
}

/// End positions of the `nodeRe` group `([^\[\]:\/]+)?`, longest first.
fn node_ends(chars: &[char], start: usize) -> Vec<usize> {
    let n = chars.len();
    let mut p = start;
    while p < n && is_word_char_or_dot(chars[p]) {
        p += 1;
    }
    (start..=p).rev().collect()
}

/// Alternatives of the `objectRe` group `(?:\.(WC+)(?:\[(.+)\])?)?`.
///
/// Yields the accessor variants (greedy `.+`, longest first), then the
/// no-accessor variant, then the empty match.
fn object_alternatives(
    chars: &[char],
    start: usize,
) -> Vec<Option<(usize, String, Option<String>)>> {
    let n = chars.len();
    let mut results = Vec::new();
    if start < n && chars[start] == '.' {
        let mut p = start + 1;
        while p < n && is_word_char(chars[p]) {
            p += 1;
        }
        if p > start + 1 {
            let name: String = chars[start + 1..p].iter().collect();
            if p < n && chars[p] == '[' {
                for close in (p + 1..n).rev() {
                    if chars[close] == ']' {
                        let accessor: String = chars[p + 1..close].iter().collect();
                        if !accessor.is_empty() && !accessor.chars().any(is_js_line_terminator) {
                            results.push(Some((close + 1, name.clone(), Some(accessor))));
                        }
                    }
                }
            }
            results.push(Some((p, name, None)));
        }
    }
    results.push(None);
    results
}

/// Matches the `propertyRe` group `\.(WC+)(?:\[(.+)\])?` at `start`.
///
/// The group must consume the rest of the string (it is anchored by `$`).
fn property_match(chars: &[char], start: usize) -> Option<(usize, String, Option<String>)> {
    let n = chars.len();
    if start >= n || chars[start] != '.' {
        return None;
    }
    let mut p = start + 1;
    while p < n && is_word_char(chars[p]) {
        p += 1;
    }
    if p == start + 1 {
        return None;
    }
    let name: String = chars[start + 1..p].iter().collect();

    // With accessor: `[` `.+` `]` `$`. The closing bracket must be the last
    // character and the accessor must be non-empty.
    if p < n && chars[p] == '[' && n >= p + 3 && chars[n - 1] == ']' {
        let accessor: String = chars[p + 1..n - 1].iter().collect();
        if !accessor.chars().any(is_js_line_terminator) {
            return Some((n, name, Some(accessor)));
        }
    }

    // Without accessor: the word run must reach the end of the string.
    if p == n {
        return Some((n, name, None));
    }
    None
}

/// The hand-written equivalent of the upstream `_trackRe` regex.
fn parse_track_name_inner(track_name: &str) -> Result<ParsedTrackName, PropertyBindingError> {
    let chars: Vec<char> = track_name.chars().collect();
    let n = chars.len();

    for dir_end in directory_ends(&chars) {
        for node_end in node_ends(&chars, dir_end) {
            let node_name = if node_end > dir_end {
                Some(chars[dir_end..node_end].iter().collect::<String>())
            } else {
                None
            };

            for object in object_alternatives(&chars, node_end) {
                let (object_end, object_name, object_index) = match &object {
                    Some((end, name, index)) => (*end, Some(name.clone()), index.clone()),
                    None => (node_end, None, None),
                };

                if let Some((prop_end, property_name, property_index)) =
                    property_match(&chars, object_end)
                {
                    if prop_end != n {
                        continue;
                    }
                    let mut result = ParsedTrackName {
                        node_name,
                        object_name,
                        object_index,
                        property_name,
                        property_index,
                    };

                    // `nodeName.lastIndexOf('.')`: split a supported object
                    // name off the end of the node name.
                    if let Some(node_name) = result.node_name.as_ref() {
                        if let Some(last_dot) = node_name.rfind('.') {
                            let candidate = &node_name[last_dot + 1..];
                            if SUPPORTED_OBJECT_NAMES.contains(&candidate) {
                                result.object_name = Some(candidate.to_string());
                                result.node_name = Some(node_name[..last_dot].to_string());
                            }
                        }
                    }

                    if result.property_name.is_empty() {
                        return Err(PropertyBindingError::MissingPropertyName(
                            track_name.to_string(),
                        ));
                    }
                    return Ok(result);
                }
            }
        }
    }

    Err(PropertyBindingError::UnparsableTrackName(
        track_name.to_string(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interpolant::InterpolationMode;

    const EPS: f32 = 1e-6;

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() <= EPS
    }

    fn approx_slice(actual: &[f32], expected: &[f32]) -> bool {
        actual.len() == expected.len() && actual.iter().zip(expected).all(|(a, b)| approx(*a, *b))
    }

    fn number_track(times: &[f32], values: &[f32]) -> NumberKeyframeTrack {
        NumberKeyframeTrack::new("test", times.to_vec(), values.to_vec())
    }

    fn evaluate_f32(track: &KeyframeTrack, time: f32) -> Vec<f32> {
        let value_size = track.value_size();
        let mut buffer = vec![0.0; value_size];
        track.evaluate(time, &mut buffer).expect("numeric track");
        buffer
    }

    // ------------------------------------------------------------------
    // Construction & validation
    // ------------------------------------------------------------------

    #[test]
    fn track_new_validates_value_size() {
        // times.len() * value_size == values.len()
        assert!(NumberKeyframeTrack::try_new("n", vec![0.0, 1.0], vec![0.0, 1.0]).is_ok());
        let err = NumberKeyframeTrack::try_new("n", vec![0.0, 1.0], vec![0.0]).unwrap_err();
        assert_eq!(
            err,
            KeyframeTrackError::ValueSizeMismatch(2, 1, "n".to_string())
        );

        assert!(QuaternionKeyframeTrack::try_new("q", vec![0.0], vec![0.0, 0.0, 0.0, 1.0]).is_ok());
        let err =
            QuaternionKeyframeTrack::try_new("q", vec![0.0], vec![0.0, 0.0, 0.0]).unwrap_err();
        assert_eq!(
            err,
            KeyframeTrackError::ValueSizeMismatch(4, 3, "q".to_string())
        );

        assert!(ColorKeyframeTrack::try_new("c", vec![0.0], vec![1.0, 0.0, 0.0]).is_ok());
        assert!(VectorKeyframeTrack::try_new("v", vec![0.0], vec![1.0, 2.0, 3.0]).is_ok());
        // Variable-size vector tracks accept any positive stride.
        assert!(VectorKeyframeTrack::try_new("v2", vec![0.0], vec![1.0, 2.0]).is_ok());

        assert!(BooleanKeyframeTrack::try_new("b", vec![0.0], vec![true]).is_ok());
        let err = BooleanKeyframeTrack::try_new("b", vec![0.0], vec![]).unwrap_err();
        assert_eq!(
            err,
            KeyframeTrackError::ValueSizeMismatch(1, 0, "b".to_string())
        );

        assert!(StringKeyframeTrack::try_new("s", vec![0.0], vec!["a".to_string()]).is_ok());
    }

    #[test]
    fn track_new_rejects_empty_times() {
        let err = NumberKeyframeTrack::try_new("empty", vec![], vec![]).unwrap_err();
        assert_eq!(err, KeyframeTrackError::NoKeyframes("empty".to_string()));
        let err = BooleanKeyframeTrack::try_new("empty", vec![], vec![]).unwrap_err();
        assert_eq!(err, KeyframeTrackError::NoKeyframes("empty".to_string()));
    }

    #[test]
    fn track_new_panics_on_invalid_input() {
        // The infallible constructor (upstream throws) panics on bad input.
        let track = NumberKeyframeTrack::new("n", vec![0.0, 1.0], vec![0.0, 1.0]);
        assert_eq!(track.times, vec![0.0, 1.0]);
        assert_eq!(track.values, vec![0.0, 1.0]);

        let result = std::panic::catch_unwind(|| {
            let _ = NumberKeyframeTrack::new("bad", vec![0.0], vec![0.0, 1.0]);
        });
        assert!(result.is_err());

        let result = std::panic::catch_unwind(|| {
            let _ = BooleanKeyframeTrack::new("bad", vec![], vec![]);
        });
        assert!(result.is_err());

        let result = std::panic::catch_unwind(|| {
            let _ = KeyframeTrack::new("bad", vec![0.0], vec![0.0], 2, InterpolateMode::Linear);
        });
        assert!(result.is_err());
    }

    #[test]
    fn keyframe_track_new_infers_variant() {
        let track = KeyframeTrack::new(
            "t",
            vec![0.0, 1.0],
            vec![0.0, 1.0],
            1,
            InterpolateMode::Linear,
        );
        assert!(matches!(track, KeyframeTrack::Number(_)));

        let track = KeyframeTrack::new(
            "t",
            vec![0.0],
            vec![0.0, 0.0, 0.0, 1.0],
            4,
            InterpolateMode::Linear,
        );
        assert!(matches!(track, KeyframeTrack::Quaternion(_)));

        let track = KeyframeTrack::new(
            "t",
            vec![0.0],
            vec![1.0, 0.0, 0.0],
            3,
            InterpolateMode::Linear,
        );
        assert!(matches!(track, KeyframeTrack::Color(_)));

        let track = KeyframeTrack::new("t", vec![0.0], vec![1.0, 2.0], 2, InterpolateMode::Linear);
        assert!(matches!(track, KeyframeTrack::Vector(_)));

        let err = KeyframeTrack::try_new("t", vec![0.0], vec![1.0], 2, InterpolateMode::Linear)
            .unwrap_err();
        assert_eq!(
            err,
            KeyframeTrackError::ValueSizeMismatch(2, 1, "t".to_string())
        );
        let err =
            KeyframeTrack::try_new("t", vec![], vec![], 1, InterpolateMode::Linear).unwrap_err();
        assert_eq!(err, KeyframeTrackError::NoKeyframes("t".to_string()));
    }

    #[test]
    fn track_value_type_names_and_default_interpolation() {
        assert_eq!(NumberKeyframeTrack::value_type_name(), "number");
        assert_eq!(QuaternionKeyframeTrack::value_type_name(), "quaternion");
        assert_eq!(VectorKeyframeTrack::value_type_name(), "vector");
        assert_eq!(ColorKeyframeTrack::value_type_name(), "color");
        assert_eq!(BooleanKeyframeTrack::value_type_name(), "bool");
        assert_eq!(StringKeyframeTrack::value_type_name(), "string");

        assert_eq!(
            NumberKeyframeTrack::default_interpolation(),
            InterpolateMode::Linear
        );
        assert_eq!(
            QuaternionKeyframeTrack::default_interpolation(),
            InterpolateMode::Linear
        );
        assert_eq!(
            BooleanKeyframeTrack::default_interpolation(),
            InterpolateMode::Discrete
        );
        assert_eq!(
            StringKeyframeTrack::default_interpolation(),
            InterpolateMode::Discrete
        );
    }

    #[test]
    fn track_interpolation_mode_roundtrip() {
        let modes = [
            InterpolateMode::Linear,
            InterpolateMode::Discrete,
            InterpolateMode::Cubic,
            InterpolateMode::CubicCentripetal,
            InterpolateMode::CubicChordal,
            InterpolateMode::CubicCatmullRom,
            InterpolateMode::Bezier,
        ];
        for mode in modes {
            assert_eq!(mode.to_string(), mode.as_str());
        }
        for mode in [
            InterpolateMode::Linear,
            InterpolateMode::Discrete,
            InterpolateMode::Cubic,
            InterpolateMode::Bezier,
        ] {
            assert_eq!(
                InterpolateMode::from_upstream(mode.as_upstream()),
                Some(mode)
            );
        }
        // The cubic variants are many-to-one with the upstream Smooth constant.
        for mode in [
            InterpolateMode::CubicCentripetal,
            InterpolateMode::CubicChordal,
            InterpolateMode::CubicCatmullRom,
        ] {
            assert_eq!(mode.as_upstream(), 2302);
            assert_eq!(
                InterpolateMode::from_upstream(mode.as_upstream()),
                Some(InterpolateMode::Cubic)
            );
        }
        assert_eq!(InterpolateMode::Linear.as_upstream(), 2301);
        assert_eq!(InterpolateMode::Discrete.as_upstream(), 2300);
        assert_eq!(InterpolateMode::Cubic.as_upstream(), 2302);
        assert_eq!(InterpolateMode::Bezier.as_upstream(), 2303);
        assert_eq!(InterpolateMode::from_upstream(0), None);
        assert!(InterpolateMode::Cubic.is_cubic());
        assert!(InterpolateMode::CubicCatmullRom.is_cubic());
        assert!(!InterpolateMode::Linear.is_cubic());
        assert!(!InterpolateMode::Discrete.is_cubic());
        assert!(!InterpolateMode::Bezier.is_cubic());
        assert_eq!(InterpolateMode::default(), InterpolateMode::Linear);
    }

    #[test]
    fn interpolate_mode_unified() {
        // `InterpolationMode` (interpolant module) is a type alias for
        // `InterpolateMode` (keyframe_track module): both names denote the
        // same type, so values are freely interchangeable.
        fn assert_same_type<T>(value: T) -> T {
            value
        }
        let mode: InterpolateMode = InterpolateMode::Cubic;
        let alias: InterpolationMode = mode;
        let back: InterpolateMode = assert_same_type(alias);
        assert_eq!(back, InterpolateMode::Cubic);

        // Both names expose the same variants and associated constants.
        assert_eq!(InterpolationMode::Linear, InterpolateMode::Linear);
        assert_eq!(InterpolationMode::Discrete, InterpolateMode::Discrete);
        assert_eq!(InterpolationMode::Cubic, InterpolateMode::Cubic);
        assert_eq!(InterpolationMode::Bezier, InterpolateMode::Bezier);
        assert_eq!(
            InterpolationMode::INTERPOLATE_SMOOTH,
            InterpolateMode::INTERPOLATE_SMOOTH
        );
        assert_eq!(
            InterpolationMode::from_u32(2302),
            InterpolateMode::from_upstream(2302)
        );

        // The factory is reachable through both names.
        let mut a = InterpolateMode::Cubic.create_interpolant(
            vec![0.0, 1.0],
            vec![0.0, 10.0],
            1,
        );
        let mut b = InterpolationMode::Cubic.create_interpolant(
            vec![0.0, 1.0],
            vec![0.0, 10.0],
            1,
        );
        assert_eq!(a.evaluate(0.5), b.evaluate(0.5));
    }

    // ------------------------------------------------------------------
    // Evaluation parity
    // ------------------------------------------------------------------

    #[test]
    fn number_track_evaluate() {
        let track = number_track(&[0.0, 1.0], &[0.0, 10.0]);
        assert_eq!(track.value_size(), 1);
        assert!(approx(
            evaluate_f32(&KeyframeTrack::Number(track.clone()), 0.0)[0],
            0.0
        ));
        assert!(approx(
            evaluate_f32(&KeyframeTrack::Number(track.clone()), 0.25)[0],
            2.5
        ));
        assert!(approx(
            evaluate_f32(&KeyframeTrack::Number(track.clone()), 0.5)[0],
            5.0
        ));
        assert!(approx(
            evaluate_f32(&KeyframeTrack::Number(track.clone()), 1.0)[0],
            10.0
        ));
        // Out-of-range clamps to the first / last sample.
        assert!(approx(
            evaluate_f32(&KeyframeTrack::Number(track.clone()), -1.0)[0],
            0.0
        ));
        assert!(approx(
            evaluate_f32(&KeyframeTrack::Number(track), 2.0)[0],
            10.0
        ));
    }

    #[test]
    fn quaternion_track_evaluate_slerp() {
        // Identity -> 90 degrees about Z.
        let track = QuaternionKeyframeTrack::new(
            "q",
            vec![0.0, 1.0],
            vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.707_106_78, 0.707_106_78],
        );
        let result = evaluate_f32(&KeyframeTrack::Quaternion(track), 0.5);
        // slerp(identity, q, 0.5) == 45 degrees about Z.
        assert!(approx(result[0], 0.0));
        assert!(approx(result[1], 0.0));
        assert!(approx(result[2], 0.382_683_43));
        assert!(approx(result[3], 0.923_879_5));
    }

    #[test]
    fn quaternion_track_evaluate_slerp_shortest_path() {
        // q1 is the negation of a 90 degree rotation about Z: the dot product
        // is negative, so slerpFlat must negate it and take the short way.
        let track = QuaternionKeyframeTrack::new(
            "q",
            vec![0.0, 1.0],
            vec![
                0.0,
                0.0,
                0.0,
                1.0, //
                0.0,
                0.0,
                -0.707_106_78,
                -0.707_106_78,
            ],
        );
        let result = evaluate_f32(&KeyframeTrack::Quaternion(track), 0.5);
        // Same midpoint as the non-negated track: 45 degrees about Z.
        assert!(approx(result[0], 0.0));
        assert!(approx(result[1], 0.0));
        assert!(approx(result[2], 0.382_683_43));
        assert!(approx(result[3], 0.923_879_5));
    }

    #[test]
    fn vector_track_evaluate() {
        let track =
            VectorKeyframeTrack::new("v", vec![0.0, 1.0], vec![0.0, 0.0, 0.0, 1.0, 2.0, 3.0]);
        let result = evaluate_f32(&KeyframeTrack::Vector(track), 0.5);
        assert!(approx_slice(&result, &[0.5, 1.0, 1.5]));
    }

    #[test]
    fn color_track_evaluate() {
        let track =
            ColorKeyframeTrack::new("c", vec![0.0, 1.0], vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
        let result = evaluate_f32(&KeyframeTrack::Color(track), 0.5);
        assert!(approx_slice(&result, &[0.5, 0.0, 0.5]));
    }

    #[test]
    fn boolean_track_evaluate() {
        let track = BooleanKeyframeTrack::new("b", vec![0.0, 1.0, 2.0], vec![true, false, true]);
        assert_eq!(track.value_size(), 1);
        assert!(track.evaluate(0.0));
        assert!(track.evaluate(0.5));
        assert!(!track.evaluate(1.0));
        assert!(!track.evaluate(1.5));
        assert!(track.evaluate(2.0));
        assert!(track.evaluate(3.0));
        assert!(track.evaluate(-1.0));
    }

    #[test]
    fn string_track_evaluate() {
        let track = StringKeyframeTrack::new(
            "s",
            vec![0.0, 1.0],
            vec!["hello".to_string(), "world".to_string()],
        );
        assert_eq!(track.evaluate(0.0), "hello");
        assert_eq!(track.evaluate(0.5), "hello");
        assert_eq!(track.evaluate(1.0), "world");
        assert_eq!(track.evaluate(2.0), "world");
    }

    #[test]
    fn track_evaluate_enum_dispatch() {
        let number = KeyframeTrack::Number(number_track(&[0.0, 1.0], &[0.0, 1.0]));
        assert!(approx(evaluate_f32(&number, 0.5)[0], 0.5));
        assert_eq!(number.evaluate_bool(0.5), None);
        assert_eq!(number.evaluate_string(0.5), None);

        let boolean = KeyframeTrack::Boolean(BooleanKeyframeTrack::new(
            "b",
            vec![0.0, 1.0],
            vec![true, false],
        ));
        assert_eq!(boolean.evaluate_bool(0.5), Some(true));
        assert!(boolean.evaluate(0.5, &mut [0.0]).is_err());

        let string = KeyframeTrack::String(StringKeyframeTrack::new(
            "s",
            vec![0.0, 1.0],
            vec!["a".to_string(), "b".to_string()],
        ));
        assert_eq!(string.evaluate_string(0.5), Some("a".to_string()));
    }

    #[test]
    fn track_evaluate_result_buffer_too_small() {
        let track = number_track(&[0.0, 1.0], &[0.0, 1.0]);
        let err = track.evaluate(0.5, &mut []).unwrap_err();
        assert_eq!(
            err,
            KeyframeTrackError::ResultBufferTooSmall {
                expected: 1,
                got: 0
            }
        );
    }

    // ------------------------------------------------------------------
    // Interpolation modes
    // ------------------------------------------------------------------

    #[test]
    fn track_interpolation_modes() {
        let times = vec![0.0, 1.0, 2.0];
        let values = vec![0.0, 1.0, 0.0];
        let modes = [
            InterpolateMode::Linear,
            InterpolateMode::Discrete,
            InterpolateMode::Cubic,
            InterpolateMode::CubicCentripetal,
            InterpolateMode::CubicChordal,
            InterpolateMode::CubicCatmullRom,
            InterpolateMode::Bezier,
        ];
        for mode in modes {
            let track = NumberKeyframeTrack::new("n", times.clone(), values.clone())
                .with_interpolation(mode);
            assert_eq!(track.get_interpolation(), mode);
            let mut interpolant = track.create_interpolant();
            let result = interpolant.evaluate(0.5).expect("numeric");
            assert_eq!(result.len(), 1);
            if mode == InterpolateMode::Discrete {
                assert!(approx(result[0], 0.0));
            } else if mode == InterpolateMode::Linear || mode == InterpolateMode::Bezier {
                // Linear interpolation; Bezier falls back to linear because no
                // bezier interpolant is provided.
                assert!(approx(result[0], 0.5));
            } else {
                // All cubic variants use the uniform Catmull-Rom spline.
                assert!(approx(result[0], 0.625));
            }
        }
    }

    #[test]
    fn track_create_interpolant() {
        let track = number_track(&[0.0, 1.0], &[0.0, 10.0]);
        let mut interpolant = track.create_interpolant();
        assert!(interpolant.is_numeric());
        assert!(!interpolant.is_boolean());
        assert!(!interpolant.is_string());
        assert_eq!(interpolant.value_size(), 1);
        assert!(approx(interpolant.evaluate(0.5).unwrap()[0], 5.0));

        let boolean = BooleanKeyframeTrack::new("b", vec![0.0, 1.0], vec![true, false]);
        let mut interpolant = boolean.create_interpolant();
        assert!(interpolant.is_boolean());
        assert_eq!(interpolant.evaluate_bool(0.5), Some(true));
        assert_eq!(interpolant.evaluate(0.5), None);

        let string =
            StringKeyframeTrack::new("s", vec![0.0, 1.0], vec!["a".to_string(), "b".to_string()]);
        let mut interpolant = string.create_interpolant();
        assert!(interpolant.is_string());
        assert_eq!(interpolant.evaluate_string(0.5), Some("a"));
        assert_eq!(interpolant.evaluate_bool(0.5), None);
    }

    #[test]
    fn quaternion_track_cubic_falls_back_to_slerp() {
        // Upstream QuaternionKeyframeTrack has no Smooth factory: Cubic falls
        // back to the default Linear (QuaternionLinearInterpolant).
        let track = QuaternionKeyframeTrack::new(
            "q",
            vec![0.0, 1.0],
            vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.707_106_78, 0.707_106_78],
        )
        .with_interpolation(InterpolateMode::Cubic);
        let result = evaluate_f32(&KeyframeTrack::Quaternion(track), 0.5);
        assert!(approx(result[2], 0.382_683_43));
        assert!(approx(result[3], 0.923_879_5));
    }

    #[test]
    fn discrete_interpolant_holds_previous_value() {
        let track = number_track(&[0.0, 1.0, 2.0], &[10.0, 20.0, 30.0])
            .with_interpolation(InterpolateMode::Discrete);
        let mut interpolant = track.create_interpolant();
        assert!(approx(interpolant.evaluate(0.0).unwrap()[0], 10.0));
        assert!(approx(interpolant.evaluate(0.999).unwrap()[0], 10.0));
        assert!(approx(interpolant.evaluate(1.0).unwrap()[0], 20.0));
        assert!(approx(interpolant.evaluate(1.999).unwrap()[0], 20.0));
        assert!(approx(interpolant.evaluate(2.0).unwrap()[0], 30.0));
        assert!(approx(interpolant.evaluate(3.0).unwrap()[0], 30.0));
    }

    #[test]
    fn interpolant_out_of_range_clamps() {
        let track = number_track(&[1.0, 2.0], &[5.0, 6.0]);
        let mut interpolant = track.create_interpolant();
        assert!(approx(interpolant.evaluate(0.0).unwrap()[0], 5.0));
        assert!(approx(interpolant.evaluate(1.0).unwrap()[0], 5.0));
        assert!(approx(interpolant.evaluate(2.0).unwrap()[0], 6.0));
        assert!(approx(interpolant.evaluate(3.0).unwrap()[0], 6.0));
    }

    #[test]
    fn interpolant_single_keyframe() {
        let track = number_track(&[0.0], &[42.0]);
        let mut interpolant = track.create_interpolant();
        assert!(approx(interpolant.evaluate(-1.0).unwrap()[0], 42.0));
        assert!(approx(interpolant.evaluate(0.0).unwrap()[0], 42.0));
        assert!(approx(interpolant.evaluate(1.0).unwrap()[0], 42.0));
    }

    #[test]
    fn interpolant_duplicate_times() {
        let track = number_track(&[0.0, 0.0, 1.0], &[0.0, 1.0, 2.0]);
        let mut interpolant = track.create_interpolant();
        // t = 0 resolves to the last duplicate interval.
        assert!(approx(interpolant.evaluate(0.0).unwrap()[0], 1.0));
        assert!(approx(interpolant.evaluate(0.5).unwrap()[0], 1.5));
    }

    #[test]
    fn cubic_interpolant_parity() {
        // Hard-coded from upstream CubicInterpolant with zero-curvature endings:
        // times [0,1,2], values [0,1,0] -> f(0.5) = 0.625.
        let track = number_track(&[0.0, 1.0, 2.0], &[0.0, 1.0, 0.0])
            .with_interpolation(InterpolateMode::Cubic);
        let mut interpolant = track.create_interpolant();
        assert!(approx(interpolant.evaluate(0.5).unwrap()[0], 0.625));
        // Endpoints are exact.
        assert!(approx(interpolant.evaluate(0.0).unwrap()[0], 0.0));
        assert!(approx(interpolant.evaluate(1.0).unwrap()[0], 1.0));
        assert!(approx(interpolant.evaluate(2.0).unwrap()[0], 0.0));
    }

    #[test]
    fn quaternion_slerp_parity() {
        // 90 degree rotation about Z, sampled at t = 0.25.
        let track = QuaternionKeyframeTrack::new(
            "q",
            vec![0.0, 1.0],
            vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.707_106_78, 0.707_106_78],
        );
        let result = evaluate_f32(&KeyframeTrack::Quaternion(track), 0.25);
        let angle = 0.25 * std::f32::consts::FRAC_PI_2;
        assert!(approx(result[2], (angle / 2.0).sin()));
        assert!(approx(result[3], (angle / 2.0).cos()));
    }

    // ------------------------------------------------------------------
    // shift / scale / trim / optimize / sort
    // ------------------------------------------------------------------

    #[test]
    fn track_shift_and_scale() {
        let mut track = number_track(&[0.0, 1.0, 2.0], &[0.0, 1.0, 2.0]);
        track.shift(1.0);
        assert_eq!(track.times, vec![1.0, 2.0, 3.0]);
        track.scale(2.0);
        assert_eq!(track.times, vec![2.0, 4.0, 6.0]);
        // No-op shifts/scales leave the times untouched.
        track.shift(0.0);
        track.scale(1.0);
        assert_eq!(track.times, vec![2.0, 4.0, 6.0]);
    }

    #[test]
    fn track_trim() {
        let mut track = number_track(&[-1.0, 0.0, 1.0, 2.0, 3.0], &[-1.0, 0.0, 1.0, 2.0, 3.0]);
        track.trim(0.0, 2.0);
        assert_eq!(track.times, vec![0.0, 1.0, 2.0]);
        assert_eq!(track.values, vec![0.0, 1.0, 2.0]);

        // Trimming everything keeps at least one keyframe.
        let mut track = number_track(&[0.0, 1.0, 2.0], &[0.0, 1.0, 2.0]);
        track.trim(10.0, 20.0);
        assert_eq!(track.times.len(), 1);
        assert_eq!(track.times[0], 2.0);

        let mut track = number_track(&[0.0, 1.0, 2.0], &[0.0, 1.0, 2.0]);
        track.trim(-10.0, -5.0);
        assert_eq!(track.times.len(), 1);
        assert_eq!(track.times[0], 0.0);
    }

    #[test]
    fn track_optimize_removes_equivalent_keys() {
        // (0,0,0,0,1,1,1,0,0,0,0,0,0,0) -> (0,0,1,1,0,0)
        let times: Vec<f32> = (0..14).map(|i| i as f32 * 0.1).collect();
        let values: Vec<f32> = vec![
            0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let mut track = number_track(&times, &values);
        track.optimize();
        assert_eq!(track.times.len(), 6);
        assert_eq!(track.values, vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0]);
        // The first and last keyframes are always preserved.
        assert_eq!(track.times[0], times[0]);
        assert_eq!(track.times[5], times[13]);
    }

    #[test]
    fn track_optimize_keeps_all_keys_for_cubic() {
        let times = vec![0.0, 0.1, 0.2, 0.3];
        let values = vec![0.0, 0.0, 0.0, 0.0];
        let mut track = number_track(&times, &values).with_interpolation(InterpolateMode::Cubic);
        track.optimize();
        assert_eq!(track.times.len(), 4);
    }

    #[test]
    fn track_optimize_single_keyframe() {
        let mut track = number_track(&[0.0], &[1.0]);
        track.optimize();
        assert_eq!(track.times, vec![0.0]);
        assert_eq!(track.values, vec![1.0]);
    }

    #[test]
    fn track_times_sorted() {
        let mut track = number_track(&[2.0, 0.0, 1.0], &[20.0, 0.0, 10.0]);
        track.sort_keyframes();
        assert_eq!(track.times, vec![0.0, 1.0, 2.0]);
        assert_eq!(track.values, vec![0.0, 10.0, 20.0]);

        // Stable sort: equal times keep their relative order.
        let mut track = number_track(&[1.0, 0.0, 1.0], &[1.0, 0.0, 2.0]);
        track.sort_keyframes();
        assert_eq!(track.times, vec![0.0, 1.0, 1.0]);
        assert_eq!(track.values, vec![0.0, 1.0, 2.0]);
    }

    #[test]
    fn track_sort_keyframes_vector_stride() {
        let mut track =
            VectorKeyframeTrack::new("v", vec![2.0, 0.0], vec![20.0, 21.0, 22.0, 0.0, 1.0, 2.0]);
        track.sort_keyframes();
        assert_eq!(track.times, vec![0.0, 2.0]);
        assert_eq!(track.values, vec![0.0, 1.0, 2.0, 20.0, 21.0, 22.0]);
    }

    #[test]
    fn track_validate() {
        assert!(number_track(&[0.0, 1.0], &[0.0, 1.0]).validate());
        assert!(!number_track(&[1.0, 0.0], &[0.0, 1.0]).validate());
        assert!(!number_track(&[0.0, f32::NAN], &[0.0, 1.0]).validate());
        assert!(!number_track(&[0.0, 1.0], &[0.0, f32::NAN]).validate());
        assert!(BooleanKeyframeTrack::new("b", vec![0.0, 1.0], vec![true, false]).validate());
        assert!(!BooleanKeyframeTrack::new("b", vec![1.0, 0.0], vec![true, false]).validate());
    }

    #[test]
    fn track_clone_is_deep() {
        let track = number_track(&[0.0, 1.0], &[0.0, 1.0]);
        let mut clone = track.clone();
        clone.times[0] = 5.0;
        assert_eq!(track.times[0], 0.0);
        assert_eq!(clone.times[0], 5.0);
    }

    #[test]
    fn track_enum_accessors() {
        let mut track = KeyframeTrack::Number(number_track(&[0.0, 1.0], &[0.0, 1.0]));
        assert_eq!(track.name(), "test");
        assert_eq!(track.times(), &[0.0, 1.0]);
        assert_eq!(track.len(), 2);
        assert!(!track.is_empty());
        assert_eq!(track.value_size(), 1);
        assert_eq!(track.value_type_name(), "number");
        assert_eq!(track.interpolation(), InterpolateMode::Linear);
        assert!(track.is_numeric());
        assert_eq!(track.values_f32(), Some(&[0.0, 1.0][..]));
        assert_eq!(track.values_bool(), None);
        assert_eq!(track.values_string(), None);
        assert!(track.as_number().is_some());
        assert!(track.as_quaternion().is_none());
        assert!(track.as_vector().is_none());
        assert!(track.as_color().is_none());
        assert!(track.as_boolean().is_none());
        assert!(track.as_string().is_none());

        track.set_interpolation(InterpolateMode::Discrete);
        assert_eq!(track.get_interpolation(), InterpolateMode::Discrete);
    }

    #[test]
    fn track_enum_shift_scale_trim_optimize_sort() {
        let mut track = KeyframeTrack::Number(number_track(&[0.0, 1.0, 2.0], &[0.0, 1.0, 2.0]));
        track.shift(1.0);
        assert_eq!(track.times(), &[1.0, 2.0, 3.0]);
        track.scale(0.5);
        assert_eq!(track.times(), &[0.5, 1.0, 1.5]);
        track.trim(0.5, 1.0);
        assert_eq!(track.times(), &[0.5, 1.0]);
        track.optimize();
        track.sort_keyframes();
        assert!(track.validate());
    }

    #[test]
    fn track_subclip() {
        let track = number_track(&[0.0, 1.0, 2.0, 3.0], &[0.0, 1.0, 2.0, 3.0]);
        let sub = KeyframeTrack::Number(track)
            .subclip(1.0, 3.0, 1.0)
            .expect("subclip");
        assert_eq!(sub.times(), &[1.0, 2.0]);
        assert_eq!(sub.values_f32(), Some(&[1.0, 2.0][..]));

        let track = number_track(&[0.0, 1.0], &[0.0, 1.0]);
        assert!(
            KeyframeTrack::Number(track)
                .subclip(5.0, 6.0, 1.0)
                .is_none()
        );
    }

    // ------------------------------------------------------------------
    // PropertyBinding
    // ------------------------------------------------------------------

    #[test]
    fn property_binding_parse() {
        let parsed = PropertyBinding::parse_track_name(".rotation[y]");
        assert_eq!(parsed.node_name, None);
        assert_eq!(parsed.object_name, None);
        assert_eq!(parsed.object_index, None);
        assert_eq!(parsed.property_name, "rotation");
        assert_eq!(parsed.property_index, Some("y".to_string()));

        let parsed = PropertyBinding::parse_track_name("scale.x");
        assert_eq!(parsed.node_name, Some("scale".to_string()));
        assert_eq!(parsed.property_name, "x");
        assert_eq!(parsed.property_index, None);

        let parsed = PropertyBinding::parse_track_name("node.position");
        assert_eq!(parsed.node_name, Some("node".to_string()));
        assert_eq!(parsed.property_name, "position");

        let parsed = PropertyBinding::parse_track_name(".bones[Armature.DEF_cog].position");
        assert_eq!(parsed.node_name, None);
        assert_eq!(parsed.object_name, Some("bones".to_string()));
        assert_eq!(parsed.object_index, Some("Armature.DEF_cog".to_string()));
        assert_eq!(parsed.property_name, "position");

        let parsed = PropertyBinding::parse_track_name(
            "scene:helium_balloon_model:helium_balloon_model.position",
        );
        assert_eq!(parsed.node_name, Some("helium_balloon_model".to_string()));
        assert_eq!(parsed.property_name, "position");

        let parsed = PropertyBinding::parse_track_name("uuid.property[accessor]");
        assert_eq!(parsed.node_name, Some("uuid".to_string()));
        assert_eq!(parsed.property_name, "property");
        assert_eq!(parsed.property_index, Some("accessor".to_string()));

        let parsed = PropertyBinding::parse_track_name("parentName/nodeName.property");
        assert_eq!(parsed.node_name, Some("nodeName".to_string()));
        assert_eq!(parsed.property_name, "property");

        let parsed = PropertyBinding::parse_track_name("nodeName.material.property[accessor]");
        assert_eq!(parsed.node_name, Some("nodeName".to_string()));
        assert_eq!(parsed.object_name, Some("material".to_string()));
        assert_eq!(parsed.property_name, "property");
        assert_eq!(parsed.property_index, Some("accessor".to_string()));

        let parsed = PropertyBinding::parse_track_name("nodeName.property[accessor]");
        assert_eq!(parsed.node_name, Some("nodeName".to_string()));
        assert_eq!(parsed.object_name, None);
        assert_eq!(parsed.property_name, "property");
        assert_eq!(parsed.property_index, Some("accessor".to_string()));

        let parsed = PropertyBinding::parse_track_name("node.material.color");
        assert_eq!(parsed.node_name, Some("node".to_string()));
        assert_eq!(parsed.object_name, Some("material".to_string()));
        assert_eq!(parsed.property_name, "color");
    }

    #[test]
    fn property_binding_parse_errors() {
        // Upstream quirk: a bare property name has no leading dot and does not
        // match the track-name grammar.
        assert_eq!(
            PropertyBinding::try_parse_track_name("position"),
            Err(PropertyBindingError::UnparsableTrackName(
                "position".to_string()
            ))
        );
        assert_eq!(
            PropertyBinding::try_parse_track_name(""),
            Err(PropertyBindingError::UnparsableTrackName(String::new()))
        );
        assert_eq!(
            PropertyBinding::try_parse_track_name("."),
            Err(PropertyBindingError::UnparsableTrackName(".".to_string()))
        );
        assert_eq!(
            PropertyBinding::try_parse_track_name("a["),
            Err(PropertyBindingError::UnparsableTrackName("a[".to_string()))
        );
        // A leading dot is a valid (root-node) node name upstream.
        let parsed = PropertyBinding::parse_track_name(".a.b.c.d.e");
        assert_eq!(parsed.node_name, Some(".a.b.c.d".to_string()));
        assert_eq!(parsed.property_name, "e");
    }

    #[test]
    fn property_binding_struct() {
        let mut binding = PropertyBinding::new("node.position").expect("binding");
        assert_eq!(binding.path, "node.position");
        assert_eq!(binding.parsed_path.property_name, "position");
        assert_eq!(binding.binding_type, BindingType::Direct);
        assert_eq!(binding.versioning, Versioning::None);
        assert!(!binding.is_bound());

        let root = ObjectHandle::NULL;
        binding = PropertyBinding::create(Some(root), "node.position").expect("binding");
        assert_eq!(binding.root_node, Some(root));
        let _ = binding.bind(root);
        assert!(binding.is_bound());
        binding.get_value(&mut [0.0; 4], 0);
        binding.set_value(&[1.0, 2.0, 3.0, 4.0], 0);
        binding.unbind();
        assert!(!binding.is_bound());

        let binding = PropertyBinding::parse("node.position");
        assert_eq!(binding.parsed_path.property_name, "position");
    }

    #[test]
    fn property_binding_sanitize_node_name() {
        assert_eq!(
            PropertyBinding::sanitize_node_name("Armature.DEF_cog"),
            "ArmatureDEF_cog"
        );
        assert_eq!(PropertyBinding::sanitize_node_name("my node"), "my_node");
        assert_eq!(PropertyBinding::sanitize_node_name("a[b]/c:d"), "abcd");
        assert_eq!(PropertyBinding::sanitize_node_name("tab\there"), "tab_here");
        assert_eq!(PropertyBinding::sanitize_node_name(""), "");
    }

    #[test]
    fn property_binding_parsed_default() {
        let parsed = ParsedTrackName::default();
        assert_eq!(parsed.node_name, None);
        assert_eq!(parsed.property_name, "");
    }
}
