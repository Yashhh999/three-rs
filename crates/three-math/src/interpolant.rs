//! Interpolants over parametric samples.
//!
//! 1:1 port of Three.js r188
//! [`src/math/interpolants`](https://github.com/mrdoob/three.js/tree/dev/src/math/interpolants)
//! and [`Interpolant.js`](https://github.com/mrdoob/three.js/blob/dev/src/math/Interpolant.js).
//!
//! The parameter domain is one dimensional (typically time or a path along a
//! curve). Sample values can have any dimensionality (`value_size` is the
//! stride). The base [`Interpolant`] trait provides the interval seek in a
//! Template Method pattern, deferring the actual interpolation to the
//! `interpolate` hook of each derived struct.
//!
//! Time complexity is O(1) for linear access crossing at most two points and
//! O(log N) for random access, where N is the number of positions.
//!
//! ## Rust shape
//!
//! Upstream is a class hierarchy (`Interpolant` → `LinearInterpolant`, ...).
//! Rust models this with:
//!
//! * [`InterpolantBase`] — the shared storage (`parameter_positions`,
//!   `sample_values`, `result_buffer`, `value_size`, `cached_index`,
//!   `settings`) plus the interval-seeking algorithm.
//! * [`Interpolant`] — the trait. Its `evaluate` method is the template method;
//!   `interpolate` and `interval_changed` are the overridable hooks.
//! * [`LinearInterpolant`], [`CubicInterpolant`], [`DiscreteInterpolant`] and
//!   [`QuaternionLinearInterpolant`] — the concrete strategies.
//!
//! Every concrete type also has inherent delegating methods, so the trait does
//! not need to be imported to call `evaluate`.
//!
//! ```
//! use three_math::{Interpolant, LinearInterpolant};
//!
//! let mut interpolant = LinearInterpolant::new(
//!     vec![0.0, 1.0, 2.0],
//!     vec![0.0, 10.0, 20.0],
//!     1,
//! );
//! assert_eq!(interpolant.evaluate(0.5), &[5.0]);
//! assert_eq!(interpolant.evaluate(1.5), &[15.0]);
//! assert_eq!(interpolant.evaluate(-1.0), &[0.0]);
//! assert_eq!(interpolant.evaluate(3.0), &[20.0]);
//! ```
//!
//! ## Out-of-range reads
//!
//! The JavaScript implementation reads past the end of a `TypedArray` and gets
//! `undefined`, which propagates as `NaN` through the arithmetic. This port
//! mirrors that: out-of-range sample reads return `f32::NAN` instead of
//! panicking.
//!
//! The test fixtures below quote the JavaScript reference values verbatim, so
//! the `unreadable_literal` lint is allowed for this module.
#![allow(
    clippy::unreadable_literal,
    clippy::excessive_precision,
    clippy::float_cmp,
    clippy::neg_cmp_op_on_partial_ord
)]

use std::fmt::Debug;

/// Cubic-spline ending mode (upstream `ZeroCurvatureEnding`, `ZeroSlopeEnding`,
/// `WrapAroundEnding`).
///
/// The discriminants are dense (`0`, `1`, `2`) so that the type is
/// `bytemuck::Zeroable`; the upstream numeric constants (`2400`, `2401`,
/// `2402`) are exposed as associated constants for reference.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum Ending {
    /// Natural spline: `f''(t0) = 0` / `f''(tN) = 0` (upstream `2400`).
    #[default]
    ZeroCurvature = 0,
    /// Zero slope: `f'(t0) = 0` / `f'(tN) = 0` (upstream `2401`).
    ZeroSlope = 1,
    /// Wrap around: use the other end of the curve (upstream `2402`).
    WrapAround = 2,
}

#[allow(unsafe_code)]
// SAFETY: `Ending` is a `#[repr(u16)]` fieldless enum and discriminant `0`
// (`ZeroCurvature`) is a valid value, so an all-zero bit pattern is valid.
unsafe impl bytemuck::Zeroable for Ending {}

impl Ending {
    /// Upstream `ZeroCurvatureEnding` (`2400`).
    pub const ZERO_CURVATURE_ENDING: u16 = 2400;
    /// Upstream `ZeroSlopeEnding` (`2401`).
    pub const ZERO_SLOPE_ENDING: u16 = 2401;
    /// Upstream `WrapAroundEnding` (`2402`).
    pub const WRAP_AROUND_ENDING: u16 = 2402;

    /// Returns the upstream constant name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Ending::ZeroCurvature => "ZeroCurvatureEnding",
            Ending::ZeroSlope => "ZeroSlopeEnding",
            Ending::WrapAround => "WrapAroundEnding",
        }
    }
}

/// Interpolation settings (upstream `Interpolant.settings`).
///
/// When `None`, the interpolant falls back to its `DefaultSettings_`
/// (zero-curvature endings for [`CubicInterpolant`]).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InterpolantSettings {
    /// Ending mode used before the first sample.
    pub ending_start: Ending,
    /// Ending mode used after the last sample.
    pub ending_end: Ending,
}

#[allow(unsafe_code)]
// SAFETY: Both fields are `Ending`, a zero-discriminant `#[repr(u16)]` enum, so
// an all-zero `InterpolantSettings` is valid.
unsafe impl bytemuck::Zeroable for InterpolantSettings {}

/// The result of the interval seek performed by [`InterpolantBase::seek`].
#[derive(Clone, Copy, Debug, PartialEq)]
enum Seek {
    /// A regular interval `[t0, t1]` containing `t`, with index `i1`.
    Interval { i1: usize, t0: f32, t1: f32 },
    /// A boundary case: copy sample `index` into the result buffer.
    CopySample { index: isize },
}

/// Shared storage and interval-seeking logic (upstream `Interpolant`).
///
/// Construct this directly only when you need the base behaviour; normally use
/// one of the concrete interpolants.
#[derive(Clone, Debug)]
pub struct InterpolantBase {
    parameter_positions: Vec<f32>,
    sample_values: Vec<f32>,
    result_buffer: Vec<f32>,
    value_size: usize,
    cached_index: usize,
    settings: Option<InterpolantSettings>,
    default_settings: InterpolantSettings,
}

impl InterpolantBase {
    /// Builds a base interpolant with a zero-initialized result buffer of
    /// `value_size` elements (upstream `new sampleValues.constructor(sampleSize)`).
    pub fn new(parameter_positions: Vec<f32>, sample_values: Vec<f32>, value_size: usize) -> Self {
        Self::with_result_buffer(
            parameter_positions,
            sample_values,
            value_size,
            vec![0.0; value_size],
        )
    }

    /// Builds a base interpolant with an explicit result buffer
    /// (upstream `resultBuffer !== undefined ? resultBuffer : ...`).
    pub fn with_result_buffer(
        parameter_positions: Vec<f32>,
        sample_values: Vec<f32>,
        value_size: usize,
        result_buffer: Vec<f32>,
    ) -> Self {
        Self {
            parameter_positions,
            sample_values,
            result_buffer,
            value_size,
            cached_index: 0,
            settings: None,
            default_settings: InterpolantSettings::default(),
        }
    }

    /// Returns the ascending parameter positions.
    #[must_use]
    pub fn parameter_positions(&self) -> &[f32] {
        &self.parameter_positions
    }

    /// Returns the flat sample values (stride `value_size`).
    #[must_use]
    pub fn sample_values(&self) -> &[f32] {
        &self.sample_values
    }

    /// Returns the result buffer.
    #[must_use]
    pub fn result_buffer(&self) -> &[f32] {
        &self.result_buffer
    }

    /// Returns the value size (stride).
    #[must_use]
    pub const fn value_size(&self) -> usize {
        self.value_size
    }

    /// Returns the cached interval index.
    #[must_use]
    pub const fn cached_index(&self) -> usize {
        self.cached_index
    }

    /// Returns the explicit settings, if any.
    #[must_use]
    pub const fn settings(&self) -> Option<InterpolantSettings> {
        self.settings
    }

    /// Returns the default settings.
    #[must_use]
    pub const fn default_settings(&self) -> InterpolantSettings {
        self.default_settings
    }

    /// Returns the resolved settings (`settings` or `default_settings`).
    #[must_use]
    pub const fn get_settings(&self) -> InterpolantSettings {
        match self.settings {
            Some(settings) => settings,
            None => self.default_settings,
        }
    }

    /// Sets the explicit settings (`None` restores the defaults).
    pub fn set_settings(&mut self, settings: Option<InterpolantSettings>) {
        self.settings = settings;
    }

    /// Sets the default settings.
    pub fn set_default_settings(&mut self, settings: InterpolantSettings) {
        self.default_settings = settings;
    }

    /// Sets the cached interval index.
    pub fn set_cached_index(&mut self, index: usize) {
        self.cached_index = index;
    }

    /// Copies sample `index` into the result buffer (upstream
    /// `copySampleValue_`).
    ///
    /// Out-of-range reads produce `NaN`, mirroring JavaScript `undefined`.
    pub fn copy_sample_value(&mut self, index: usize) -> &[f32] {
        self.copy_sample_value_at(index as isize)
    }

    /// Copies sample `index` (possibly negative) into the result buffer.
    pub fn copy_sample_value_at(&mut self, index: isize) -> &[f32] {
        let stride = self.value_size;
        // Saturating arithmetic mirrors JavaScript's out-of-range `undefined`
        // reads without panicking on overflow in debug builds.
        let offset = index.saturating_mul(stride as isize);
        for (i, slot) in self.result_buffer.iter_mut().enumerate() {
            *slot = read(&self.sample_values, offset.saturating_add(i as isize));
        }
        &self.result_buffer
    }

    /// The interval seek of upstream `Interpolant.evaluate`.
    ///
    /// Implements the exact linear-scan / binary-search / boundary-clamping
    /// algorithm, including the `undefined`-aware comparisons.
    fn seek(&mut self, t: f32) -> Seek {
        let pp = &self.parameter_positions;
        let len = pp.len();
        let mut i1: isize = self.cached_index as isize;
        let mut t1 = at(pp, i1);
        let mut t0 = at(pp, i1 - 1);
        let mut right: isize;

        'seek: {
            'linear_scan: {
                'forward_scan: {
                    // forward_scan: if ( ! ( t < t1 ) )
                    if !(t < t1.unwrap_or(f32::NAN)) {
                        let give_up_at = i1 + 2;
                        loop {
                            if t1.is_none() {
                                if t < t0.unwrap_or(f32::NAN) {
                                    break 'forward_scan;
                                }
                                // after end
                                let i1 = len;
                                self.cached_index = i1;
                                return Seek::CopySample {
                                    index: i1 as isize - 1,
                                };
                            }
                            if i1 == give_up_at {
                                break;
                            }
                            t0 = t1;
                            i1 += 1;
                            t1 = at(pp, i1);
                            if t < t1.unwrap_or(f32::NAN) {
                                // we have arrived at the sought interval
                                break 'seek;
                            }
                        }
                        // prepare binary search on the right side of the index
                        right = len as isize;
                        break 'linear_scan;
                    }
                }

                // if ( ! ( t >= t0 ) )
                if !(t >= t0.unwrap_or(f32::NAN)) {
                    // looping?
                    let t1global = at(pp, 1);
                    if t < t1global.unwrap_or(f32::NAN) {
                        i1 = 2; // + 1, using the scan for the details
                        t0 = t1global;
                    }

                    // linear reverse scan
                    let give_up_at = i1 - 2;
                    loop {
                        if t0.is_none() {
                            // before start
                            self.cached_index = 0;
                            return Seek::CopySample { index: 0 };
                        }
                        if i1 == give_up_at {
                            break;
                        }
                        t1 = t0;
                        i1 -= 1;
                        t0 = at(pp, i1 - 1);
                        if t >= t0.unwrap_or(f32::NAN) {
                            // we have arrived at the sought interval
                            break 'seek;
                        }
                    }

                    // prepare binary search on the left side of the index
                    right = i1;
                    i1 = 0;
                    break 'linear_scan;
                }

                // the interval is valid
                break 'seek;
            }

            // binary search
            while i1 < right {
                let mid = ((i1 + right) as usize) >> 1;
                if t < pp[mid] {
                    right = mid as isize;
                } else {
                    i1 = mid as isize + 1;
                }
            }
            t1 = at(pp, i1);
            t0 = at(pp, i1 - 1);

            // check boundary cases, again
            if t0.is_none() {
                self.cached_index = 0;
                return Seek::CopySample { index: 0 };
            }
            if t1.is_none() {
                let i1 = len;
                self.cached_index = i1;
                return Seek::CopySample {
                    index: i1 as isize - 1,
                };
            }
        }

        // validate_interval tail. Every `None` boundary case returned early,
        // so `t0` and `t1` are always `Some` here; `unwrap_or` keeps the code
        // panic-free without an `unwrap()`.
        let i1 = i1 as usize;
        self.cached_index = i1;
        Seek::Interval {
            i1,
            t0: t0.unwrap_or(f32::NAN),
            t1: t1.unwrap_or(f32::NAN),
        }
    }
}

/// The interpolant interface (upstream abstract class `Interpolant`).
///
/// `evaluate` is the template method: it performs the interval seek, calls
/// [`interval_changed`](Self::interval_changed) and then
/// [`interpolate`](Self::interpolate).
pub trait Interpolant: Debug {
    /// Returns the shared base storage.
    fn base(&self) -> &InterpolantBase;

    /// Returns the shared base storage mutably.
    fn base_mut(&mut self) -> &mut InterpolantBase;

    /// Interpolates between the samples at `i1 - 1` and `i1` and writes the
    /// result to the result buffer (upstream `interpolate_`).
    ///
    /// Implementations shall return `self.base_mut().result_buffer()`.
    fn interpolate(&mut self, i1: usize, t0: f32, t: f32, t1: f32) -> &[f32];

    /// Optional hook executed when the interval has changed
    /// (upstream `intervalChanged_`). Default: no-op.
    fn interval_changed(&mut self, _i1: usize, _t0: f32, _t1: f32) {}

    /// Evaluates the interpolant at position `t` and returns the result buffer
    /// (upstream `evaluate`).
    fn evaluate(&mut self, t: f32) -> &[f32] {
        let seek = self.base_mut().seek(t);
        match seek {
            Seek::CopySample { index } => self.base_mut().copy_sample_value_at(index),
            Seek::Interval { i1, t0, t1 } => {
                self.base_mut().set_cached_index(i1);
                self.interval_changed(i1, t0, t1);
                self.interpolate(i1, t0, t, t1)
            }
        }
    }

    /// Copies sample `index` into the result buffer
    /// (upstream `copySampleValue_`).
    fn copy_sample_value(&mut self, index: usize) -> &[f32] {
        self.base_mut().copy_sample_value(index)
    }

    /// Returns the ascending parameter positions.
    fn parameter_positions(&self) -> &[f32] {
        self.base().parameter_positions()
    }

    /// Returns the flat sample values.
    fn sample_values(&self) -> &[f32] {
        self.base().sample_values()
    }

    /// Returns the result buffer.
    fn result_buffer(&self) -> &[f32] {
        self.base().result_buffer()
    }

    /// Returns the value size (stride).
    fn value_size(&self) -> usize {
        self.base().value_size()
    }

    /// Returns the cached interval index.
    fn cached_index(&self) -> usize {
        self.base().cached_index()
    }

    /// Returns the resolved interpolation settings.
    fn get_settings(&self) -> InterpolantSettings {
        self.base().get_settings()
    }

    /// Sets the explicit interpolation settings.
    fn set_settings(&mut self, settings: Option<InterpolantSettings>) {
        self.base_mut().set_settings(settings);
    }
}

/// Generates the inherent delegating methods for a concrete interpolant.
///
/// This keeps the trait import optional: `interpolant.evaluate(t)` works with
/// or without `use three_math::Interpolant;`.
macro_rules! interpolant_inherent_methods {
    ($ty:ident) => {
        impl $ty {
            /// Evaluates the interpolant at `t` (see [`Interpolant::evaluate`]).
            pub fn evaluate(&mut self, t: f32) -> &[f32] {
                Interpolant::evaluate(self, t)
            }

            /// Copies sample `index` into the result buffer
            /// (see [`Interpolant::copy_sample_value`]).
            pub fn copy_sample_value(&mut self, index: usize) -> &[f32] {
                Interpolant::copy_sample_value(self, index)
            }

            /// Returns the ascending parameter positions.
            pub fn parameter_positions(&self) -> &[f32] {
                Interpolant::parameter_positions(self)
            }

            /// Returns the flat sample values.
            pub fn sample_values(&self) -> &[f32] {
                Interpolant::sample_values(self)
            }

            /// Returns the result buffer.
            pub fn result_buffer(&self) -> &[f32] {
                Interpolant::result_buffer(self)
            }

            /// Returns the value size (stride).
            pub fn value_size(&self) -> usize {
                Interpolant::value_size(self)
            }

            /// Returns the cached interval index.
            pub fn cached_index(&self) -> usize {
                Interpolant::cached_index(self)
            }

            /// Returns the resolved interpolation settings.
            pub fn get_settings(&self) -> InterpolantSettings {
                Interpolant::get_settings(self)
            }

            /// Sets the explicit interpolation settings.
            pub fn set_settings(&mut self, settings: Option<InterpolantSettings>) {
                Interpolant::set_settings(self, settings);
            }
        }
    };
}

/// A basic linear interpolant (upstream `LinearInterpolant`).
#[derive(Clone, Debug)]
pub struct LinearInterpolant {
    base: InterpolantBase,
}

impl LinearInterpolant {
    /// Builds a linear interpolant with a zero-initialized result buffer.
    pub fn new(parameter_positions: Vec<f32>, sample_values: Vec<f32>, sample_size: usize) -> Self {
        Self {
            base: InterpolantBase::new(parameter_positions, sample_values, sample_size),
        }
    }

    /// Builds a linear interpolant with an explicit result buffer.
    pub fn with_result_buffer(
        parameter_positions: Vec<f32>,
        sample_values: Vec<f32>,
        sample_size: usize,
        result_buffer: Vec<f32>,
    ) -> Self {
        Self {
            base: InterpolantBase::with_result_buffer(
                parameter_positions,
                sample_values,
                sample_size,
                result_buffer,
            ),
        }
    }
}

interpolant_inherent_methods!(LinearInterpolant);

impl Interpolant for LinearInterpolant {
    fn base(&self) -> &InterpolantBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut InterpolantBase {
        &mut self.base
    }

    fn interpolate(&mut self, i1: usize, t0: f32, t: f32, t1: f32) -> &[f32] {
        let base = &mut self.base;
        let stride = base.value_size;
        let offset1 = i1 as isize * stride as isize;
        let offset0 = offset1 - stride as isize;

        let weight1 = (t - t0) / (t1 - t0);
        let weight0 = 1.0 - weight1;

        let values = &base.sample_values;
        let result = &mut base.result_buffer;
        for (i, slot) in result.iter_mut().enumerate() {
            let index = i as isize;
            *slot =
                read(values, offset0 + index) * weight0 + read(values, offset1 + index) * weight1;
        }
        &base.result_buffer
    }
}

/// Fast and simple cubic spline interpolant (upstream `CubicInterpolant`).
///
/// Derived from a Hermitian construction setting the first derivative at each
/// sample position to the linear slope between neighboring positions over their
/// parameter interval (Catmull-Rom).
#[derive(Clone, Debug)]
pub struct CubicInterpolant {
    base: InterpolantBase,
    weight_prev: f32,
    offset_prev: isize,
    weight_next: f32,
    offset_next: isize,
}

impl CubicInterpolant {
    /// Builds a cubic interpolant with zero-curvature endings and a
    /// zero-initialized result buffer.
    pub fn new(parameter_positions: Vec<f32>, sample_values: Vec<f32>, sample_size: usize) -> Self {
        Self::with_result_buffer(
            parameter_positions,
            sample_values,
            sample_size,
            vec![0.0; sample_size],
        )
    }

    /// Builds a cubic interpolant with zero-curvature endings and an explicit
    /// result buffer.
    pub fn with_result_buffer(
        parameter_positions: Vec<f32>,
        sample_values: Vec<f32>,
        sample_size: usize,
        result_buffer: Vec<f32>,
    ) -> Self {
        let mut base = InterpolantBase::with_result_buffer(
            parameter_positions,
            sample_values,
            sample_size,
            result_buffer,
        );
        // this.DefaultSettings_ = { endingStart: ZeroCurvatureEnding, endingEnd: ZeroCurvatureEnding }
        base.set_default_settings(InterpolantSettings {
            ending_start: Ending::ZeroCurvature,
            ending_end: Ending::ZeroCurvature,
        });
        Self {
            base,
            weight_prev: -0.0,
            offset_prev: 0,
            weight_next: -0.0,
            offset_next: 0,
        }
    }
}

interpolant_inherent_methods!(CubicInterpolant);

impl Interpolant for CubicInterpolant {
    fn base(&self) -> &InterpolantBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut InterpolantBase {
        &mut self.base
    }

    fn interval_changed(&mut self, i1: usize, t0: f32, t1: f32) {
        let settings = self.base.get_settings();
        let pp = &self.base.parameter_positions;
        let len = pp.len();

        let mut i_prev = i1 as isize - 2;
        let mut i_next = i1 as isize + 1;
        let mut t_prev = at(pp, i_prev);
        let mut t_next = at(pp, i_next);

        if t_prev.is_none() {
            match settings.ending_start {
                Ending::ZeroSlope => {
                    // f'(t0) = 0
                    i_prev = i1 as isize;
                    t_prev = Some(2.0 * t0 - t1);
                }
                Ending::WrapAround => {
                    // use the other end of the curve
                    i_prev = len as isize - 2;
                    t_prev = Some(t0 + read(pp, i_prev) - read(pp, i_prev + 1));
                }
                Ending::ZeroCurvature => {
                    // f''(t0) = 0 a.k.a. Natural Spline
                    i_prev = i1 as isize;
                    t_prev = Some(t1);
                }
            }
        }

        if t_next.is_none() {
            match settings.ending_end {
                Ending::ZeroSlope => {
                    // f'(tN) = 0
                    i_next = i1 as isize;
                    t_next = Some(2.0 * t1 - t0);
                }
                Ending::WrapAround => {
                    // use the other end of the curve
                    i_next = 1;
                    t_next = Some(t1 + read(pp, 1) - read(pp, 0));
                }
                Ending::ZeroCurvature => {
                    // f''(tN) = 0, a.k.a. Natural Spline
                    i_next = i1 as isize - 1;
                    t_next = Some(t0);
                }
            }
        }

        let half_dt = (t1 - t0) * 0.5;
        let stride = self.base.value_size;
        let prev_dt = t0 - t_prev.unwrap_or(f32::NAN);
        let next_dt = t_next.unwrap_or(f32::NAN) - t1;

        // Repeated keyframe times give a zero neighbour interval; use a flat
        // tangent instead of letting `half_dt / 0` turn the spline into NaN.
        self.weight_prev = if prev_dt == 0.0 {
            0.0
        } else {
            half_dt / prev_dt
        };
        self.weight_next = if next_dt == 0.0 {
            0.0
        } else {
            half_dt / next_dt
        };
        self.offset_prev = i_prev * stride as isize;
        self.offset_next = i_next * stride as isize;
    }

    fn interpolate(&mut self, i1: usize, t0: f32, t: f32, t1: f32) -> &[f32] {
        let (weight_prev, offset_prev, weight_next, offset_next) = (
            self.weight_prev,
            self.offset_prev,
            self.weight_next,
            self.offset_next,
        );

        let base = &mut self.base;
        let stride = base.value_size;
        let o1 = i1 as isize * stride as isize;
        let o0 = o1 - stride as isize;

        let p = (t - t0) / (t1 - t0);
        let pp = p * p;
        let ppp = pp * p;

        // evaluate polynomials
        let s_p = -weight_prev * ppp + 2.0 * weight_prev * pp - weight_prev * p;
        let s0 = (1.0 + weight_prev) * ppp
            + (-1.5 - 2.0 * weight_prev) * pp
            + (-0.5 + weight_prev) * p
            + 1.0;
        let s1 = (-1.0 - weight_next) * ppp + (1.5 + weight_next) * pp + 0.5 * p;
        let s_n = weight_next * ppp - weight_next * pp;

        // combine data linearly
        let values = &base.sample_values;
        let result = &mut base.result_buffer;
        for (i, slot) in result.iter_mut().enumerate() {
            let index = i as isize;
            *slot = s_p * read(values, offset_prev + index)
                + s0 * read(values, o0 + index)
                + s1 * read(values, o1 + index)
                + s_n * read(values, offset_next + index);
        }
        &base.result_buffer
    }
}

/// Interpolant that evaluates to the sample value at the position preceding
/// the parameter (upstream `DiscreteInterpolant`).
#[derive(Clone, Debug)]
pub struct DiscreteInterpolant {
    base: InterpolantBase,
}

impl DiscreteInterpolant {
    /// Builds a discrete interpolant with a zero-initialized result buffer.
    pub fn new(parameter_positions: Vec<f32>, sample_values: Vec<f32>, sample_size: usize) -> Self {
        Self {
            base: InterpolantBase::new(parameter_positions, sample_values, sample_size),
        }
    }

    /// Builds a discrete interpolant with an explicit result buffer.
    pub fn with_result_buffer(
        parameter_positions: Vec<f32>,
        sample_values: Vec<f32>,
        sample_size: usize,
        result_buffer: Vec<f32>,
    ) -> Self {
        Self {
            base: InterpolantBase::with_result_buffer(
                parameter_positions,
                sample_values,
                sample_size,
                result_buffer,
            ),
        }
    }
}

interpolant_inherent_methods!(DiscreteInterpolant);

impl Interpolant for DiscreteInterpolant {
    fn base(&self) -> &InterpolantBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut InterpolantBase {
        &mut self.base
    }

    fn interpolate(&mut self, i1: usize, _t0: f32, _t: f32, _t1: f32) -> &[f32] {
        self.base.copy_sample_value_at(i1 as isize - 1)
    }
}

/// Spherical linear unit-quaternion interpolant (upstream
/// `QuaternionLinearInterpolant`).
///
/// The sample stride must be a multiple of four; each group of four values is
/// treated as one quaternion and interpolated with
/// [`Quaternion::slerpFlat`](https://github.com/mrdoob/three.js/blob/dev/src/math/Quaternion.js).
#[derive(Clone, Debug)]
pub struct QuaternionLinearInterpolant {
    base: InterpolantBase,
}

impl QuaternionLinearInterpolant {
    /// Builds a quaternion interpolant with a zero-initialized result buffer.
    pub fn new(parameter_positions: Vec<f32>, sample_values: Vec<f32>, sample_size: usize) -> Self {
        Self {
            base: InterpolantBase::new(parameter_positions, sample_values, sample_size),
        }
    }

    /// Builds a quaternion interpolant with an explicit result buffer.
    pub fn with_result_buffer(
        parameter_positions: Vec<f32>,
        sample_values: Vec<f32>,
        sample_size: usize,
        result_buffer: Vec<f32>,
    ) -> Self {
        Self {
            base: InterpolantBase::with_result_buffer(
                parameter_positions,
                sample_values,
                sample_size,
                result_buffer,
            ),
        }
    }
}

interpolant_inherent_methods!(QuaternionLinearInterpolant);

impl Interpolant for QuaternionLinearInterpolant {
    fn base(&self) -> &InterpolantBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut InterpolantBase {
        &mut self.base
    }

    fn interpolate(&mut self, i1: usize, t0: f32, t: f32, t1: f32) -> &[f32] {
        let base = &mut self.base;
        let stride = base.value_size;
        let alpha = (t - t0) / (t1 - t0);

        let values = &base.sample_values;
        let result = &mut base.result_buffer;
        let mut offset = i1 * stride;
        let end = offset + stride;
        // Upstream uses `offset !== end`; `offset < end` is identical for the
        // required multiple-of-four strides and cannot loop forever if a caller
        // passes a stride that is not a multiple of four.
        while offset < end {
            slerp_flat(
                result,
                0,
                values,
                offset as isize - stride as isize,
                values,
                offset as isize,
                alpha,
            );
            offset += 4;
        }
        &base.result_buffer
    }
}

/// Reads `values[index]`, returning `NaN` for out-of-range indices
/// (JavaScript `undefined`).
#[inline]
fn read(values: &[f32], index: isize) -> f32 {
    if index < 0 {
        f32::NAN
    } else {
        values.get(index as usize).copied().unwrap_or(f32::NAN)
    }
}

/// Reads `positions[index]` as an `Option` (JavaScript `undefined`).
#[inline]
fn at(positions: &[f32], index: isize) -> Option<f32> {
    if index < 0 {
        None
    } else {
        positions.get(index as usize).copied()
    }
}

/// Upstream `Quaternion.slerpFlat`.
///
/// Writes the spherical-linear interpolation of the quaternions at
/// `src_offset0` and `src_offset1` into `dst[dst_offset..dst_offset + 4]`.
/// The shortest-path fix negates the second quaternion when the dot product is
/// negative. For `dot >= 0.9995` it falls back to normalized lerp.
#[allow(clippy::too_many_lines)]
fn slerp_flat(
    dst: &mut [f32],
    dst_offset: usize,
    src0: &[f32],
    src_offset0: isize,
    src1: &[f32],
    src_offset1: isize,
    t: f32,
) {
    let mut x0 = read(src0, src_offset0);
    let mut y0 = read(src0, src_offset0 + 1);
    let mut z0 = read(src0, src_offset0 + 2);
    let mut w0 = read(src0, src_offset0 + 3);

    let mut x1 = read(src1, src_offset1);
    let mut y1 = read(src1, src_offset1 + 1);
    let mut z1 = read(src1, src_offset1 + 2);
    let mut w1 = read(src1, src_offset1 + 3);

    if w0 != w1 || x0 != x1 || y0 != y1 || z0 != z1 {
        let mut dot = x0 * x1 + y0 * y1 + z0 * z1 + w0 * w1;

        if dot < 0.0 {
            x1 = -x1;
            y1 = -y1;
            z1 = -z1;
            w1 = -w1;
            dot = -dot;
        }

        let mut s = 1.0 - t;

        if dot < 0.9995 {
            // slerp
            let theta = dot.acos();
            let sin = theta.sin();

            s = (s * theta).sin() / sin;
            let t = (t * theta).sin() / sin;

            x0 = x0 * s + x1 * t;
            y0 = y0 * s + y1 * t;
            z0 = z0 * s + z1 * t;
            w0 = w0 * s + w1 * t;
        } else {
            // for small angles, lerp then normalize
            x0 = x0 * s + x1 * t;
            y0 = y0 * s + y1 * t;
            z0 = z0 * s + z1 * t;
            w0 = w0 * s + w1 * t;

            let f = 1.0 / (x0 * x0 + y0 * y0 + z0 * z0 + w0 * w0).sqrt();

            x0 *= f;
            y0 *= f;
            z0 *= f;
            w0 *= f;
        }
    }

    dst[dst_offset] = x0;
    dst[dst_offset + 1] = y0;
    dst[dst_offset + 2] = z0;
    dst[dst_offset + 3] = w0;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    fn assert_slice_near(actual: &[f32], expected: &[f32], eps: f32) {
        assert_eq!(actual.len(), expected.len(), "length mismatch");
        for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
            assert!(near(*a, *e, eps), "index {i}: {a} != {e}");
        }
    }

    #[test]
    fn linear_interpolant_evaluate() {
        let times = [0.0, 1.0, 2.0, 3.0];
        let values = [0.0, 10.0, 20.0, 30.0];
        let ts = [-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0];
        let expected = [
            [0.0],
            [0.0],
            [5.0],
            [10.0],
            [15.0],
            [20.0],
            [25.0],
            [30.0],
            [30.0],
        ];

        let mut interpolant = LinearInterpolant::new(times.to_vec(), values.to_vec(), 1);
        for (t, expected) in ts.into_iter().zip(expected) {
            assert_slice_near(interpolant.evaluate(t), &expected, 1e-6);
        }

        // vec3 stride
        let values = [0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let mut interpolant = LinearInterpolant::new(times.to_vec(), values.to_vec(), 3);
        assert_slice_near(interpolant.evaluate(0.5), &[0.5, 1.0, 1.5], 1e-6);
        assert_slice_near(interpolant.evaluate(1.5), &[2.5, 3.5, 4.5], 1e-6);
        assert_slice_near(interpolant.evaluate(2.5), &[5.5, 6.5, 7.5], 1e-6);
        assert_slice_near(interpolant.evaluate(-1.0), &[0.0, 0.0, 0.0], 1e-6);
        assert_slice_near(interpolant.evaluate(4.0), &[7.0, 8.0, 9.0], 1e-6);
    }

    #[test]
    fn cubic_interpolant_evaluate() {
        let times = [0.0, 1.0, 2.0, 3.0];
        let values = [0.0, 10.0, 20.0, 30.0];
        let ts = [-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0];
        let expected = [
            [0.0],
            [0.0],
            [5.0],
            [10.0],
            [15.0],
            [20.0],
            [25.0],
            [30.0],
            [30.0],
        ];

        let mut interpolant = CubicInterpolant::new(times.to_vec(), values.to_vec(), 1);
        for (t, expected) in ts.into_iter().zip(expected) {
            assert_slice_near(interpolant.evaluate(t), &expected, 1e-5);
        }

        // vec3 stride
        let values3 = [0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let mut interpolant = CubicInterpolant::new(times.to_vec(), values3.to_vec(), 3);
        assert_slice_near(interpolant.evaluate(0.5), &[0.375, 0.9375, 1.5], 1e-5);
        assert_slice_near(interpolant.evaluate(1.5), &[2.375, 3.4375, 4.5], 1e-5);
        assert_slice_near(interpolant.evaluate(2.5), &[5.5, 6.5, 7.5], 1e-5);

        // Zero-slope endings.
        let mut interpolant = CubicInterpolant::new(times.to_vec(), values.to_vec(), 1);
        interpolant.set_settings(Some(InterpolantSettings {
            ending_start: Ending::ZeroSlope,
            ending_end: Ending::ZeroSlope,
        }));
        assert_slice_near(interpolant.evaluate(0.5), &[3.75], 1e-5);
        assert_slice_near(interpolant.evaluate(2.5), &[25.625], 1e-5);

        // Wrap-around endings.
        let mut interpolant = CubicInterpolant::new(times.to_vec(), values.to_vec(), 1);
        interpolant.set_settings(Some(InterpolantSettings {
            ending_start: Ending::WrapAround,
            ending_end: Ending::WrapAround,
        }));
        assert_slice_near(interpolant.evaluate(0.5), &[3.125], 1e-5);
        assert_slice_near(interpolant.evaluate(2.5), &[26.875], 1e-5);

        // Default settings are zero-curvature.
        let interpolant = CubicInterpolant::new(times.to_vec(), values.to_vec(), 1);
        assert_eq!(
            interpolant.get_settings(),
            InterpolantSettings {
                ending_start: Ending::ZeroCurvature,
                ending_end: Ending::ZeroCurvature,
            }
        );
    }

    #[test]
    fn discrete_interpolant_evaluate() {
        let times = [0.0, 1.0, 2.0, 3.0];
        let values = [0.0, 10.0, 20.0, 30.0];
        let ts = [-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0];
        let expected = [
            [0.0],
            [0.0],
            [0.0],
            [10.0],
            [10.0],
            [20.0],
            [20.0],
            [30.0],
            [30.0],
        ];

        let mut interpolant = DiscreteInterpolant::new(times.to_vec(), values.to_vec(), 1);
        for (t, expected) in ts.into_iter().zip(expected) {
            assert_slice_near(interpolant.evaluate(t), &expected, 1e-6);
        }
    }

    #[test]
    fn quaternion_linear_interpolant_evaluate() {
        // 90-degree rotation about Z: identity -> (0,0,sqrt(1/2),sqrt(1/2)).
        let values = [
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            std::f32::consts::FRAC_1_SQRT_2,
            std::f32::consts::FRAC_1_SQRT_2,
        ];
        let mut interpolant = QuaternionLinearInterpolant::new(vec![0.0, 1.0], values.to_vec(), 4);
        assert_slice_near(interpolant.evaluate(0.0), &[0.0, 0.0, 0.0, 1.0], 1e-6);
        assert_slice_near(
            interpolant.evaluate(0.5),
            &[0.0, 0.0, 0.38268343, 0.92387953],
            1e-6,
        );
        assert_slice_near(
            interpolant.evaluate(1.0),
            &[0.0, 0.0, 0.70710677, 0.70710677],
            1e-6,
        );

        // Shortest path: (1,0,0,0) -> (0,1,0,0) is a 180-degree rotation; the
        // dot product is 0, so slerp takes the short way through (0.707,0.707,0,0).
        let values = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let mut interpolant = QuaternionLinearInterpolant::new(vec![0.0, 1.0], values.to_vec(), 4);
        assert_slice_near(
            interpolant.evaluate(0.5),
            &[0.70710677, 0.70710677, 0.0, 0.0],
            1e-6,
        );

        // Negative dot product is flipped (shortest-path fix). src1 and -src1
        // are the same rotation; slerp must take the 60-degree quaternion path
        // to (0.5, 0.866, 0, 0), giving the midpoint (0.866, 0.5, 0, 0).
        let values = [1.0, 0.0, 0.0, 0.0, -0.5, -0.8660254, 0.0, 0.0];
        let mut interpolant = QuaternionLinearInterpolant::new(vec![0.0, 1.0], values.to_vec(), 4);
        assert_slice_near(interpolant.evaluate(0.5), &[0.8660254, 0.5, 0.0, 0.0], 1e-6);

        // Two quaternions per sample (stride 8). `slerpFlat` always writes to
        // `dstOffset = 0`, so the second quaternion of each sample overwrites
        // the first in the result buffer (matching upstream).
        let values = [
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            std::f32::consts::FRAC_1_SQRT_2,
            std::f32::consts::FRAC_1_SQRT_2, // sample 0
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0, // sample 1
        ];
        let mut interpolant = QuaternionLinearInterpolant::new(vec![0.0, 1.0], values.to_vec(), 8);
        assert_slice_near(
            interpolant.evaluate(0.0),
            &[0.0, 0.0, 0.70710677, 0.70710677, 0.0, 0.0, 0.0, 0.0],
            1e-6,
        );
        assert_slice_near(
            interpolant.evaluate(0.5),
            &[0.0, 0.70710677, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0],
            1e-6,
        );
        assert_slice_near(
            interpolant.evaluate(1.0),
            &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            1e-6,
        );
    }

    #[test]
    fn interpolant_evaluate_interval() {
        // The seek algorithm: sequential access, random access, boundary
        // clamping and the cached-index fast path must all agree.
        let times = [0.0, 1.0, 2.0, 3.0];
        let values = [0.0, 10.0, 20.0, 30.0];

        let mut sequential = LinearInterpolant::new(times.to_vec(), values.to_vec(), 1);
        let mut random = LinearInterpolant::new(times.to_vec(), values.to_vec(), 1);

        let ts = [0.5, 2.5, 1.5, 0.25, 3.0, -5.0, 0.0, 1.0, 2.0, 3.5, 1.25];
        for t in ts {
            let a = sequential.evaluate(t)[0];
            let b = random.evaluate(t)[0];
            assert!(near(a, b, 1e-6), "t = {t}: {a} != {b}");
        }

        // Exact expected values from the JS reference.
        let expected = [5.0, 25.0, 15.0, 2.5, 30.0, 0.0, 0.0, 10.0, 20.0, 30.0, 12.5];
        for (t, expected) in ts.into_iter().zip(expected) {
            assert!(near(random.evaluate(t)[0], expected, 1e-6), "t = {t}");
        }

        // Boundary clamping: before the first sample copies sample 0, after the
        // last sample copies the last sample.
        let mut interpolant = LinearInterpolant::new(times.to_vec(), values.to_vec(), 1);
        assert_slice_near(interpolant.evaluate(-100.0), &[0.0], 1e-6);
        assert_eq!(interpolant.cached_index(), 0);
        assert_slice_near(interpolant.evaluate(100.0), &[30.0], 1e-6);
        assert_eq!(interpolant.cached_index(), 4);

        // Single sample: every t evaluates to that sample.
        let mut interpolant = LinearInterpolant::new(vec![0.0], vec![5.0], 1);
        assert_slice_near(interpolant.evaluate(-1.0), &[5.0], 1e-6);
        assert_slice_near(interpolant.evaluate(0.0), &[5.0], 1e-6);
        assert_slice_near(interpolant.evaluate(1.0), &[5.0], 1e-6);

        let mut interpolant = CubicInterpolant::new(vec![0.0], vec![5.0], 1);
        assert_slice_near(interpolant.evaluate(-1.0), &[5.0], 1e-6);
        assert_slice_near(interpolant.evaluate(0.0), &[5.0], 1e-6);
        assert_slice_near(interpolant.evaluate(1.0), &[5.0], 1e-6);

        let mut interpolant = DiscreteInterpolant::new(vec![0.0], vec![5.0], 1);
        assert_slice_near(interpolant.evaluate(0.0), &[5.0], 1e-6);

        // Empty sample set: out-of-range reads become NaN (JS undefined).
        let mut interpolant = LinearInterpolant::new(Vec::new(), Vec::new(), 1);
        assert!(interpolant.evaluate(0.0)[0].is_nan());
    }

    #[test]
    fn interpolant_result_buffer_and_copy() {
        let mut interpolant = LinearInterpolant::with_result_buffer(
            vec![0.0, 1.0],
            vec![1.0, 2.0, 3.0, 4.0],
            2,
            vec![9.0, 9.0],
        );
        assert_eq!(interpolant.result_buffer(), &[9.0, 9.0]);
        assert_slice_near(interpolant.copy_sample_value(1), &[3.0, 4.0], 0.0);
        assert_slice_near(interpolant.evaluate(0.5), &[2.0, 3.0], 1e-6);
        // The same buffer is reused.
        assert_eq!(interpolant.result_buffer(), &[2.0, 3.0]);

        // copy_sample_value out of range -> NaN.
        let mut interpolant = LinearInterpolant::new(vec![0.0, 1.0], vec![1.0, 2.0], 1);
        assert!(interpolant.copy_sample_value(5)[0].is_nan());
    }

    #[test]
    fn interpolant_duplicate_times_are_finite() {
        // Linear: a repeated timestamp is a step; evaluation stays finite.
        let mut linear = LinearInterpolant::new(
            vec![0.0, 0.0, 1.0],
            vec![0.0, 10.0, 20.0],
            1,
        );
        for t in [-1.0, 0.0, 0.25, 0.5, 1.0, 2.0] {
            let v = linear.evaluate(t)[0];
            assert!(v.is_finite(), "linear at {t}: {v}");
        }
        assert_slice_near(linear.evaluate(0.5), &[15.0], 1e-6);

        // Cubic: duplicate timestamps must not divide by zero in Catmull-Rom.
        let mut cubic = CubicInterpolant::new(
            vec![0.0, 0.0, 1.0, 2.0],
            vec![0.0, 10.0, 20.0, 30.0],
            1,
        );
        for t in [-1.0, 0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0] {
            let v = cubic.evaluate(t)[0];
            assert!(v.is_finite(), "cubic at {t}: {v}");
        }

        let mut cubic_end = CubicInterpolant::new(
            vec![0.0, 1.0, 1.0],
            vec![0.0, 10.0, 20.0],
            1,
        );
        for t in [0.0, 0.5, 1.0, 2.0] {
            assert!(cubic_end.evaluate(t)[0].is_finite());
        }
    }

    #[test]
    fn interpolant_settings_and_base() {
        let mut interpolant = LinearInterpolant::new(vec![0.0, 1.0], vec![0.0, 1.0], 1);
        assert_eq!(interpolant.value_size(), 1);
        assert_eq!(interpolant.parameter_positions(), &[0.0, 1.0]);
        assert_eq!(interpolant.sample_values(), &[0.0, 1.0]);
        assert_eq!(interpolant.cached_index(), 0);
        assert_eq!(interpolant.get_settings(), InterpolantSettings::default());

        let settings = InterpolantSettings {
            ending_start: Ending::ZeroSlope,
            ending_end: Ending::WrapAround,
        };
        interpolant.set_settings(Some(settings));
        assert_eq!(interpolant.get_settings(), settings);
        interpolant.set_settings(None);
        assert_eq!(interpolant.get_settings(), InterpolantSettings::default());

        // Base storage is reachable through the trait.
        let base = Interpolant::base(&interpolant);
        assert_eq!(base.value_size(), 1);
        let base = Interpolant::base_mut(&mut interpolant);
        base.set_cached_index(1);
        assert_eq!(interpolant.cached_index(), 1);
    }

    #[test]
    fn interpolant_pod_and_ending() {
        assert_eq!(size_of::<Ending>(), 2);
        assert_eq!(size_of::<InterpolantSettings>(), 4);
        let zero = <Ending as bytemuck::Zeroable>::zeroed();
        assert_eq!(zero, Ending::ZeroCurvature);
        let zero = <InterpolantSettings as bytemuck::Zeroable>::zeroed();
        assert_eq!(zero, InterpolantSettings::default());
        assert_eq!(size_of::<InterpolantSettings>(), 4);
        assert_eq!(align_of::<InterpolantSettings>(), 2);

        assert_eq!(Ending::ZeroCurvature.as_str(), "ZeroCurvatureEnding");
        assert_eq!(Ending::ZeroSlope.as_str(), "ZeroSlopeEnding");
        assert_eq!(Ending::WrapAround.as_str(), "WrapAroundEnding");
        assert_eq!(Ending::ZERO_CURVATURE_ENDING, 2400);
        assert_eq!(Ending::ZERO_SLOPE_ENDING, 2401);
        assert_eq!(Ending::WRAP_AROUND_ENDING, 2402);
    }

    #[test]
    fn slerp_flat_shortest_path() {
        // Negative dot product: src1 is flipped before slerp.
        let mut dst = [0.0_f32; 4];
        slerp_flat(
            &mut dst,
            0,
            &[1.0, 0.0, 0.0, 0.0],
            0,
            &[-0.5, -0.8660254, 0.0, 0.0],
            0,
            0.5,
        );
        assert_slice_near(&dst, &[0.8660254, 0.5, 0.0, 0.0], 1e-6);

        // Identical quaternions: the branch is skipped.
        let mut dst = [0.0_f32; 4];
        slerp_flat(
            &mut dst,
            0,
            &[0.0, 0.0, 0.0, 1.0],
            0,
            &[0.0, 0.0, 0.0, 1.0],
            0,
            0.5,
        );
        assert_slice_near(&dst, &[0.0, 0.0, 0.0, 1.0], 0.0);

        // Small angle: normalized lerp fallback.
        let mut dst = [0.0_f32; 4];
        slerp_flat(
            &mut dst,
            0,
            &[0.0, 0.0, 0.0, 1.0],
            0,
            &[0.0, 0.0, 0.001, 1.0],
            0,
            0.5,
        );
        let length = (dst[0] * dst[0] + dst[1] * dst[1] + dst[2] * dst[2] + dst[3] * dst[3]).sqrt();
        assert!(near(length, 1.0, 1e-5), "length = {length}");
    }
}
