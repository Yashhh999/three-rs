//! Interpolants over parametric samples.
//!
//! **Canonical home:** [`three_math::interpolant`] (CONTRACTS.md §4.10). This
//! module re-exports that implementation so the animation crate
//! (`KeyframeTrack`, `AnimationAction`, `AnimationMixer`) and downstream crates
//! can import interpolants from `three_animation::interpolant` without a second
//! copy of the mathematics.
//!
//! Re-exported from `three-math`:
//! * [`Interpolant`] — the template-method trait (interval seek + hooks).
//! * [`InterpolantBase`] — shared storage (`parameter_positions`,
//!   `sample_values`, `result_buffer`, `value_size`, `cached_index`, `settings`)
//!   plus the interval-seeking algorithm.
//! * [`Ending`], [`InterpolantSettings`] — cubic-spline boundary behaviour.
//! * [`LinearInterpolant`], [`CubicInterpolant`], [`DiscreteInterpolant`],
//!   [`QuaternionLinearInterpolant`] — the four upstream strategies.
//!
//! Defined in this module:
//! * [`InterpolationMode`] — the keyframe-track interpolation selector
//!   (upstream `InterpolateDiscrete` / `InterpolateLinear` / `InterpolateSmooth`
//!   / `InterpolateBezier`) with a [`InterpolationMode::create_interpolant`]
//!   factory.
//! * [`BezierInterpolant`] — the COLLADA/Maya bezier strategy (upstream
//!   `BezierInterpolant.js`), which is not part of `three-math`.
//!
//! ```
//! use three_animation::interpolant::{InterpolationMode, Interpolant};
//!
//! let mut interpolant = InterpolationMode::Linear
//!     .create_interpolant(vec![0.0, 1.0], vec![0.0, 10.0], 1);
//! assert_eq!(interpolant.evaluate(0.5), &[5.0]);
//! ```

pub use three_math::{
    CubicInterpolant, DiscreteInterpolant, Ending, Interpolant, InterpolantBase,
    InterpolantSettings, LinearInterpolant, QuaternionLinearInterpolant,
};

/// The interpolation strategy of a keyframe track.
///
/// The discriminants are the upstream numeric constants so that serialized
/// tracks round-trip (`InterpolateDiscrete` = 2300, `InterpolateLinear` = 2301,
/// `InterpolateSmooth` = 2302, `InterpolateBezier` = 2303).
///
/// **Note:** the task notes for the keyframe-track crate use the legacy
/// Three.js names `Cubic` / `CubicCentripetal` / `CubicChordal` /
/// `CubicCatmullRom`; in r188 these were consolidated into
/// `InterpolateSmooth` (a Catmull-Rom [`CubicInterpolant`]) and
/// `InterpolateBezier`. This enum follows r188. The companion
/// [`crate::keyframe_track::InterpolateMode`] enum keeps the legacy names and
/// maps onto this one through [`InterpolationMode::from_u32`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum InterpolationMode {
    /// Upstream `InterpolateDiscrete` (2300): hold the preceding sample.
    Discrete = 2300,
    /// Upstream `InterpolateLinear` (2301): linear interpolation. Default.
    #[default]
    Linear = 2301,
    /// Upstream `InterpolateSmooth` (2302): Catmull-Rom cubic spline.
    Smooth = 2302,
    /// Upstream `InterpolateBezier` (2303): COLLADA/Maya bezier tangents.
    Bezier = 2303,
}

impl InterpolationMode {
    /// Upstream `InterpolateDiscrete` (2300).
    pub const INTERPOLATE_DISCRETE: u32 = 2300;
    /// Upstream `InterpolateLinear` (2301).
    pub const INTERPOLATE_LINEAR: u32 = 2301;
    /// Upstream `InterpolateSmooth` (2302).
    pub const INTERPOLATE_SMOOTH: u32 = 2302;
    /// Upstream `InterpolateBezier` (2303).
    pub const INTERPOLATE_BEZIER: u32 = 2303;

    /// Maps an upstream numeric constant to a mode, or `None` if unknown.
    #[must_use]
    pub const fn from_u32(value: u32) -> Option<Self> {
        match value {
            Self::INTERPOLATE_DISCRETE => Some(Self::Discrete),
            Self::INTERPOLATE_LINEAR => Some(Self::Linear),
            Self::INTERPOLATE_SMOOTH => Some(Self::Smooth),
            Self::INTERPOLATE_BEZIER => Some(Self::Bezier),
            _ => None,
        }
    }

    /// Returns the upstream numeric constant.
    #[must_use]
    pub const fn to_u32(self) -> u32 {
        self as u32
    }

    /// Returns the upstream constant name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Discrete => "InterpolateDiscrete",
            Self::Linear => "InterpolateLinear",
            Self::Smooth => "InterpolateSmooth",
            Self::Bezier => "InterpolateBezier",
        }
    }

    /// Builds the interpolant for this mode.
    ///
    /// `parameter_positions` are the ascending keyframe times, `sample_values`
    /// the flat sample buffer and `value_size` the per-sample stride.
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
            Self::Linear => Box::new(LinearInterpolant::new(
                parameter_positions,
                sample_values,
                value_size,
            )),
            Self::Smooth => Box::new(CubicInterpolant::new(
                parameter_positions,
                sample_values,
                value_size,
            )),
            Self::Bezier => Box::new(BezierInterpolant::new(
                parameter_positions,
                sample_values,
                value_size,
            )),
        }
    }
}

/// A bezier interpolant using cubic Bezier curves with 2D control points
/// (upstream `BezierInterpolant.js`).
///
/// Tangent data is read from [`BezierInterpolant::in_tangents`] and
/// [`BezierInterpolant::out_tangents`] (populated by
/// `KeyframeTrack::InterpolantFactoryMethodBezier`). When either is missing the
/// interpolant falls back to linear interpolation, exactly like upstream.
///
/// For a track with `N` keyframes and stride `S`, each tangent array holds
/// `N * S * 2` values laid out as one `(time, value)` control point per
/// keyframe per component: `[k0_c0_time, k0_c0_value, k1_c0_time, k1_c0_value,
/// ...]`.
#[derive(Clone, Debug)]
pub struct BezierInterpolant {
    base: InterpolantBase,
    in_tangents: Option<Vec<f32>>,
    out_tangents: Option<Vec<f32>>,
}

impl BezierInterpolant {
    /// Builds a bezier interpolant with no tangent data (linear fallback) and
    /// a zero-initialized result buffer.
    pub fn new(
        parameter_positions: Vec<f32>,
        sample_values: Vec<f32>,
        sample_size: usize,
    ) -> Self {
        Self {
            base: InterpolantBase::new(parameter_positions, sample_values, sample_size),
            in_tangents: None,
            out_tangents: None,
        }
    }

    /// Builds a bezier interpolant with an explicit result buffer.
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
            in_tangents: None,
            out_tangents: None,
        }
    }

    /// Returns the incoming tangent control points, if any.
    #[must_use]
    pub fn in_tangents(&self) -> Option<&[f32]> {
        self.in_tangents.as_deref()
    }

    /// Returns the outgoing tangent control points, if any.
    #[must_use]
    pub fn out_tangents(&self) -> Option<&[f32]> {
        self.out_tangents.as_deref()
    }

    /// Sets the incoming tangent control points (`None` restores the linear
    /// fallback).
    pub fn set_in_tangents(&mut self, tangents: Option<Vec<f32>>) {
        self.in_tangents = tangents;
    }

    /// Sets the outgoing tangent control points (`None` restores the linear
    /// fallback).
    pub fn set_out_tangents(&mut self, tangents: Option<Vec<f32>>) {
        self.out_tangents = tangents;
    }
}

impl Interpolant for BezierInterpolant {
    fn base(&self) -> &InterpolantBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut InterpolantBase {
        &mut self.base
    }

    #[allow(clippy::too_many_lines)]
    fn interpolate(&mut self, i1: usize, t0: f32, t: f32, t1: f32) -> &[f32] {
        let base = &mut self.base;
        let stride = base.value_size();
        let offset1 = i1 * stride;
        let offset0 = offset1 - stride;

        let (Some(in_tangents), Some(out_tangents)) =
            (self.in_tangents.as_ref(), self.out_tangents.as_ref())
        else {
            // If no tangent data, fall back to linear interpolation.
            let weight1 = (t - t0) / (t1 - t0);
            let weight0 = 1.0 - weight1;
            let values = &base.sample_values;
            let result = &mut base.result_buffer;
            for (i, slot) in result.iter_mut().enumerate() {
                *slot = read(values, offset0 as isize + i as isize) * weight0
                    + read(values, offset1 as isize + i as isize) * weight1;
            }
            return &base.result_buffer;
        };

        let tangent_stride = stride * 2;
        let i0 = i1 as isize - 1;
        let values = &base.sample_values;
        let result = &mut base.result_buffer;

        for (i, slot) in result.iter_mut().enumerate() {
            let v0 = read(values, offset0 as isize + i as isize);
            let v1 = read(values, offset1 as isize + i as isize);

            // outTangent of previous keyframe (C0)
            let out_tangent_offset = i0 * tangent_stride as isize + i as isize * 2;
            let c0x = read(out_tangents, out_tangent_offset);
            let c0y = read(out_tangents, out_tangent_offset + 1);

            // inTangent of current keyframe (C1)
            let in_tangent_offset = i1 as isize * tangent_stride as isize + i as isize * 2;
            let c1x = read(in_tangents, in_tangent_offset);
            let c1y = read(in_tangents, in_tangent_offset + 1);

            // Find the curve parameter s where Bezier X(s) matches t, then
            // evaluate Y(s).
            let s = solve_bezier_parameter(t, t0, c0x, c1x, t1);
            *slot = cubic_bezier(s, v0, c0y, c1y, v1);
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

/// `k * k * k * p0 + 3 * k * k * s * p1 + 3 * k * s * s * p2 + s * s * s * p3`
#[inline]
fn cubic_bezier(s: f32, p0: f32, p1: f32, p2: f32, p3: f32) -> f32 {
    let k = 1.0 - s;
    k * k * k * p0 + 3.0 * k * k * s * p1 + 3.0 * k * s * s * p2 + s * s * s * p3
}

/// Derivative of [`cubic_bezier`] with respect to `s`.
#[inline]
fn cubic_bezier_slope(s: f32, p0: f32, p1: f32, p2: f32, p3: f32) -> f32 {
    let k = 1.0 - s;
    3.0 * k * k * (p1 - p0) + 6.0 * k * s * (p2 - p1) + 3.0 * s * s * (p3 - p2)
}

/// Solves `cubic_bezier(s, x0, x1, x2, x3) = x` for `s` in `[0, 1]` using
/// Newton-Raphson (8 iterations, `1e-10` epsilon), exactly like upstream.
fn solve_bezier_parameter(x: f32, x0: f32, x1: f32, x2: f32, x3: f32) -> f32 {
    let mut s = (x - x0) / (x3 - x0);
    for _ in 0..8 {
        let error = cubic_bezier(s, x0, x1, x2, x3) - x;
        if error.abs() < 1e-10 {
            break;
        }
        let slope = cubic_bezier_slope(s, x0, x1, x2, x3);
        if slope.abs() < 1e-10 {
            break;
        }
        s = (s - error / slope).clamp(0.0, 1.0);
    }
    s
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
        let expected = [[0.0], [0.0], [5.0], [10.0], [15.0], [20.0], [25.0], [30.0], [30.0]];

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
        // Catmull-Rom reproduces linear ramps exactly (zero-curvature endings).
        let times = [0.0, 1.0, 2.0, 3.0];
        let values = [0.0, 10.0, 20.0, 30.0];
        let ts = [-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0];
        let expected = [[0.0], [0.0], [5.0], [10.0], [15.0], [20.0], [25.0], [30.0], [30.0]];

        let mut interpolant = CubicInterpolant::new(times.to_vec(), values.to_vec(), 1);
        for (t, expected) in ts.into_iter().zip(expected) {
            assert_slice_near(interpolant.evaluate(t), &expected, 1e-5);
        }

        // vec3 stride
        let values = [0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let mut interpolant = CubicInterpolant::new(times.to_vec(), values.to_vec(), 3);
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
        let expected = [[0.0], [0.0], [0.0], [10.0], [10.0], [20.0], [20.0], [30.0], [30.0]];

        let mut interpolant = DiscreteInterpolant::new(times.to_vec(), values.to_vec(), 1);
        for (t, expected) in ts.into_iter().zip(expected) {
            assert_slice_near(interpolant.evaluate(t), &expected, 1e-6);
        }
    }

    #[test]
    fn quaternion_linear_interpolant_evaluate() {
        // 90-degree rotation about Z: identity -> (0,0,sqrt(1/2),sqrt(1/2)).
        let values = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.70710678, 0.70710678];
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

        // Negative dot product is flipped (shortest-path fix).
        let values = [1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0];
        let mut interpolant = QuaternionLinearInterpolant::new(vec![0.0, 1.0], values.to_vec(), 4);
        assert_slice_near(
            interpolant.evaluate(0.5),
            &[0.70710677, 0.70710677, 0.0, 0.0],
            1e-6,
        );

        // Two quaternions per sample (stride 8): upstream writes every group to
        // result offset 0, so the last group wins.
        let values = [
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.70710678, 0.70710678, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0,
            0.0, 0.0,
        ];
        let mut interpolant =
            QuaternionLinearInterpolant::new(vec![0.0, 1.0, 2.0], values.to_vec(), 8);
        assert_slice_near(
            interpolant.evaluate(0.0),
            &[0.0, 0.0, 0.70710677, 0.70710677, 0.0, 0.0, 0.0, 0.0],
            1e-6,
        );
        assert_slice_near(
            interpolant.evaluate(1.0),
            &[0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            1e-6,
        );
    }

    #[test]
    fn interpolation_mode_numeric_parity() {
        assert_eq!(InterpolationMode::Discrete.to_u32(), 2300);
        assert_eq!(InterpolationMode::Linear.to_u32(), 2301);
        assert_eq!(InterpolationMode::Smooth.to_u32(), 2302);
        assert_eq!(InterpolationMode::Bezier.to_u32(), 2303);

        assert_eq!(InterpolationMode::from_u32(2300), Some(InterpolationMode::Discrete));
        assert_eq!(InterpolationMode::from_u32(2301), Some(InterpolationMode::Linear));
        assert_eq!(InterpolationMode::from_u32(2302), Some(InterpolationMode::Smooth));
        assert_eq!(InterpolationMode::from_u32(2303), Some(InterpolationMode::Bezier));
        assert_eq!(InterpolationMode::from_u32(0), None);

        assert_eq!(InterpolationMode::Linear.as_str(), "InterpolateLinear");
        assert_eq!(InterpolationMode::default(), InterpolationMode::Linear);
        assert_eq!(InterpolationMode::INTERPOLATE_SMOOTH, 2302);
    }

    #[test]
    fn interpolation_mode_factory() {
        let times = vec![0.0, 1.0];
        let values = vec![0.0, 10.0];

        let mut interpolant = InterpolationMode::Linear.create_interpolant(times.clone(), values.clone(), 1);
        assert_slice_near(interpolant.evaluate(0.5), &[5.0], 1e-6);

        let mut interpolant = InterpolationMode::Discrete.create_interpolant(times.clone(), values.clone(), 1);
        assert_slice_near(interpolant.evaluate(0.5), &[0.0], 1e-6);

        let mut interpolant = InterpolationMode::Smooth.create_interpolant(times.clone(), values.clone(), 1);
        assert_slice_near(interpolant.evaluate(0.5), &[5.0], 1e-5);

        let mut interpolant = InterpolationMode::Bezier.create_interpolant(times, values, 1);
        // No tangent data -> linear fallback.
        assert_slice_near(interpolant.evaluate(0.5), &[5.0], 1e-6);
    }

    #[test]
    fn bezier_interpolant_evaluate() {
        // Zero tangents collapse the bezier to Y = X, i.e. linear interpolation.
        let mut interpolant = BezierInterpolant::new(vec![0.0, 1.0], vec![0.0, 1.0], 1);
        interpolant.set_out_tangents(Some(vec![0.0, 0.0]));
        interpolant.set_in_tangents(Some(vec![0.0, 0.0]));
        assert_slice_near(interpolant.evaluate(0.0), &[0.0], 1e-6);
        assert_slice_near(interpolant.evaluate(0.25), &[0.25], 1e-5);
        assert_slice_near(interpolant.evaluate(0.5), &[0.5], 1e-5);
        assert_slice_near(interpolant.evaluate(0.75), &[0.75], 1e-5);
        assert_slice_near(interpolant.evaluate(1.0), &[1.0], 1e-6);

        // Asymmetric tangents: out C0 = (0.5, 0.1), in C1 = (0.5, 0.2).
        // X(0.5) = 0.5 exactly, so Newton converges immediately and
        // Y(0.5) = 3*0.25*0.5*0.1 + 3*0.5*0.25*0.2 + 0.125 = 0.2375.
        let mut interpolant = BezierInterpolant::new(vec![0.0, 1.0], vec![0.0, 1.0], 1);
        interpolant.set_out_tangents(Some(vec![0.5, 0.1]));
        interpolant.set_in_tangents(Some(vec![0.0, 0.0, 0.5, 0.2]));
        assert_slice_near(interpolant.evaluate(0.5), &[0.2375], 1e-6);

        // Missing tangents -> linear fallback (upstream behaviour).
        let mut interpolant = BezierInterpolant::new(vec![0.0, 1.0], vec![0.0, 10.0], 1);
        assert_slice_near(interpolant.evaluate(0.5), &[5.0], 1e-6);
        assert!(interpolant.in_tangents().is_none());
        assert!(interpolant.out_tangents().is_none());

        // Stride 3 with per-component tangents.
        let mut interpolant = BezierInterpolant::new(
            vec![0.0, 1.0],
            vec![0.0, 0.0, 0.0, 3.0, 6.0, 9.0],
            3,
        );
        // All control points at the endpoints -> linear per component.
        interpolant.set_out_tangents(Some(vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0]));
        interpolant.set_in_tangents(Some(vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]));
        assert_slice_near(interpolant.evaluate(0.5), &[1.5, 3.0, 4.5], 1e-5);
    }

    #[test]
    fn bezier_solve_bezier_parameter() {
        // Identity X curve: s == x.
        assert!(near(solve_bezier_parameter(0.3, 0.0, 0.0, 1.0, 1.0), 0.3, 1e-9));
        // Degenerate zero-length curve: Newton bails on a zero slope.
        let s = solve_bezier_parameter(0.5, 0.0, 0.0, 0.0, 1.0);
        assert!(s >= 0.0 && s <= 1.0);
    }

    #[test]
    fn interpolant_reexports_are_three_math_types() {
        // The re-exported names are the canonical three-math types.
        let interpolant = LinearInterpolant::new(vec![0.0, 1.0], vec![0.0, 1.0], 1);
        let _: &InterpolantBase = interpolant.base();
        let _: InterpolantSettings = InterpolantSettings::default();
        let _: Ending = Ending::ZeroCurvature;
        assert_eq!(Ending::ZeroCurvature.as_str(), "ZeroCurvatureEnding");
    }
}
