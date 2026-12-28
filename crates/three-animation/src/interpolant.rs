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
//! * [`InterpolationMode`] — a type alias for the canonical
//!   [`crate::keyframe_track::InterpolateMode`] enum (upstream
//!   `InterpolateDiscrete` / `InterpolateLinear` / `InterpolateSmooth` /
//!   `InterpolateBezier`). The alias exists so both historical names denote
//!   the same type; new code should use [`InterpolateMode`].
//!
//! Upstream `BezierInterpolant.js` (COLLADA/Maya bezier tangents) is **not**
//! ported: it is not part of the frozen contract, `three-math` does not provide
//! it, and [`InterpolateMode::Bezier`] falls back to [`LinearInterpolant`].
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

use crate::keyframe_track::InterpolateMode;

/// The interpolation strategy of a keyframe track.
///
/// **Type alias:** this is an alias for [`InterpolateMode`], the canonical
/// enum. Both names denote the same type, so values are freely interchangeable;
/// new code should prefer [`InterpolateMode`].
///
/// The alias is retained for source compatibility with the historical
/// `three_animation::interpolant::InterpolationMode` path. The upstream numeric
/// constants (`InterpolateDiscrete` = 2300, `InterpolateLinear` = 2301,
/// `InterpolateSmooth` = 2302, `InterpolateBezier` = 2303) are exposed as
/// [`InterpolateMode::INTERPOLATE_DISCRETE`],
/// [`InterpolateMode::INTERPOLATE_LINEAR`],
/// [`InterpolateMode::INTERPOLATE_SMOOTH`] and
/// [`InterpolateMode::INTERPOLATE_BEZIER`].
pub type InterpolationMode = InterpolateMode;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keyframe_track::InterpolateMode;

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
        // Catmull-Rom reproduces linear ramps exactly (zero-curvature endings).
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

        // Negative dot product is flipped (shortest-path fix): identity and
        // its negation have dot -1; after negation both are the identity and
        // the small-angle lerp fallback yields the identity (without the flip
        // the slerp would divide by sin(pi) = 0).
        let values = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0];
        let mut interpolant = QuaternionLinearInterpolant::new(vec![0.0, 1.0], values.to_vec(), 4);
        assert_slice_near(interpolant.evaluate(0.5), &[0.0, 0.0, 0.0, 1.0], 1e-6);

        // Stride 8 (two quaternions per sample): upstream writes every group
        // to result offset 0, so the last group wins and the tail stays zero.
        let values = [
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.70710678, 0.70710678, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0,
            0.0, 0.0,
        ];
        let mut interpolant = QuaternionLinearInterpolant::new(vec![0.0, 1.0], values.to_vec(), 8);
        assert_slice_near(
            interpolant.evaluate(0.0),
            &[0.0, 0.0, 0.70710677, 0.70710677, 0.0, 0.0, 0.0, 0.0],
            1e-6,
        );
        // At the last keyframe the whole last sample is copied.
        assert_slice_near(
            interpolant.evaluate(1.0),
            &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            1e-6,
        );
    }

    #[test]
    fn interpolation_mode_numeric_parity() {
        assert_eq!(InterpolationMode::Discrete.to_u32(), 2300);
        assert_eq!(InterpolationMode::Linear.to_u32(), 2301);
        assert_eq!(InterpolationMode::Cubic.to_u32(), 2302);
        assert_eq!(InterpolationMode::Bezier.to_u32(), 2303);

        assert_eq!(
            InterpolationMode::from_u32(2300),
            Some(InterpolationMode::Discrete)
        );
        assert_eq!(
            InterpolationMode::from_u32(2301),
            Some(InterpolationMode::Linear)
        );
        assert_eq!(
            InterpolationMode::from_u32(2302),
            Some(InterpolationMode::Cubic)
        );
        assert_eq!(
            InterpolationMode::from_u32(2303),
            Some(InterpolationMode::Bezier)
        );
        assert_eq!(InterpolationMode::from_u32(0), None);

        assert_eq!(InterpolationMode::Linear.as_str(), "Linear");
        assert_eq!(InterpolationMode::default(), InterpolationMode::Linear);
        assert_eq!(InterpolationMode::INTERPOLATE_SMOOTH, 2302);
    }

    #[test]
    fn interpolation_mode_factory() {
        let times = vec![0.0, 1.0];
        let values = vec![0.0, 10.0];

        let mut interpolant =
            InterpolationMode::Linear.create_interpolant(times.clone(), values.clone(), 1);
        assert_slice_near(interpolant.evaluate(0.5), &[5.0], 1e-6);

        let mut interpolant =
            InterpolationMode::Discrete.create_interpolant(times.clone(), values.clone(), 1);
        assert_slice_near(interpolant.evaluate(0.5), &[0.0], 1e-6);

        let mut interpolant =
            InterpolationMode::Cubic.create_interpolant(times.clone(), values.clone(), 1);
        assert_slice_near(interpolant.evaluate(0.5), &[5.0], 1e-5);

        // Bezier falls back to linear (no bezier interpolant is provided).
        let mut interpolant = InterpolationMode::Bezier.create_interpolant(times, values, 1);
        assert_slice_near(interpolant.evaluate(0.5), &[5.0], 1e-6);
    }

    #[test]
    fn interpolation_mode_is_interpolate_mode_alias() {
        // `InterpolationMode` is a type alias for `InterpolateMode`: values
        // flow freely between the two names and both expose the same API.
        let mode: InterpolateMode = InterpolationMode::Cubic;
        assert_eq!(mode, InterpolateMode::Cubic);
        assert_eq!(InterpolationMode::from_u32(2302), Some(mode));
        assert_eq!(InterpolateMode::from_upstream(2302), Some(mode));
        assert_eq!(mode.to_u32(), mode.as_upstream() as u32);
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
