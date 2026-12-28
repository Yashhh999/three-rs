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
//!
//! Upstream `BezierInterpolant.js` (COLLADA/Maya bezier tangents) is **not**
//! ported: it is not part of the frozen contract, `three-math` does not provide
//! it, and the keyframe-track crate maps `InterpolateBezier` to linear
//! interpolation. [`InterpolationMode::Bezier`] is kept for numeric parity and
//! falls back to [`LinearInterpolant`].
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
    ///
    /// No bezier interpolant is provided (see the module docs); the factory
    /// falls back to linear interpolation.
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
    ///
    /// [`InterpolationMode::Bezier`] falls back to a [`LinearInterpolant`]
    /// because no bezier interpolant is provided (see the module docs).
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
            Self::Smooth => Box::new(CubicInterpolant::new(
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
        assert_eq!(InterpolationMode::Smooth.to_u32(), 2302);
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
            Some(InterpolationMode::Smooth)
        );
        assert_eq!(
            InterpolationMode::from_u32(2303),
            Some(InterpolationMode::Bezier)
        );
        assert_eq!(InterpolationMode::from_u32(0), None);

        assert_eq!(InterpolationMode::Linear.as_str(), "InterpolateLinear");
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
            InterpolationMode::Smooth.create_interpolant(times.clone(), values.clone(), 1);
        assert_slice_near(interpolant.evaluate(0.5), &[5.0], 1e-5);

        // Bezier falls back to linear (no bezier interpolant is provided).
        let mut interpolant = InterpolationMode::Bezier.create_interpolant(times, values, 1);
        assert_slice_near(interpolant.evaluate(0.5), &[5.0], 1e-6);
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
