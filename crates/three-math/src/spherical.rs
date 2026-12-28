//! Spherical coordinates — 1:1 port of three.js r188
//! [`Spherical.js`](https://github.com/mrdoob/three.js/blob/dev/src/math/Spherical.js).
//!
//! A `Spherical` represents a point in 3D space as `(radius, phi, theta)`:
//!
//! * `radius` — the Euclidean distance from the point to the origin.
//! * `phi` — the polar angle in radians from the y (up) axis.
//! * `theta` — the azimuthal angle in radians around the y (up) axis, measured
//!   from the positive z-axis towards the positive x-axis.
//!
//! ```
//! use three_math::{Spherical, Vector3};
//!
//! let mut s = Spherical::new(1.0, 0.0, 0.0);
//! let _ = s.set_from_vector3(&Vector3::new(0.0, 0.0, 1.0));
//! assert!((s.radius - 1.0).abs() < 1e-6);
//! assert!((s.phi - std::f32::consts::FRAC_PI_2).abs() < 1e-6);
//! assert!(s.theta.abs() < 1e-6);
//! ```

use bytemuck::{Pod, Zeroable};

use crate::vector3::Vector3;

/// The epsilon used by [`Spherical::make_safe`], matching `0.000001` in three.js.
pub const EPS: f32 = 1e-6;

/// A point in 3D space expressed in spherical coordinates.
#[derive(Clone, Copy, PartialEq, Debug)]
#[repr(C)]
pub struct Spherical {
    /// The radius, or the Euclidean distance from the point to the origin.
    pub radius: f32,
    /// The polar angle in radians from the y (up) axis.
    pub phi: f32,
    /// The azimuthal angle in radians around the y (up) axis.
    pub theta: f32,
}

// SAFETY: `Spherical` is `#[repr(C)]` with three `f32` fields, so it has no
// padding and every bit pattern is a valid value.
#[expect(unsafe_code)] // workspace denies `unsafe_code`; this is a documented Pod impl
unsafe impl Pod for Spherical {}

// SAFETY: The all-zero bit pattern is `Spherical { radius: 0.0, phi: 0.0,
// theta: 0.0 }`, a valid (degenerate) value.
#[expect(unsafe_code)] // workspace denies `unsafe_code`; this is a documented Zeroable impl
unsafe impl Zeroable for Spherical {}

impl Default for Spherical {
    fn default() -> Self {
        Self {
            radius: 1.0,
            phi: 0.0,
            theta: 0.0,
        }
    }
}

impl Spherical {
    /// Constructs a new spherical with the given components.
    #[must_use]
    pub fn new(radius: f32, phi: f32, theta: f32) -> Self {
        Self { radius, phi, theta }
    }

    /// Sets the spherical components by copying the given values.
    pub fn set(&mut self, radius: f32, phi: f32, theta: f32) -> &mut Self {
        self.radius = radius;
        self.phi = phi;
        self.theta = theta;
        self
    }

    /// Copies the values of `other` into this instance.
    pub fn copy(&mut self, other: &Spherical) -> &mut Self {
        self.radius = other.radius;
        self.phi = other.phi;
        self.theta = other.theta;
        self
    }

    /// Restricts the polar angle [`Spherical::phi`] to be between `0.000001`
    /// and `pi - 0.000001`.
    pub fn make_safe(&mut self) -> &mut Self {
        self.phi = self.phi.clamp(EPS, std::f32::consts::PI - EPS);
        self
    }

    /// Sets the spherical components from the given Cartesian vector.
    pub fn set_from_vector3(&mut self, v: &Vector3) -> &mut Self {
        self.set_from_cartesian_coords(v.x, v.y, v.z)
    }

    /// Sets the spherical components from the given Cartesian coordinates.
    pub fn set_from_cartesian_coords(&mut self, x: f32, y: f32, z: f32) -> &mut Self {
        self.radius = (x * x + y * y + z * z).sqrt();

        if self.radius == 0.0 {
            self.theta = 0.0;
            self.phi = 0.0;
        } else {
            self.theta = x.atan2(z);
            self.phi = (y / self.radius).clamp(-1.0, 1.0).acos();
        }

        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPS_TEST: f32 = 1e-6;

    fn assert_close(a: f32, b: f32) {
        assert!(
            (a - b).abs() <= EPS_TEST,
            "expected {a} to be within {EPS_TEST} of {b} (diff {})",
            (a - b).abs()
        );
    }

    fn assert_spherical(s: &Spherical, radius: f32, phi: f32, theta: f32) {
        assert_close(s.radius, radius);
        assert_close(s.phi, phi);
        assert_close(s.theta, theta);
    }

    #[test]
    fn spherical_set_from_vector3() {
        // Hard-coded values produced by three.js r188
        //   new THREE.Spherical().setFromVector3(new THREE.Vector3(x, y, z))
        let cases: [([f32; 3], [f32; 3]); 10] = [
            (
                [1.0, 0.0, 0.0],
                [1.0, 1.5707963267948966, 1.5707963267948966],
            ),
            ([0.0, 1.0, 0.0], [1.0, 0.0, 0.0]),
            ([0.0, 0.0, 1.0], [1.0, 1.5707963267948966, 0.0]),
            ([0.0, -1.0, 0.0], [1.0, 3.141592653589793, 0.0]),
            (
                [1.0, 1.0, 1.0],
                [1.7320508075688772, 0.9553166181245093, 0.7853981633974483],
            ),
            (
                [-1.0, -1.0, -1.0],
                [1.7320508075688772, 2.186276035465284, -2.356194490192345],
            ),
            ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
            (
                [3.0, 4.0, 0.0],
                [5.0, 0.6435011087932844, 1.5707963267948966],
            ),
            (
                [0.0, 0.0, -5.0],
                [5.0, 1.5707963267948966, 3.141592653589793],
            ),
            (
                [0.3, 0.8, 0.52],
                [1.0001999800059994, 0.6437676482655185, 0.5232783222232023],
            ),
        ];

        for (input, expected) in cases {
            let mut s = Spherical::default();
            let _ = s.set_from_vector3(&Vector3::new(input[0], input[1], input[2]));
            assert_spherical(&s, expected[0], expected[1], expected[2]);
        }
    }

    #[test]
    fn spherical_make_safe() {
        // Hard-coded values produced by three.js r188
        //   new THREE.Spherical(1, phi, 0).makeSafe().phi
        let cases: [(f32, f32); 5] = [
            (-1.0, 0.000001),
            (10.0, 3.141591653589793),
            (0.5, 0.5),
            (0.0, 0.000001),
            (std::f32::consts::PI, 3.141591653589793),
        ];

        for (phi, expected) in cases {
            let mut s = Spherical::new(1.0, phi, 0.0);
            let _ = s.make_safe();
            assert_close(s.phi, expected);
        }

        // make_safe only touches phi.
        let mut s = Spherical::new(2.0, -1.0, 0.75);
        let _ = s.make_safe();
        assert_eq!(s.radius, 2.0);
        assert_eq!(s.theta, 0.75);
    }

    #[test]
    fn spherical_new_defaults_set_copy() {
        let s = Spherical::new(2.0, 0.5, 1.5);
        assert_eq!(
            s,
            Spherical {
                radius: 2.0,
                phi: 0.5,
                theta: 1.5
            }
        );
        assert_eq!(Spherical::default(), Spherical::new(1.0, 0.0, 0.0));

        let mut s = Spherical::default();
        let _ = s.set(3.0, 0.25, 0.75);
        assert_eq!(s, Spherical::new(3.0, 0.25, 0.75));

        let mut copy = Spherical::default();
        let _ = copy.copy(&s);
        assert_eq!(copy, s);
    }

    #[test]
    fn spherical_set_from_cartesian_coords() {
        let mut s = Spherical::default();
        let _ = s.set_from_cartesian_coords(1.0, 0.0, 0.0);
        assert_spherical(
            &s,
            1.0,
            std::f32::consts::FRAC_PI_2,
            std::f32::consts::FRAC_PI_2,
        );

        // The zero vector is a special case: theta and phi are both zero.
        let mut s = Spherical::default();
        let _ = s.set_from_cartesian_coords(0.0, 0.0, 0.0);
        assert_spherical(&s, 0.0, 0.0, 0.0);

        // set_from_vector3 is a thin wrapper around set_from_cartesian_coords.
        let mut a = Spherical::default();
        let mut b = Spherical::default();
        let v = Vector3::new(3.0, 4.0, 0.0);
        let _ = a.set_from_vector3(&v);
        let _ = b.set_from_cartesian_coords(3.0, 4.0, 0.0);
        assert_eq!(a, b);
    }

    #[test]
    fn spherical_pod_layout() {
        use std::mem::{align_of, size_of};

        use bytemuck::Zeroable;

        assert_eq!(size_of::<Spherical>(), 12);
        assert_eq!(align_of::<Spherical>(), 4);
        assert_eq!(bytemuck::bytes_of(&Spherical::default()).len(), 12);
        let zero = Spherical::zeroed();
        assert_eq!(zero.radius, 0.0);
        assert_eq!(zero.phi, 0.0);
        assert_eq!(zero.theta, 0.0);
    }
}
