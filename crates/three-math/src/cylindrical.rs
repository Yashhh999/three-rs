//! Cylindrical coordinates — 1:1 port of three.js r188
//! [`Cylindrical.js`](https://github.com/mrdoob/three.js/blob/dev/src/math/Cylindrical.js).
//!
//! A `Cylindrical` represents a point in 3D space as `(radius, theta, y)`:
//!
//! * `radius` — the distance from the origin to a point in the x-z plane.
//! * `theta` — a counterclockwise angle in the x-z plane measured in radians
//!   from the positive z-axis.
//! * `y` — the height above the x-z plane.
//!
//! ```
//! use three_math::{Cylindrical, Vector3};
//!
//! let mut c = Cylindrical::new(1.0, 0.0, 0.0);
//! let _ = c.set_from_vector3(&Vector3::new(0.0, 2.0, 1.0));
//! assert!((c.radius - 1.0).abs() < 1e-6);
//! assert!((c.y - 2.0).abs() < 1e-6);
//! ```

use bytemuck::{Pod, Zeroable};

use crate::vector3::Vector3;

/// A point in 3D space expressed in cylindrical coordinates.
#[derive(Clone, Copy, PartialEq, Debug)]
#[repr(C)]
pub struct Cylindrical {
    /// The distance from the origin to a point in the x-z plane.
    pub radius: f32,
    /// A counterclockwise angle in the x-z plane measured from the positive
    /// z-axis.
    pub theta: f32,
    /// The height above the x-z plane.
    pub y: f32,
}

// SAFETY: `Cylindrical` is `#[repr(C)]` with three `f32` fields, so it has no
// padding and every bit pattern is a valid value.
#[expect(unsafe_code)] // workspace denies `unsafe_code`; this is a documented Pod impl
unsafe impl Pod for Cylindrical {}

// SAFETY: The all-zero bit pattern is `Cylindrical { radius: 0.0, theta: 0.0,
// y: 0.0 }`, a valid (degenerate) value.
#[expect(unsafe_code)] // workspace denies `unsafe_code`; this is a documented Zeroable impl
unsafe impl Zeroable for Cylindrical {}

impl Default for Cylindrical {
    fn default() -> Self {
        Self {
            radius: 1.0,
            theta: 0.0,
            y: 0.0,
        }
    }
}

impl Cylindrical {
    /// Constructs a new cylindrical with the given components.
    #[must_use]
    pub fn new(radius: f32, theta: f32, y: f32) -> Self {
        Self { radius, theta, y }
    }

    /// Sets the cylindrical components by copying the given values.
    pub fn set(&mut self, radius: f32, theta: f32, y: f32) -> &mut Self {
        self.radius = radius;
        self.theta = theta;
        self.y = y;
        self
    }

    /// Copies the values of `other` into this instance.
    pub fn copy(&mut self, other: &Cylindrical) -> &mut Self {
        self.radius = other.radius;
        self.theta = other.theta;
        self.y = other.y;
        self
    }

    /// Sets the cylindrical components from the given Cartesian vector.
    pub fn set_from_vector3(&mut self, v: &Vector3) -> &mut Self {
        self.set_from_cartesian_coords(v.x, v.y, v.z)
    }

    /// Sets the cylindrical components from the given Cartesian coordinates.
    pub fn set_from_cartesian_coords(&mut self, x: f32, y: f32, z: f32) -> &mut Self {
        self.radius = (x * x + z * z).sqrt();
        self.theta = x.atan2(z);
        self.y = y;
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

    fn assert_cylindrical(c: &Cylindrical, radius: f32, theta: f32, y: f32) {
        assert_close(c.radius, radius);
        assert_close(c.theta, theta);
        assert_close(c.y, y);
    }

    #[test]
    fn cylindrical_set_from_vector3() {
        // Hard-coded values produced by three.js r188
        //   new THREE.Cylindrical().setFromVector3(new THREE.Vector3(x, y, z))
        let cases: [([f32; 3], [f32; 3]); 10] = [
            ([1.0, 0.0, 0.0], [1.0, 1.5707963267948966, 0.0]),
            ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
            ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
            ([0.0, -1.0, 0.0], [0.0, 0.0, -1.0]),
            (
                [1.0, 1.0, 1.0],
                [1.4142135623730951, 0.7853981633974483, 1.0],
            ),
            (
                [-1.0, -1.0, -1.0],
                [1.4142135623730951, -2.356194490192345, -1.0],
            ),
            ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
            ([3.0, 4.0, 0.0], [3.0, 1.5707963267948966, 4.0]),
            ([0.0, 0.0, -5.0], [5.0, 3.141592653589793, 0.0]),
            (
                [0.3, 0.8, 0.52],
                [0.6003332412611874, 0.5232783222232023, 0.8],
            ),
        ];

        for (input, expected) in cases {
            let mut c = Cylindrical::default();
            let _ = c.set_from_vector3(&Vector3::new(input[0], input[1], input[2]));
            assert_cylindrical(&c, expected[0], expected[1], expected[2]);
        }
    }

    #[test]
    fn cylindrical_new_defaults_set_copy() {
        let c = Cylindrical::new(2.0, 0.5, 1.5);
        assert_eq!(
            c,
            Cylindrical {
                radius: 2.0,
                theta: 0.5,
                y: 1.5
            }
        );
        assert_eq!(Cylindrical::default(), Cylindrical::new(1.0, 0.0, 0.0));

        let mut c = Cylindrical::default();
        let _ = c.set(3.0, 0.25, 0.75);
        assert_eq!(c, Cylindrical::new(3.0, 0.25, 0.75));

        let mut copy = Cylindrical::default();
        let _ = copy.copy(&c);
        assert_eq!(copy, c);
    }

    #[test]
    fn cylindrical_set_from_cartesian_coords() {
        let mut c = Cylindrical::default();
        let _ = c.set_from_cartesian_coords(1.0, 2.0, 0.0);
        assert_cylindrical(&c, 1.0, std::f32::consts::FRAC_PI_2, 2.0);

        let mut c = Cylindrical::default();
        let _ = c.set_from_cartesian_coords(0.0, 0.0, 0.0);
        assert_cylindrical(&c, 0.0, 0.0, 0.0);

        let mut a = Cylindrical::default();
        let mut b = Cylindrical::default();
        let v = Vector3::new(3.0, 4.0, 0.0);
        let _ = a.set_from_vector3(&v);
        let _ = b.set_from_cartesian_coords(3.0, 4.0, 0.0);
        assert_eq!(a, b);
    }

    #[test]
    fn cylindrical_pod_layout() {
        use std::mem::{align_of, size_of};

        use bytemuck::Zeroable;

        assert_eq!(size_of::<Cylindrical>(), 12);
        assert_eq!(align_of::<Cylindrical>(), 4);
        assert_eq!(bytemuck::bytes_of(&Cylindrical::default()).len(), 12);
        let zero = Cylindrical::zeroed();
        assert_eq!(zero.radius, 0.0);
        assert_eq!(zero.theta, 0.0);
        assert_eq!(zero.y, 0.0);
    }
}
