//! Euler angles — 1:1 port of three.js r188 [`Euler.js`](https://github.com/mrdoob/three.js/blob/dev/src/math/Euler.js).
//!
//! Euler angles describe a rotational transformation by rotating an object on
//! its various axes in specified amounts per axis, and a specified axis order.
//!
//! ```
//! use three_math::{Euler, Vector3};
//!
//! let euler = Euler::new(0.0, 0.0, std::f32::consts::FRAC_PI_2, "XYZ");
//! let v = Vector3::new(1.0, 0.0, 0.0).apply_quaternion(&euler.to_quaternion());
//! assert!((v.x - 0.0).abs() < 1e-6);
//! assert!((v.y - 1.0).abs() < 1e-6);
//!
//! let q = three_math::Quaternion::new(0.0, 0.0, 0.0, 1.0);
//! let back = Euler::from_quaternion(&q);
//! assert_eq!(back, Euler::default());
//! ```

use std::fmt;
use std::str::FromStr;

use bytemuck::{Pod, Zeroable};

use crate::matrix4::Matrix4;
use crate::quaternion::Quaternion;
use crate::vector3::Vector3;

/// The default Euler rotation order, mirroring `Euler.DEFAULT_ORDER` (`'XYZ'`).
pub const DEFAULT_ORDER: EulerOrder = EulerOrder::XYZ;

/// Error returned by [`EulerOrder::from_str`] when the input is not one of the
/// six three.js rotation orders.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct ParseEulerOrderError;

impl fmt::Display for ParseEulerOrderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("invalid Euler order: expected one of 'XYZ', 'YXZ', 'ZXY', 'ZYX', 'YZX', 'XZY'")
    }
}

impl std::error::Error for ParseEulerOrderError {}

/// The six intrinsic rotation orders supported by three.js.
///
/// three.js uses *intrinsic* rotations: each rotation is performed around the
/// local axes of the already rotated object. For `'XYZ'` the object is rotated
/// around its local X axis first, then its local Y axis and finally its local
/// Z axis, which equals the rotation matrix `Rx * Ry * Rz`.
///
/// The variants are spelled in upper case so that [`Display`] / [`FromStr`]
/// round-trip losslessly with the JavaScript string representation (`'XYZ'`,
/// `'YXZ'`, `'ZXY'`, `'ZYX'`, `'YZX'`, `'XZY'`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[repr(u32)] // stable discriminants; `repr(C)` on a fieldless enum is equivalent
#[allow(non_camel_case_types)] // three.js spells the orders in upper case
pub enum EulerOrder {
    /// Rotate around X, then Y, then Z (intrinsic).
    #[default]
    XYZ,
    /// Rotate around Y, then X, then Z (intrinsic).
    YXZ,
    /// Rotate around Z, then X, then Y (intrinsic).
    ZXY,
    /// Rotate around Z, then Y, then X (intrinsic).
    ZYX,
    /// Rotate around Y, then Z, then X (intrinsic).
    YZX,
    /// Rotate around X, then Z, then Y (intrinsic).
    XZY,
}

impl EulerOrder {
    /// Returns the three.js string spelling of this order (e.g. `"XYZ"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::XYZ => "XYZ",
            Self::YXZ => "YXZ",
            Self::ZXY => "ZXY",
            Self::ZYX => "ZYX",
            Self::YZX => "YZX",
            Self::XZY => "XZY",
        }
    }
}

impl fmt::Display for EulerOrder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for EulerOrder {
    type Err = ParseEulerOrderError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "XYZ" => Ok(Self::XYZ),
            "YXZ" => Ok(Self::YXZ),
            "ZXY" => Ok(Self::ZXY),
            "ZYX" => Ok(Self::ZYX),
            "YZX" => Ok(Self::YZX),
            "XZY" => Ok(Self::XZY),
            _ => Err(ParseEulerOrderError),
        }
    }
}

impl From<&str> for EulerOrder {
    fn from(s: &str) -> Self {
        s.parse()
            .unwrap_or_else(|_| panic!("EulerOrder: invalid order '{s}'"))
    }
}

// SAFETY: `EulerOrder` is a fieldless `#[repr(u32)]` enum. Every value produced
// by the public API is one of the six valid discriminants, the type is `Copy`,
// has no padding and is `'static`. The impl is required by the frozen contract
// (GPU upload of `Euler`); see CONTRACTS.md §0.3 and §4.6.
#[expect(unsafe_code)] // workspace denies `unsafe_code`; this is a documented Pod impl
unsafe impl Pod for EulerOrder {}

// SAFETY: The all-zero bit pattern is the valid discriminant `EulerOrder::XYZ`.
#[expect(unsafe_code)] // workspace denies `unsafe_code`; this is a documented Zeroable impl
unsafe impl Zeroable for EulerOrder {}

/// A set of Euler angles `(x, y, z)` plus the [`EulerOrder`] they are applied in.
///
/// The fields are public so the type can be constructed with a struct literal
/// and uploaded to the GPU as a `#[repr(C)]` value.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
#[repr(C)]
pub struct Euler {
    /// The angle of the x axis in radians.
    pub x: f32,
    /// The angle of the y axis in radians.
    pub y: f32,
    /// The angle of the z axis in radians.
    pub z: f32,
    /// The order the rotations are applied in.
    pub order: EulerOrder,
}

// SAFETY: `Euler` is `#[repr(C)]` with four `u32`-sized fields (`f32`, `f32`,
// `f32`, `EulerOrder`), so it has no padding. `EulerOrder` is `Pod` and every
// value of `Euler` is reachable through the public API.
#[expect(unsafe_code)] // workspace denies `unsafe_code`; this is a documented Pod impl
unsafe impl Pod for Euler {}

// SAFETY: The all-zero bit pattern is `Euler { x: 0.0, y: 0.0, z: 0.0,
// order: EulerOrder::XYZ }`, a valid value.
#[expect(unsafe_code)] // workspace denies `unsafe_code`; this is a documented Zeroable impl
unsafe impl Zeroable for Euler {}

impl Euler {
    /// Constructs a new Euler instance.
    ///
    /// # Examples
    ///
    /// ```
    /// use three_math::Euler;
    /// let e = Euler::new(0.1, 0.2, 0.3, "XYZ");
    /// assert_eq!(e.order, three_math::EulerOrder::XYZ);
    /// ```
    #[must_use]
    pub fn new(x: f32, y: f32, z: f32, order: impl Into<EulerOrder>) -> Self {
        Self {
            x,
            y,
            z,
            order: order.into(),
        }
    }

    /// Sets the Euler components. `None` keeps the current order.
    pub fn set(&mut self, x: f32, y: f32, z: f32, order: Option<EulerOrder>) -> &mut Self {
        self.x = x;
        self.y = y;
        self.z = z;
        if let Some(order) = order {
            self.order = order;
        }
        self
    }

    /// Copies the values of `other` into this instance.
    pub fn copy(&mut self, other: &Euler) -> &mut Self {
        self.x = other.x;
        self.y = other.y;
        self.z = other.z;
        self.order = other.order;
        self
    }

    /// Sets the angles of this Euler instance from a pure rotation matrix.
    ///
    /// `m` must have a pure rotation matrix in its upper 3x3 block (i.e.
    /// unscaled). `None` keeps the current order. `update` is accepted for
    /// API parity with three.js' `onChange` callback and is a no-op in Rust.
    pub fn set_from_rotation_matrix(
        &mut self,
        m: &Matrix4,
        order: Option<EulerOrder>,
        _update: bool,
    ) -> &mut Self {
        let te = &m.elements;
        let m11 = te[0];
        let m12 = te[4];
        let m13 = te[8];
        let m21 = te[1];
        let m22 = te[5];
        let m23 = te[9];
        let m31 = te[2];
        let m32 = te[6];
        let m33 = te[10];

        let order = order.unwrap_or(self.order);

        match order {
            EulerOrder::XYZ => {
                self.y = m13.clamp(-1.0, 1.0).asin();

                if m13.abs() < 0.999_999_9 {
                    self.x = (-m23).atan2(m33);
                    self.z = (-m12).atan2(m11);
                } else {
                    self.x = m32.atan2(m22);
                    self.z = 0.0;
                }
            }
            EulerOrder::YXZ => {
                self.x = (-m23).clamp(-1.0, 1.0).asin();

                if m23.abs() < 0.999_999_9 {
                    self.y = m13.atan2(m33);
                    self.z = m21.atan2(m22);
                } else {
                    self.y = (-m31).atan2(m11);
                    self.z = 0.0;
                }
            }
            EulerOrder::ZXY => {
                self.x = m32.clamp(-1.0, 1.0).asin();

                if m32.abs() < 0.999_999_9 {
                    self.y = (-m31).atan2(m33);
                    self.z = (-m12).atan2(m22);
                } else {
                    self.y = 0.0;
                    self.z = m21.atan2(m11);
                }
            }
            EulerOrder::ZYX => {
                self.y = (-m31).clamp(-1.0, 1.0).asin();

                if m31.abs() < 0.999_999_9 {
                    self.x = m32.atan2(m33);
                    self.z = m21.atan2(m11);
                } else {
                    self.x = 0.0;
                    self.z = (-m12).atan2(m22);
                }
            }
            EulerOrder::YZX => {
                self.z = m21.clamp(-1.0, 1.0).asin();

                if m21.abs() < 0.999_999_9 {
                    self.x = (-m23).atan2(m22);
                    self.y = (-m31).atan2(m11);
                } else {
                    self.x = 0.0;
                    self.y = m13.atan2(m33);
                }
            }
            EulerOrder::XZY => {
                self.z = (-m12).clamp(-1.0, 1.0).asin();

                if m12.abs() < 0.999_999_9 {
                    self.x = m32.atan2(m22);
                    self.y = m13.atan2(m11);
                } else {
                    self.x = (-m23).atan2(m33);
                    self.y = 0.0;
                }
            }
        }

        self.order = order;
        self
    }

    /// Sets the angles of this Euler instance from a normalized quaternion.
    ///
    /// Mirrors three.js `setFromQuaternion(q, order, update)`: the quaternion
    /// is converted to a rotation matrix and then fed through
    /// [`Euler::set_from_rotation_matrix`]. The current order is used.
    pub fn set_from_quaternion(&mut self, q: &Quaternion, update: bool) -> &mut Self {
        let mut m = Matrix4::new();
        make_rotation_from_quaternion(&mut m, q);
        self.set_from_rotation_matrix(&m, Some(self.order), update)
    }

    /// Creates a new Euler from a normalized quaternion using the default order.
    #[must_use]
    pub fn from_quaternion(q: &Quaternion) -> Self {
        let mut euler = Self::default();
        let _ = euler.set_from_quaternion(q, true);
        euler
    }

    /// Returns the quaternion equivalent of this Euler angle.
    ///
    /// Mirrors three.js `Quaternion::setFromEuler(this)`.
    #[must_use]
    pub fn to_quaternion(&self) -> Quaternion {
        quaternion_from_euler(self)
    }

    /// Sets the angles of this Euler instance from the given vector.
    pub fn set_from_vector3(&mut self, v: &Vector3, order: Option<EulerOrder>) -> &mut Self {
        self.set(v.x, v.y, v.z, order)
    }

    /// Resets the Euler angle with a new order by creating a quaternion from
    /// this Euler angle and then setting this Euler angle with the quaternion
    /// and the new order.
    ///
    /// Warning: this discards revolution information.
    pub fn reorder(&mut self, new_order: EulerOrder) -> &mut Self {
        let q = self.to_quaternion();
        self.order = new_order;
        self.set_from_quaternion(&q, true)
    }

    /// Returns `true` if this Euler instance is equal to `other`.
    ///
    /// This is an *exact* comparison, matching three.js' `===` semantics.
    #[must_use]
    #[allow(clippy::float_cmp)] // three.js uses exact `===` comparison
    pub fn equals(&self, other: &Euler) -> bool {
        self.x == other.x && self.y == other.y && self.z == other.z && self.order == other.order
    }

    /// Sets this Euler instance's components from the first three entries of
    /// `array`. The order is reset to [`DEFAULT_ORDER`].
    #[must_use]
    pub fn from_array(array: &[f32]) -> Self {
        Self {
            x: array.first().copied().unwrap_or(0.0),
            y: array.get(1).copied().unwrap_or(0.0),
            z: array.get(2).copied().unwrap_or(0.0),
            order: DEFAULT_ORDER,
        }
    }

    /// Returns the components of this Euler instance as `[x, y, z]`.
    #[must_use]
    pub fn to_array(&self) -> [f32; 3] {
        [self.x, self.y, self.z]
    }
}

/// Fills `m` with the rotation matrix of `q`.
///
/// This is exactly `Matrix4::makeRotationFromQuaternion(q)`, which three.js
/// implements as `compose(zero, q, one)`.
fn make_rotation_from_quaternion(m: &mut Matrix4, q: &Quaternion) {
    let x = q.x;
    let y = q.y;
    let z = q.z;
    let w = q.w;

    let x2 = x + x;
    let y2 = y + y;
    let z2 = z + z;
    let xx = x * x2;
    let xy = x * y2;
    let xz = x * z2;
    let yy = y * y2;
    let yz = y * z2;
    let zz = z * z2;
    let wx = w * x2;
    let wy = w * y2;
    let wz = w * z2;

    let e = &mut m.elements;
    e[0] = 1.0 - (yy + zz);
    e[1] = xy + wz;
    e[2] = xz - wy;
    e[3] = 0.0;
    e[4] = xy - wz;
    e[5] = 1.0 - (xx + zz);
    e[6] = yz + wx;
    e[7] = 0.0;
    e[8] = xz + wy;
    e[9] = yz - wx;
    e[10] = 1.0 - (xx + yy);
    e[11] = 0.0;
    e[12] = 0.0;
    e[13] = 0.0;
    e[14] = 0.0;
    e[15] = 1.0;
}

/// Mirrors three.js `Quaternion::setFromEuler(euler)`.
fn quaternion_from_euler(euler: &Euler) -> Quaternion {
    let x = euler.x;
    let y = euler.y;
    let z = euler.z;

    let c1 = (x / 2.0).cos();
    let c2 = (y / 2.0).cos();
    let c3 = (z / 2.0).cos();
    let s1 = (x / 2.0).sin();
    let s2 = (y / 2.0).sin();
    let s3 = (z / 2.0).sin();

    let (qx, qy, qz, qw) = match euler.order {
        EulerOrder::XYZ => (
            s1 * c2 * c3 + c1 * s2 * s3,
            c1 * s2 * c3 - s1 * c2 * s3,
            c1 * c2 * s3 + s1 * s2 * c3,
            c1 * c2 * c3 - s1 * s2 * s3,
        ),
        EulerOrder::YXZ => (
            s1 * c2 * c3 + c1 * s2 * s3,
            c1 * s2 * c3 - s1 * c2 * s3,
            c1 * c2 * s3 - s1 * s2 * c3,
            c1 * c2 * c3 + s1 * s2 * s3,
        ),
        EulerOrder::ZXY => (
            s1 * c2 * c3 - c1 * s2 * s3,
            c1 * s2 * c3 + s1 * c2 * s3,
            c1 * c2 * s3 + s1 * s2 * c3,
            c1 * c2 * c3 - s1 * s2 * s3,
        ),
        EulerOrder::ZYX => (
            s1 * c2 * c3 - c1 * s2 * s3,
            c1 * s2 * c3 + s1 * c2 * s3,
            c1 * c2 * s3 - s1 * s2 * c3,
            c1 * c2 * c3 + s1 * s2 * s3,
        ),
        EulerOrder::YZX => (
            s1 * c2 * c3 + c1 * s2 * s3,
            c1 * s2 * c3 + s1 * c2 * s3,
            c1 * c2 * s3 - s1 * s2 * c3,
            c1 * c2 * c3 - s1 * s2 * s3,
        ),
        EulerOrder::XZY => (
            s1 * c2 * c3 - c1 * s2 * s3,
            c1 * s2 * c3 - s1 * c2 * s3,
            c1 * c2 * s3 + s1 * s2 * c3,
            c1 * c2 * c3 + s1 * s2 * s3,
        ),
    };

    Quaternion::new(qx, qy, qz, qw)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vector3::Vector3;

    const EPS: f32 = 1e-6;

    fn assert_close(a: f32, b: f32) {
        assert!(
            (a - b).abs() <= EPS,
            "expected {a} to be within {EPS} of {b} (diff {})",
            (a - b).abs()
        );
    }

    fn assert_quat_close(q: &Quaternion, expected: [f32; 4]) {
        assert_close(q.x, expected[0]);
        assert_close(q.y, expected[1]);
        assert_close(q.z, expected[2]);
        assert_close(q.w, expected[3]);
    }

    /// Asserts that two quaternions represent the same rotation (`q` and `-q`
    /// are equivalent, and the Euler extraction may pick either branch).
    fn assert_quat_equiv(a: &Quaternion, b: &Quaternion) {
        let dot = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        let b = if dot < 0.0 {
            Quaternion::new(-b.x, -b.y, -b.z, -b.w)
        } else {
            *b
        };
        assert_close(a.x, b.x);
        assert_close(a.y, b.y);
        assert_close(a.z, b.z);
        assert_close(a.w, b.w);
    }

    fn assert_euler_close(e: &Euler, expected: [f32; 3], order: EulerOrder) {
        assert_close(e.x, expected[0]);
        assert_close(e.y, expected[1]);
        assert_close(e.z, expected[2]);
        assert_eq!(e.order, order);
    }

    #[test]
    fn euler_xyz_order_matches_js() {
        // Values produced by three.js r188:
        //   new THREE.Euler(0.1, 0.2, 0.3, 'XYZ')
        //   new THREE.Quaternion().setFromEuler(euler)
        let euler = Euler::new(0.1, 0.2, 0.3, "XYZ");
        assert_quat_close(
            &euler.to_quaternion(),
            [
                0.06407134770607115,
                0.09115754934299071,
                0.15343930202422257,
                0.9818561728660807,
            ],
        );

        // Second hard-coded case: Euler(1, -2, 0.5, 'XYZ').
        let euler = Euler::new(1.0, -2.0, 0.5, "XYZ");
        assert_quat_close(
            &euler.to_quaternion(),
            [
                0.06828396901752029,
                -0.7795895376788292,
                -0.2735722138878818,
                0.5592277676451758,
            ],
        );

        // Third hard-coded case: Euler(-0.7, 0.3, 2, 'XYZ').
        let euler = Euler::new(-0.7, 0.3, 2.0, "XYZ");
        assert_quat_close(
            &euler.to_quaternion(),
            [
                -0.06506400942884427,
                0.3611451920063274,
                0.7538927504523106,
                0.5449647197601016,
            ],
        );
    }

    #[test]
    fn euler_yxz_order_matches_js() {
        let euler = Euler::new(0.1, 0.2, 0.3, "YXZ");
        assert_quat_close(
            &euler.to_quaternion(),
            [
                0.06407134770607115,
                0.09115754934299071,
                0.14357217502739189,
                0.9833474432563557,
            ],
        );

        let euler = Euler::new(1.0, -2.0, 0.5, "YXZ");
        assert_quat_close(
            &euler.to_quaternion(),
            [
                0.06828396901752029,
                -0.7795895376788292,
                0.5081902780314628,
                0.35961103101994546,
            ],
        );

        let euler = Euler::new(-0.7, 0.3, 2.0, "YXZ");
        assert_quat_close(
            &euler.to_quaternion(),
            [
                -0.06506400942884427,
                0.3611451920063274,
                0.8092651005851924,
                0.45872739393085576,
            ],
        );
    }

    #[test]
    fn euler_zxy_zyx_yzx_xzy_orders() {
        let cases: [(EulerOrder, [f32; 4]); 4] = [
            (
                EulerOrder::ZXY,
                [
                    0.03427079855048209,
                    0.10602051106179562,
                    0.15343930202422257,
                    0.9818561728660807,
                ],
            ),
            (
                EulerOrder::ZYX,
                [
                    0.03427079855048209,
                    0.10602051106179562,
                    0.14357217502739189,
                    0.9833474432563557,
                ],
            ),
            (
                EulerOrder::YZX,
                [
                    0.06407134770607115,
                    0.10602051106179562,
                    0.14357217502739189,
                    0.9818561728660807,
                ],
            ),
            (
                EulerOrder::XZY,
                [
                    0.03427079855048209,
                    0.09115754934299071,
                    0.15343930202422257,
                    0.9833474432563557,
                ],
            ),
        ];

        for (order, expected) in cases {
            let euler = Euler::new(0.1, 0.2, 0.3, order);
            assert_quat_close(&euler.to_quaternion(), expected);
        }

        // The same four orders with a second, non-trivial angle set.
        let euler = Euler::new(1.0, -2.0, 0.5, EulerOrder::ZXY);
        assert_quat_close(
            &euler.to_quaternion(),
            [
                0.43367995445831264,
                -0.6514171050748608,
                -0.2735722138878818,
                0.5592277676451758,
            ],
        );
        let euler = Euler::new(1.0, -2.0, 0.5, EulerOrder::ZYX);
        assert_quat_close(
            &euler.to_quaternion(),
            [
                0.43367995445831264,
                -0.6514171050748608,
                0.5081902780314628,
                0.35961103101994546,
            ],
        );
        let euler = Euler::new(1.0, -2.0, 0.5, EulerOrder::YZX);
        assert_quat_close(
            &euler.to_quaternion(),
            [
                0.06828396901752029,
                -0.6514171050748608,
                0.5081902780314628,
                0.5592277676451758,
            ],
        );
        let euler = Euler::new(1.0, -2.0, 0.5, EulerOrder::XZY);
        assert_quat_close(
            &euler.to_quaternion(),
            [
                0.43367995445831264,
                -0.7795895376788292,
                -0.2735722138878818,
                0.35961103101994546,
            ],
        );
    }

    #[test]
    fn euler_set_from_quaternion_roundtrip() {
        let orders = [
            EulerOrder::XYZ,
            EulerOrder::YXZ,
            EulerOrder::ZXY,
            EulerOrder::ZYX,
            EulerOrder::YZX,
            EulerOrder::XZY,
        ];
        let angle_sets = [
            [0.1, 0.2, 0.3],
            [1.0, -2.0, 0.5],
            [-0.7, 0.3, 2.0],
            [0.123456789, -0.987654321, 2.3456789],
        ];

        // The Euler -> quaternion -> Euler round trip preserves the rotation
        // (not necessarily the angles: Euler representations are not unique).
        for order in orders {
            for a in angle_sets {
                let euler = Euler::new(a[0], a[1], a[2], order);
                let q = euler.to_quaternion();
                let mut back = Euler::default();
                back.order = order;
                let _ = back.set_from_quaternion(&q, true);
                assert_eq!(back.order, order);
                assert_quat_equiv(&back.to_quaternion(), &q);
            }
        }

        // Hard-coded three.js round-trip results (the angles are *not* the
        // original ones because the representation is not unique).
        //   new THREE.Euler().setFromQuaternion(
        //     new THREE.Quaternion().setFromEuler(new THREE.Euler(1, -2, 0.5, 'XYZ')),
        //     'XYZ')
        let euler = Euler::new(1.0, -2.0, 0.5, "XYZ");
        let q = euler.to_quaternion();
        let mut back = Euler::default();
        let _ = back.set_from_quaternion(&q, true);
        assert_euler_close(
            &back,
            [-2.141592653589793, -1.1415926535897933, -2.6415926535897927],
            EulerOrder::XYZ,
        );

        //   new THREE.Euler().setFromQuaternion(
        //     new THREE.Quaternion().setFromEuler(new THREE.Euler(-0.7, 0.3, 2, 'YZX')),
        //     'YZX')
        let euler = Euler::new(-0.7, 0.3, 2.0, "YZX");
        let q = euler.to_quaternion();
        let mut back = Euler::default();
        back.order = EulerOrder::YZX;
        let _ = back.set_from_quaternion(&q, true);
        assert_euler_close(
            &back,
            [2.4415926535897929, -2.8415926535897933, 1.1415926535897933],
            EulerOrder::YZX,
        );

        // from_quaternion uses the default order.
        let q = Quaternion::new(0.0, 0.0, 0.0, 1.0);
        assert_eq!(Euler::from_quaternion(&q), Euler::default());
    }

    #[test]
    fn euler_to_quaternion_xyz() {
        // Identity.
        assert_quat_close(
            &Euler::new(0.0, 0.0, 0.0, "XYZ").to_quaternion(),
            [0.0, 0.0, 0.0, 1.0],
        );

        // 90 degree rotations about each axis.
        let half_pi = std::f32::consts::FRAC_PI_2;

        assert_quat_close(
            &Euler::new(half_pi, 0.0, 0.0, "XYZ").to_quaternion(),
            [(half_pi / 2.0).sin(), 0.0, 0.0, (half_pi / 2.0).cos()],
        );
        assert_quat_close(
            &Euler::new(0.0, half_pi, 0.0, "XYZ").to_quaternion(),
            [0.0, (half_pi / 2.0).sin(), 0.0, (half_pi / 2.0).cos()],
        );
        assert_quat_close(
            &Euler::new(0.0, 0.0, half_pi, "XYZ").to_quaternion(),
            [0.0, 0.0, (half_pi / 2.0).sin(), (half_pi / 2.0).cos()],
        );

        // Gimbal lock: Euler(PI, PI/2, 0, 'XYZ') is a 180 degree Z rotation
        // composed with a 90 degree Y rotation; the quaternion is
        // (sqrt(1/2), 0, sqrt(1/2), 0) up to numerical noise.
        let q = Euler::new(
            std::f32::consts::PI,
            std::f32::consts::FRAC_PI_2,
            0.0,
            "XYZ",
        )
        .to_quaternion();
        assert_close(q.x, std::f32::consts::FRAC_1_SQRT_2);
        assert_close(q.y, 0.0);
        assert_close(q.z, std::f32::consts::FRAC_1_SQRT_2);
        assert_close(q.w, 0.0);
    }

    #[test]
    fn euler_equals_epsilon() {
        let a = Euler::new(0.1, 0.2, 0.3, "XYZ");
        let b = Euler::new(0.1, 0.2, 0.3, "XYZ");
        assert!(a.equals(&b));
        assert!(a == b);

        // three.js uses exact `===` comparison: a 1e-7 difference is NOT equal.
        let c = Euler::new(0.1 + 1e-7, 0.2, 0.3, "XYZ");
        assert!(!a.equals(&c));

        // Different order is never equal, even with identical angles.
        let d = Euler::new(0.1, 0.2, 0.3, "YXZ");
        assert!(!a.equals(&d));

        // NaN is not equal to itself (JS `===` semantics).
        let nan = Euler::new(f32::NAN, 0.0, 0.0, "XYZ");
        assert!(!nan.equals(&nan));
    }

    #[test]
    fn euler_set_copy_clone() {
        let mut euler = Euler::new(1.0, 2.0, 3.0, "XYZ");
        let _ = euler.set(4.0, 5.0, 6.0, Some(EulerOrder::ZYX));
        assert_eq!(euler, Euler::new(4.0, 5.0, 6.0, "ZYX"));

        // None keeps the current order.
        let _ = euler.set(7.0, 8.0, 9.0, None);
        assert_eq!(euler, Euler::new(7.0, 8.0, 9.0, "ZYX"));

        let mut copy = Euler::default();
        let _ = copy.copy(&euler);
        assert_eq!(copy, euler);
        assert_eq!(euler.clone(), euler);
    }

    #[test]
    fn euler_set_from_vector3() {
        let v = Vector3::new(0.1, 0.2, 0.3);
        let mut euler = Euler::default();
        let _ = euler.set_from_vector3(&v, Some(EulerOrder::YZX));
        assert_eq!(euler, Euler::new(0.1, 0.2, 0.3, "YZX"));
    }

    #[test]
    fn euler_reorder() {
        let mut euler = Euler::new(0.1, 0.2, 0.3, "XYZ");
        let q = euler.to_quaternion();
        let _ = euler.reorder(EulerOrder::ZYX);
        assert_eq!(euler.order, EulerOrder::ZYX);
        // The rotation is preserved.
        assert_quat_close(&euler.to_quaternion(), q_to_array(&q));
    }

    fn q_to_array(q: &Quaternion) -> [f32; 4] {
        [q.x, q.y, q.z, q.w]
    }

    #[test]
    fn euler_from_to_array() {
        let euler = Euler::from_array(&[0.1, 0.2, 0.3]);
        assert_eq!(euler, Euler::new(0.1, 0.2, 0.3, "XYZ"));
        assert_eq!(euler.to_array(), [0.1, 0.2, 0.3]);

        // Short arrays are padded with zeros (JS would produce undefined).
        assert_eq!(Euler::from_array(&[1.0]).to_array(), [1.0, 0.0, 0.0]);
        assert_eq!(Euler::from_array(&[]).to_array(), [0.0, 0.0, 0.0]);
    }

    #[test]
    fn euler_set_from_rotation_matrix() {
        // Rotation matrices for Euler(0.1, 0.2, 0.3, order) as produced by
        // three.js Matrix4.makeRotationFromEuler (upper 3x3 block, column-major,
        // the remaining elements are the identity's).
        let cases: [(EulerOrder, [f32; 12]); 6] = [
            (
                EulerOrder::XYZ,
                [
                    0.9362933635841992,
                    0.3129918257854679,
                    -0.15934507930797787,
                    0.0,
                    -0.28962947762551555,
                    0.9447024859948941,
                    0.1537919979889642,
                    0.0,
                    0.19866933079506122,
                    -0.09784339500725571,
                    0.9751703272018158,
                    0.0,
                ],
            ),
            (
                EulerOrder::YXZ,
                [
                    0.9421546635113683,
                    0.2940438365518558,
                    -0.16088136066569614,
                    0.0,
                    -0.2706814883919034,
                    0.9505637859220633,
                    0.15218416716418803,
                    0.0,
                    0.19767681165408385,
                    -0.09983341664682815,
                    0.9751703272018158,
                    0.0,
                ],
            ),
            (
                EulerOrder::ZXY,
                [
                    0.9304320636570301,
                    0.3085774668591277,
                    -0.19767681165408385,
                    0.0,
                    -0.2940438365518558,
                    0.9505637859220633,
                    0.09983341664682815,
                    0.0,
                    0.2187107612916787,
                    -0.034762563776535,
                    0.9751703272018158,
                    0.0,
                ],
            ),
            (
                EulerOrder::ZYX,
                [
                    0.9362933635841992,
                    0.28962947762551555,
                    -0.19866933079506122,
                    0.0,
                    -0.27509584731824366,
                    0.9564250858492324,
                    0.09784339500725571,
                    0.0,
                    0.2183506631463344,
                    -0.03695701352462509,
                    0.9751703272018158,
                    0.0,
                ],
            ),
            (
                EulerOrder::YZX,
                [
                    0.9362933635841992,
                    0.29552020666133955,
                    -0.18979606097868743,
                    0.0,
                    -0.26834869854847687,
                    0.9505637859220633,
                    0.15626088723942527,
                    0.0,
                    0.22659151196707514,
                    -0.09537450575679464,
                    0.9693090272746467,
                    0.0,
                ],
            ),
            (
                EulerOrder::XZY,
                [
                    0.9362933635841992,
                    0.3080163747008966,
                    -0.16876211134109256,
                    0.0,
                    -0.29552020666133955,
                    0.9505637859220633,
                    0.09537450575679464,
                    0.0,
                    0.18979606097868743,
                    -0.039425902775086154,
                    0.981031627128985,
                    0.0,
                ],
            ),
        ];

        for (order, upper) in cases {
            let mut elements = [0.0; 16];
            elements[..12].copy_from_slice(&upper);
            elements[15] = 1.0;
            let m = Matrix4 { elements };

            let mut euler = Euler::default();
            let _ = euler.set_from_rotation_matrix(&m, Some(order), true);
            assert_eq!(euler.order, order);
            assert_close(euler.x, 0.1);
            assert_close(euler.y, 0.2);
            assert_close(euler.z, 0.3);
        }
    }

    #[test]
    fn euler_order_string_roundtrip() {
        for order in [
            EulerOrder::XYZ,
            EulerOrder::YXZ,
            EulerOrder::ZXY,
            EulerOrder::ZYX,
            EulerOrder::YZX,
            EulerOrder::XZY,
        ] {
            let s = order.to_string();
            assert_eq!(order.as_str(), s);
            assert_eq!(s.parse::<EulerOrder>().unwrap(), order);
            assert_eq!(EulerOrder::from(s.as_str()), order);
        }

        assert!("xyz".parse::<EulerOrder>().is_err());
        assert!("".parse::<EulerOrder>().is_err());
        assert_eq!(
            "nope".parse::<EulerOrder>().unwrap_err().to_string(),
            "invalid Euler order: expected one of 'XYZ', 'YXZ', 'ZXY', 'ZYX', 'YZX', 'XZY'"
        );
        assert_eq!(DEFAULT_ORDER, EulerOrder::XYZ);
    }

    #[test]
    fn euler_pod_layout() {
        use std::mem::{align_of, size_of};

        use bytemuck::Zeroable;

        assert_eq!(size_of::<Euler>(), 16);
        assert_eq!(align_of::<Euler>(), 4);
        assert_eq!(size_of::<EulerOrder>(), 4);
        assert_eq!(bytemuck::bytes_of(&Euler::default()).len(), 16);
        assert_eq!(bytemuck::bytes_of(&EulerOrder::XYZ).len(), 4);
        let zero = Euler::zeroed();
        assert_eq!(zero, Euler::default());
    }
}
