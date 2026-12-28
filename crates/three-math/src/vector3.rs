//! `Vector3` — 1:1 Rust port of Three.js r188 `src/math/Vector3.js`.
//!
//! # Numerical parity
//!
//! Every method mirrors the JavaScript source operation-for-operation. Two
//! deliberate, contract-mandated deviations are documented below.
//!
//! ## `apply_matrix4` does not perspective-divide
//!
//! Upstream `Vector3.applyMatrix4` divides by the homogeneous `w`
//! (`1 / (e[3]*x + e[7]*y + e[11]*z + e[15])`). The frozen contract
//! (`.three-rs/CONTRACTS.md` §4.3 and the `math-vectors` task notes) requires
//! `Vector3::apply_matrix4` to **not** perspective-divide; the divide belongs to
//! `Matrix4::transform_vector4_array`. The upstream behaviour is preserved in
//! [`Vector3::apply_matrix4_perspective`] and is used by [`Vector3::project`] /
//! [`Vector3::unproject`], where the divide is mathematically required.
//!
//! ## `project` / `unproject` take matrices
//!
//! `Camera` lives in `three-core`, which depends on `three-math`, so the
//! camera cannot be referenced here. The two matrices the JavaScript method
//! consumes are passed explicitly.
//!
//! # Extensions
//!
//! A handful of helpers not present upstream (`new_scalar`, `from_vec3`,
//! `slerp`, `is_zero`, `is_nan`, `is_finite`, operator overloads, ...) are
//! provided for ergonomic Rust use; each is documented as an extension.

#![allow(clippy::trivially_copy_pass_by_ref)] // JS-style API: `&Vector3` params are idiomatic.
#![allow(clippy::missing_const_for_fn)] // Most accessors could be `const`, but parity is the goal.
#![allow(clippy::float_cmp)] // 1:1 JS parity requires exact `== 0.0` comparisons.
#![allow(clippy::imprecise_flops)] // `sqrt(x*x + y*y)` must match JS bit-for-bit, not `hypot`.
#![allow(clippy::suboptimal_flops)] // `2.0 * x` etc. mirror the JS source.
#![allow(clippy::op_ref)]
// Reference operator overloads are intentional.

// Clippy allows for the 1:1 Three.js port. These idioms are intentional and
// must not be "fixed":
// * `self -> Self` methods mirror JS `return this` (no `#[must_use]`).
// * Inherent `add`/`sub`/`mul`/`div` mirror the JS method names.
// * `(a + c) / 2` mirrors JS exactly; `midpoint` would change the bits.
// * Exact JS float literals, `== 0.0` comparisons and `!=` are required for
//   numerical parity.
#![allow(clippy::return_self_not_must_use)]
#![allow(clippy::should_implement_trait)]
#![allow(clippy::manual_midpoint)]
#![allow(clippy::manual_range_contains)]
#![allow(clippy::excessive_precision)]
#![allow(clippy::unreadable_literal)]
#![allow(clippy::similar_names)]
#![allow(clippy::mixed_attributes_style)]
#![allow(clippy::if_same_then_else)]
#![allow(clippy::if_not_else)]
#![allow(clippy::type_complexity)]
#![allow(clippy::decimal_bitwise_operands)]
#![allow(clippy::used_underscore_binding)]
#![allow(clippy::neg_cmp_op_on_partial_ord)]
#![allow(clippy::bool_assert_comparison)]

use std::f32::consts::{FRAC_PI_2, PI};
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use bytemuck::{Pod, Zeroable};
use glam::Vec3;

use crate::color::Color;
use crate::cylindrical::Cylindrical;
use crate::euler::Euler;
use crate::math_utils::{BufferAttributeView, clamp, js_max, js_min, or_one, rand_float};
use crate::matrix3::Matrix3;
use crate::matrix4::Matrix4;
use crate::quaternion::Quaternion;
use crate::spherical::Spherical;

/// A 3D vector.
///
/// A `Vector3` is an ordered triplet of numbers `(x, y, z)` which can be used
/// to represent a point in 3D space, a direction and length, or any arbitrary
/// ordered triplet of numbers.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
#[repr(C)]
pub struct Vector3 {
    /// The x value of this vector.
    pub x: f32,
    /// The y value of this vector.
    pub y: f32,
    /// The z value of this vector.
    pub z: f32,
}

// SAFETY: `Vector3` is `#[repr(C)]`, contains only three `f32`s, is `Copy` and
// has no padding. Any bit pattern is a valid value.
#[allow(unsafe_code)]
unsafe impl Pod for Vector3 {}

// SAFETY: `Vector3` is `#[repr(C)]` and all-zero bytes are a valid value.
#[allow(unsafe_code)]
unsafe impl Zeroable for Vector3 {}

impl Vector3 {
    /// A vector with all components zero.
    pub const ZERO: Vector3 = Vector3::new(0.0, 0.0, 0.0);
    /// A vector with all components one.
    pub const ONE: Vector3 = Vector3::new(1.0, 1.0, 1.0);
    /// The unit vector along the x axis.
    pub const UNIT_X: Vector3 = Vector3::new(1.0, 0.0, 0.0);
    /// The unit vector along the y axis.
    pub const UNIT_Y: Vector3 = Vector3::new(0.0, 1.0, 0.0);
    /// The unit vector along the z axis.
    pub const UNIT_Z: Vector3 = Vector3::new(0.0, 0.0, 1.0);
    /// The negated unit vector along the x axis.
    pub const NEG_UNIT_X: Vector3 = Vector3::new(-1.0, 0.0, 0.0);
    /// The negated unit vector along the y axis.
    pub const NEG_UNIT_Y: Vector3 = Vector3::new(0.0, -1.0, 0.0);
    /// The negated unit vector along the z axis.
    pub const NEG_UNIT_Z: Vector3 = Vector3::new(0.0, 0.0, -1.0);
    /// A vector with all components minus one.
    pub const NEG_ONE: Vector3 = Vector3::new(-1.0, -1.0, -1.0);
    /// A vector with all components negative zero.
    pub const NEG_ZERO: Vector3 = Vector3::new(-0.0, -0.0, -0.0);
    /// A vector with all components `NaN`.
    pub const NAN: Vector3 = Vector3::new(f32::NAN, f32::NAN, f32::NAN);
    /// A vector with all components positive infinity.
    pub const INFINITY: Vector3 = Vector3::new(f32::INFINITY, f32::INFINITY, f32::INFINITY);
    /// A vector with all components negative infinity.
    pub const NEG_INFINITY: Vector3 =
        Vector3::new(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);

    /// Constructs a new 3D vector.
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    /// Constructs a new 3D vector with all components equal to `scalar`.
    ///
    /// Extension: Three.js has no `Vector3.newScalar` constructor.
    pub const fn new_scalar(scalar: f32) -> Self {
        Self {
            x: scalar,
            y: scalar,
            z: scalar,
        }
    }

    /// Constructs a vector from the first three values of `array`.
    ///
    /// # Panics
    /// Panics if `array` has fewer than three elements.
    pub fn from_array(array: &[f32]) -> Self {
        Self::from_array_offset(array, 0)
    }

    /// Constructs a vector from the first three values of `array`.
    ///
    /// Alias of [`Vector3::from_array`].
    ///
    /// # Panics
    /// Panics if `array` has fewer than three elements.
    pub fn from_slice(array: &[f32]) -> Self {
        Self::from_array(array)
    }

    /// Constructs a vector from `array[offset..offset + 3]`.
    ///
    /// # Panics
    /// Panics if `array` is too short.
    pub fn from_array_offset(array: &[f32], offset: usize) -> Self {
        Self {
            x: array[offset],
            y: array[offset + 1],
            z: array[offset + 2],
        }
    }

    /// Constructs a `Vector3` from a `glam::Vec3`.
    pub fn from_vec3(v: Vec3) -> Self {
        Self::new(v.x, v.y, v.z)
    }

    /// Constructs a `Vector3` from any value convertible into a `Vector3`.
    ///
    /// Extension: the contract mentions `from_point3`, but glam 0.34 has no
    /// `Point3` type; this accepts anything `Into<Vector3>` (e.g. `[f32; 3]`).
    pub fn from_point3<P: Into<Vector3>>(p: P) -> Self {
        p.into()
    }

    /// Returns the x component.
    pub fn x(&self) -> f32 {
        self.x
    }

    /// Returns the y component.
    pub fn y(&self) -> f32 {
        self.y
    }

    /// Returns the z component.
    pub fn z(&self) -> f32 {
        self.z
    }

    /// Sets the vector components.
    pub fn set(mut self, x: f32, y: f32, z: f32) -> Self {
        self.x = x;
        self.y = y;
        self.z = z;
        self
    }

    /// Sets the x and y components, leaving z unchanged.
    ///
    /// Extension: mirrors the JavaScript `set(x, y)` overload used by
    /// `sprite.scale.set(x, y)`.
    pub fn set_xy(mut self, x: f32, y: f32) -> Self {
        self.x = x;
        self.y = y;
        self
    }

    /// Sets the vector components to the same value.
    pub fn set_scalar(mut self, scalar: f32) -> Self {
        self.x = scalar;
        self.y = scalar;
        self.z = scalar;
        self
    }

    /// Sets the x component.
    pub fn set_x(mut self, x: f32) -> Self {
        self.x = x;
        self
    }

    /// Sets the y component.
    pub fn set_y(mut self, y: f32) -> Self {
        self.y = y;
        self
    }

    /// Sets the z component.
    pub fn set_z(mut self, z: f32) -> Self {
        self.z = z;
        self
    }

    /// Sets the component at `index` (`0` = x, `1` = y, `2` = z).
    ///
    /// # Panics
    /// Panics if `index` is greater than 2.
    pub fn set_component(mut self, index: u32, value: f32) -> Self {
        match index {
            0 => self.x = value,
            1 => self.y = value,
            2 => self.z = value,
            _ => panic!("THREE.Vector3: index is out of range: {index}"),
        }
        self
    }

    /// Returns the component at `index` (`0` = x, `1` = y, `2` = z).
    ///
    /// # Panics
    /// Panics if `index` is greater than 2.
    pub fn get_component(&self, index: u32) -> f32 {
        match index {
            0 => self.x,
            1 => self.y,
            2 => self.z,
            _ => panic!("THREE.Vector3: index is out of range: {index}"),
        }
    }

    /// Returns a copy of this vector.
    #[allow(clippy::should_implement_trait)]
    pub fn clone(&self) -> Self {
        *self
    }

    /// Copies the components of `v` into this vector.
    pub fn copy(mut self, v: &Vector3) -> Self {
        self.x = v.x;
        self.y = v.y;
        self.z = v.z;
        self
    }

    /// Adds `v` to this vector.
    pub fn add(mut self, v: &Vector3) -> Self {
        self.x += v.x;
        self.y += v.y;
        self.z += v.z;
        self
    }

    /// Adds `s` to all components.
    pub fn add_scalar(mut self, s: f32) -> Self {
        self.x += s;
        self.y += s;
        self.z += s;
        self
    }

    /// Sets this vector to `a + b`.
    pub fn add_vectors(mut self, a: &Vector3, b: &Vector3) -> Self {
        self.x = a.x + b.x;
        self.y = a.y + b.y;
        self.z = a.z + b.z;
        self
    }

    /// Adds `v` scaled by `s` to this vector.
    pub fn add_scaled_vector(mut self, v: &Vector3, s: f32) -> Self {
        self.x += v.x * s;
        self.y += v.y * s;
        self.z += v.z * s;
        self
    }

    /// Subtracts `v` from this vector.
    pub fn sub(mut self, v: &Vector3) -> Self {
        self.x -= v.x;
        self.y -= v.y;
        self.z -= v.z;
        self
    }

    /// Subtracts `s` from all components.
    pub fn sub_scalar(mut self, s: f32) -> Self {
        self.x -= s;
        self.y -= s;
        self.z -= s;
        self
    }

    /// Sets this vector to `a - b`.
    pub fn sub_vectors(mut self, a: &Vector3, b: &Vector3) -> Self {
        self.x = a.x - b.x;
        self.y = a.y - b.y;
        self.z = a.z - b.z;
        self
    }

    /// Multiplies this vector component-wise by `v`.
    pub fn multiply(mut self, v: &Vector3) -> Self {
        self.x *= v.x;
        self.y *= v.y;
        self.z *= v.z;
        self
    }

    /// Multiplies all components by `scalar`.
    pub fn multiply_scalar(mut self, scalar: f32) -> Self {
        self.x *= scalar;
        self.y *= scalar;
        self.z *= scalar;
        self
    }

    /// Sets this vector to `a * b` (component-wise).
    pub fn multiply_vectors(mut self, a: &Vector3, b: &Vector3) -> Self {
        self.x = a.x * b.x;
        self.y = a.y * b.y;
        self.z = a.z * b.z;
        self
    }

    /// Alias of [`Vector3::multiply_scalar`].
    pub fn mul_scalar(self, scalar: f32) -> Self {
        self.multiply_scalar(scalar)
    }

    /// Alias of [`Vector3::multiply`].
    pub fn mul(self, v: &Vector3) -> Self {
        self.multiply(v)
    }

    /// Divides this vector component-wise by `v`.
    pub fn divide(mut self, v: &Vector3) -> Self {
        self.x /= v.x;
        self.y /= v.y;
        self.z /= v.z;
        self
    }

    /// Divides all components by `scalar` (by multiplying with `1 / scalar`).
    pub fn divide_scalar(self, scalar: f32) -> Self {
        self.multiply_scalar(1.0 / scalar)
    }

    /// Alias of [`Vector3::divide`].
    pub fn div(self, v: &Vector3) -> Self {
        self.divide(v)
    }

    /// Alias of [`Vector3::divide_scalar`].
    pub fn div_scalar(self, scalar: f32) -> Self {
        self.divide_scalar(scalar)
    }

    /// Negates this vector.
    pub fn negate(mut self) -> Self {
        self.x = -self.x;
        self.y = -self.y;
        self.z = -self.z;
        self
    }

    /// Multiplies this vector (with an implicit 1 in the 4th dimension) by `m`,
    /// **without** perspective division.
    ///
    /// This is the contract-mandated behaviour. See the module documentation.
    pub fn apply_matrix4(mut self, m: &Matrix4) -> Self {
        let x = self.x;
        let y = self.y;
        let z = self.z;
        let e = &m.elements;
        self.x = e[0] * x + e[4] * y + e[8] * z + e[12];
        self.y = e[1] * x + e[5] * y + e[9] * z + e[13];
        self.z = e[2] * x + e[6] * y + e[10] * z + e[14];
        self
    }

    /// Multiplies this vector (with an implicit 1 in the 4th dimension) by `m`
    /// and divides by the perspective `w`, exactly like upstream
    /// `Vector3.applyMatrix4`.
    ///
    /// Extension: the upstream behaviour that the contract removed from
    /// [`Vector3::apply_matrix4`].
    pub fn apply_matrix4_perspective(mut self, m: &Matrix4) -> Self {
        let x = self.x;
        let y = self.y;
        let z = self.z;
        let e = &m.elements;
        let w = 1.0 / (e[3] * x + e[7] * y + e[11] * z + e[15]);
        self.x = (e[0] * x + e[4] * y + e[8] * z + e[12]) * w;
        self.y = (e[1] * x + e[5] * y + e[9] * z + e[13]) * w;
        self.z = (e[2] * x + e[6] * y + e[10] * z + e[14]) * w;
        self
    }

    /// Multiplies this vector by the 3x3 matrix `m`.
    pub fn apply_matrix3(mut self, m: &Matrix3) -> Self {
        let x = self.x;
        let y = self.y;
        let z = self.z;
        let e = &m.elements;
        self.x = e[0] * x + e[3] * y + e[6] * z;
        self.y = e[1] * x + e[4] * y + e[7] * z;
        self.z = e[2] * x + e[5] * y + e[8] * z;
        self
    }

    /// Multiplies this vector by the normal matrix `m` and normalizes the result.
    pub fn apply_normal_matrix(self, m: &Matrix3) -> Self {
        self.apply_matrix3(m).normalize()
    }

    /// Applies the quaternion `q` (assumed to be normalized).
    pub fn apply_quaternion(self, q: &Quaternion) -> Self {
        self.apply_quaternion_xyzw(q.x, q.y, q.z, q.w)
    }

    /// Applies the quaternion `(qx, qy, qz, qw)` (assumed to be normalized).
    fn apply_quaternion_xyzw(mut self, qx: f32, qy: f32, qz: f32, qw: f32) -> Self {
        let vx = self.x;
        let vy = self.y;
        let vz = self.z;
        // t = 2 * cross(q.xyz, v)
        let tx = 2.0 * (qy * vz - qz * vy);
        let ty = 2.0 * (qz * vx - qx * vz);
        let tz = 2.0 * (qx * vy - qy * vx);
        // v + q.w * t + cross(q.xyz, t)
        self.x = vx + qw * tx + qy * tz - qz * ty;
        self.y = vy + qw * ty + qz * tx - qx * tz;
        self.z = vz + qw * tz + qx * ty - qy * tx;
        self
    }

    /// Applies the Euler rotation `e`.
    pub fn apply_euler(self, e: &Euler) -> Self {
        self.apply_quaternion(&e.to_quaternion())
    }

    /// Applies a rotation specified by `axis` (normalized) and `angle` (radians).
    pub fn apply_axis_angle(self, axis: &Vector3, angle: f32) -> Self {
        // Equivalent to applyQuaternion(Quaternion::setFromAxisAngle(axis, angle)).
        let (s, c) = (angle / 2.0).sin_cos();
        self.apply_quaternion_xyzw(axis.x * s, axis.y * s, axis.z * s, c)
    }

    /// Transforms this vector by the upper-left 3x3 sub-matrix of `m` and
    /// normalizes the result.
    pub fn transform_direction(mut self, m: &Matrix4) -> Self {
        let x = self.x;
        let y = self.y;
        let z = self.z;
        let e = &m.elements;
        self.x = e[0] * x + e[4] * y + e[8] * z;
        self.y = e[1] * x + e[5] * y + e[9] * z;
        self.z = e[2] * x + e[6] * y + e[10] * z;
        self.normalize()
    }

    /// Projects this vector from world space into NDC space.
    ///
    /// `matrix_world_inverse` is `camera.matrixWorldInverse` and
    /// `projection_matrix` is `camera.projectionMatrix`.
    pub fn project(self, matrix_world_inverse: &Matrix4, projection_matrix: &Matrix4) -> Self {
        self.apply_matrix4_perspective(matrix_world_inverse)
            .apply_matrix4_perspective(projection_matrix)
    }

    /// Unprojects this vector from NDC space into world space.
    ///
    /// `projection_matrix_inverse` is `camera.projectionMatrixInverse` and
    /// `matrix_world` is `camera.matrixWorld`.
    pub fn unproject(self, projection_matrix_inverse: &Matrix4, matrix_world: &Matrix4) -> Self {
        self.apply_matrix4_perspective(projection_matrix_inverse)
            .apply_matrix4_perspective(matrix_world)
    }

    /// If this vector's components are greater than `v`'s, replaces them with
    /// the corresponding minimum value.
    pub fn min(mut self, v: &Vector3) -> Self {
        self.x = js_min(self.x, v.x);
        self.y = js_min(self.y, v.y);
        self.z = js_min(self.z, v.z);
        self
    }

    /// If this vector's components are less than `v`'s, replaces them with the
    /// corresponding maximum value.
    pub fn max(mut self, v: &Vector3) -> Self {
        self.x = js_max(self.x, v.x);
        self.y = js_max(self.y, v.y);
        self.z = js_max(self.z, v.z);
        self
    }

    /// Clamps this vector component-wise into `[min, max]`.
    pub fn clamp(mut self, min: &Vector3, max: &Vector3) -> Self {
        self.x = clamp(self.x, min.x, max.x);
        self.y = clamp(self.y, min.y, max.y);
        self.z = clamp(self.z, min.z, max.z);
        self
    }

    /// Clamps all components into `[min_val, max_val]`.
    pub fn clamp_scalar(mut self, min_val: f32, max_val: f32) -> Self {
        self.x = clamp(self.x, min_val, max_val);
        self.y = clamp(self.y, min_val, max_val);
        self.z = clamp(self.z, min_val, max_val);
        self
    }

    /// Clamps the vector length into `[min, max]`.
    pub fn clamp_length(self, min: f32, max: f32) -> Self {
        let length = self.length();
        self.divide_scalar(or_one(length))
            .multiply_scalar(clamp(length, min, max))
    }

    /// Rounds all components down to the nearest integer.
    pub fn floor(mut self) -> Self {
        self.x = self.x.floor();
        self.y = self.y.floor();
        self.z = self.z.floor();
        self
    }

    /// Rounds all components up to the nearest integer.
    pub fn ceil(mut self) -> Self {
        self.x = self.x.ceil();
        self.y = self.y.ceil();
        self.z = self.z.ceil();
        self
    }

    /// Rounds all components to the nearest integer (JavaScript `Math.round`).
    pub fn round(mut self) -> Self {
        self.x = crate::math_utils::js_round(self.x);
        self.y = crate::math_utils::js_round(self.y);
        self.z = crate::math_utils::js_round(self.z);
        self
    }

    /// Rounds all components towards zero.
    pub fn round_to_zero(mut self) -> Self {
        self.x = self.x.trunc();
        self.y = self.y.trunc();
        self.z = self.z.trunc();
        self
    }

    /// Returns a copy of this vector with all components set to their absolute
    /// value.
    ///
    /// Extension: Three.js has no `Vector3.abs`.
    pub fn abs(mut self) -> Self {
        self.x = self.x.abs();
        self.y = self.y.abs();
        self.z = self.z.abs();
        self
    }

    /// Returns the largest component of this vector.
    ///
    /// Extension: Three.js has no `Vector3.maxComponent`.
    pub fn max_component(&self) -> f32 {
        js_max(js_max(self.x, self.y), self.z)
    }

    /// Returns the smallest component of this vector.
    ///
    /// Extension: Three.js has no `Vector3.minComponent`.
    pub fn min_component(&self) -> f32 {
        js_min(js_min(self.x, self.y), self.z)
    }

    /// Normalizes every vector in `vectors` in place.
    ///
    /// Extension: Three.js has no `Vector3.normalizeVectors`.
    pub fn normalize_vectors(vectors: &mut [Vector3]) {
        for v in vectors {
            *v = (*v).normalize();
        }
    }

    /// Returns the dot product of this vector and `v`.
    pub fn dot(&self, v: &Vector3) -> f32 {
        self.x * v.x + self.y * v.y + self.z * v.z
    }

    /// Computes the cross product of this vector and `v` (in that order).
    pub fn cross(self, v: &Vector3) -> Self {
        let a = self;
        self.cross_vectors(&a, v)
    }

    /// Sets this vector to the cross product `a x b`.
    pub fn cross_vectors(mut self, a: &Vector3, b: &Vector3) -> Self {
        let ax = a.x;
        let ay = a.y;
        let az = a.z;
        let bx = b.x;
        let by = b.y;
        let bz = b.z;
        self.x = ay * bz - az * by;
        self.y = az * bx - ax * bz;
        self.z = ax * by - ay * bx;
        self
    }

    /// Returns the squared Euclidean length of this vector.
    pub fn length_sq(&self) -> f32 {
        self.x * self.x + self.y * self.y + self.z * self.z
    }

    /// Returns the Euclidean length of this vector.
    pub fn length(&self) -> f32 {
        self.length_sq().sqrt()
    }

    /// Returns the Manhattan length of this vector.
    pub fn manhattan_length(&self) -> f32 {
        self.x.abs() + self.y.abs() + self.z.abs()
    }

    /// Converts this vector to a unit vector.
    pub fn normalize(self) -> Self {
        self.divide_scalar(or_one(self.length()))
    }

    /// Sets this vector to the same direction but with the given `length`.
    pub fn set_length(self, length: f32) -> Self {
        self.normalize().multiply_scalar(length)
    }

    /// Projects this vector onto `v`.
    pub fn project_on_vector(self, v: &Vector3) -> Self {
        let denominator = v.length_sq();
        if denominator == 0.0 {
            return self.set(0.0, 0.0, 0.0);
        }
        let scalar = v.dot(&self) / denominator;
        self.copy(v).multiply_scalar(scalar)
    }

    /// Projects this vector onto a plane with the given normal.
    pub fn project_on_plane(self, plane_normal: &Vector3) -> Self {
        let projection = self.project_on_vector(plane_normal);
        self.sub(&projection)
    }

    /// Reflects this vector off a plane orthogonal to the (normalized) `normal`.
    pub fn reflect(mut self, normal: &Vector3) -> Self {
        let d = 2.0 * self.dot(normal);
        self.x -= normal.x * d;
        self.y -= normal.y * d;
        self.z -= normal.z * d;
        self
    }

    /// Returns the angle between this vector and `v` in radians.
    pub fn angle_to(&self, v: &Vector3) -> f32 {
        let denominator = (self.length_sq() * v.length_sq()).sqrt();
        if denominator == 0.0 {
            return FRAC_PI_2;
        }
        let theta = self.dot(v) / denominator;
        clamp(theta, -1.0, 1.0).acos()
    }

    /// Returns the Euclidean distance from this vector to `v`.
    pub fn distance_to(&self, v: &Vector3) -> f32 {
        self.distance_sq_to(v).sqrt()
    }

    /// Returns the squared Euclidean distance from this vector to `v`.
    pub fn distance_sq_to(&self, v: &Vector3) -> f32 {
        let dx = self.x - v.x;
        let dy = self.y - v.y;
        let dz = self.z - v.z;
        dx * dx + dy * dy + dz * dz
    }

    /// Alias of [`Vector3::distance_sq_to`] (upstream name `distanceToSquared`).
    pub fn distance_to_squared(&self, v: &Vector3) -> f32 {
        self.distance_sq_to(v)
    }

    /// Returns the Manhattan distance from this vector to `v`.
    pub fn manhattan_distance_to(&self, v: &Vector3) -> f32 {
        (self.x - v.x).abs() + (self.y - v.y).abs() + (self.z - v.z).abs()
    }

    /// Sets this vector to the position elements of `m`.
    pub fn set_from_matrix_position(mut self, m: &Matrix4) -> Self {
        let e = &m.elements;
        self.x = e[12];
        self.y = e[13];
        self.z = e[14];
        self
    }

    /// Sets this vector to the scale elements of `m`.
    pub fn set_from_matrix_scale(self, m: &Matrix4) -> Self {
        let sx = Self::from_array_offset(&m.elements, 0).length();
        let sy = Self::from_array_offset(&m.elements, 4).length();
        let sz = Self::from_array_offset(&m.elements, 8).length();
        self.set(sx, sy, sz)
    }

    /// Sets this vector to the `index`-th column of `m`.
    pub fn set_from_matrix_column(self, m: &Matrix4, index: u32) -> Self {
        Self::from_array_offset(&m.elements, index as usize * 4)
    }

    /// Sets this vector to the `index`-th column of the 3x3 matrix `m`,
    /// normalized.
    ///
    /// Extension: Three.js has no `Vector3.setFromMatrixNormal`.
    pub fn set_from_matrix_normal(self, m: &Matrix3, index: u32) -> Self {
        self.set_from_matrix3_column(m, index).normalize()
    }

    /// Sets this vector to the `index`-th column of the 3x3 matrix `m`.
    pub fn set_from_matrix3_column(self, m: &Matrix3, index: u32) -> Self {
        Self::from_array_offset(&m.elements, index as usize * 3)
    }

    /// Sets this vector to the components of the spherical coordinates `s`.
    pub fn set_from_spherical(self, s: &Spherical) -> Self {
        self.set_from_spherical_coords(s.radius, s.phi, s.theta)
    }

    /// Sets this vector from spherical coordinates.
    pub fn set_from_spherical_coords(mut self, radius: f32, phi: f32, theta: f32) -> Self {
        let sin_phi_radius = phi.sin() * radius;
        self.x = sin_phi_radius * theta.sin();
        self.y = phi.cos() * radius;
        self.z = sin_phi_radius * theta.cos();
        self
    }

    /// Sets this vector to the components of the cylindrical coordinates `c`.
    pub fn set_from_cylindrical(self, c: &Cylindrical) -> Self {
        self.set_from_cylindrical_coords(c.radius, c.theta, c.y)
    }

    /// Sets this vector from cylindrical coordinates.
    pub fn set_from_cylindrical_coords(mut self, radius: f32, theta: f32, y: f32) -> Self {
        self.x = radius * theta.sin();
        self.y = y;
        self.z = radius * theta.cos();
        self
    }

    /// Sets this vector to the Euler angles `e`.
    pub fn set_from_euler(mut self, e: &Euler) -> Self {
        self.x = e.x;
        self.y = e.y;
        self.z = e.z;
        self
    }

    /// Sets this vector to the RGB components of `c`.
    pub fn set_from_color(mut self, c: &Color) -> Self {
        self.x = c.r;
        self.y = c.g;
        self.z = c.b;
        self
    }

    /// Copies `v` into this vector.
    ///
    /// Extension: Three.js has no `Vector3.setFromVector3`.
    pub fn set_from_vector3(self, v: &Vector3) -> Self {
        self.copy(v)
    }

    /// Sets this vector to `points[index]`.
    ///
    /// Extension: Three.js has `setFromPoints` on `Box2`/`Box3`/`Sphere`, not on
    /// `Vector3`.
    ///
    /// # Panics
    /// Panics if `index` is out of bounds.
    pub fn set_from_points(mut self, points: &[Vector3], index: u32) -> Self {
        self = points[index as usize];
        self
    }

    /// Linearly interpolates between this vector and `v` by `alpha`.
    pub fn lerp(mut self, v: &Vector3, alpha: f32) -> Self {
        self.x += (v.x - self.x) * alpha;
        self.y += (v.y - self.y) * alpha;
        self.z += (v.z - self.z) * alpha;
        self
    }

    /// Linearly interpolates between `v1` and `v2` by `alpha`.
    pub fn lerp_vectors(mut self, v1: &Vector3, v2: &Vector3, alpha: f32) -> Self {
        self.x = v1.x + (v2.x - v1.x) * alpha;
        self.y = v1.y + (v2.y - v1.y) * alpha;
        self.z = v1.z + (v2.z - v1.z) * alpha;
        self
    }

    /// Spherically interpolates between this vector and `v` by `t`.
    ///
    /// Extension: Three.js has no `Vector3.slerp`.
    pub fn slerp(self, v: &Vector3, t: f32) -> Self {
        let a = self;
        self.slerp_vectors(&a, v, t)
    }

    /// Spherically interpolates between `v1` and `v2` by `t`.
    ///
    /// Falls back to [`Vector3::lerp_vectors`] when the vectors are (nearly)
    /// parallel or antiparallel.
    ///
    /// Extension: Three.js has no `Vector3.slerpVectors`.
    pub fn slerp_vectors(self, v1: &Vector3, v2: &Vector3, t: f32) -> Self {
        let len1 = v1.length();
        let len2 = v2.length();
        if len1 == 0.0 || len2 == 0.0 {
            return self.set(0.0, 0.0, 0.0);
        }
        let cos_omega = clamp(v1.dot(v2) / (len1 * len2), -1.0, 1.0);
        let omega = cos_omega.acos();
        let sin_omega = omega.sin();
        if sin_omega.abs() < 1e-6 {
            return self.lerp_vectors(v1, v2, t);
        }
        let a = ((1.0 - t) * omega).sin() / sin_omega;
        let b = (t * omega).sin() / sin_omega;
        self.set(
            v1.x * a + v2.x * b,
            v1.y * a + v2.y * b,
            v1.z * a + v2.z * b,
        )
    }

    /// Returns `true` if this vector is equal to `v`.
    pub fn equals(&self, v: &Vector3) -> bool {
        *self == *v
    }

    /// Returns `true` if all components are zero.
    ///
    /// Extension: Three.js has no `Vector3.isZero`.
    #[allow(clippy::float_cmp)]
    pub fn is_zero(&self) -> bool {
        self.x == 0.0 && self.y == 0.0 && self.z == 0.0
    }

    /// Returns `true` if any component is `NaN`.
    ///
    /// Extension: Three.js has no `Vector3.isNan`.
    pub fn is_nan(&self) -> bool {
        self.x.is_nan() || self.y.is_nan() || self.z.is_nan()
    }

    /// Returns `true` if all components are finite.
    ///
    /// Extension: Three.js has no `Vector3.isFinite`.
    pub fn is_finite(&self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }

    /// Sets each component to a pseudo-random value in `[0, 1)`.
    pub fn random(mut self) -> Self {
        self.x = rand_float(0.0, 1.0);
        self.y = rand_float(0.0, 1.0);
        self.z = rand_float(0.0, 1.0);
        self
    }

    /// Sets this vector to a uniformly random point on the unit sphere.
    pub fn random_direction(mut self) -> Self {
        // https://mathworld.wolfram.com/SpherePointPicking.html
        let theta = rand_float(0.0, 1.0) * PI * 2.0;
        let u = rand_float(0.0, 1.0) * 2.0 - 1.0;
        let c = (1.0 - u * u).sqrt();
        self.x = c * theta.cos();
        self.y = u;
        self.z = c * theta.sin();
        self
    }

    /// Writes the components into a new `[f32; 3]`.
    pub fn to_array(&self) -> [f32; 3] {
        [self.x, self.y, self.z]
    }

    /// Writes the components into `array` at `offset`.
    ///
    /// # Panics
    /// Panics if `array[offset..offset + 3]` is out of bounds.
    pub fn to_array_writable(&self, array: &mut [f32], offset: usize) {
        array[offset] = self.x;
        array[offset + 1] = self.y;
        array[offset + 2] = self.z;
    }

    /// Sets the components from the buffer attribute at `index`.
    pub fn from_buffer_attribute(
        mut self,
        attribute: &impl BufferAttributeView,
        index: u32,
    ) -> Self {
        self.x = attribute.get_x(index);
        self.y = attribute.get_y(index);
        self.z = attribute.get_z(index);
        self
    }
}

impl From<Vector3> for Vec3 {
    fn from(v: Vector3) -> Self {
        Vec3::new(v.x, v.y, v.z)
    }
}

impl From<Vec3> for Vector3 {
    fn from(v: Vec3) -> Self {
        Self::new(v.x, v.y, v.z)
    }
}

impl From<[f32; 3]> for Vector3 {
    fn from(a: [f32; 3]) -> Self {
        Self::new(a[0], a[1], a[2])
    }
}

impl From<Vector3> for [f32; 3] {
    fn from(v: Vector3) -> Self {
        [v.x, v.y, v.z]
    }
}

impl From<(f32, f32, f32)> for Vector3 {
    fn from(t: (f32, f32, f32)) -> Self {
        Self::new(t.0, t.1, t.2)
    }
}

impl From<Vector3> for (f32, f32, f32) {
    fn from(v: Vector3) -> Self {
        (v.x, v.y, v.z)
    }
}

macro_rules! impl_vector3_binary {
    ($trait:ident, $method:ident, $op:tt) => {
        impl $trait for Vector3 {
            type Output = Vector3;
            #[inline]
            fn $method(self, rhs: Vector3) -> Vector3 {
                Vector3::new(self.x $op rhs.x, self.y $op rhs.y, self.z $op rhs.z)
            }
        }

        impl $trait<&Vector3> for Vector3 {
            type Output = Vector3;
            #[inline]
            fn $method(self, rhs: &Vector3) -> Vector3 {
                Vector3::new(self.x $op rhs.x, self.y $op rhs.y, self.z $op rhs.z)
            }
        }

        impl $trait<Vector3> for &Vector3 {
            type Output = Vector3;
            #[inline]
            fn $method(self, rhs: Vector3) -> Vector3 {
                Vector3::new(self.x $op rhs.x, self.y $op rhs.y, self.z $op rhs.z)
            }
        }

        impl $trait<&Vector3> for &Vector3 {
            type Output = Vector3;
            #[inline]
            fn $method(self, rhs: &Vector3) -> Vector3 {
                Vector3::new(self.x $op rhs.x, self.y $op rhs.y, self.z $op rhs.z)
            }
        }
    };
}

impl_vector3_binary!(Add, add, +);
impl_vector3_binary!(Sub, sub, -);
impl_vector3_binary!(Mul, mul, *);
impl_vector3_binary!(Div, div, /);

impl Mul<f32> for Vector3 {
    type Output = Vector3;
    #[inline]
    fn mul(self, rhs: f32) -> Vector3 {
        Vector3::new(self.x * rhs, self.y * rhs, self.z * rhs)
    }
}

impl Mul<Vector3> for f32 {
    type Output = Vector3;
    #[inline]
    fn mul(self, rhs: Vector3) -> Vector3 {
        Vector3::new(self * rhs.x, self * rhs.y, self * rhs.z)
    }
}

impl Mul<&Vector3> for f32 {
    type Output = Vector3;
    #[inline]
    fn mul(self, rhs: &Vector3) -> Vector3 {
        Vector3::new(self * rhs.x, self * rhs.y, self * rhs.z)
    }
}

impl Mul<f32> for &Vector3 {
    type Output = Vector3;
    #[inline]
    fn mul(self, rhs: f32) -> Vector3 {
        Vector3::new(self.x * rhs, self.y * rhs, self.z * rhs)
    }
}

impl Div<f32> for Vector3 {
    type Output = Vector3;
    #[inline]
    fn div(self, rhs: f32) -> Vector3 {
        Vector3::new(self.x / rhs, self.y / rhs, self.z / rhs)
    }
}

impl Div<f32> for &Vector3 {
    type Output = Vector3;
    #[inline]
    fn div(self, rhs: f32) -> Vector3 {
        Vector3::new(self.x / rhs, self.y / rhs, self.z / rhs)
    }
}

impl Neg for Vector3 {
    type Output = Vector3;
    #[inline]
    fn neg(self) -> Vector3 {
        Vector3::new(-self.x, -self.y, -self.z)
    }
}

impl Neg for &Vector3 {
    type Output = Vector3;
    #[inline]
    fn neg(self) -> Vector3 {
        Vector3::new(-self.x, -self.y, -self.z)
    }
}

impl AddAssign for Vector3 {
    fn add_assign(&mut self, rhs: Vector3) {
        self.x += rhs.x;
        self.y += rhs.y;
        self.z += rhs.z;
    }
}

impl AddAssign<&Vector3> for Vector3 {
    fn add_assign(&mut self, rhs: &Vector3) {
        self.x += rhs.x;
        self.y += rhs.y;
        self.z += rhs.z;
    }
}

impl SubAssign for Vector3 {
    fn sub_assign(&mut self, rhs: Vector3) {
        self.x -= rhs.x;
        self.y -= rhs.y;
        self.z -= rhs.z;
    }
}

impl SubAssign<&Vector3> for Vector3 {
    fn sub_assign(&mut self, rhs: &Vector3) {
        self.x -= rhs.x;
        self.y -= rhs.y;
        self.z -= rhs.z;
    }
}

impl MulAssign<f32> for Vector3 {
    fn mul_assign(&mut self, rhs: f32) {
        self.x *= rhs;
        self.y *= rhs;
        self.z *= rhs;
    }
}

impl MulAssign<Vector3> for Vector3 {
    fn mul_assign(&mut self, rhs: Vector3) {
        self.x *= rhs.x;
        self.y *= rhs.y;
        self.z *= rhs.z;
    }
}

impl MulAssign<&Vector3> for Vector3 {
    fn mul_assign(&mut self, rhs: &Vector3) {
        self.x *= rhs.x;
        self.y *= rhs.y;
        self.z *= rhs.z;
    }
}

impl DivAssign<f32> for Vector3 {
    fn div_assign(&mut self, rhs: f32) {
        self.x /= rhs;
        self.y /= rhs;
        self.z /= rhs;
    }
}

impl DivAssign<Vector3> for Vector3 {
    fn div_assign(&mut self, rhs: Vector3) {
        self.x /= rhs.x;
        self.y /= rhs.y;
        self.z /= rhs.z;
    }
}

impl DivAssign<&Vector3> for Vector3 {
    fn div_assign(&mut self, rhs: &Vector3) {
        self.x /= rhs.x;
        self.y /= rhs.y;
        self.z /= rhs.z;
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::{FRAC_1_SQRT_2, FRAC_PI_2};

    use glam::Vec3;

    use super::*;
    use crate::euler::EulerOrder;
    use crate::math_utils::set_monte_carlo;

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-6
    }

    fn approx_vec(a: Vector3, b: Vector3) -> bool {
        approx(a.x, b.x) && approx(a.y, b.y) && approx(a.z, b.z)
    }

    fn translation(x: f32, y: f32, z: f32) -> Matrix4 {
        Matrix4::from_array(&[
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, x, y, z, 1.0,
        ])
    }

    #[test]
    fn vector3_arithmetic_matches_js() {
        let a = Vector3::new(1.0, 2.0, 3.0);
        let b = Vector3::new(4.0, 5.0, 6.0);

        assert_eq!(a.clone().add(&b), Vector3::new(5.0, 7.0, 9.0));
        assert_eq!(a.clone().add_scalar(2.0), Vector3::new(3.0, 4.0, 5.0));
        assert_eq!(
            Vector3::ZERO.clone().add_vectors(&a, &b),
            Vector3::new(5.0, 7.0, 9.0)
        );
        assert_eq!(
            Vector3::ZERO.clone().add_scaled_vector(&b, 2.0),
            Vector3::new(8.0, 10.0, 12.0)
        );
        assert_eq!(a.clone().sub(&b), Vector3::new(-3.0, -3.0, -3.0));
        assert_eq!(a.clone().sub_scalar(1.0), Vector3::new(0.0, 1.0, 2.0));
        assert_eq!(
            Vector3::ZERO.clone().sub_vectors(&a, &b),
            Vector3::new(-3.0, -3.0, -3.0)
        );
        assert_eq!(a.clone().multiply(&b), Vector3::new(4.0, 10.0, 18.0));
        assert_eq!(a.clone().multiply_scalar(3.0), Vector3::new(3.0, 6.0, 9.0));
        assert_eq!(
            Vector3::ZERO.clone().multiply_vectors(&a, &b),
            Vector3::new(4.0, 10.0, 18.0)
        );
        assert_eq!(b.clone().divide(&a), Vector3::new(4.0, 2.5, 2.0));
        assert_eq!(a.clone().divide_scalar(2.0), Vector3::new(0.5, 1.0, 1.5));
        assert_eq!(a.clone().negate(), Vector3::new(-1.0, -2.0, -3.0));

        // Aliases.
        assert_eq!(a.clone().mul(&b), a.clone().multiply(&b));
        assert_eq!(a.clone().mul_scalar(3.0), a.clone().multiply_scalar(3.0));
        assert_eq!(b.clone().div(&a), b.clone().divide(&a));
        assert_eq!(a.clone().div_scalar(2.0), a.clone().divide_scalar(2.0));

        // Operator overloads.
        assert_eq!(a + b, Vector3::new(5.0, 7.0, 9.0));
        assert_eq!(a - b, Vector3::new(-3.0, -3.0, -3.0));
        assert_eq!(a * b, Vector3::new(4.0, 10.0, 18.0));
        assert_eq!(a * 2.0, Vector3::new(2.0, 4.0, 6.0));
        assert_eq!(2.0 * a, Vector3::new(2.0, 4.0, 6.0));
        assert_eq!(b / a, Vector3::new(4.0, 2.5, 2.0));
        assert_eq!(-a, Vector3::new(-1.0, -2.0, -3.0));
        assert_eq!(&a + &b, Vector3::new(5.0, 7.0, 9.0));
        assert_eq!(&a * 2.0, Vector3::new(2.0, 4.0, 6.0));

        let mut c = a;
        c += b;
        assert_eq!(c, Vector3::new(5.0, 7.0, 9.0));
        let mut c = a;
        c -= b;
        assert_eq!(c, Vector3::new(-3.0, -3.0, -3.0));
        let mut c = a;
        c *= 2.0;
        assert_eq!(c, Vector3::new(2.0, 4.0, 6.0));
        let mut c = a;
        c /= 2.0;
        assert_eq!(c, Vector3::new(0.5, 1.0, 1.5));
    }

    #[test]
    fn vector3_apply_matrix4_perspective_divide() {
        // A projection-like matrix whose bottom row is (0, 0, -1, 0): the
        // homogeneous w would be -z. The contract requires NO perspective
        // divide in apply_matrix4.
        let m = Matrix4::from_array(&[
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0,
        ]);
        let v = Vector3::new(2.0, 3.0, 4.0).apply_matrix4(&m);
        assert_eq!(v, Vector3::new(2.0, 3.0, 4.0));

        // The upstream (dividing) behaviour is available separately.
        let v2 = Vector3::new(2.0, 3.0, 4.0).apply_matrix4_perspective(&m);
        assert!(approx(v2.x, -0.5));
        assert!(approx(v2.y, -0.75));
        assert!(approx(v2.z, -1.0));

        // Affine transform: translation.
        let m = translation(1.0, 2.0, 3.0);
        assert_eq!(
            Vector3::new(1.0, 1.0, 1.0).apply_matrix4(&m),
            Vector3::new(2.0, 3.0, 4.0)
        );
        // Scaling.
        let m = Matrix4::from_array(&[
            2.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ]);
        assert_eq!(
            Vector3::new(1.0, 1.0, 1.0).apply_matrix4(&m),
            Vector3::new(2.0, 3.0, 4.0)
        );
    }

    #[test]
    fn vector3_cross_dot_length() {
        let a = Vector3::new(1.0, 2.0, 3.0);
        let b = Vector3::new(4.0, 5.0, 6.0);

        assert!(approx(a.dot(&b), 32.0));
        assert_eq!(a.clone().cross(&b), Vector3::new(-3.0, 6.0, -3.0));
        assert_eq!(
            Vector3::ZERO.clone().cross_vectors(&a, &b),
            Vector3::new(-3.0, 6.0, -3.0)
        );
        // Anti-commutativity.
        let mut c1 = a;
        c1 = c1.cross(&b);
        let mut c2 = b;
        c2 = c2.cross(&a);
        assert_eq!(c1, -c2);

        assert!(approx(a.length_sq(), 14.0));
        assert!(approx(a.length(), 14.0f32.sqrt()));
        assert!(approx(a.manhattan_length(), 6.0));
        assert!(approx(Vector3::new(3.0, 4.0, 0.0).length(), 5.0));

        let mut n = a;
        n = n.normalize();
        assert!(approx(n.length(), 1.0));
        assert!(approx_vec(n, a / a.length()));

        let mut z = Vector3::ZERO;
        z = z.normalize();
        assert_eq!(z, Vector3::ZERO);

        let mut l = a;
        l = l.set_length(10.0);
        assert!(approx(l.length(), 10.0));

        assert!(approx(a.distance_to(&b), a.distance_sq_to(&b).sqrt()));
        assert!(approx(a.distance_sq_to(&b), 27.0));
        assert!(approx(a.manhattan_distance_to(&b), 9.0));
        assert!(approx(a.angle_to(&a), 0.0));
        assert!(approx(
            a.angle_to(&b),
            (a.dot(&b) / (a.length() * b.length())).acos()
        ));
        assert!(approx(
            a.clone().normalize().angle_to(&b.clone().normalize()),
            a.angle_to(&b)
        ));

        // Zero-length angle.
        assert_eq!(Vector3::ZERO.angle_to(&Vector3::ZERO), FRAC_PI_2);
    }

    #[test]
    fn vector3_lerp_clamp() {
        let a = Vector3::new(0.0, 0.0, 0.0);
        let b = Vector3::new(10.0, 20.0, 30.0);

        assert!(approx_vec(a.clone().lerp(&b, 0.0), a));
        assert!(approx_vec(a.clone().lerp(&b, 1.0), b));
        assert!(approx_vec(
            a.clone().lerp(&b, 0.5),
            Vector3::new(5.0, 10.0, 15.0)
        ));
        assert!(approx_vec(
            Vector3::ZERO.clone().lerp_vectors(&a, &b, 0.25),
            Vector3::new(2.5, 5.0, 7.5)
        ));

        let mut v = Vector3::new(5.0, -5.0, 0.5);
        v = v.clamp(&Vector3::new(0.0, 0.0, 0.0), &Vector3::new(1.0, 1.0, 1.0));
        assert_eq!(v, Vector3::new(1.0, 0.0, 0.5));

        let mut v = Vector3::new(5.0, -5.0, 0.5);
        v = v.clamp_scalar(0.0, 1.0);
        assert_eq!(v, Vector3::new(1.0, 0.0, 0.5));

        let mut v = Vector3::new(3.0, 4.0, 0.0);
        v = v.clamp_length(1.0, 2.0);
        assert!(approx(v.length(), 2.0));

        let mut v = Vector3::new(0.3, 0.4, 0.0);
        v = v.clamp_length(1.0, 2.0);
        assert!(approx(v.length(), 1.0));

        // floor / ceil / round / round_to_zero
        let mut v = Vector3::new(1.2, -1.2, 1.5);
        v = v.floor();
        assert_eq!(v, Vector3::new(1.0, -2.0, 1.0));
        let mut v = Vector3::new(1.2, -1.2, 1.5);
        v = v.ceil();
        assert_eq!(v, Vector3::new(2.0, -1.0, 2.0));
        let mut v = Vector3::new(1.5, -1.5, 2.5);
        v = v.round();
        // JS Math.round: ties toward +Infinity.
        assert_eq!(v, Vector3::new(2.0, -1.0, 3.0));
        let mut v = Vector3::new(1.9, -1.9, 0.0);
        v = v.round_to_zero();
        assert_eq!(v, Vector3::new(1.0, -1.0, 0.0));

        // min / max
        let mut v = Vector3::new(5.0, -5.0, 0.5);
        v = v.min(&Vector3::new(1.0, 1.0, 1.0));
        assert_eq!(v, Vector3::new(1.0, -5.0, 0.5));
        let mut v = Vector3::new(5.0, -5.0, 0.5);
        v = v.max(&Vector3::new(1.0, 1.0, 1.0));
        assert_eq!(v, Vector3::new(5.0, 1.0, 1.0));

        // slerp
        let a = Vector3::new(1.0, 0.0, 0.0);
        let b = Vector3::new(0.0, 1.0, 0.0);
        let mut s = a.clone().slerp(&b, 0.5);
        assert!(approx(s.length(), 1.0));
        assert!(approx_vec(
            s,
            Vector3::new(FRAC_1_SQRT_2, FRAC_1_SQRT_2, 0.0)
        ));
        s = Vector3::ZERO.clone().slerp_vectors(&a, &b, 0.0);
        assert!(approx_vec(s, a));
        s = Vector3::ZERO.clone().slerp_vectors(&a, &b, 1.0);
        assert!(approx_vec(s, b));
    }

    #[test]
    fn vector3_apply_quaternion() {
        // 90 degree rotation about Z.
        let q = Quaternion::new(0.0, 0.0, FRAC_1_SQRT_2, FRAC_1_SQRT_2);
        let v = Vector3::new(1.0, 0.0, 0.0).apply_quaternion(&q);
        assert!(approx(v.x, 0.0));
        assert!(approx(v.y, 1.0));
        assert!(approx(v.z, 0.0));

        // Identity quaternion.
        let q = Quaternion::new(0.0, 0.0, 0.0, 1.0);
        let v = Vector3::new(1.0, 2.0, 3.0).apply_quaternion(&q);
        assert!(approx_vec(v, Vector3::new(1.0, 2.0, 3.0)));

        // 180 degree rotation about Y.
        let q = Quaternion::new(0.0, 1.0, 0.0, 0.0);
        let v = Vector3::new(1.0, 0.0, 0.0).apply_quaternion(&q);
        assert!(approx_vec(v, Vector3::new(-1.0, 0.0, 0.0)));

        // apply_axis_angle matches the quaternion path.
        let axis = Vector3::UNIT_Z;
        let v1 = Vector3::new(1.0, 0.0, 0.0).apply_axis_angle(&axis, FRAC_PI_2);
        assert!(approx_vec(v1, Vector3::new(0.0, 1.0, 0.0)));

        // apply_euler matches apply_quaternion.
        let e = Euler::new(0.0, 0.0, FRAC_PI_2, EulerOrder::XYZ);
        let v3 = Vector3::new(1.0, 0.0, 0.0).apply_euler(&e);
        assert!(approx_vec(v3, Vector3::new(0.0, 1.0, 0.0)));
    }

    #[test]
    fn vector3_from_array_to_array_roundtrip() {
        let v = Vector3::new(1.5, -2.5, 3.5);
        let a = v.to_array();
        assert_eq!(a, [1.5, -2.5, 3.5]);
        assert_eq!(Vector3::from_array(&a), v);
        assert_eq!(Vector3::from_slice(&a), v);
        assert_eq!(Vector3::from([1.5, -2.5, 3.5]), v);
        assert_eq!(Vector3::from((1.5, -2.5, 3.5)), v);

        let mut buf = [9.0f32; 6];
        v.to_array_writable(&mut buf, 3);
        assert_eq!(buf, [9.0, 9.0, 9.0, 1.5, -2.5, 3.5]);
        assert_eq!(Vector3::from_array_offset(&buf, 3), v);

        // glam interop
        let g: Vec3 = v.into();
        assert_eq!(g, Vec3::new(1.5, -2.5, 3.5));
        let back = Vector3::from(g);
        assert_eq!(back, v);
        assert_eq!(Vector3::from_point3([1.5, -2.5, 3.5]), v);

        // buffer attribute view
        struct Attr([f32; 6]);
        impl BufferAttributeView for Attr {
            fn get_x(&self, index: u32) -> f32 {
                self.0[index as usize * 2]
            }
            fn get_y(&self, index: u32) -> f32 {
                self.0[index as usize * 2 + 1]
            }
            fn get_z(&self, index: u32) -> f32 {
                self.0[index as usize * 2 + 1]
            }
            fn get_w(&self, index: u32) -> f32 {
                self.0[index as usize * 2 + 1]
            }
        }
        let attr = Attr([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let mut out = Vector3::ZERO;
        out = out.from_buffer_attribute(&attr, 1);
        assert_eq!(out, Vector3::new(3.0, 4.0, 4.0));
    }

    #[test]
    fn vector3_random_direction_is_unit() {
        set_monte_carlo(1234);
        for _ in 0..100 {
            let mut v = Vector3::ZERO;
            v = v.random_direction();
            assert!(approx(v.length(), 1.0), "v={v:?}");
        }
        // random() components are in [0, 1).
        for _ in 0..100 {
            let mut v = Vector3::ZERO;
            v = v.random();
            for c in [v.x, v.y, v.z] {
                assert!(c >= 0.0 && c < 1.0, "c={c}");
            }
        }
    }

    #[test]
    fn vector3_transform_helpers() {
        // apply_matrix3
        let m3 = Matrix3::identity();
        let v = Vector3::new(1.0, 2.0, 3.0).apply_matrix3(&m3);
        assert_eq!(v, Vector3::new(1.0, 2.0, 3.0));

        // transform_direction ignores translation and normalizes.
        let m = translation(10.0, 20.0, 30.0);
        let v = Vector3::new(3.0, 4.0, 0.0).transform_direction(&m);
        assert!(approx(v.length(), 1.0));
        assert!(approx_vec(v, Vector3::new(0.6, 0.8, 0.0)));

        // set_from_matrix_position / column / scale
        let m = Matrix4::from_array(&[
            2.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 5.0, 6.0, 7.0, 1.0,
        ]);
        let mut v = Vector3::ZERO;
        v = v.set_from_matrix_position(&m);
        assert_eq!(v, Vector3::new(5.0, 6.0, 7.0));
        v = v.set_from_matrix_column(&m, 1);
        assert_eq!(v, Vector3::new(0.0, 3.0, 0.0));
        v = v.set_from_matrix_scale(&m);
        assert_eq!(v, Vector3::new(2.0, 3.0, 4.0));

        // project_on_vector / project_on_plane / reflect
        let mut v = Vector3::new(1.0, 1.0, 0.0);
        v = v.project_on_vector(&Vector3::new(1.0, 0.0, 0.0));
        assert!(approx_vec(v, Vector3::new(1.0, 0.0, 0.0)));
        let mut v = Vector3::new(1.0, 1.0, 0.0);
        v = v.project_on_plane(&Vector3::new(1.0, 0.0, 0.0));
        assert!(approx_vec(v, Vector3::new(0.0, 1.0, 0.0)));
        let mut v = Vector3::new(1.0, -1.0, 0.0);
        v = v.reflect(&Vector3::new(0.0, 1.0, 0.0));
        assert!(approx_vec(v, Vector3::new(1.0, 1.0, 0.0)));

        // set_from_spherical_coords / set_from_cylindrical_coords
        let mut v = Vector3::ZERO;
        v = v.set_from_spherical_coords(1.0, FRAC_PI_2, 0.0);
        assert!(approx_vec(v, Vector3::new(0.0, 0.0, 1.0)));
        let mut v = Vector3::ZERO;
        v = v.set_from_cylindrical_coords(1.0, 0.0, 2.0);
        assert!(approx_vec(v, Vector3::new(0.0, 2.0, 1.0)));

        // is_zero / is_nan / is_finite / equals
        assert!(Vector3::ZERO.is_zero());
        assert!(!Vector3::new(0.0, 0.0, 1.0).is_zero());
        assert!(Vector3::NAN.is_nan());
        assert!(!Vector3::ZERO.is_nan());
        assert!(Vector3::ZERO.is_finite());
        assert!(!Vector3::INFINITY.is_finite());
        assert!(Vector3::new(1.0, 2.0, 3.0).equals(&Vector3::new(1.0, 2.0, 3.0)));
        assert!(!Vector3::new(1.0, 2.0, 3.0).equals(&Vector3::new(1.0, 2.0, 4.0)));

        // set_component / get_component
        let mut v = Vector3::ZERO;
        v = v
            .set_component(0, 1.0)
            .set_component(1, 2.0)
            .set_component(2, 3.0);
        assert_eq!(v.get_component(0), 1.0);
        assert_eq!(v.get_component(1), 2.0);
        assert_eq!(v.get_component(2), 3.0);
        assert_eq!(v.x(), 1.0);
        assert_eq!(v.y(), 2.0);
        assert_eq!(v.z(), 3.0);
    }

    #[test]
    #[should_panic(expected = "index is out of range")]
    fn vector3_component_out_of_range() {
        let _ = Vector3::ZERO.get_component(3);
    }

    #[test]
    fn vector3_abs_max_min_normalize_vectors() {
        assert_eq!(
            Vector3::new(-1.0, 2.0, -3.0).abs(),
            Vector3::new(1.0, 2.0, 3.0)
        );
        assert_eq!(Vector3::new(1.0, 5.0, 3.0).max_component(), 5.0);
        assert_eq!(Vector3::new(1.0, 5.0, 3.0).min_component(), 1.0);
        assert_eq!(Vector3::new(-1.0, -5.0, -3.0).max_component(), -1.0);
        assert_eq!(Vector3::new(-1.0, -5.0, -3.0).min_component(), -5.0);

        let mut vs = [Vector3::new(3.0, 4.0, 0.0), Vector3::ZERO];
        Vector3::normalize_vectors(&mut vs);
        assert!(approx(vs[0].length(), 1.0));
        assert_eq!(vs[1], Vector3::ZERO);
    }
}
