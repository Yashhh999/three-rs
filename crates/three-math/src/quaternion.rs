//! Quaternion — a 1:1 Rust port of Three.js r188 `Quaternion`.
//!
//! Upstream reference:
//! [`Quaternion.js`](https://github.com/mrdoob/three.js/blob/dev/src/math/Quaternion.js).
//!
//! Quaternions are used to represent rotations. Three.js expects quaternions
//! to be normalized; the methods below mirror the JS source operation for
//! operation, including its quirks (e.g. the `1e-8` epsilon in
//! [`Quaternion::set_from_unit_vectors`], the `0.9995` slerp threshold, and
//! the `1e-6` epsilon in [`Quaternion::equals`]).
//!
//! # bytemuck derives
//!
//! The frozen workspace manifest enables `bytemuck` without its `derive`
//! feature, so the `Pod`/`Zeroable` derive macros are unavailable. This module
//! writes the two impls out by hand (exactly what `#[derive(Pod, Zeroable)]`
//! would generate) and opts out of the workspace-level `unsafe_code` deny for
//! that purpose only.

// The `Pod`/`Zeroable` impls below are the manual equivalent of
// `#[derive(Pod, Zeroable)]`; see the SAFETY comment on each impl.
#![allow(unsafe_code)]

use crate::euler::Euler;
use crate::euler::EulerOrder;
use crate::matrix4::Matrix4;
use crate::vector3::Vector3;
use bytemuck::{Pod, Zeroable};

/// A quaternion `(x, y, z, w)` representing a rotation.
///
/// The default value is the identity quaternion `(0, 0, 0, 1)`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Quaternion {
    /// The x component.
    pub x: f32,
    /// The y component.
    pub y: f32,
    /// The z component.
    pub z: f32,
    /// The w (scalar) component.
    pub w: f32,
}

// SAFETY: `Quaternion` is `#[repr(C)]`, `Copy`, `'static`, has no padding and
// contains four `f32` fields. `f32` is `Zeroable` (an all-zero bit pattern is
// the valid value `0.0`), so an all-zero byte pattern is a valid `Quaternion`.
// This is precisely the contract of `bytemuck::Zeroable`.
unsafe impl Zeroable for Quaternion {}

// SAFETY: `Quaternion` is `#[repr(C)]`, `Copy`, `'static`, has no padding, and
// every field (`f32`) is `Pod`. This is precisely the contract of
// `bytemuck::Pod`.
unsafe impl Pod for Quaternion {}

impl Quaternion {
    /// The identity quaternion `(0, 0, 0, 1)`.
    pub const IDENTITY: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        w: 1.0,
    };

    /// Creates a new quaternion from its four components.
    ///
    /// Three.js parity: `new Quaternion(x, y, z, w)` (JS defaults are
    /// `x = y = z = 0`, `w = 1`; use [`Quaternion::identity`] for that case).
    pub const fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self { x, y, z, w }
    }

    /// Creates the identity quaternion `(0, 0, 0, 1)`.
    ///
    /// This is the associated-function form of the Three.js `identity()`
    /// method (which mutates in JS); use [`Quaternion::set_identity`] for the
    /// mutating form.
    pub const fn identity() -> Self {
        Self::IDENTITY
    }

    /// Sets this quaternion to the identity `(0, 0, 0, 1)`.
    ///
    /// Three.js parity: `q.identity()`.
    pub fn set_identity(&mut self) {
        *self = Self::IDENTITY;
    }

    /// Sets the quaternion components.
    ///
    /// Three.js parity: `q.set(x, y, z, w)`.
    pub fn set(&mut self, x: f32, y: f32, z: f32, w: f32) {
        self.x = x;
        self.y = y;
        self.z = z;
        self.w = w;
    }

    /// Copies the values of the given quaternion into this one.
    ///
    /// Three.js parity: `q.copy(quaternion)`.
    pub fn copy(&mut self, quaternion: &Quaternion) {
        *self = *quaternion;
    }

    /// Creates a quaternion from Euler angles.
    ///
    /// Convenience constructor: `Quaternion::identity().set_from_euler(euler)`.
    /// Three.js parity: `new Quaternion().setFromEuler(euler)`.
    pub fn from_euler(euler: &Euler) -> Self {
        let mut q = Self::IDENTITY;
        q.set_from_euler(euler);
        q
    }

    /// Sets this quaternion from the rotation specified by the given Euler
    /// angles.
    ///
    /// Three.js parity: `q.setFromEuler(euler)` (all six Euler orders, exact
    /// JS formulas).
    pub fn set_from_euler(&mut self, euler: &Euler) {
        let x = euler.x;
        let y = euler.y;
        let z = euler.z;

        let c1 = (x / 2.0).cos();
        let c2 = (y / 2.0).cos();
        let c3 = (z / 2.0).cos();

        let s1 = (x / 2.0).sin();
        let s2 = (y / 2.0).sin();
        let s3 = (z / 2.0).sin();

        match euler.order {
            EulerOrder::XYZ => {
                self.x = s1 * c2 * c3 + c1 * s2 * s3;
                self.y = c1 * s2 * c3 - s1 * c2 * s3;
                self.z = c1 * c2 * s3 + s1 * s2 * c3;
                self.w = c1 * c2 * c3 - s1 * s2 * s3;
            }
            EulerOrder::YXZ => {
                self.x = s1 * c2 * c3 + c1 * s2 * s3;
                self.y = c1 * s2 * c3 - s1 * c2 * s3;
                self.z = c1 * c2 * s3 - s1 * s2 * c3;
                self.w = c1 * c2 * c3 + s1 * s2 * s3;
            }
            EulerOrder::ZXY => {
                self.x = s1 * c2 * c3 - c1 * s2 * s3;
                self.y = c1 * s2 * c3 + s1 * c2 * s3;
                self.z = c1 * c2 * s3 + s1 * s2 * c3;
                self.w = c1 * c2 * c3 - s1 * s2 * s3;
            }
            EulerOrder::ZYX => {
                self.x = s1 * c2 * c3 - c1 * s2 * s3;
                self.y = c1 * s2 * c3 + s1 * c2 * s3;
                self.z = c1 * c2 * s3 - s1 * s2 * c3;
                self.w = c1 * c2 * c3 + s1 * s2 * s3;
            }
            EulerOrder::YZX => {
                self.x = s1 * c2 * c3 + c1 * s2 * s3;
                self.y = c1 * s2 * c3 + s1 * c2 * s3;
                self.z = c1 * c2 * s3 - s1 * s2 * c3;
                self.w = c1 * c2 * c3 - s1 * s2 * s3;
            }
            EulerOrder::XZY => {
                self.x = s1 * c2 * c3 - c1 * s2 * s3;
                self.y = c1 * s2 * c3 - s1 * c2 * s3;
                self.z = c1 * c2 * s3 + s1 * s2 * c3;
                self.w = c1 * c2 * c3 + s1 * s2 * s3;
            }
        }
    }

    /// Sets this quaternion from the given axis and angle.
    ///
    /// Three.js parity: `q.setFromAxisAngle(axis, angle)`; `axis` is assumed
    /// to be normalized.
    pub fn set_from_axis_angle(&mut self, axis: &Vector3, angle: f32) {
        let half_angle = angle / 2.0;
        let s = half_angle.sin();

        self.x = axis.x * s;
        self.y = axis.y * s;
        self.z = axis.z * s;
        self.w = half_angle.cos();
    }

    /// Creates a quaternion from the given axis and angle.
    ///
    /// Convenience constructor: `Quaternion::identity().set_from_axis_angle(axis, angle)`.
    pub fn from_axis_angle(axis: &Vector3, angle: f32) -> Self {
        let mut q = Self::IDENTITY;
        q.set_from_axis_angle(axis, angle);
        q
    }

    /// Sets this quaternion from the given rotation matrix.
    ///
    /// The upper 3x3 of `m` is assumed to be a pure rotation matrix (i.e.
    /// unscaled). Three.js parity: `q.setFromRotationMatrix(m)`.
    pub fn set_from_rotation_matrix(&mut self, m: &Matrix4) {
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

        let trace = m11 + m22 + m33;

        if trace > 0.0 {
            let s = 0.5 / (trace + 1.0).sqrt();

            self.w = 0.25 / s;
            self.x = (m32 - m23) * s;
            self.y = (m13 - m31) * s;
            self.z = (m21 - m12) * s;
        } else if m11 > m22 && m11 > m33 {
            let s = 2.0 * (1.0 + m11 - m22 - m33).sqrt();

            self.w = (m32 - m23) / s;
            self.x = 0.25 * s;
            self.y = (m12 + m21) / s;
            self.z = (m13 + m31) / s;
        } else if m22 > m33 {
            let s = 2.0 * (1.0 + m22 - m11 - m33).sqrt();

            self.w = (m13 - m31) / s;
            self.x = (m12 + m21) / s;
            self.y = 0.25 * s;
            self.z = (m23 + m32) / s;
        } else {
            let s = 2.0 * (1.0 + m33 - m11 - m22).sqrt();

            self.w = (m21 - m12) / s;
            self.x = (m13 + m31) / s;
            self.y = (m23 + m32) / s;
            self.z = 0.25 * s;
        }
    }

    /// Sets this quaternion to the rotation required to rotate the direction
    /// vector `v_from` to the direction vector `v_to`.
    ///
    /// Both vectors are assumed to be normalized. Three.js parity:
    /// `q.setFromUnitVectors(vFrom, vTo)` (including the `1e-8` opposite-vector
    /// epsilon and the axis fallback).
    pub fn set_from_unit_vectors(&mut self, v_from: &Vector3, v_to: &Vector3) {
        // assumes direction vectors vFrom and vTo are normalized

        let mut r = v_from.x * v_to.x + v_from.y * v_to.y + v_from.z * v_to.z + 1.0;

        if r < 1e-8 {
            // vFrom and vTo point in opposite directions

            r = 0.0;

            if v_from.x.abs() > v_from.z.abs() {
                self.x = -v_from.y;
                self.y = v_from.x;
                self.z = 0.0;
                self.w = r;
            } else {
                self.x = 0.0;
                self.y = -v_from.z;
                self.z = v_from.y;
                self.w = r;
            }
        } else {
            // crossVectors( vFrom, vTo )

            self.x = v_from.y * v_to.z - v_from.z * v_to.y;
            self.y = v_from.z * v_to.x - v_from.x * v_to.z;
            self.z = v_from.x * v_to.y - v_from.y * v_to.x;
            self.w = r;
        }

        self.normalize();
    }

    /// Returns the angle between this quaternion and the given one in radians.
    ///
    /// Three.js parity: `q.angleTo(q)` — `2 * acos(abs(clamp(dot, -1, 1)))`.
    pub fn angle_to(&self, q: &Quaternion) -> f32 {
        2.0 * self.dot(q).clamp(-1.0, 1.0).abs().acos()
    }

    /// Rotates this quaternion by a given angular step towards the given
    /// quaternion, without overshooting it.
    ///
    /// Three.js parity: `q.rotateTowards(q, step)`.
    pub fn rotate_towards(&mut self, q: &Quaternion, step: f32) {
        let angle = self.angle_to(q);

        if angle == 0.0 {
            return;
        }

        let t = 1.0f32.min(step / angle);

        self.slerp(q, t);
    }

    /// Inverts this quaternion via [`Quaternion::conjugate`].
    ///
    /// The quaternion is assumed to have unit length. Three.js parity:
    /// `q.invert()`.
    pub fn invert(&mut self) {
        self.conjugate();
    }

    /// Returns the rotational conjugate of this quaternion.
    ///
    /// Three.js parity: `q.conjugate()`.
    pub fn conjugate(&mut self) {
        self.x *= -1.0;
        self.y *= -1.0;
        self.z *= -1.0;
    }

    /// Calculates the dot product of this quaternion and the given one.
    ///
    /// Three.js parity: `q.dot(v)`.
    pub fn dot(&self, v: &Quaternion) -> f32 {
        self.x * v.x + self.y * v.y + self.z * v.z + self.w * v.w
    }

    /// Computes the squared Euclidean length of this quaternion, considered
    /// as a 4 dimensional vector.
    ///
    /// Three.js parity: `q.lengthSq()`.
    pub fn length_sq(&self) -> f32 {
        self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w
    }

    /// Computes the Euclidean length of this quaternion, considered as a
    /// 4 dimensional vector.
    ///
    /// Three.js parity: `q.length()`.
    pub fn length(&self) -> f32 {
        self.length_sq().sqrt()
    }

    /// Normalizes this quaternion so that it performs the same rotation but
    /// has unit length.
    ///
    /// A zero-length quaternion becomes the identity, matching the JS guard
    /// `if (l === 0)`. Three.js parity: `q.normalize()`.
    pub fn normalize(&mut self) {
        let l = self.length();

        if l == 0.0 {
            *self = Self::IDENTITY;
        } else {
            let inv = 1.0 / l;

            self.x *= inv;
            self.y *= inv;
            self.z *= inv;
            self.w *= inv;
        }
    }

    /// Multiplies this quaternion by the given one (`self = self * q`).
    ///
    /// Three.js parity: `q.multiply(q)`.
    pub fn multiply(&mut self, q: &Quaternion) {
        let this = *self;
        self.multiply_quaternions(&this, q);
    }

    /// Pre-multiplies this quaternion by the given one (`self = q * self`).
    ///
    /// Three.js parity: `q.premultiply(q)`.
    pub fn premultiply(&mut self, q: &Quaternion) {
        let this = *self;
        self.multiply_quaternions(q, &this);
    }

    /// Multiplies the given quaternions and stores the result in this one
    /// (`self = a * b`).
    ///
    /// Three.js parity: `q.multiplyQuaternions(a, b)`.
    pub fn multiply_quaternions(&mut self, a: &Quaternion, b: &Quaternion) {
        let qax = a.x;
        let qay = a.y;
        let qaz = a.z;
        let qaw = a.w;

        let qbx = b.x;
        let qby = b.y;
        let qbz = b.z;
        let qbw = b.w;

        self.x = qax * qbw + qaw * qbx + qay * qbz - qaz * qby;
        self.y = qay * qbw + qaw * qby + qaz * qbx - qax * qbz;
        self.z = qaz * qbw + qaw * qbz + qax * qby - qay * qbx;
        self.w = qaw * qbw - qax * qbx - qay * qby - qaz * qbz;
    }

    /// Performs a spherical linear interpolation between this quaternion and
    /// the target quaternion.
    ///
    /// Three.js parity: `q.slerp(qb, t)` (including the `0.9995` lerp
    /// fallback for small angles and the shortest-arc dot negation).
    pub fn slerp(&mut self, qb: &Quaternion, t: f32) {
        let mut x = qb.x;
        let mut y = qb.y;
        let mut z = qb.z;
        let mut w = qb.w;

        let mut dot = self.dot(qb);

        if dot < 0.0 {
            x = -x;
            y = -y;
            z = -z;
            w = -w;

            dot = -dot;
        }

        let mut s = 1.0 - t;

        if dot < 0.9995 {
            // slerp

            let theta = dot.acos();
            let sin = theta.sin();

            s = (s * theta).sin() / sin;
            let t = (t * theta).sin() / sin;

            self.x = self.x * s + x * t;
            self.y = self.y * s + y * t;
            self.z = self.z * s + z * t;
            self.w = self.w * s + w * t;
        } else {
            // for small angles, lerp then normalize

            self.x = self.x * s + x * t;
            self.y = self.y * s + y * t;
            self.z = self.z * s + z * t;
            self.w = self.w * s + w * t;

            self.normalize();
        }
    }

    /// Performs a spherical linear interpolation between the given
    /// quaternions and stores the result in this one.
    ///
    /// Three.js parity: `q.slerpQuaternions(qa, qb, t)`.
    pub fn slerp_quaternions(&mut self, qa: &Quaternion, qb: &Quaternion, t: f32) {
        self.copy(qa);
        self.slerp(qb, t);
    }

    /// Interpolates between two quaternions via SLERP, operating on flat
    /// arrays (static version of [`Quaternion::slerp`]).
    ///
    /// Three.js parity: `Quaternion.slerpFlat(dst, dstOffset, src0, srcOffset0, src1, srcOffset1, t)`.
    // The exact `!=` comparisons mirror JS `!==` on the four components.
    #[allow(clippy::float_cmp)]
    pub fn slerp_flat(
        dst: &mut [f32],
        dst_offset: usize,
        src0: &[f32],
        src_offset0: usize,
        src1: &[f32],
        src_offset1: usize,
        t: f32,
    ) {
        let mut x0 = src0[src_offset0];
        let mut y0 = src0[src_offset0 + 1];
        let mut z0 = src0[src_offset0 + 2];
        let mut w0 = src0[src_offset0 + 3];

        let mut x1 = src1[src_offset1];
        let mut y1 = src1[src_offset1 + 1];
        let mut z1 = src1[src_offset1 + 2];
        let mut w1 = src1[src_offset1 + 3];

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

    /// Multiplies two quaternions stored in flat arrays (static version of
    /// [`Quaternion::multiply_quaternions`]).
    ///
    /// Three.js parity:
    /// `Quaternion.multiplyQuaternionsFlat(dst, dstOffset, src0, srcOffset0, src1, srcOffset1)`.
    pub fn multiply_quaternions_flat(
        dst: &mut [f32],
        dst_offset: usize,
        src0: &[f32],
        src_offset0: usize,
        src1: &[f32],
        src_offset1: usize,
    ) {
        let x0 = src0[src_offset0];
        let y0 = src0[src_offset0 + 1];
        let z0 = src0[src_offset0 + 2];
        let w0 = src0[src_offset0 + 3];

        let x1 = src1[src_offset1];
        let y1 = src1[src_offset1 + 1];
        let z1 = src1[src_offset1 + 2];
        let w1 = src1[src_offset1 + 3];

        dst[dst_offset] = x0 * w1 + w0 * x1 + y0 * z1 - z0 * y1;
        dst[dst_offset + 1] = y0 * w1 + w0 * y1 + z0 * x1 - x0 * z1;
        dst[dst_offset + 2] = z0 * w1 + w0 * z1 + x0 * y1 - y0 * x1;
        dst[dst_offset + 3] = w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1;
    }

    /// Returns `true` if this quaternion is equal to the given one.
    ///
    /// **Task-specified epsilon:** unlike the upstream JS (`===` on all four
    /// components), this uses a `1e-6` absolute epsilon on all four
    /// components, as required by the frozen task contract.
    pub fn equals(&self, quaternion: &Quaternion) -> bool {
        (self.x - quaternion.x).abs() <= 1e-6
            && (self.y - quaternion.y).abs() <= 1e-6
            && (self.z - quaternion.z).abs() <= 1e-6
            && (self.w - quaternion.w).abs() <= 1e-6
    }

    /// Sets this quaternion's components from the given array.
    ///
    /// The array holds `[x, y, z, w]`. Three.js parity:
    /// `q.fromArray(array, offset = 0)`.
    pub fn from_array(array: &[f32]) -> Self {
        Self::from_array_with_offset(array, 0)
    }

    /// Alias of [`Quaternion::from_array`].
    pub fn from_slice(array: &[f32]) -> Self {
        Self::from_array(array)
    }

    /// Sets this quaternion's components from the given array starting at
    /// `offset` (Three.js `fromArray(array, offset)`).
    ///
    /// Panics if the slice is shorter than `offset + 4`.
    pub fn from_array_with_offset(array: &[f32], offset: usize) -> Self {
        assert!(
            array.len() >= offset + 4,
            "Quaternion::from_array_with_offset: slice too short (need {0}, got {1})",
            offset + 4,
            array.len()
        );
        Self {
            x: array[offset],
            y: array[offset + 1],
            z: array[offset + 2],
            w: array[offset + 3],
        }
    }

    /// Writes the components of this quaternion as `[x, y, z, w]`.
    pub fn to_array(&self) -> [f32; 4] {
        [self.x, self.y, self.z, self.w]
    }

    /// Copies the components of this quaternion into `out` starting at
    /// `offset` (Three.js `toArray(array, offset)`).
    ///
    /// Panics if `out` is shorter than `offset + 4`.
    pub fn copy_into(&self, out: &mut [f32], offset: usize) {
        assert!(
            out.len() >= offset + 4,
            "Quaternion::copy_into: slice too short (need {0}, got {1})",
            offset + 4,
            out.len()
        );
        out[offset] = self.x;
        out[offset + 1] = self.y;
        out[offset + 2] = self.z;
        out[offset + 3] = self.w;
    }
}

impl Default for Quaternion {
    /// The identity quaternion, matching `new Quaternion()`.
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl From<Quaternion> for glam::Quat {
    /// Converts a `Quaternion` into a `glam::Quat`.
    fn from(q: Quaternion) -> Self {
        glam::Quat::from_xyzw(q.x, q.y, q.z, q.w)
    }
}

impl From<glam::Quat> for Quaternion {
    /// Converts a `glam::Quat` into a `Quaternion`.
    fn from(q: glam::Quat) -> Self {
        let a: [f32; 4] = q.into();
        Self {
            x: a[0],
            y: a[1],
            z: a[2],
            w: a[3],
        }
    }
}

#[cfg(test)]
mod tests {
    // Exact comparisons of known-exact values are intentional; approximate
    // checks go through `close` / `close_quat` with a 1e-6 tolerance.
    #![allow(clippy::float_cmp)]

    use super::*;

    /// Float comparison with a 1e-6 tolerance.
    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() <= 1e-6
    }

    /// Normalizes a 3-vector (test helper; avoids depending on Vector3 methods).
    fn normalize_v3(v: Vector3) -> Vector3 {
        let l = (v.x * v.x + v.y * v.y + v.z * v.z).sqrt();
        Vector3::new(v.x / l, v.y / l, v.z / l)
    }

    /// Normalizes a quaternion (test helper).
    fn normalize_q(q: Quaternion) -> Quaternion {
        let l = q.length();
        Quaternion::new(q.x / l, q.y / l, q.z / l, q.w / l)
    }

    /// Component-wise quaternion comparison with a 1e-6 tolerance.
    fn close_quat(a: &Quaternion, b: &Quaternion) -> bool {
        close(a.x, b.x) && close(a.y, b.y) && close(a.z, b.z) && close(a.w, b.w)
    }

    /// Asserts two quaternions are equal up to 1e-6.
    fn assert_close(a: &Quaternion, b: &Quaternion) {
        assert!(close_quat(a, b), "quaternions differ: {a:?} vs {b:?}");
    }

    /// Rotates `v` by `q` using the explicit formula `v' = q * v * q^-1`,
    /// implemented with plain arithmetic so the tests do not depend on
    /// Vector3/Matrix4 helpers.
    fn rotate_vector(q: &Quaternion, v: &Vector3) -> Vector3 {
        // t = 2 * cross(q.xyz, v)
        let tx = 2.0 * (q.y * v.z - q.z * v.y);
        let ty = 2.0 * (q.z * v.x - q.x * v.z);
        let tz = 2.0 * (q.x * v.y - q.y * v.x);
        // v' = v + w * t + cross(q.xyz, t)
        Vector3::new(
            v.x + q.w * tx + (q.y * tz - q.z * ty),
            v.y + q.w * ty + (q.z * tx - q.x * tz),
            v.z + q.w * tz + (q.x * ty - q.y * tx),
        )
    }

    fn sqrt_half() -> f32 {
        0.5f32.sqrt()
    }

    #[test]
    fn quaternion_identity_and_default() {
        let q = Quaternion::new(0.0, 0.0, 0.0, 1.0);
        assert_eq!(q, Quaternion::IDENTITY);
        assert_eq!(q, Quaternion::identity());
        assert_eq!(q, Quaternion::default());
        assert_eq!(q.to_array(), [0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn quaternion_set_and_copy() {
        let mut q = Quaternion::default();
        q.set(1.0, 2.0, 3.0, 4.0);
        assert_eq!(q.to_array(), [1.0, 2.0, 3.0, 4.0]);

        let mut r = Quaternion::default();
        r.copy(&q);
        assert_eq!(r, q);

        let mut s = Quaternion::default();
        s.set_identity();
        assert_eq!(s, Quaternion::IDENTITY);
    }

    #[test]
    fn quaternion_set_from_axis_angle() {
        // 90 degrees about Y
        let q =
            Quaternion::from_axis_angle(&Vector3::new(0.0, 1.0, 0.0), std::f32::consts::FRAC_PI_2);
        let s = sqrt_half();
        assert_close(&q, &Quaternion::new(0.0, s, 0.0, s));

        // zero angle -> identity
        let q0 = Quaternion::from_axis_angle(&Vector3::new(0.0, 1.0, 0.0), 0.0);
        assert_close(&q0, &Quaternion::IDENTITY);

        // 180 degrees about X -> (1, 0, 0, ~0)
        let qx = Quaternion::from_axis_angle(&Vector3::new(1.0, 0.0, 0.0), std::f32::consts::PI);
        assert_close(&qx, &Quaternion::new(1.0, 0.0, 0.0, 0.0));

        // 120 degrees about the normalized (1,1,1) diagonal -> (0.5, 0.5, 0.5, 0.5)
        let axis = normalize_v3(Vector3::new(1.0, 1.0, 1.0));
        let qd = Quaternion::from_axis_angle(&axis, 2.0 * std::f32::consts::PI / 3.0);
        assert_close(&qd, &Quaternion::new(0.5, 0.5, 0.5, 0.5));

        // rotating X by 90deg about Z maps X -> Y
        let qz =
            Quaternion::from_axis_angle(&Vector3::new(0.0, 0.0, 1.0), std::f32::consts::FRAC_PI_2);
        let v = rotate_vector(&qz, &Vector3::new(1.0, 0.0, 0.0));
        assert!(close(v.x, 0.0) && close(v.y, 1.0) && close(v.z, 0.0));
    }

    #[test]
    fn quaternion_set_from_rotation_matrix() {
        // identity
        let mut q = Quaternion::default();
        q.set_from_rotation_matrix(&Matrix4::identity());
        assert_close(&q, &Quaternion::IDENTITY);

        // 90deg about X (trace > 0 branch)
        let mut q = Quaternion::default();
        q.set_from_rotation_matrix(&Matrix4::make_rotation_x(std::f32::consts::FRAC_PI_2));
        let s = sqrt_half();
        assert_close(&q, &Quaternion::new(s, 0.0, 0.0, s));

        // 90deg about Y
        let mut q = Quaternion::default();
        q.set_from_rotation_matrix(&Matrix4::make_rotation_y(std::f32::consts::FRAC_PI_2));
        assert_close(&q, &Quaternion::new(0.0, s, 0.0, s));

        // 90deg about Z
        let mut q = Quaternion::default();
        q.set_from_rotation_matrix(&Matrix4::make_rotation_z(std::f32::consts::FRAC_PI_2));
        assert_close(&q, &Quaternion::new(0.0, 0.0, s, s));

        // 180deg about X: diag(1,-1,-1), trace = -1 -> m11 branch
        let mut m = Matrix4::identity();
        m.set(
            1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        );
        let mut q = Quaternion::default();
        q.set_from_rotation_matrix(&m);
        assert_close(&q, &Quaternion::new(1.0, 0.0, 0.0, 0.0));

        // 180deg about Y: diag(-1,1,-1) -> m22 branch
        let mut m = Matrix4::identity();
        m.set(
            -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        );
        let mut q = Quaternion::default();
        q.set_from_rotation_matrix(&m);
        assert_close(&q, &Quaternion::new(0.0, 1.0, 0.0, 0.0));

        // 180deg about Z: diag(-1,-1,1) -> else branch
        let mut m = Matrix4::identity();
        m.set(
            -1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        );
        let mut q = Quaternion::default();
        q.set_from_rotation_matrix(&m);
        assert_close(&q, &Quaternion::new(0.0, 0.0, 1.0, 0.0));
    }

    #[test]
    fn quaternion_slerp() {
        let qa = Quaternion::IDENTITY;
        let qb =
            Quaternion::from_axis_angle(&Vector3::new(0.0, 0.0, 1.0), std::f32::consts::FRAC_PI_2);

        // t = 0 and t = 1 are the endpoints
        let mut q = qa;
        q.slerp(&qb, 0.0);
        assert_close(&q, &qa);
        let mut q = qa;
        q.slerp(&qb, 1.0);
        assert_close(&q, &qb);

        // t = 0.5 is the halfway rotation (45deg about Z, i.e. half-angle 22.5deg)
        let mut q = qa;
        q.slerp(&qb, 0.5);
        let (s, c) = (
            std::f32::consts::FRAC_PI_8.sin(),
            std::f32::consts::FRAC_PI_8.cos(),
        );
        assert_close(&q, &Quaternion::new(0.0, 0.0, s, c));
        // and it stays unit length
        assert!(close(q.length(), 1.0));

        // antipodal target (dot < 0) takes the shortest arc
        let qb_neg = Quaternion::new(0.0, 0.0, -sqrt_half(), -sqrt_half());
        let mut q = qa;
        q.slerp(&qb_neg, 0.5);
        assert_close(&q, &Quaternion::new(0.0, 0.0, s, c));

        // near-identical quaternions use the lerp+normalize fallback
        // (dot = cos(0.025) ~ 0.99969 >= 0.9995). `angle_to` is ill-conditioned
        // near zero in f32, so check a robust range around the halfway angle.
        let qb_small = Quaternion::from_axis_angle(&Vector3::new(0.0, 0.0, 1.0), 0.05);
        let mut q = qa;
        q.slerp(&qb_small, 0.5);
        let angle = q.angle_to(&Quaternion::IDENTITY);
        assert!(angle > 0.024 && angle < 0.026, "angle {angle}");
        assert!(close(q.length(), 1.0));

        // slerp_quaternions(qa, qb, t) == copy(qa).slerp(qb, t)
        let mut q1 = Quaternion::default();
        q1.slerp_quaternions(&qa, &qb, 0.25);
        let mut q2 = qa;
        q2.slerp(&qb, 0.25);
        assert_close(&q1, &q2);
    }

    #[test]
    fn quaternion_multiply_order() {
        let s = sqrt_half();
        // 90deg about X, then 90deg about Y
        let qx = Quaternion::new(s, 0.0, 0.0, s);
        let qy = Quaternion::new(0.0, s, 0.0, s);

        // Hamilton product qx * qy = (0.5, 0.5, 0.5, 0.5)
        let mut q = qx;
        q.multiply(&qy);
        assert_close(&q, &Quaternion::new(0.5, 0.5, 0.5, 0.5));

        // premultiply: qy * qx = (0.5, 0.5, -0.5, 0.5) -- NOT commutative
        let mut q = qx;
        q.premultiply(&qy);
        assert_close(&q, &Quaternion::new(0.5, 0.5, -0.5, 0.5));

        // multiply_quaternions(a, b) computes a * b
        let mut q = Quaternion::default();
        q.multiply_quaternions(&qx, &qy);
        assert_close(&q, &Quaternion::new(0.5, 0.5, 0.5, 0.5));
        let mut q = Quaternion::default();
        q.multiply_quaternions(&qy, &qx);
        assert_close(&q, &Quaternion::new(0.5, 0.5, -0.5, 0.5));

        // Rotation composition: (qx * qy) applied to v equals qy first, then qx.
        let v = Vector3::new(1.0, 0.0, 0.0);
        let qxy = {
            let mut q = qx;
            q.multiply(&qy);
            q
        };
        let direct = rotate_vector(&qxy, &v);
        let step1 = rotate_vector(&qy, &v);
        let step2 = rotate_vector(&qx, &step1);
        assert!(
            close(direct.x, step2.x) && close(direct.y, step2.y) && close(direct.z, step2.z),
            "composition mismatch: {direct:?} vs {step2:?}"
        );
    }

    #[test]
    fn quaternion_equals_epsilon_1e6() {
        let a = Quaternion::new(0.1, 0.2, 0.3, 0.4);
        let b = Quaternion::new(0.1, 0.2, 0.3, 0.4);
        assert!(a.equals(&b));

        // each component within 1e-6 -> equal
        let c = Quaternion::new(0.1 + 1e-7, 0.2 - 1e-7, 0.3 + 1e-7, 0.4 - 1e-7);
        assert!(a.equals(&c));

        // any component beyond 1e-6 -> not equal
        let d = Quaternion::new(0.1 + 1e-5, 0.2, 0.3, 0.4);
        assert!(!a.equals(&d));
        let e = Quaternion::new(0.1, 0.2 + 1e-5, 0.3, 0.4);
        assert!(!a.equals(&e));
        let f = Quaternion::new(0.1, 0.2, 0.3 + 1e-5, 0.4);
        assert!(!a.equals(&f));
        let g = Quaternion::new(0.1, 0.2, 0.3, 0.4 + 1e-5);
        assert!(!a.equals(&g));

        // NaN never equals anything (abs(NaN) <= eps is false)
        let nan = Quaternion::new(f32::NAN, 0.0, 0.0, 0.0);
        assert!(!a.equals(&nan));

        // PartialEq remains exact (derive), equals is the epsilon version
        assert_ne!(a, c);
    }

    #[test]
    fn quaternion_set_from_unit_vectors() {
        // X -> Y is a 90deg rotation about Z
        let mut q = Quaternion::default();
        q.set_from_unit_vectors(&Vector3::new(1.0, 0.0, 0.0), &Vector3::new(0.0, 1.0, 0.0));
        let s = sqrt_half();
        assert_close(&q, &Quaternion::new(0.0, 0.0, s, s));

        // same vector -> identity
        let mut q = Quaternion::default();
        q.set_from_unit_vectors(&Vector3::new(1.0, 0.0, 0.0), &Vector3::new(1.0, 0.0, 0.0));
        assert_close(&q, &Quaternion::IDENTITY);

        // opposite vectors: |x| > |z| branch -> 180deg about Y
        let mut q = Quaternion::default();
        q.set_from_unit_vectors(&Vector3::new(1.0, 0.0, 0.0), &Vector3::new(-1.0, 0.0, 0.0));
        assert_close(&q, &Quaternion::new(0.0, 1.0, 0.0, 0.0));

        // opposite vectors: else branch -> 180deg about -Y
        let mut q = Quaternion::default();
        q.set_from_unit_vectors(&Vector3::new(0.0, 0.0, 1.0), &Vector3::new(0.0, 0.0, -1.0));
        assert_close(&q, &Quaternion::new(0.0, -1.0, 0.0, 0.0));

        // X -> Z
        let mut q = Quaternion::default();
        q.set_from_unit_vectors(&Vector3::new(1.0, 0.0, 0.0), &Vector3::new(0.0, 0.0, 1.0));
        assert_close(&q, &Quaternion::new(0.0, -s, 0.0, s));

        // The resulting quaternion actually maps v_from to v_to.
        let vf = Vector3::new(0.6, 0.8, 0.0);
        let vt = Vector3::new(0.0, 0.0, 1.0);
        let mut q = Quaternion::default();
        q.set_from_unit_vectors(&vf, &vt);
        let got = rotate_vector(&q, &vf);
        assert!(close(got.x, vt.x) && close(got.y, vt.y) && close(got.z, vt.z));
    }

    #[test]
    fn quaternion_normalize_length_dot() {
        let mut q = Quaternion::new(1.0, 1.0, 1.0, 1.0);
        assert!(close(q.length(), 2.0));
        assert!(close(q.length_sq(), 4.0));
        q.normalize();
        assert!(close(q.length(), 1.0));
        assert!(close(q.x, 0.5));

        // zero quaternion normalizes to identity (JS guard)
        let mut z = Quaternion::new(0.0, 0.0, 0.0, 0.0);
        z.normalize();
        assert_eq!(z, Quaternion::IDENTITY);

        let a = Quaternion::new(1.0, 2.0, 3.0, 4.0);
        let b = Quaternion::new(5.0, 6.0, 7.0, 8.0);
        assert!(close(
            a.dot(&b),
            1.0 * 5.0 + 2.0 * 6.0 + 3.0 * 7.0 + 4.0 * 8.0
        ));
    }

    #[test]
    fn quaternion_conjugate_invert() {
        let mut q = Quaternion::new(1.0, 2.0, 3.0, 4.0);
        q.conjugate();
        assert_eq!(q.to_array(), [-1.0, -2.0, -3.0, 4.0]);

        let mut q = Quaternion::new(1.0, 2.0, 3.0, 4.0);
        q.invert();
        assert_eq!(q.to_array(), [-1.0, -2.0, -3.0, 4.0]);

        // unit quaternion: q * q^-1 == identity
        let mut q = Quaternion::from_axis_angle(&Vector3::new(0.0, 1.0, 0.0), 0.7);
        let qc = {
            let mut c = q;
            c.conjugate();
            c
        };
        q.multiply(&qc);
        assert_close(&q, &Quaternion::IDENTITY);
    }

    #[test]
    fn quaternion_angle_to_and_rotate_towards() {
        let qa = Quaternion::IDENTITY;
        let qb =
            Quaternion::from_axis_angle(&Vector3::new(0.0, 0.0, 1.0), std::f32::consts::FRAC_PI_2);
        assert!(close(qa.angle_to(&qb), std::f32::consts::FRAC_PI_2));
        assert!(close(qa.angle_to(&qa), 0.0));
        // antipodal quaternions represent the same rotation: angle 0
        let qb_neg = Quaternion::new(0.0, 0.0, -sqrt_half(), -sqrt_half());
        assert!(close(qa.angle_to(&qb_neg), std::f32::consts::FRAC_PI_2));

        // rotate_towards with a step smaller than the angle
        let mut q = qa;
        q.rotate_towards(&qb, std::f32::consts::FRAC_PI_4);
        assert!(close(q.angle_to(&qa), std::f32::consts::FRAC_PI_4));

        // rotate_towards with a huge step lands on the target
        let mut q = qa;
        q.rotate_towards(&qb, 100.0);
        assert_close(&q, &qb);

        // rotate_towards with angle 0 is a no-op
        let mut q = qa;
        q.rotate_towards(&qa, 1.0);
        assert_eq!(q, qa);
    }

    #[test]
    fn quaternion_slerp_flat() {
        let qa = [0.0f32, 0.0, 0.0, 1.0];
        let qb = [0.0f32, 0.0, sqrt_half(), sqrt_half()];
        let (s, c) = (
            std::f32::consts::FRAC_PI_8.sin(),
            std::f32::consts::FRAC_PI_8.cos(),
        );
        let mut dst = [0.0f32; 4];
        Quaternion::slerp_flat(&mut dst, 0, &qa, 0, &qb, 0, 0.5);
        assert_close(
            &Quaternion::from_array(&dst),
            &Quaternion::new(0.0, 0.0, s, c),
        );

        // with offsets
        let src0 = [9.0f32, 0.0, 0.0, 0.0, 1.0];
        let src1 = [9.0f32, 0.0, 0.0, sqrt_half(), sqrt_half()];
        let mut dst2 = [0.0f32; 6];
        Quaternion::slerp_flat(&mut dst2, 2, &src0, 1, &src1, 1, 0.5);
        assert_close(
            &Quaternion::from_array(&dst2[2..]),
            &Quaternion::new(0.0, 0.0, s, c),
        );

        // identical inputs are copied through unchanged
        let mut dst3 = [0.0f32; 4];
        Quaternion::slerp_flat(&mut dst3, 0, &qa, 0, &qa, 0, 0.5);
        assert_eq!(dst3, qa);
    }

    #[test]
    fn quaternion_multiply_quaternions_flat() {
        let s = sqrt_half();
        let qx = [s, 0.0f32, 0.0, s];
        let qy = [0.0f32, s, 0.0, s];
        let mut dst = [0.0f32; 4];
        Quaternion::multiply_quaternions_flat(&mut dst, 0, &qx, 0, &qy, 0);
        assert_close(
            &Quaternion::from_array(&dst),
            &Quaternion::new(0.5, 0.5, 0.5, 0.5),
        );

        // with offsets
        let a = [9.0f32, s, 0.0, 0.0, s];
        let b = [9.0f32, 0.0f32, s, 0.0, s];
        let mut dst2 = [0.0f32; 6];
        Quaternion::multiply_quaternions_flat(&mut dst2, 2, &a, 1, &b, 1);
        assert_close(
            &Quaternion::from_array(&dst2[2..]),
            &Quaternion::new(0.5, 0.5, 0.5, 0.5),
        );
    }

    #[test]
    fn quaternion_from_euler_all_orders() {
        // Cross-check set_from_euler against make_rotation_from_euler +
        // set_from_rotation_matrix for all six orders.
        let orders = [
            EulerOrder::XYZ,
            EulerOrder::YXZ,
            EulerOrder::ZXY,
            EulerOrder::ZYX,
            EulerOrder::YZX,
            EulerOrder::XZY,
        ];
        let angles = (0.3f32, -0.7f32, 1.1f32);

        for order in orders {
            let euler = Euler::new(angles.0, angles.1, angles.2, order);
            let q1 = Quaternion::from_euler(&euler);

            let m = Matrix4::make_rotation_from_euler(&euler);
            let mut q2 = Quaternion::default();
            q2.set_from_rotation_matrix(&m);

            // q1 and q2 may differ by sign (same rotation); accept either.
            let same = close_quat(&q1, &q2)
                || close_quat(&q1, &Quaternion::new(-q2.x, -q2.y, -q2.z, -q2.w));
            assert!(same, "order {order:?}: {q1:?} vs {q2:?}");
        }
    }

    #[test]
    fn quaternion_set_from_euler_xyz_exact() {
        // Known closed form for XYZ with x = y = z = 90deg.
        let euler = Euler::new(
            std::f32::consts::FRAC_PI_2,
            std::f32::consts::FRAC_PI_2,
            std::f32::consts::FRAC_PI_2,
            EulerOrder::XYZ,
        );
        let q = Quaternion::from_euler(&euler);
        // c1=c2=c3=s1=s2=s3=sqrt(1/2)
        let h = 0.5f32.sqrt();
        let expected = Quaternion::new(
            h * h * h + h * h * h,
            h * h * h - h * h * h,
            h * h * h + h * h * h,
            h * h * h - h * h * h,
        );
        assert_close(&q, &expected);
    }

    #[test]
    fn quaternion_from_to_array() {
        let q = Quaternion::new(1.5, -2.0, 3.25, 4.0);
        let a = q.to_array();
        assert_eq!(a, [1.5, -2.0, 3.25, 4.0]);
        assert_eq!(Quaternion::from_array(&a), q);
        assert_eq!(Quaternion::from_slice(&a), q);

        let data = [99.0f32, 1.5, -2.0, 3.25, 4.0, 99.0];
        assert_eq!(Quaternion::from_array_with_offset(&data, 1), q);

        let mut out = [7.0f32; 8];
        q.copy_into(&mut out, 2);
        assert_eq!(out, [7.0, 7.0, 1.5, -2.0, 3.25, 4.0, 7.0, 7.0]);
    }

    #[test]
    fn quaternion_glam_roundtrip() {
        let q = normalize_q(Quaternion::new(0.1, 0.2, 0.3, 0.4));
        let g: glam::Quat = q.into();
        let back: Quaternion = g.into();
        assert_close(&back, &q);
        // glam identity converts to our identity
        let gi: Quaternion = glam::Quat::IDENTITY.into();
        assert_eq!(gi, Quaternion::IDENTITY);
    }

    #[test]
    fn quaternion_glam_multiply_parity() {
        // Cross-check multiply_quaternions against glam's quaternion product.
        let a = normalize_q(Quaternion::new(0.3, -0.5, 0.7, 0.2));
        let b = normalize_q(Quaternion::new(-0.1, 0.4, 0.2, 0.6));

        let mut ab = Quaternion::default();
        ab.multiply_quaternions(&a, &b);
        let ga: glam::Quat = a.into();
        let gb: glam::Quat = b.into();
        let gab: glam::Quat = ga * gb;
        let expected = Quaternion::from(gab);
        assert_close(&ab, &expected);

        // slerp parity with glam (midpoint)
        let mut mid = Quaternion::default();
        mid.slerp_quaternions(&a, &b, 0.5);
        let gmid = ga.slerp(gb, 0.5);
        let expected = Quaternion::from(gmid);
        // glam slerp may take the opposite sign; accept either.
        let same = close_quat(&mid, &expected)
            || close_quat(
                &mid,
                &Quaternion::new(-expected.x, -expected.y, -expected.z, -expected.w),
            );
        assert!(same, "slerp mismatch: {mid:?} vs {expected:?}");
    }

    #[test]
    fn quaternion_pod_layout() {
        use std::mem::size_of;
        assert_eq!(size_of::<Quaternion>(), 16);
        assert_eq!(size_of::<Quaternion>(), size_of::<[f32; 4]>());
        let z = Quaternion::zeroed();
        assert_eq!(z.to_array(), [0.0; 4]);
        let bytes = bytemuck::bytes_of(&Quaternion::IDENTITY);
        assert_eq!(bytes.len(), 16);
    }

    #[test]
    fn quaternion_zeroed_and_default_are_distinct() {
        assert_eq!(Quaternion::default(), Quaternion::IDENTITY);
        assert_eq!(Quaternion::zeroed(), Quaternion::new(0.0, 0.0, 0.0, 0.0));
    }
}
