//! 4x4 matrix — a 1:1 Rust port of Three.js r188 `Matrix4`.
//!
//! Upstream reference:
//! [`Matrix4.js`](https://github.com/mrdoob/three.js/blob/dev/src/math/Matrix4.js).
//!
//! # A note on row-major and column-major ordering
//!
//! The constructor and [`Matrix4::set`] take arguments in **row-major** order,
//! while internally the values are stored in [`Matrix4::elements`] in
//! **column-major** order (Three.js order):
//!
//! ```text
//! m.set( 11, 12, 13, 14,
//!        21, 22, 23, 24,
//!        31, 32, 33, 34,
//!        41, 42, 43, 44 );
//! // elements == [ 11, 21, 31, 41, 12, 22, 32, 42, 13, 23, 33, 43, 14, 24, 34, 44 ]
//! ```
//!
//! # API style
//!
//! * Associated functions named `new` / `identity` / `make_*` / `compose` /
//!   `from_*` are **constructors** returning a new matrix (the Three.js
//!   constructor + mutator pair fused, idiomatic for `Copy` types).
//! * Methods that mutate in Three.js (`set`, `multiply`, `invert`, ...)
//!   mutate `self` and return `()` (the workspace `unused_results` lint
//!   forbids discarding a returned `&mut Self`).
//! * Methods that read outputs (`decompose`, `extract_basis`, ...) take
//!   `&mut` output parameters, mirroring the JS signature.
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

use crate::box3::Box3;
use crate::euler::Euler;
use crate::euler::EulerOrder;
use crate::matrix3::Matrix3;
use crate::quaternion::Quaternion;
use crate::ray::Ray;
use crate::sphere::Sphere;
use crate::vector3::Vector3;
use bytemuck::{Pod, Zeroable};

/// The clip-space / NDC convention a projection matrix targets.
///
/// Mirrors the Three.js constants `WebGLCoordinateSystem` (0) and
/// `WebGPUCoordinateSystem` (1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum CoordinateSystem {
    /// WebGL convention: depth in `[-1, 1]`.
    #[default]
    WebGl,
    /// WebGPU convention: depth in `[0, 1]`.
    WebGpu,
}

/// A 4x4 matrix stored in column-major order (Three.js order).
///
/// The default value is the identity matrix, matching the Three.js
/// constructor `new Matrix4()`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Matrix4 {
    /// Column-major elements: `elements[0..4]` is column 0, `elements[4..8]`
    /// is column 1, and so on.
    pub elements: [f32; 16],
}

// SAFETY: `Matrix4` is `#[repr(C)]`, `Copy`, `'static`, has no padding and
// contains a single `[f32; 16]` field. `f32` is `Zeroable` (an all-zero bit
// pattern is the valid value `0.0`), so an all-zero byte pattern is a valid
// `Matrix4`. This is precisely the contract of `bytemuck::Zeroable`.
unsafe impl Zeroable for Matrix4 {}

// SAFETY: `Matrix4` is `#[repr(C)]`, `Copy`, `'static`, has no padding, and
// every field (`[f32; 16]`) is `Pod`. This is precisely the contract of
// `bytemuck::Pod`.
unsafe impl Pod for Matrix4 {}

impl Matrix4 {
    /// The 4x4 identity matrix.
    pub const IDENTITY: Self = Self {
        elements: [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
    };

    /// Creates a new identity matrix, matching `new Matrix4()` with no
    /// arguments.
    pub const fn new() -> Self {
        Self::IDENTITY
    }

    /// Creates a new identity matrix.
    ///
    /// This is the associated-function form of the Three.js `identity()`
    /// method (which mutates in JS); use [`Matrix4::set_identity`] for the
    /// mutating form.
    pub const fn identity() -> Self {
        Self::IDENTITY
    }

    /// Sets this matrix to the 4x4 identity matrix.
    ///
    /// Three.js parity: `m.identity()`.
    pub fn set_identity(&mut self) {
        self.elements = Self::IDENTITY.elements;
    }

    /// Sets every element of this matrix to zero.
    pub fn zero(&mut self) {
        self.elements = [0.0; 16];
    }

    /// Sets the elements of the matrix.
    ///
    /// The arguments are in **row-major** order; the storage is column-major.
    /// Three.js parity: `m.set(n11, ..., n44)`.
    pub fn set(
        &mut self,
        n11: f32,
        n12: f32,
        n13: f32,
        n14: f32,
        n21: f32,
        n22: f32,
        n23: f32,
        n24: f32,
        n31: f32,
        n32: f32,
        n33: f32,
        n34: f32,
        n41: f32,
        n42: f32,
        n43: f32,
        n44: f32,
    ) {
        let te = &mut self.elements;
        te[0] = n11;
        te[4] = n12;
        te[8] = n13;
        te[12] = n14;
        te[1] = n21;
        te[5] = n22;
        te[9] = n23;
        te[13] = n24;
        te[2] = n31;
        te[6] = n32;
        te[10] = n33;
        te[14] = n34;
        te[3] = n41;
        te[7] = n42;
        te[11] = n43;
        te[15] = n44;
    }

    /// Copies the values of the given matrix into this one.
    ///
    /// Three.js parity: `m.copy(m)`.
    pub fn copy(&mut self, m: &Matrix4) {
        self.elements = m.elements;
    }

    /// Copies the translation component of the given matrix into this
    /// matrix's translation component.
    ///
    /// Three.js parity: `m.copyPosition(m)`.
    pub fn copy_position(&mut self, m: &Matrix4) {
        let te = &mut self.elements;
        let me = &m.elements;
        te[12] = me[12];
        te[13] = me[13];
        te[14] = me[14];
    }

    /// Sets the upper-left 3x3 elements of this matrix to the values of the
    /// given 3x3 matrix and the remaining elements to the identity (the
    /// translation is reset).
    ///
    /// Three.js parity: `m.setFromMatrix3(m)`.
    pub fn set_from_matrix3(&mut self, m: &Matrix3) {
        let me = &m.elements;
        self.set(
            me[0], me[3], me[6], 0.0, me[1], me[4], me[7], 0.0, me[2], me[5], me[8], 0.0, 0.0, 0.0,
            0.0, 1.0,
        );
    }

    /// Sets the position component for this matrix from the given scalars,
    /// without affecting the rest of the matrix.
    ///
    /// Three.js parity: `m.setPosition(x, y, z)`.
    pub fn set_position(&mut self, x: f32, y: f32, z: f32) {
        let te = &mut self.elements;
        te[12] = x;
        te[13] = y;
        te[14] = z;
    }

    /// Sets the position component for this matrix from the given vector,
    /// without affecting the rest of the matrix.
    ///
    /// Convenience form of [`Matrix4::set_position`] (Three.js also accepts a
    /// `Vector3` as the first argument).
    pub fn set_position_vector(&mut self, v: &Vector3) {
        self.set_position(v.x, v.y, v.z);
    }

    /// Sets the entire column `index` (0..4) of this matrix.
    ///
    /// The array holds the four column components `[x, y, z, w]`.
    pub fn set_column(&mut self, index: usize, column: &[f32; 4]) {
        assert!(
            index < 4,
            "Matrix4::set_column: index {index} out of range 0..4"
        );
        let te = &mut self.elements;
        te[index * 4] = column[0];
        te[index * 4 + 1] = column[1];
        te[index * 4 + 2] = column[2];
        te[index * 4 + 3] = column[3];
    }

    /// Sets the entire row `index` (0..4) of this matrix.
    ///
    /// The array holds the four row components `[x, y, z, w]`.
    pub fn set_row(&mut self, index: usize, row: &[f32; 4]) {
        assert!(
            index < 4,
            "Matrix4::set_row: index {index} out of range 0..4"
        );
        let te = &mut self.elements;
        te[index] = row[0];
        te[4 + index] = row[1];
        te[8 + index] = row[2];
        te[12 + index] = row[3];
    }

    /// Extracts the basis vectors of this matrix into the three vectors
    /// provided (the columns of the matrix).
    ///
    /// If the affine determinant is zero, the identity basis is extracted
    /// instead. Three.js parity: `m.extractBasis(xAxis, yAxis, zAxis)`.
    pub fn extract_basis(&self, x_axis: &mut Vector3, y_axis: &mut Vector3, z_axis: &mut Vector3) {
        if self.determinant_affine() == 0.0 {
            *x_axis = x_axis.set(1.0, 0.0, 0.0);
            *y_axis = y_axis.set(0.0, 1.0, 0.0);
            *z_axis = z_axis.set(0.0, 0.0, 1.0);
            return;
        }

        let e = &self.elements;
        *x_axis = x_axis.set(e[0], e[1], e[2]);
        *y_axis = y_axis.set(e[4], e[5], e[6]);
        *z_axis = z_axis.set(e[8], e[9], e[10]);
    }

    /// Sets the given basis vectors to this matrix.
    ///
    /// Three.js parity: `m.makeBasis(xAxis, yAxis, zAxis)`.
    pub fn make_basis(x_axis: &Vector3, y_axis: &Vector3, z_axis: &Vector3) -> Self {
        let mut m = Self::IDENTITY;
        m.set(
            x_axis.x, y_axis.x, z_axis.x, 0.0, x_axis.y, y_axis.y, z_axis.y, 0.0, x_axis.z,
            y_axis.z, z_axis.z, 0.0, 0.0, 0.0, 0.0, 1.0,
        );
        m
    }

    /// Extracts the rotation component of the given matrix into this
    /// matrix's rotation component.
    ///
    /// Note: this method does not support reflection matrices. Three.js
    /// parity: `m.extractRotation(m)`.
    pub fn extract_rotation(&mut self, m: &Matrix4) {
        if m.determinant_affine() == 0.0 {
            self.set_identity();
            return;
        }

        let te = &mut self.elements;
        let me = &m.elements;

        let scale_x = 1.0 / column_length(me, 0);
        let scale_y = 1.0 / column_length(me, 1);
        let scale_z = 1.0 / column_length(me, 2);

        te[0] = me[0] * scale_x;
        te[1] = me[1] * scale_x;
        te[2] = me[2] * scale_x;
        te[3] = 0.0;

        te[4] = me[4] * scale_y;
        te[5] = me[5] * scale_y;
        te[6] = me[6] * scale_y;
        te[7] = 0.0;

        te[8] = me[8] * scale_z;
        te[9] = me[9] * scale_z;
        te[10] = me[10] * scale_z;
        te[11] = 0.0;

        te[12] = 0.0;
        te[13] = 0.0;
        te[14] = 0.0;
        te[15] = 1.0;
    }

    /// Extracts the rotation component of this matrix as a new 4x4 matrix
    /// (functional form of [`Matrix4::extract_rotation`]).
    pub fn extract_rotation_matrix(&self) -> Matrix4 {
        let mut out = Self::IDENTITY;
        out.extract_rotation(self);
        out
    }

    /// Sets the rotation component (the upper left 3x3 matrix) of this matrix
    /// to the rotation specified by the given Euler angles. The rest of the
    /// matrix is set to the identity.
    ///
    /// Three.js parity: `m.makeRotationFromEuler(euler)` (all six orders,
    /// exact JS formulas).
    pub fn make_rotation_from_euler(euler: &Euler) -> Self {
        let mut m = Self::IDENTITY;
        m.make_rotation_from_euler_mut(euler);
        m
    }

    /// Mutating core of [`Matrix4::make_rotation_from_euler`].
    pub fn make_rotation_from_euler_mut(&mut self, euler: &Euler) {
        let te = &mut self.elements;

        let x = euler.x;
        let y = euler.y;
        let z = euler.z;
        let a = x.cos();
        let b = x.sin();
        let c = y.cos();
        let d = y.sin();
        let e = z.cos();
        let f = z.sin();

        match euler.order {
            EulerOrder::XYZ => {
                let ae = a * e;
                let af = a * f;
                let be = b * e;
                let bf = b * f;

                te[0] = c * e;
                te[4] = -c * f;
                te[8] = d;

                te[1] = af + be * d;
                te[5] = ae - bf * d;
                te[9] = -b * c;

                te[2] = bf - ae * d;
                te[6] = be + af * d;
                te[10] = a * c;
            }
            EulerOrder::YXZ => {
                let ce = c * e;
                let cf = c * f;
                let de = d * e;
                let df = d * f;

                te[0] = ce + df * b;
                te[4] = de * b - cf;
                te[8] = a * d;

                te[1] = a * f;
                te[5] = a * e;
                te[9] = -b;

                te[2] = cf * b - de;
                te[6] = df + ce * b;
                te[10] = a * c;
            }
            EulerOrder::ZXY => {
                let ce = c * e;
                let cf = c * f;
                let de = d * e;
                let df = d * f;

                te[0] = ce - df * b;
                te[4] = -a * f;
                te[8] = de + cf * b;

                te[1] = cf + de * b;
                te[5] = a * e;
                te[9] = df - ce * b;

                te[2] = -a * d;
                te[6] = b;
                te[10] = a * c;
            }
            EulerOrder::ZYX => {
                let ae = a * e;
                let af = a * f;
                let be = b * e;
                let bf = b * f;

                te[0] = c * e;
                te[4] = be * d - af;
                te[8] = ae * d + bf;

                te[1] = c * f;
                te[5] = bf * d + ae;
                te[9] = af * d - be;

                te[2] = -d;
                te[6] = b * c;
                te[10] = a * c;
            }
            EulerOrder::YZX => {
                let ac = a * c;
                let ad = a * d;
                let bc = b * c;
                let bd = b * d;

                te[0] = c * e;
                te[4] = bd - ac * f;
                te[8] = bc * f + ad;

                te[1] = f;
                te[5] = a * e;
                te[9] = -b * e;

                te[2] = -d * e;
                te[6] = ad * f + bc;
                te[10] = ac - bd * f;
            }
            EulerOrder::XZY => {
                let ac = a * c;
                let ad = a * d;
                let bc = b * c;
                let bd = b * d;

                te[0] = c * e;
                te[4] = -f;
                te[8] = d * e;

                te[1] = ac * f + bd;
                te[5] = a * e;
                te[9] = ad * f - bc;

                te[2] = bc * f - ad;
                te[6] = b * e;
                te[10] = bd * f + ac;
            }
        }

        // bottom row
        te[3] = 0.0;
        te[7] = 0.0;
        te[11] = 0.0;

        // last column
        te[12] = 0.0;
        te[13] = 0.0;
        te[14] = 0.0;
        te[15] = 1.0;
    }

    /// Sets the rotation component of this matrix to the rotation specified
    /// by the given quaternion. The rest of the matrix is set to the identity.
    ///
    /// Three.js parity: `m.makeRotationFromQuaternion(q)`.
    pub fn make_rotation_from_quaternion(q: &Quaternion) -> Self {
        Self::compose(
            &Vector3::new(0.0, 0.0, 0.0),
            q,
            &Vector3::new(1.0, 1.0, 1.0),
        )
    }

    /// Sets the rotation component of the transformation matrix, looking from
    /// `eye` towards `target`, and oriented by the up-direction.
    ///
    /// Following the camera convention, the negative z-axis of the result
    /// points towards `target`. The translation is **not** modified (Three.js
    /// parity: `m.lookAt(eye, target, up)`).
    // The exact `== 1.0` comparison mirrors JS `Math.abs(up.z) === 1`.
    #[allow(clippy::float_cmp)]
    pub fn look_at(&mut self, eye: &Vector3, target: &Vector3, up: &Vector3) {
        let te = &mut self.elements;

        // _z.subVectors( eye, target )
        let mut zx = eye.x - target.x;
        let mut zy = eye.y - target.y;
        let mut zz = eye.z - target.z;

        if zx * zx + zy * zy + zz * zz == 0.0 {
            // eye and target are in the same position
            zz = 1.0;
        }

        // _z.normalize() -- JS uses division
        let zlen = (zx * zx + zy * zy + zz * zz).sqrt();
        zx /= zlen;
        zy /= zlen;
        zz /= zlen;

        // Normalize `up` so collinear-but-unscaled vectors (e.g. `(0, 0, 2)`)
        // take the parallel-up fallback below instead of yielding a zero cross
        // product. A zero-length `up` falls back to world +Y (a finite basis is
        // still required for rendering).
        let mut ux = up.x;
        let mut uy = up.y;
        let mut uz = up.z;
        let ulen_sq = ux * ux + uy * uy + uz * uz;
        if ulen_sq == 0.0 {
            ux = 0.0;
            uy = 1.0;
            uz = 0.0;
        } else {
            let ulen = ulen_sq.sqrt();
            ux /= ulen;
            uy /= ulen;
            uz /= ulen;
        }

        // _x.crossVectors( up, _z )
        let mut xx = uy * zz - uz * zy;
        let mut xy = uz * zx - ux * zz;
        let mut xz = ux * zy - uy * zx;

        if xx * xx + xy * xy + xz * xz == 0.0 {
            // up and z are parallel

            if uz.abs() == 1.0 {
                zx += 0.0001;
            } else {
                zz += 0.0001;
            }

            let zlen = (zx * zx + zy * zy + zz * zz).sqrt();
            zx /= zlen;
            zy /= zlen;
            zz /= zlen;

            xx = uy * zz - uz * zy;
            xy = uz * zx - ux * zz;
            xz = ux * zy - uy * zx;
        }

        // _x.normalize()
        let xlen = (xx * xx + xy * xy + xz * xz).sqrt();
        xx /= xlen;
        xy /= xlen;
        xz /= xlen;

        // _y.crossVectors( _z, _x )
        let yx = zy * xz - zz * xy;
        let yy = zz * xx - zx * xz;
        let yz = zx * xy - zy * xx;

        te[0] = xx;
        te[4] = yx;
        te[8] = zx;
        te[1] = xy;
        te[5] = yy;
        te[9] = zy;
        te[2] = xz;
        te[6] = yz;
        te[10] = zz;
    }

    /// Sets this matrix as a rotation transformation looking from `eye`
    /// towards `target` with the given up-direction and zero translation.
    ///
    /// Constructor form of [`Matrix4::look_at`].
    pub fn make_look_at(eye: &Vector3, target: &Vector3, up: &Vector3) -> Self {
        let mut m = Self::IDENTITY;
        m.look_at(eye, target, up);
        m
    }

    /// Post-multiplies this matrix by the given 4x4 matrix (`self = self * m`).
    ///
    /// Three.js parity: `m.multiply(m)`.
    pub fn multiply(&mut self, m: &Matrix4) {
        let this = *self;
        self.multiply_matrices(&this, m);
    }

    /// Pre-multiplies this matrix by the given 4x4 matrix (`self = m * self`).
    ///
    /// Three.js parity: `m.premultiply(m)`.
    pub fn premultiply(&mut self, m: &Matrix4) {
        let this = *self;
        self.multiply_matrices(m, &this);
    }

    /// Multiplies the given 4x4 matrices and stores the result in this one
    /// (`self = a * b`).
    ///
    /// Three.js parity: `m.multiplyMatrices(a, b)`.
    pub fn multiply_matrices(&mut self, a: &Matrix4, b: &Matrix4) {
        let ae = &a.elements;
        let be = &b.elements;
        let te = &mut self.elements;

        let a11 = ae[0];
        let a12 = ae[4];
        let a13 = ae[8];
        let a14 = ae[12];
        let a21 = ae[1];
        let a22 = ae[5];
        let a23 = ae[9];
        let a24 = ae[13];
        let a31 = ae[2];
        let a32 = ae[6];
        let a33 = ae[10];
        let a34 = ae[14];
        let a41 = ae[3];
        let a42 = ae[7];
        let a43 = ae[11];
        let a44 = ae[15];

        let b11 = be[0];
        let b12 = be[4];
        let b13 = be[8];
        let b14 = be[12];
        let b21 = be[1];
        let b22 = be[5];
        let b23 = be[9];
        let b24 = be[13];
        let b31 = be[2];
        let b32 = be[6];
        let b33 = be[10];
        let b34 = be[14];
        let b41 = be[3];
        let b42 = be[7];
        let b43 = be[11];
        let b44 = be[15];

        te[0] = a11 * b11 + a12 * b21 + a13 * b31 + a14 * b41;
        te[4] = a11 * b12 + a12 * b22 + a13 * b32 + a14 * b42;
        te[8] = a11 * b13 + a12 * b23 + a13 * b33 + a14 * b43;
        te[12] = a11 * b14 + a12 * b24 + a13 * b34 + a14 * b44;

        te[1] = a21 * b11 + a22 * b21 + a23 * b31 + a24 * b41;
        te[5] = a21 * b12 + a22 * b22 + a23 * b32 + a24 * b42;
        te[9] = a21 * b13 + a22 * b23 + a23 * b33 + a24 * b43;
        te[13] = a21 * b14 + a22 * b24 + a23 * b34 + a24 * b44;

        te[2] = a31 * b11 + a32 * b21 + a33 * b31 + a34 * b41;
        te[6] = a31 * b12 + a32 * b22 + a33 * b32 + a34 * b42;
        te[10] = a31 * b13 + a32 * b23 + a33 * b33 + a34 * b43;
        te[14] = a31 * b14 + a32 * b24 + a33 * b34 + a34 * b44;

        te[3] = a41 * b11 + a42 * b21 + a43 * b31 + a44 * b41;
        te[7] = a41 * b12 + a42 * b22 + a43 * b32 + a44 * b42;
        te[11] = a41 * b13 + a42 * b23 + a43 * b33 + a44 * b43;
        te[15] = a41 * b14 + a42 * b24 + a43 * b34 + a44 * b44;
    }

    /// Multiplies every component of the matrix by the given scalar.
    ///
    /// Three.js parity: `m.multiplyScalar(s)`.
    pub fn multiply_scalar(&mut self, s: f32) {
        let te = &mut self.elements;
        te[0] *= s;
        te[4] *= s;
        te[8] *= s;
        te[12] *= s;
        te[1] *= s;
        te[5] *= s;
        te[9] *= s;
        te[13] *= s;
        te[2] *= s;
        te[6] *= s;
        te[10] *= s;
        te[14] *= s;
        te[3] *= s;
        te[7] *= s;
        te[11] *= s;
        te[15] *= s;
    }

    /// Post-multiplies this matrix by the given 3x3 matrix (embedded in the
    /// upper-left 3x3 with a `[0, 0, 0, 1]` bottom row).
    ///
    /// Three.js parity: the historical `Matrix4.multiplyMatrix3`.
    pub fn multiply_matrix3(&mut self, m: &Matrix3) {
        let ae = &self.elements;
        let me = &m.elements;
        let mut te = [0.0f32; 16];

        // Only the first three columns change; column 3 is preserved.
        for col in 0..3 {
            for row in 0..4 {
                let mut sum = 0.0;
                for k in 0..3 {
                    sum += ae[k * 4 + row] * me[col * 3 + k];
                }
                te[col * 4 + row] = sum;
            }
        }
        te[12] = ae[12];
        te[13] = ae[13];
        te[14] = ae[14];
        te[15] = ae[15];

        self.elements = te;
    }

    /// Post-multiplies this matrix by the given 4x4 matrix.
    ///
    /// Alias of [`Matrix4::multiply`] (Three.js parity: the historical
    /// `Matrix4.multiplyMatrix4`).
    pub fn multiply_matrix4(&mut self, m: &Matrix4) {
        self.multiply(m);
    }

    /// Computes and returns the determinant of this matrix.
    ///
    /// Three.js parity: `m.determinant()`.
    pub fn determinant(&self) -> f32 {
        let te = &self.elements;

        let n11 = te[0];
        let n12 = te[4];
        let n13 = te[8];
        let n14 = te[12];
        let n21 = te[1];
        let n22 = te[5];
        let n23 = te[9];
        let n24 = te[13];
        let n31 = te[2];
        let n32 = te[6];
        let n33 = te[10];
        let n34 = te[14];
        let n41 = te[3];
        let n42 = te[7];
        let n43 = te[11];
        let n44 = te[15];

        let t11 = n23 * n34 - n24 * n33;
        let t12 = n22 * n34 - n24 * n32;
        let t13 = n22 * n33 - n23 * n32;

        let t21 = n21 * n34 - n24 * n31;
        let t22 = n21 * n33 - n23 * n31;
        let t23 = n21 * n32 - n22 * n31;

        n11 * (n42 * t11 - n43 * t12 + n44 * t13) - n12 * (n41 * t11 - n43 * t21 + n44 * t22)
            + n13 * (n41 * t12 - n42 * t21 + n44 * t23)
            - n14 * (n41 * t13 - n42 * t22 + n43 * t23)
    }

    /// Computes the determinant of the 4x4 matrix, assuming it is affine
    /// (bottom row `[0, 0, 0, 1]`), saving some computations.
    ///
    /// Three.js parity: `m.determinantAffine()`.
    pub fn determinant_affine(&self) -> f32 {
        let te = &self.elements;

        let n11 = te[0];
        let n12 = te[4];
        let n13 = te[8];
        let n21 = te[1];
        let n22 = te[5];
        let n23 = te[9];
        let n31 = te[2];
        let n32 = te[6];
        let n33 = te[10];

        n11 * (n22 * n33 - n23 * n32) - n12 * (n21 * n33 - n23 * n31)
            + n13 * (n21 * n32 - n22 * n31)
    }

    /// Transposes this matrix in place.
    ///
    /// Three.js parity: `m.transpose()`.
    pub fn transpose(&mut self) {
        let te = &mut self.elements;
        te.swap(1, 4);
        te.swap(2, 8);
        te.swap(6, 9);
        te.swap(3, 12);
        te.swap(7, 13);
        te.swap(11, 14);
    }

    /// Writes the transpose of this matrix into `out`.
    ///
    /// Functional form of [`Matrix4::transpose`] (Three.js parity: the
    /// historical `Matrix4.transposeIntoArray`).
    pub fn transpose_into(&self, out: &mut Matrix4) {
        let te = &self.elements;
        let oe = &mut out.elements;
        for col in 0..4 {
            for row in 0..4 {
                oe[col * 4 + row] = te[row * 4 + col];
            }
        }
    }

    /// Inverts this matrix using the analytic (gl-matrix) method.
    ///
    /// **Task-specified singular behaviour:** if the determinant is zero, this
    /// matrix becomes the **identity matrix**. (The upstream JS sets a zero
    /// matrix; the frozen task contract requires identity, matching
    /// `glam::Mat4::inverse`. [`Matrix3::invert`] keeps the JS zero-matrix
    /// behaviour.)
    ///
    /// Three.js parity: `m.invert()`.
    pub fn invert(&mut self) {
        // based on https://github.com/toji/gl-matrix
        let te = &mut self.elements;

        let n11 = te[0];
        let n21 = te[1];
        let n31 = te[2];
        let n41 = te[3];
        let n12 = te[4];
        let n22 = te[5];
        let n32 = te[6];
        let n42 = te[7];
        let n13 = te[8];
        let n23 = te[9];
        let n33 = te[10];
        let n43 = te[11];
        let n14 = te[12];
        let n24 = te[13];
        let n34 = te[14];
        let n44 = te[15];

        let t1 = n11 * n22 - n21 * n12;
        let t2 = n11 * n32 - n31 * n12;
        let t3 = n11 * n42 - n41 * n12;
        let t4 = n21 * n32 - n31 * n22;
        let t5 = n21 * n42 - n41 * n22;
        let t6 = n31 * n42 - n41 * n32;
        let t7 = n13 * n24 - n23 * n14;
        let t8 = n13 * n34 - n33 * n14;
        let t9 = n13 * n44 - n43 * n14;
        let t10 = n23 * n34 - n33 * n24;
        let t11 = n23 * n44 - n43 * n24;
        let t12 = n33 * n44 - n43 * n34;

        let det = t1 * t12 - t2 * t11 + t3 * t10 + t4 * t9 - t5 * t8 + t6 * t7;

        if det == 0.0 {
            self.set_identity();
            return;
        }

        let det_inv = 1.0 / det;

        te[0] = (n22 * t12 - n32 * t11 + n42 * t10) * det_inv;
        te[1] = (n31 * t11 - n21 * t12 - n41 * t10) * det_inv;
        te[2] = (n24 * t6 - n34 * t5 + n44 * t4) * det_inv;
        te[3] = (n33 * t5 - n23 * t6 - n43 * t4) * det_inv;

        te[4] = (n32 * t9 - n12 * t12 - n42 * t8) * det_inv;
        te[5] = (n11 * t12 - n31 * t9 + n41 * t8) * det_inv;
        te[6] = (n34 * t3 - n14 * t6 - n44 * t2) * det_inv;
        te[7] = (n13 * t6 - n33 * t3 + n43 * t2) * det_inv;

        te[8] = (n12 * t11 - n22 * t9 + n42 * t7) * det_inv;
        te[9] = (n21 * t9 - n11 * t11 - n41 * t7) * det_inv;
        te[10] = (n14 * t5 - n24 * t3 + n44 * t1) * det_inv;
        te[11] = (n23 * t3 - n13 * t5 - n43 * t1) * det_inv;

        te[12] = (n22 * t8 - n12 * t10 - n32 * t7) * det_inv;
        te[13] = (n11 * t10 - n21 * t8 + n31 * t7) * det_inv;
        te[14] = (n24 * t2 - n14 * t4 - n34 * t1) * det_inv;
        te[15] = (n13 * t4 - n23 * t2 + n33 * t1) * det_inv;
    }

    /// Scales each of the first three columns of this matrix by the
    /// corresponding component of the given vector.
    ///
    /// Three.js parity: `m.scale(v)`.
    pub fn scale(&mut self, v: &Vector3) {
        let te = &mut self.elements;
        let x = v.x;
        let y = v.y;
        let z = v.z;

        te[0] *= x;
        te[4] *= y;
        te[8] *= z;
        te[1] *= x;
        te[5] *= y;
        te[9] *= z;
        te[2] *= x;
        te[6] *= y;
        te[10] *= z;
        te[3] *= x;
        te[7] *= y;
        te[11] *= z;
    }

    /// Gets the maximum scale value of the three axes.
    ///
    /// Three.js parity: `m.getMaxScaleOnAxis()`.
    pub fn get_max_scale_on_axis(&self) -> f32 {
        let te = &self.elements;

        let scale_x_sq = te[0] * te[0] + te[1] * te[1] + te[2] * te[2];
        let scale_y_sq = te[4] * te[4] + te[5] * te[5] + te[6] * te[6];
        let scale_z_sq = te[8] * te[8] + te[9] * te[9] + te[10] * te[10];

        scale_x_sq.max(scale_y_sq).max(scale_z_sq).sqrt()
    }

    /// Sets this matrix as a translation transform from the given scalars.
    ///
    /// Three.js parity: `m.makeTranslation(x, y, z)`.
    pub fn make_translation(x: f32, y: f32, z: f32) -> Self {
        let mut m = Self::IDENTITY;
        m.set(
            1.0, 0.0, 0.0, x, 0.0, 1.0, 0.0, y, 0.0, 0.0, 1.0, z, 0.0, 0.0, 0.0, 1.0,
        );
        m
    }

    /// Sets this matrix as a translation transform from the given vector.
    ///
    /// Convenience form of [`Matrix4::make_translation`] (Three.js also
    /// accepts a `Vector3` as the first argument).
    pub fn make_translation_vector(v: &Vector3) -> Self {
        Self::make_translation(v.x, v.y, v.z)
    }

    /// Sets this matrix as a rotational transformation around the X axis by
    /// the given angle.
    ///
    /// Three.js parity: `m.makeRotationX(theta)`.
    pub fn make_rotation_x(theta: f32) -> Self {
        let c = theta.cos();
        let s = theta.sin();
        let mut m = Self::IDENTITY;
        m.set(
            1.0, 0.0, 0.0, 0.0, 0.0, c, -s, 0.0, 0.0, s, c, 0.0, 0.0, 0.0, 0.0, 1.0,
        );
        m
    }

    /// Sets this matrix as a rotational transformation around the Y axis by
    /// the given angle.
    ///
    /// Three.js parity: `m.makeRotationY(theta)`.
    pub fn make_rotation_y(theta: f32) -> Self {
        let c = theta.cos();
        let s = theta.sin();
        let mut m = Self::IDENTITY;
        m.set(
            c, 0.0, s, 0.0, 0.0, 1.0, 0.0, 0.0, -s, 0.0, c, 0.0, 0.0, 0.0, 0.0, 1.0,
        );
        m
    }

    /// Sets this matrix as a rotational transformation around the Z axis by
    /// the given angle.
    ///
    /// Three.js parity: `m.makeRotationZ(theta)`.
    pub fn make_rotation_z(theta: f32) -> Self {
        let c = theta.cos();
        let s = theta.sin();
        let mut m = Self::IDENTITY;
        m.set(
            c, -s, 0.0, 0.0, s, c, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        );
        m
    }

    /// Sets this matrix as a rotational transformation around the given axis
    /// by the given angle.
    ///
    /// Three.js parity: `m.makeRotationAxis(axis, angle)`; `axis` is assumed
    /// to be normalized.
    pub fn make_rotation_axis(axis: &Vector3, angle: f32) -> Self {
        let c = angle.cos();
        let s = angle.sin();
        let t = 1.0 - c;
        let x = axis.x;
        let y = axis.y;
        let z = axis.z;
        let tx = t * x;
        let ty = t * y;

        let mut m = Self::IDENTITY;
        m.set(
            tx * x + c,
            tx * y - s * z,
            tx * z + s * y,
            0.0,
            tx * y + s * z,
            ty * y + c,
            ty * z - s * x,
            0.0,
            tx * z - s * y,
            ty * z + s * x,
            t * z * z + c,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
        );
        m
    }

    /// Sets this matrix as a scale transformation.
    ///
    /// Three.js parity: `m.makeScale(x, y, z)`.
    pub fn make_scale(x: f32, y: f32, z: f32) -> Self {
        let mut m = Self::IDENTITY;
        m.set(
            x, 0.0, 0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 0.0, z, 0.0, 0.0, 0.0, 0.0, 1.0,
        );
        m
    }

    /// Sets this matrix as a shear transformation.
    ///
    /// Three.js parity: `m.makeShear(xy, xz, yx, yz, zx, zy)`.
    pub fn make_shear(xy: f32, xz: f32, yx: f32, yz: f32, zx: f32, zy: f32) -> Self {
        let mut m = Self::IDENTITY;
        m.set(
            1.0, yx, zx, 0.0, xy, 1.0, zy, 0.0, xz, yz, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        );
        m
    }

    /// Sets this matrix to the transformation composed of the given position,
    /// rotation (quaternion) and scale.
    ///
    /// Three.js parity: `m.compose(position, quaternion, scale)`.
    pub fn compose(position: &Vector3, quaternion: &Quaternion, scale: &Vector3) -> Self {
        let mut m = Self::IDENTITY;
        m.compose_mut(position, quaternion, scale);
        m
    }

    /// Mutating core of [`Matrix4::compose`].
    pub fn compose_mut(&mut self, position: &Vector3, quaternion: &Quaternion, scale: &Vector3) {
        let te = &mut self.elements;

        let x = quaternion.x;
        let y = quaternion.y;
        let z = quaternion.z;
        let w = quaternion.w;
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

        let sx = scale.x;
        let sy = scale.y;
        let sz = scale.z;

        te[0] = (1.0 - (yy + zz)) * sx;
        te[1] = (xy + wz) * sx;
        te[2] = (xz - wy) * sx;
        te[3] = 0.0;

        te[4] = (xy - wz) * sy;
        te[5] = (1.0 - (xx + zz)) * sy;
        te[6] = (yz + wx) * sy;
        te[7] = 0.0;

        te[8] = (xz + wy) * sz;
        te[9] = (yz - wx) * sz;
        te[10] = (1.0 - (xx + yy)) * sz;
        te[11] = 0.0;

        te[12] = position.x;
        te[13] = position.y;
        te[14] = position.z;
        te[15] = 1.0;
    }

    /// Decomposes this matrix into its position, rotation and scale
    /// components and provides the result in the given objects.
    ///
    /// Note: not all matrices are decomposable in this way. Three.js parity:
    /// `m.decompose(position, quaternion, scale)` — scale is extracted from
    /// the column lengths (with the sign flip for negative determinants),
    /// then the rotation is extracted from the scale-normalized matrix.
    pub fn decompose(
        &self,
        position: &mut Vector3,
        quaternion: &mut Quaternion,
        scale: &mut Vector3,
    ) {
        let te = &self.elements;

        position.x = te[12];
        position.y = te[13];
        position.z = te[14];

        let det = self.determinant_affine();

        if det == 0.0 {
            *scale = scale.set(1.0, 1.0, 1.0);
            quaternion.set_identity();
            return;
        }

        let mut sx = (te[0] * te[0] + te[1] * te[1] + te[2] * te[2]).sqrt();
        let sy = (te[4] * te[4] + te[5] * te[5] + te[6] * te[6]).sqrt();
        let sz = (te[8] * te[8] + te[9] * te[9] + te[10] * te[10]).sqrt();

        // if determinant is negative, we need to invert one scale
        if det < 0.0 {
            sx = -sx;
        }

        // scale the rotation part
        let mut m1 = *self;

        let inv_sx = 1.0 / sx;
        let inv_sy = 1.0 / sy;
        let inv_sz = 1.0 / sz;

        m1.elements[0] *= inv_sx;
        m1.elements[1] *= inv_sx;
        m1.elements[2] *= inv_sx;

        m1.elements[4] *= inv_sy;
        m1.elements[5] *= inv_sy;
        m1.elements[6] *= inv_sy;

        m1.elements[8] *= inv_sz;
        m1.elements[9] *= inv_sz;
        m1.elements[10] *= inv_sz;

        quaternion.set_from_rotation_matrix(&m1);

        scale.x = sx;
        scale.y = sy;
        scale.z = sz;
    }

    /// Creates a perspective projection matrix (WebGL coordinate system,
    /// standard depth).
    ///
    /// Three.js parity: `m.makePerspective(left, right, top, bottom, near, far)`.
    /// Note that `far == near` yields infinities, exactly as in JS.
    pub fn make_perspective(
        left: f32,
        right: f32,
        top: f32,
        bottom: f32,
        near: f32,
        far: f32,
    ) -> Self {
        Self::make_perspective_with(
            left,
            right,
            top,
            bottom,
            near,
            far,
            CoordinateSystem::WebGl,
            false,
        )
    }

    /// Creates a perspective projection matrix with an explicit coordinate
    /// system and reversed-depth flag.
    ///
    /// Three.js parity:
    /// `m.makePerspective(left, right, top, bottom, near, far, coordinateSystem, reversedDepth)`.
    pub fn make_perspective_with(
        left: f32,
        right: f32,
        top: f32,
        bottom: f32,
        near: f32,
        far: f32,
        coordinate_system: CoordinateSystem,
        reversed_depth: bool,
    ) -> Self {
        let mut m = Self::IDENTITY;
        m.make_perspective_mut(
            left,
            right,
            top,
            bottom,
            near,
            far,
            coordinate_system,
            reversed_depth,
        );
        m
    }

    /// Mutating core of [`Matrix4::make_perspective_with`].
    pub fn make_perspective_mut(
        &mut self,
        left: f32,
        right: f32,
        top: f32,
        bottom: f32,
        near: f32,
        far: f32,
        coordinate_system: CoordinateSystem,
        reversed_depth: bool,
    ) {
        let te = &mut self.elements;

        let x = 2.0 * near / (right - left);
        let y = 2.0 * near / (top - bottom);

        let a = (right + left) / (right - left);
        let b = (top + bottom) / (top - bottom);

        let c;
        let d;

        if reversed_depth {
            c = near / (far - near);
            d = (far * near) / (far - near);
        } else {
            match coordinate_system {
                CoordinateSystem::WebGl => {
                    c = -(far + near) / (far - near);
                    d = (-2.0 * far * near) / (far - near);
                }
                CoordinateSystem::WebGpu => {
                    c = -far / (far - near);
                    d = (-far * near) / (far - near);
                }
            }
        }

        te[0] = x;
        te[4] = 0.0;
        te[8] = a;
        te[12] = 0.0;
        te[1] = 0.0;
        te[5] = y;
        te[9] = b;
        te[13] = 0.0;
        te[2] = 0.0;
        te[6] = 0.0;
        te[10] = c;
        te[14] = d;
        te[3] = 0.0;
        te[7] = 0.0;
        te[11] = -1.0;
        te[15] = 0.0;
    }

    /// Creates an orthographic projection matrix (WebGL coordinate system,
    /// standard depth).
    ///
    /// Three.js parity: `m.makeOrthographic(left, right, top, bottom, near, far)`.
    pub fn make_orthographic(
        left: f32,
        right: f32,
        top: f32,
        bottom: f32,
        near: f32,
        far: f32,
    ) -> Self {
        Self::make_orthographic_with(
            left,
            right,
            top,
            bottom,
            near,
            far,
            CoordinateSystem::WebGl,
            false,
        )
    }

    /// Creates an orthographic projection matrix with an explicit coordinate
    /// system and reversed-depth flag.
    ///
    /// Three.js parity:
    /// `m.makeOrthographic(left, right, top, bottom, near, far, coordinateSystem, reversedDepth)`.
    pub fn make_orthographic_with(
        left: f32,
        right: f32,
        top: f32,
        bottom: f32,
        near: f32,
        far: f32,
        coordinate_system: CoordinateSystem,
        reversed_depth: bool,
    ) -> Self {
        let mut m = Self::IDENTITY;
        m.make_orthographic_mut(
            left,
            right,
            top,
            bottom,
            near,
            far,
            coordinate_system,
            reversed_depth,
        );
        m
    }

    /// Mutating core of [`Matrix4::make_orthographic_with`].
    pub fn make_orthographic_mut(
        &mut self,
        left: f32,
        right: f32,
        top: f32,
        bottom: f32,
        near: f32,
        far: f32,
        coordinate_system: CoordinateSystem,
        reversed_depth: bool,
    ) {
        let te = &mut self.elements;

        let x = 2.0 / (right - left);
        let y = 2.0 / (top - bottom);

        let a = -(right + left) / (right - left);
        let b = -(top + bottom) / (top - bottom);

        let c;
        let d;

        if reversed_depth {
            c = 1.0 / (far - near);
            d = far / (far - near);
        } else {
            match coordinate_system {
                CoordinateSystem::WebGl => {
                    c = -2.0 / (far - near);
                    d = -(far + near) / (far - near);
                }
                CoordinateSystem::WebGpu => {
                    c = -1.0 / (far - near);
                    d = -near / (far - near);
                }
            }
        }

        te[0] = x;
        te[4] = 0.0;
        te[8] = 0.0;
        te[12] = a;
        te[1] = 0.0;
        te[5] = y;
        te[9] = 0.0;
        te[13] = b;
        te[2] = 0.0;
        te[6] = 0.0;
        te[10] = c;
        te[14] = d;
        te[3] = 0.0;
        te[7] = 0.0;
        te[11] = 0.0;
        te[15] = 1.0;
    }

    /// Returns `true` if this matrix is equal to the given one.
    ///
    /// Three.js parity: `m.equals(matrix)` — exact component-wise comparison.
    #[allow(clippy::float_cmp)]
    pub fn equals(&self, matrix: &Matrix4) -> bool {
        self.elements == matrix.elements
    }

    /// Sets the elements of the matrix from the given array (column-major).
    ///
    /// Three.js parity: `m.fromArray(array, offset = 0)`. Panics if the slice
    /// is shorter than 16 elements.
    pub fn from_array(array: &[f32]) -> Self {
        Self::from_array_with_offset(array, 0)
    }

    /// Alias of [`Matrix4::from_array`].
    pub fn from_slice(array: &[f32]) -> Self {
        Self::from_array(array)
    }

    /// Sets the elements of the matrix from the given array starting at
    /// `offset` (Three.js `fromArray(array, offset)`).
    ///
    /// Panics if the slice is shorter than `offset + 16`.
    pub fn from_array_with_offset(array: &[f32], offset: usize) -> Self {
        assert!(
            array.len() >= offset + 16,
            "Matrix4::from_array_with_offset: slice too short (need {0}, got {1})",
            offset + 16,
            array.len()
        );
        let mut m = Self::IDENTITY;
        m.elements.copy_from_slice(&array[offset..offset + 16]);
        m
    }

    /// Creates a matrix from its four columns (column-major).
    ///
    /// Columns 0..3 get `w = 0`; the fourth column (`w_axis`) gets
    /// `w = 1`, so passing the translation as `w_axis` builds a transform.
    pub fn from_cols(
        x_axis: &Vector3,
        y_axis: &Vector3,
        z_axis: &Vector3,
        w_axis: &Vector3,
    ) -> Self {
        let mut m = Self::IDENTITY;
        m.set_column(0, &[x_axis.x, x_axis.y, x_axis.z, 0.0]);
        m.set_column(1, &[y_axis.x, y_axis.y, y_axis.z, 0.0]);
        m.set_column(2, &[z_axis.x, z_axis.y, z_axis.z, 0.0]);
        m.set_column(3, &[w_axis.x, w_axis.y, w_axis.z, 1.0]);
        m
    }

    /// Writes the elements of this matrix in column-major order.
    pub fn to_array(&self) -> [f32; 16] {
        self.elements
    }

    /// Copies the elements of this matrix into `out` starting at `offset`
    /// (Three.js `toArray(array, offset)`).
    ///
    /// Panics if `out` is shorter than `offset + 16`.
    pub fn copy_into(&self, out: &mut [f32], offset: usize) {
        assert!(
            out.len() >= offset + 16,
            "Matrix4::copy_into: slice too short (need {0}, got {1})",
            offset + 16,
            out.len()
        );
        out[offset..offset + 16].copy_from_slice(&self.elements);
    }

    /// Extracts the translation component of this matrix.
    pub fn extract_position(&self) -> Vector3 {
        let te = &self.elements;
        Vector3::new(te[12], te[13], te[14])
    }

    /// Extracts the scale component of this matrix from the column lengths.
    ///
    /// If the affine determinant is negative, the x scale is negated (the same
    /// sign convention as [`Matrix4::decompose`]).
    pub fn extract_scale(&self) -> Vector3 {
        let te = &self.elements;
        let mut sx = (te[0] * te[0] + te[1] * te[1] + te[2] * te[2]).sqrt();
        let sy = (te[4] * te[4] + te[5] * te[5] + te[6] * te[6]).sqrt();
        let sz = (te[8] * te[8] + te[9] * te[9] + te[10] * te[10]).sqrt();
        if self.determinant_affine() < 0.0 {
            sx = -sx;
        }
        Vector3::new(sx, sy, sz)
    }

    /// Computes the adjugate (classical adjoint) of this matrix: the
    /// transpose of the cofactor matrix.
    ///
    /// `self * self.adjoint() == determinant * identity` holds for every
    /// matrix, including singular ones.
    pub fn adjoint(&self) -> Matrix4 {
        let mut out = Self::zeroed();
        for row in 0..4 {
            for col in 0..4 {
                // out[col][row] = cofactor(col, row) = (-1)^(col+row) * minor(col, row)
                let sign = if (row + col) % 2 == 0 { 1.0 } else { -1.0 };
                out.elements[col * 4 + row] = sign * minor3(&self.elements, col, row);
            }
        }
        out
    }

    /// Applies this matrix to the given point (with perspective divide),
    /// returning a new vector.
    ///
    /// This is the functional counterpart of `Vector3::apply_matrix4`.
    pub fn apply_to_vector3(&self, v: &Vector3) -> Vector3 {
        let e = &self.elements;
        let w = 1.0 / (e[3] * v.x + e[7] * v.y + e[11] * v.z + e[15]);
        Vector3::new(
            (e[0] * v.x + e[4] * v.y + e[8] * v.z + e[12]) * w,
            (e[1] * v.x + e[5] * v.y + e[9] * v.z + e[13]) * w,
            (e[2] * v.x + e[6] * v.y + e[10] * v.z + e[14]) * w,
        )
    }

    /// Transforms the given direction vector by the upper 3x3 of this matrix
    /// and normalizes the result (no translation, no perspective divide).
    ///
    /// This is the functional counterpart of `Vector3::transform_direction`.
    pub fn transform_direction(&self, v: &Vector3) -> Vector3 {
        let e = &self.elements;
        let x = e[0] * v.x + e[4] * v.y + e[8] * v.z;
        let y = e[1] * v.x + e[5] * v.y + e[9] * v.z;
        let z = e[2] * v.x + e[6] * v.y + e[10] * v.z;
        let len = (x * x + y * y + z * z).sqrt();
        if len == 0.0 {
            return Vector3::new(0.0, 0.0, 0.0);
        }
        let inv = 1.0 / len;
        Vector3::new(x * inv, y * inv, z * inv)
    }

    /// Transforms `length` floats (a run of 3-component points) starting at
    /// `offset`, in place, with perspective divide.
    ///
    /// `length == 0` processes the rest of the array (Three.js parity:
    /// `applyToVector3Array(array, offset, length)`). Panics if the array is
    /// too short.
    pub fn transform_vector3_array(&self, array: &mut [f32], offset: usize, length: usize) {
        let e = &self.elements;
        let len = if length == 0 {
            array.len() - offset
        } else {
            length
        };
        assert!(
            offset + len <= array.len(),
            "Matrix4::transform_vector3_array: range out of bounds"
        );
        let mut i = 0;
        while i < len {
            let x = array[offset + i];
            let y = array[offset + i + 1];
            let z = array[offset + i + 2];
            let w = 1.0 / (e[3] * x + e[7] * y + e[11] * z + e[15]);
            array[offset + i] = (e[0] * x + e[4] * y + e[8] * z + e[12]) * w;
            array[offset + i + 1] = (e[1] * x + e[5] * y + e[9] * z + e[13]) * w;
            array[offset + i + 2] = (e[2] * x + e[6] * y + e[10] * z + e[14]) * w;
            i += 3;
        }
    }

    /// Transforms `length` floats (a run of 4-component vectors) starting at
    /// `offset`, in place, with perspective divide.
    ///
    /// `length == 0` processes the rest of the array. Panics if the array is
    /// too short. Note: the perspective divide is performed unconditionally
    /// (task-specified; compare `Vector4::apply_matrix4`, which is a plain
    /// linear map in Three.js).
    pub fn transform_vector4_array(&self, array: &mut [f32], offset: usize, length: usize) {
        let e = &self.elements;
        let len = if length == 0 {
            array.len() - offset
        } else {
            length
        };
        assert!(
            offset + len <= array.len(),
            "Matrix4::transform_vector4_array: range out of bounds"
        );
        let mut i = 0;
        while i < len {
            let x = array[offset + i];
            let y = array[offset + i + 1];
            let z = array[offset + i + 2];
            let w = array[offset + i + 3];
            let nx = e[0] * x + e[4] * y + e[8] * z + e[12] * w;
            let ny = e[1] * x + e[5] * y + e[9] * z + e[13] * w;
            let nz = e[2] * x + e[6] * y + e[10] * z + e[14] * w;
            let nw = e[3] * x + e[7] * y + e[11] * z + e[15] * w;
            let inv = 1.0 / nw;
            array[offset + i] = nx * inv;
            array[offset + i + 1] = ny * inv;
            array[offset + i + 2] = nz * inv;
            array[offset + i + 3] = nw * inv;
            i += 4;
        }
    }

    /// Returns `true` if the given point lies within the frustum defined by
    /// this matrix, interpreted as a combined projection x view matrix
    /// (WebGL coordinate system, standard depth).
    ///
    /// This is a convenience wrapper around the plane extraction of
    /// `Frustum::set_from_projection_matrix`.
    pub fn contains_point(&self, point: &Vector3) -> bool {
        let planes = self.frustum_planes();
        for p in &planes {
            if plane_distance(p, point) < 0.0 {
                return false;
            }
        }
        true
    }

    /// Returns `true` if the given bounding box intersects the frustum defined
    /// by this matrix (conservative test, safe for culling).
    pub fn intersects_box(&self, box_: &Box3) -> bool {
        let planes = self.frustum_planes();
        for p in &planes {
            // corner at max distance
            let vx = if p[0] > 0.0 { box_.max.x } else { box_.min.x };
            let vy = if p[1] > 0.0 { box_.max.y } else { box_.min.y };
            let vz = if p[2] > 0.0 { box_.max.z } else { box_.min.z };
            let d = p[0] * vx + p[1] * vy + p[2] * vz + p[3];
            if d < 0.0 {
                return false;
            }
        }
        true
    }

    /// Returns `true` if the given bounding sphere intersects the frustum
    /// defined by this matrix (conservative test, safe for culling).
    pub fn intersects_sphere(&self, sphere: &Sphere) -> bool {
        let planes = self.frustum_planes();
        let neg_radius = -sphere.radius;
        for p in &planes {
            let d = plane_distance(p, &sphere.center);
            if d < neg_radius {
                return false;
            }
        }
        true
    }

    /// Returns `true` if the given ray intersects the frustum defined by this
    /// matrix (slab test against the six frustum half-spaces).
    pub fn intersects_ray(&self, ray: &Ray) -> bool {
        let planes = self.frustum_planes();
        let d = [ray.direction.x, ray.direction.y, ray.direction.z];
        let o = [ray.origin.x, ray.origin.y, ray.origin.z];

        let mut t_min = 0.0f32;
        let mut t_max = f32::INFINITY;

        for p in &planes {
            let n = [p[0], p[1], p[2]];
            let c = p[3];
            let denom = n[0] * d[0] + n[1] * d[1] + n[2] * d[2];
            let numer = -(n[0] * o[0] + n[1] * o[1] + n[2] * o[2] + c);
            if denom == 0.0 {
                // ray is parallel to this plane; outside if the origin is
                if numer > 0.0 {
                    return false;
                }
            } else {
                let t = numer / denom;
                if denom > 0.0 {
                    t_min = t_min.max(t);
                } else {
                    t_max = t_max.min(t);
                }
                if t_min > t_max {
                    return false;
                }
            }
        }

        true
    }

    /// Extracts the six normalized frustum planes (WebGL, standard depth)
    /// from this matrix interpreted as projection x view.
    ///
    /// Each plane is `[normal_x, normal_y, normal_z, constant]`, matching the
    /// layout of `Frustum::set_from_projection_matrix`.
    fn frustum_planes(&self) -> [[f32; 4]; 6] {
        let me = &self.elements;
        let mut planes = [[0.0f32; 4]; 6];

        planes[0] = normalize_plane([
            me[3] - me[0],
            me[7] - me[4],
            me[11] - me[8],
            me[15] - me[12],
        ]);
        planes[1] = normalize_plane([
            me[3] + me[0],
            me[7] + me[4],
            me[11] + me[8],
            me[15] + me[12],
        ]);
        planes[2] = normalize_plane([
            me[3] + me[1],
            me[7] + me[5],
            me[11] + me[9],
            me[15] + me[13],
        ]);
        planes[3] = normalize_plane([
            me[3] - me[1],
            me[7] - me[5],
            me[11] - me[9],
            me[15] - me[13],
        ]);
        planes[4] = normalize_plane([
            me[3] - me[2],
            me[7] - me[6],
            me[11] - me[10],
            me[15] - me[14],
        ]);
        planes[5] = normalize_plane([
            me[3] + me[2],
            me[7] + me[6],
            me[11] + me[10],
            me[15] + me[14],
        ]);

        planes
    }
}

impl Default for Matrix4 {
    /// The identity matrix, matching `new Matrix4()`.
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl From<Matrix4> for glam::Mat4 {
    /// Converts a `Matrix4` into a `glam::Mat4` (both are column-major).
    fn from(m: Matrix4) -> Self {
        glam::Mat4::from_cols_array(&m.elements)
    }
}

impl From<glam::Mat4> for Matrix4 {
    /// Converts a `glam::Mat4` into a `Matrix4` (both are column-major).
    fn from(m: glam::Mat4) -> Self {
        Self {
            elements: m.to_cols_array(),
        }
    }
}

// ---------------------------------------------------------------------------
// Private helpers.
// ---------------------------------------------------------------------------

/// Euclidean length of column `col` (0..3) of a column-major 4x4 matrix.
#[inline]
fn column_length(elements: &[f32; 16], col: usize) -> f32 {
    let i = col * 4;
    (elements[i] * elements[i]
        + elements[i + 1] * elements[i + 1]
        + elements[i + 2] * elements[i + 2])
        .sqrt()
}

/// Determinant of the 3x3 minor obtained by removing `row` and `col`.
fn minor3(te: &[f32; 16], row: usize, col: usize) -> f32 {
    let mut m = [0.0f32; 9];
    let mut i = 0;
    for r in 0..4 {
        if r == row {
            continue;
        }
        for c in 0..4 {
            if c == col {
                continue;
            }
            m[i] = te[c * 4 + r];
            i += 1;
        }
    }
    // m is row-major 3x3
    m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
        + m[2] * (m[3] * m[7] - m[4] * m[6])
}

/// Normalizes a plane `[nx, ny, nz, c]` to unit length (JS `Plane.normalize`).
#[inline]
fn normalize_plane(mut p: [f32; 4]) -> [f32; 4] {
    let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
    if len == 0.0 {
        return p;
    }
    let inv = 1.0 / len;
    p[0] *= inv;
    p[1] *= inv;
    p[2] *= inv;
    p[3] *= inv;
    p
}

/// Signed distance from a point to a normalized plane `[nx, ny, nz, c]`.
#[inline]
fn plane_distance(p: &[f32; 4], point: &Vector3) -> f32 {
    p[0] * point.x + p[1] * point.y + p[2] * point.z + p[3]
}

#[cfg(test)]
mod tests {
    // Exact comparisons of known-exact values are intentional; approximate
    // checks go through `close` / `assert_close` with a 1e-6 tolerance.
    #![allow(clippy::float_cmp)]

    use super::*;
    use crate::vector2::Vector2;

    /// Float comparison with a 1e-6 tolerance.
    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() <= 1e-6
    }

    /// Normalizes a 3-vector (test helper; avoids depending on Vector3 methods).
    fn normalize_v3(v: Vector3) -> Vector3 {
        let l = (v.x * v.x + v.y * v.y + v.z * v.z).sqrt();
        Vector3::new(v.x / l, v.y / l, v.z / l)
    }

    /// All-zero matrix (test helper).
    fn zeroed() -> Matrix4 {
        Matrix4 {
            elements: [0.0; 16],
        }
    }

    /// Asserts every element of two matrices is within 1e-6.
    fn assert_close(a: &Matrix4, b: &Matrix4) {
        for i in 0..16 {
            assert!(
                close(a.elements[i], b.elements[i]),
                "element {i} differs: {a:?} vs {b:?}"
            );
        }
    }

    /// Asserts every element of two matrices is within a relative tolerance
    /// (used for cross-checks against glam, which may differ by a few ulp).
    fn assert_close_rel(a: &Matrix4, b: &Matrix4, rel: f32) {
        for i in 0..16 {
            let scale = a.elements[i].abs().max(b.elements[i].abs()).max(1.0);
            assert!(
                (a.elements[i] - b.elements[i]).abs() <= rel * scale,
                "element {i} differs: {a:?} vs {b:?}"
            );
        }
    }

    #[test]
    fn matrix4_identity_elements() {
        let m = Matrix4::new();
        assert_eq!(m.elements, Matrix4::IDENTITY.elements);
        assert_eq!(m, Matrix4::default());
        assert_eq!(Matrix4::identity(), Matrix4::IDENTITY);
        // column-major identity
        assert_eq!(
            m.elements,
            [
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0
            ]
        );
    }

    #[test]
    fn matrix4_set_row_major_storage() {
        let mut m = Matrix4::new();
        m.set(
            11.0, 12.0, 13.0, 14.0, 21.0, 22.0, 23.0, 24.0, 31.0, 32.0, 33.0, 34.0, 41.0, 42.0,
            43.0, 44.0,
        );
        assert_eq!(
            m.elements,
            [
                11.0, 21.0, 31.0, 41.0, 12.0, 22.0, 32.0, 42.0, 13.0, 23.0, 33.0, 43.0, 14.0, 24.0,
                34.0, 44.0
            ]
        );
    }

    #[test]
    fn matrix4_zero_copy_set_identity() {
        let mut m = Matrix4::make_translation(1.0, 2.0, 3.0);
        m.zero();
        assert_eq!(m.elements, [0.0; 16]);

        let mut c = Matrix4::new();
        c.copy(&m);
        assert_eq!(c.elements, [0.0; 16]);

        c.set_identity();
        assert_eq!(c, Matrix4::IDENTITY);
    }

    #[test]
    fn matrix4_copy_position() {
        let src = Matrix4::make_translation(1.0, 2.0, 3.0);
        let mut dst = Matrix4::make_scale(2.0, 2.0, 2.0);
        dst.copy_position(&src);
        assert_eq!(dst.extract_position(), Vector3::new(1.0, 2.0, 3.0));
        // scale part untouched
        assert_eq!(dst.elements[0], 2.0);
    }

    #[test]
    fn matrix4_set_from_matrix3() {
        let m3 = Matrix3::from_array(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        let mut m4 = Matrix4::new();
        m4.set_from_matrix3(&m3);
        assert_eq!(
            m4.elements,
            [
                1.0, 2.0, 3.0, 0.0, 4.0, 5.0, 6.0, 0.0, 7.0, 8.0, 9.0, 0.0, 0.0, 0.0, 0.0, 1.0
            ]
        );
    }

    #[test]
    fn matrix4_set_position_and_columns() {
        let mut m = Matrix4::new();
        m.set_position(1.0, 2.0, 3.0);
        assert_eq!(m.extract_position(), Vector3::new(1.0, 2.0, 3.0));

        let mut m = Matrix4::new();
        m.set_position_vector(&Vector3::new(4.0, 5.0, 6.0));
        assert_eq!(m.extract_position(), Vector3::new(4.0, 5.0, 6.0));

        let mut m = Matrix4::new();
        m.set_column(0, &[1.0, 2.0, 3.0, 4.0]);
        // column 0 = (1,2,3,4)
        assert_eq!(&m.elements[0..4], &[1.0, 2.0, 3.0, 4.0]);

        m.set_row(1, &[5.0, 6.0, 7.0, 8.0]);
        // row 1 = elements[1], [5], [9], [13]
        assert_eq!(m.elements[1], 5.0);
        assert_eq!(m.elements[5], 6.0);
        assert_eq!(m.elements[9], 7.0);
        assert_eq!(m.elements[13], 8.0);
    }

    #[test]
    fn matrix4_make_translation() {
        let m = Matrix4::make_translation(1.0, 2.0, 3.0);
        assert_eq!(
            m.elements,
            [
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 2.0, 3.0, 1.0
            ]
        );
        let v = Matrix4::make_translation_vector(&Vector3::new(4.0, 5.0, 6.0));
        assert_eq!(v, Matrix4::make_translation(4.0, 5.0, 6.0));

        // translation applied to a point
        let p = m.apply_to_vector3(&Vector3::new(1.0, 1.0, 1.0));
        assert_eq!(p, Vector3::new(2.0, 3.0, 4.0));
    }

    #[test]
    fn matrix4_make_rotation_x_y_z() {
        let c = std::f32::consts::FRAC_PI_2.cos();
        let s = std::f32::consts::FRAC_PI_2.sin();

        // X: [1,0,0; 0,c,-s; 0,s,c]
        let mx = Matrix4::make_rotation_x(std::f32::consts::FRAC_PI_2);
        assert_close(
            &mx,
            &Matrix4::from_array(&[
                1.0, 0.0, 0.0, 0.0, 0.0, c, s, 0.0, 0.0, -s, c, 0.0, 0.0, 0.0, 0.0, 1.0,
            ]),
        );

        // Y: [c,0,s; 0,1,0; -s,0,c]
        let my = Matrix4::make_rotation_y(std::f32::consts::FRAC_PI_2);
        assert_close(
            &my,
            &Matrix4::from_array(&[
                c, 0.0, -s, 0.0, 0.0, 1.0, 0.0, 0.0, s, 0.0, c, 0.0, 0.0, 0.0, 0.0, 1.0,
            ]),
        );

        // Z: [c,-s,0; s,c,0; 0,0,1]
        let mz = Matrix4::make_rotation_z(std::f32::consts::FRAC_PI_2);
        assert_close(
            &mz,
            &Matrix4::from_array(&[
                c, s, 0.0, 0.0, -s, c, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ]),
        );

        // rotation of 0 is identity
        assert_eq!(Matrix4::make_rotation_x(0.0), Matrix4::IDENTITY);
        assert_eq!(Matrix4::make_rotation_y(0.0), Matrix4::IDENTITY);
        assert_eq!(Matrix4::make_rotation_z(0.0), Matrix4::IDENTITY);

        // X rotation maps Y -> Z
        let v = mx.apply_to_vector3(&Vector3::new(0.0, 1.0, 0.0));
        assert!(close(v.x, 0.0) && close(v.y, 0.0) && close(v.z, 1.0));
        // Y rotation maps Z -> X
        let v = my.apply_to_vector3(&Vector3::new(0.0, 0.0, 1.0));
        assert!(close(v.x, 1.0) && close(v.y, 0.0) && close(v.z, 0.0));
        // Z rotation maps X -> Y
        let v = mz.apply_to_vector3(&Vector3::new(1.0, 0.0, 0.0));
        assert!(close(v.x, 0.0) && close(v.y, 1.0) && close(v.z, 0.0));
    }

    #[test]
    fn matrix4_make_rotation_axis() {
        // 90deg about Y via makeRotationAxis equals makeRotationY
        let axis = Vector3::new(0.0, 1.0, 0.0);
        let a = Matrix4::make_rotation_axis(&axis, std::f32::consts::FRAC_PI_2);
        let b = Matrix4::make_rotation_y(std::f32::consts::FRAC_PI_2);
        assert_close(&a, &b);

        // 180deg about X
        let a = Matrix4::make_rotation_axis(&Vector3::new(1.0, 0.0, 0.0), std::f32::consts::PI);
        let v = a.apply_to_vector3(&Vector3::new(0.0, 1.0, 0.0));
        assert!(close(v.x, 0.0) && close(v.y, -1.0) && close(v.z, 0.0));
    }

    #[test]
    fn matrix4_make_rotation_from_euler() {
        // XYZ with only x set equals makeRotationX
        let euler = Euler::new(std::f32::consts::FRAC_PI_2, 0.0, 0.0, EulerOrder::XYZ);
        assert_close(
            &Matrix4::make_rotation_from_euler(&euler),
            &Matrix4::make_rotation_x(std::f32::consts::FRAC_PI_2),
        );

        // YXZ with only y set equals makeRotationY
        let euler = Euler::new(0.0, std::f32::consts::FRAC_PI_2, 0.0, EulerOrder::YXZ);
        assert_close(
            &Matrix4::make_rotation_from_euler(&euler),
            &Matrix4::make_rotation_y(std::f32::consts::FRAC_PI_2),
        );

        // ZXY with only z set equals makeRotationZ
        let euler = Euler::new(0.0, 0.0, std::f32::consts::FRAC_PI_2, EulerOrder::ZXY);
        assert_close(
            &Matrix4::make_rotation_from_euler(&euler),
            &Matrix4::make_rotation_z(std::f32::consts::FRAC_PI_2),
        );

        // bottom row / last column are identity for all orders
        for order in [
            EulerOrder::XYZ,
            EulerOrder::YXZ,
            EulerOrder::ZXY,
            EulerOrder::ZYX,
            EulerOrder::YZX,
            EulerOrder::XZY,
        ] {
            let euler = Euler::new(0.3, -0.7, 1.1, order);
            let m = Matrix4::make_rotation_from_euler(&euler);
            assert_eq!(m.elements[3], 0.0);
            assert_eq!(m.elements[7], 0.0);
            assert_eq!(m.elements[11], 0.0);
            assert_eq!(m.elements[12], 0.0);
            assert_eq!(m.elements[13], 0.0);
            assert_eq!(m.elements[14], 0.0);
            assert_eq!(m.elements[15], 1.0);
        }
    }

    #[test]
    fn matrix4_make_rotation_from_quaternion() {
        let q =
            Quaternion::from_axis_angle(&Vector3::new(0.0, 1.0, 0.0), std::f32::consts::FRAC_PI_2);
        let m = Matrix4::make_rotation_from_quaternion(&q);
        assert_close(&m, &Matrix4::make_rotation_y(std::f32::consts::FRAC_PI_2));

        let q = Quaternion::IDENTITY;
        assert_eq!(
            Matrix4::make_rotation_from_quaternion(&q),
            Matrix4::IDENTITY
        );
    }

    #[test]
    fn matrix4_make_scale_shear() {
        let m = Matrix4::make_scale(2.0, 3.0, 4.0);
        assert_eq!(
            m.elements,
            [
                2.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 1.0
            ]
        );

        // shear: the matrix is [1,yx,zx; xy,1,zy; xz,yz,1], so with xy=2, xz=3:
        // y' = y + 2x and z' = z + 3x
        let m = Matrix4::make_shear(2.0, 3.0, 0.0, 0.0, 0.0, 0.0);
        let v = m.apply_to_vector3(&Vector3::new(1.0, 1.0, 1.0));
        assert!(close(v.x, 1.0) && close(v.y, 3.0) && close(v.z, 4.0));
    }

    #[test]
    fn matrix4_make_perspective() {
        let m = Matrix4::make_perspective(-1.0, 1.0, 1.0, -1.0, 0.1, 100.0);
        let x = 2.0 * 0.1 / (1.0 - (-1.0));
        let y = 2.0 * 0.1 / (1.0 - (-1.0));
        let a = (1.0 + (-1.0)) / (1.0 - (-1.0));
        let b = (1.0 + (-1.0)) / (1.0 - (-1.0));
        let c = -(100.0 + 0.1) / (100.0 - 0.1);
        let d = (-2.0 * 100.0 * 0.1) / (100.0 - 0.1);
        assert_close(
            &m,
            &Matrix4::from_array(&[
                x, 0.0, 0.0, 0.0, 0.0, y, 0.0, 0.0, a, b, c, -1.0, 0.0, 0.0, d, 0.0,
            ]),
        );
        assert_eq!(m.elements[11], -1.0);
        assert_eq!(m.elements[15], 0.0);

        // far == near yields infinities (JS behaviour)
        let m = Matrix4::make_perspective(-1.0, 1.0, 1.0, -1.0, 1.0, 1.0);
        assert!(m.elements[10].is_infinite());
        assert!(m.elements[14].is_infinite());

        // off-axis skew terms: a = (right+left)/(right-left) = 1, b = 1,
        // x = 2*near/(right-left) = 1, y = 2*near/(top-bottom) = 1
        let m = Matrix4::make_perspective(0.0, 2.0, 2.0, 0.0, 1.0, 10.0);
        assert!(close(m.elements[8], 1.0)); // a
        assert!(close(m.elements[9], 1.0)); // b
        assert!(close(m.elements[0], 1.0)); // x
        assert!(close(m.elements[5], 1.0)); // y
    }

    #[test]
    fn matrix4_make_perspective_webgpu_and_reversed() {
        let webgl = Matrix4::make_perspective(-1.0, 1.0, 1.0, -1.0, 0.1, 100.0);
        let webgpu = Matrix4::make_perspective_with(
            -1.0,
            1.0,
            1.0,
            -1.0,
            0.1,
            100.0,
            CoordinateSystem::WebGpu,
            false,
        );
        // WebGPU: c = -far/(far-near), d = -far*near/(far-near)
        assert!(close(webgpu.elements[10], -100.0 / 99.9));
        assert!(close(webgpu.elements[14], -100.0 * 0.1 / 99.9));
        assert!(close(webgl.elements[10], -(100.0 + 0.1) / 99.9));

        let rev = Matrix4::make_perspective_with(
            -1.0,
            1.0,
            1.0,
            -1.0,
            0.1,
            100.0,
            CoordinateSystem::WebGl,
            true,
        );
        // reversed depth: c = near/(far-near), d = far*near/(far-near)
        assert!(close(rev.elements[10], 0.1 / 99.9));
        assert!(close(rev.elements[14], 100.0 * 0.1 / 99.9));
    }

    #[test]
    fn matrix4_make_orthographic() {
        let m = Matrix4::make_orthographic(-1.0, 1.0, 1.0, -1.0, 0.1, 100.0);
        let x = 2.0 / (1.0 - (-1.0));
        let y = 2.0 / (1.0 - (-1.0));
        let a = -(1.0 + (-1.0)) / (1.0 - (-1.0));
        let b = -(1.0 + (-1.0)) / (1.0 - (-1.0));
        let c = -2.0 / (100.0 - 0.1);
        let d = -(100.0 + 0.1) / (100.0 - 0.1);
        assert_close(
            &m,
            &Matrix4::from_array(&[
                x, 0.0, 0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 0.0, c, 0.0, a, b, d, 1.0,
            ]),
        );
        assert_eq!(m.elements[15], 1.0);
        assert_eq!(m.elements[11], 0.0);

        // off-axis: a = -(right+left)/(right-left) = -1, b = -1,
        // x = 2/(right-left) = 1, y = 2/(top-bottom) = 0.5
        let m = Matrix4::make_orthographic(0.0, 2.0, 4.0, 0.0, 1.0, 10.0);
        assert!(close(m.elements[12], -1.0)); // a
        assert!(close(m.elements[13], -1.0)); // b
        assert!(close(m.elements[0], 1.0));
        assert!(close(m.elements[5], 0.5));

        // WebGPU + reversed variants
        let webgpu = Matrix4::make_orthographic_with(
            -1.0,
            1.0,
            1.0,
            -1.0,
            0.1,
            100.0,
            CoordinateSystem::WebGpu,
            false,
        );
        assert!(close(webgpu.elements[10], -1.0 / 99.9));
        assert!(close(webgpu.elements[14], -0.1 / 99.9));
        let rev = Matrix4::make_orthographic_with(
            -1.0,
            1.0,
            1.0,
            -1.0,
            0.1,
            100.0,
            CoordinateSystem::WebGl,
            true,
        );
        assert!(close(rev.elements[10], 1.0 / 99.9));
        assert!(close(rev.elements[14], 100.0 / 99.9));
    }

    #[test]
    fn matrix4_make_look_at() {
        // eye on +Z looking at origin: identity rotation
        let m = Matrix4::make_look_at(
            &Vector3::new(0.0, 0.0, 5.0),
            &Vector3::new(0.0, 0.0, 0.0),
            &Vector3::new(0.0, 1.0, 0.0),
        );
        assert_eq!(m, Matrix4::IDENTITY);

        // eye on +X looking at origin
        let m = Matrix4::make_look_at(
            &Vector3::new(5.0, 0.0, 0.0),
            &Vector3::new(0.0, 0.0, 0.0),
            &Vector3::new(0.0, 1.0, 0.0),
        );
        assert_close(
            &m,
            &Matrix4::from_array(&[
                0.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ]),
        );

        // eye == target: falls back to +Z, no NaN
        let m = Matrix4::make_look_at(
            &Vector3::new(1.0, 2.0, 3.0),
            &Vector3::new(1.0, 2.0, 3.0),
            &Vector3::new(0.0, 1.0, 0.0),
        );
        assert_eq!(m, Matrix4::IDENTITY);

        // up parallel to view direction: nudge, no NaN
        let m = Matrix4::make_look_at(
            &Vector3::new(0.0, 0.0, 5.0),
            &Vector3::new(0.0, 0.0, 0.0),
            &Vector3::new(0.0, 0.0, 1.0),
        );
        for e in m.elements {
            assert!(e.is_finite());
        }
        // x axis should be ~ (0, 1, 0)
        assert!(
            close(m.elements[0], 0.0) && close(m.elements[1], 1.0) && close(m.elements[2], 0.0)
        );

        // look_at (mutating) preserves the translation
        let mut m = Matrix4::make_translation(9.0, 9.0, 9.0);
        m.look_at(
            &Vector3::new(0.0, 0.0, 5.0),
            &Vector3::new(0.0, 0.0, 0.0),
            &Vector3::new(0.0, 1.0, 0.0),
        );
        assert_eq!(m.extract_position(), Vector3::new(9.0, 9.0, 9.0));
        assert_eq!(&m.elements[0..3], &[1.0, 0.0, 0.0]);
    }

    #[test]
    fn matrix4_make_look_at_degenerate_up() {
        // Non-unit parallel up behaves like its normalized direction.
        let unit = Matrix4::make_look_at(
            &Vector3::new(0.0, 0.0, 5.0),
            &Vector3::ZERO,
            &Vector3::new(0.0, 0.0, 1.0),
        );
        let scaled = Matrix4::make_look_at(
            &Vector3::new(0.0, 0.0, 5.0),
            &Vector3::ZERO,
            &Vector3::new(0.0, 0.0, 2.0),
        );
        assert_close(&scaled, &unit);

        // Arbitrary parallel up and zero up both produce a finite orthonormal
        // right-handed basis.
        let up_parallel = Vector3::new(1.0, 1.0, 1.0);
        let eye = up_parallel;
        for up in [up_parallel, Vector3::ZERO, Vector3::new(0.0, 1.0, 0.0), Vector3::new(0.0, 0.0, -1.0)] {
            let m = Matrix4::make_look_at(&eye, &Vector3::ZERO, &up);
            for e in m.elements {
                assert!(e.is_finite(), "non-finite matrix element {e}");
            }
            let x = Vector3::new(m.elements[0], m.elements[1], m.elements[2]);
            let y = Vector3::new(m.elements[4], m.elements[5], m.elements[6]);
            let z = Vector3::new(m.elements[8], m.elements[9], m.elements[10]);
            assert!((x.length() - 1.0).abs() < 1e-5);
            assert!((y.length() - 1.0).abs() < 1e-5);
            assert!((z.length() - 1.0).abs() < 1e-5);
            assert!(x.dot(&y).abs() < 1e-5);
            assert!(y.dot(&z).abs() < 1e-5);
            assert!(z.dot(&x).abs() < 1e-5);
            assert!(x.cross(&y).sub(&z).length() < 1e-4);
            // Negative z axis points from eye towards target.
            assert!(z.dot(&eye.normalize()) > 0.999);
        }

        // Degenerate zero-length normalize() keeps vectors at zero (or
        // identity for quaternions), matching JS `|| 1` / `if (l === 0)`.
        assert_eq!(Vector3::ZERO.normalize(), Vector3::ZERO);
        assert_eq!(Vector2::ZERO.normalize(), Vector2::ZERO);
        let mut q = Quaternion::new(0.0, 0.0, 0.0, 0.0);
        q.normalize();
        assert_eq!(q, Quaternion::IDENTITY);
    }

    #[test]
    fn matrix4_non_finite_and_non_invertible_behaviour() {
        // NaN / Inf propagate through determinant and invert; singular matrices
        // still fall back to identity.
        let mut m = Matrix4::IDENTITY;
        m.elements[0] = f32::NAN;
        assert!(m.determinant().is_nan());
        m.invert();
        assert!(m.elements.iter().all(|e| e.is_nan()));

        let mut p = Vector3::new(9.0, 9.0, 9.0);
        let mut q = Quaternion::new(9.0, 9.0, 9.0, 9.0);
        let mut s = Vector3::new(9.0, 9.0, 9.0);
        Matrix4::from_array(&[f32::NAN; 16]).decompose(&mut p, &mut q, &mut s);
        assert!(p.is_nan());
        assert!(s.is_nan());
        assert!(q.x.is_nan() && q.w.is_nan());
    }

    #[test]
    fn matrix4_mirrored_normal_matrix_handles_negative_determinant() {
        let m4 = Matrix4::make_scale(-2.0, 3.0, 4.0);
        assert!(m4.determinant_affine() < 0.0);
        let mut n = Matrix3::new();
        n.get_normal_matrix(&m4);
        // inverse transpose of diag(-2, 3, 4) = diag(-0.5, 1/3, 0.25)
        let expected = [-0.5, 0.0, 0.0, 0.0, 1.0 / 3.0, 0.0, 0.0, 0.0, 0.25];
        for (got, want) in n.elements.iter().zip(expected) {
            assert!(close(*got, want), "normal matrix mismatch: {got} vs {want}");
        }
        // A mirrored transform's normal points the same way as the transform.
        let v = n.transform_direction(&Vector3::new(1.0, 0.0, 0.0));
        assert_eq!(v, Vector3::new(-1.0, 0.0, 0.0));
    }

    #[test]
    fn matrix4_multiply_matrices_order() {
        let a = Matrix4::make_translation(1.0, 2.0, 3.0);
        let b = Matrix4::make_scale(2.0, 2.0, 2.0);

        // a * b: scale first, then translate
        let mut ab = Matrix4::new();
        ab.multiply_matrices(&a, &b);
        let v = ab.apply_to_vector3(&Vector3::new(1.0, 1.0, 1.0));
        assert_eq!(v, Vector3::new(3.0, 4.0, 5.0));

        // b * a: translate first, then scale
        let mut ba = Matrix4::new();
        ba.multiply_matrices(&b, &a);
        let v = ba.apply_to_vector3(&Vector3::new(1.0, 1.0, 1.0));
        assert_eq!(v, Vector3::new(4.0, 6.0, 8.0));

        // multiply / premultiply agree with multiply_matrices
        let mut m = a;
        m.multiply(&b);
        assert_eq!(m, ab);
        let mut m = a;
        m.premultiply(&b);
        assert_eq!(m, ba);
        let mut m = a;
        m.multiply_matrix4(&b);
        assert_eq!(m, ab);

        // multiply_scalar
        let mut m = a;
        m.multiply_scalar(2.0);
        let expected = Matrix4::from_array(&[
            2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 2.0, 4.0, 6.0, 2.0,
        ]);
        assert_eq!(m, expected);
    }

    #[test]
    fn matrix4_multiply_matrix3() {
        let m3 = Matrix3::make_scale(2.0, 3.0);
        let mut m4 = Matrix4::make_translation(1.0, 1.0, 1.0);
        m4.multiply_matrix3(&m3);
        // columns 0..2 scaled, column 3 (translation) preserved
        let expected = Matrix4::from_array(&[
            2.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0,
        ]);
        assert_close(&m4, &expected);
    }

    #[test]
    fn matrix4_determinant() {
        assert_eq!(Matrix4::IDENTITY.determinant(), 1.0);
        assert_eq!(Matrix4::make_scale(2.0, 3.0, 4.0).determinant(), 24.0);
        assert_eq!(Matrix4::make_translation(1.0, 2.0, 3.0).determinant(), 1.0);
        assert!(close(
            Matrix4::make_rotation_z(std::f32::consts::FRAC_PI_2).determinant(),
            1.0
        ));

        // a singular matrix
        let mut singular = Matrix4::IDENTITY;
        singular.set_column(0, &[1.0, 0.0, 0.0, 0.0]);
        singular.set_column(1, &[1.0, 0.0, 0.0, 0.0]);
        assert_eq!(singular.determinant(), 0.0);

        // determinant_affine agrees for affine matrices
        let m = Matrix4::compose(
            &Vector3::new(1.0, 2.0, 3.0),
            &Quaternion::from_axis_angle(&Vector3::new(0.0, 1.0, 0.0), 0.7),
            &Vector3::new(2.0, 3.0, 4.0),
        );
        assert!(close(m.determinant(), m.determinant_affine()));
        assert!(close(m.determinant_affine(), 24.0));
    }

    #[test]
    fn matrix4_transpose() {
        let mut m = Matrix4::new();
        m.set(
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
        );
        m.transpose();
        // original row-major M = [1..4; 5..8; 9..12; 13..16]; M^T stored
        // column-major is [1,2,3,4, 5,6,7,8, 9,10,11,12, 13,14,15,16]
        assert_eq!(
            m.elements,
            [
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
                16.0
            ]
        );

        let t = Matrix4::new();
        let mut out = Matrix4::new();
        t.transpose_into(&mut out);
        assert_eq!(out, Matrix4::IDENTITY);
        assert_eq!(t, Matrix4::IDENTITY);

        let mut i = Matrix4::IDENTITY;
        i.transpose();
        assert_eq!(i, Matrix4::IDENTITY);
    }

    #[test]
    fn matrix4_invert_determinant() {
        // translation inverse
        let m = Matrix4::make_translation(1.0, 2.0, 3.0);
        let mut inv = m;
        inv.invert();
        assert_close(&inv, &Matrix4::make_translation(-1.0, -2.0, -3.0));

        // scale inverse
        let m = Matrix4::make_scale(2.0, 3.0, 4.0);
        let mut inv = m;
        inv.invert();
        assert_close(&inv, &Matrix4::make_scale(0.5, 1.0 / 3.0, 0.25));

        // rotation inverse = transpose
        let m = Matrix4::make_rotation_y(0.7);
        let mut inv = m;
        inv.invert();
        let mut tr = m;
        tr.transpose();
        assert_close(&inv, &tr);

        // m * m^-1 == I
        let m = Matrix4::compose(
            &Vector3::new(1.0, 2.0, 3.0),
            &Quaternion::from_axis_angle(&normalize_v3(Vector3::new(1.0, 1.0, 0.0)), 0.9),
            &Vector3::new(2.0, 3.0, 4.0),
        );
        let mut inv = m;
        inv.invert();
        let mut prod = Matrix4::new();
        prod.multiply_matrices(&m, &inv);
        assert_close(&prod, &Matrix4::IDENTITY);

        // determinant of the inverse is 1/det
        let det = m.determinant();
        assert!(close(inv.determinant(), 1.0 / det));
    }

    #[test]
    fn matrix4_invert_singular_is_identity() {
        // Task-specified behaviour: singular matrices invert to IDENTITY.
        let mut singular = Matrix4::IDENTITY;
        singular.set_column(0, &[1.0, 0.0, 0.0, 0.0]);
        singular.set_column(1, &[1.0, 0.0, 0.0, 0.0]);
        assert_eq!(singular.determinant(), 0.0);
        singular.invert();
        assert_eq!(singular, Matrix4::IDENTITY);

        // all-zero matrix is singular too
        let mut z = Matrix4::new();
        z.zero();
        z.invert();
        assert_eq!(z, Matrix4::IDENTITY);
    }

    #[test]
    fn matrix4_adjoint() {
        let m = Matrix4::make_scale(2.0, 3.0, 4.0);
        let adj = m.adjoint();
        // m * adj == det * I
        let mut prod = Matrix4::new();
        prod.multiply_matrices(&m, &adj);
        let det = m.determinant();
        let expected = Matrix4::from_array(&[
            det, 0.0, 0.0, 0.0, 0.0, det, 0.0, 0.0, 0.0, 0.0, det, 0.0, 0.0, 0.0, 0.0, det,
        ]);
        assert_close(&prod, &expected);

        // adjoint of identity is identity
        assert_eq!(Matrix4::IDENTITY.adjoint(), Matrix4::IDENTITY);

        // adjoint works for singular matrices too (product is det*I = 0)
        let mut singular = Matrix4::IDENTITY;
        singular.set_column(1, &[1.0, 0.0, 0.0, 0.0]);
        let adj = singular.adjoint();
        let mut prod = Matrix4::new();
        prod.multiply_matrices(&singular, &adj);
        assert_close(&prod, &zeroed());
    }

    #[test]
    fn matrix4_decompose_compose_roundtrip() {
        let position = Vector3::new(1.0, 2.0, 3.0);
        let quaternion =
            Quaternion::from_axis_angle(&normalize_v3(Vector3::new(1.0, 1.0, 0.0)), 0.7);
        let scale = Vector3::new(2.0, 3.0, 4.0);

        let m = Matrix4::compose(&position, &quaternion, &scale);

        let mut p = Vector3::new(0.0, 0.0, 0.0);
        let mut q = Quaternion::default();
        let mut s = Vector3::new(0.0, 0.0, 0.0);
        m.decompose(&mut p, &mut q, &mut s);

        assert_eq!(p, position);
        // scale is extracted from column lengths; allow 1-ulp drift
        assert!(close(s.x, scale.x) && close(s.y, scale.y) && close(s.z, scale.z));
        // quaternion may differ by sign (same rotation)
        let same = q.equals(&quaternion)
            || q.equals(&Quaternion::new(
                -quaternion.x,
                -quaternion.y,
                -quaternion.z,
                -quaternion.w,
            ));
        assert!(same, "quaternion mismatch: {q:?} vs {quaternion:?}");

        // recomposing gives the same matrix
        let m2 = Matrix4::compose(&p, &q, &s);
        assert_close(&m, &m2);

        // identity decomposes trivially
        let mut p = Vector3::new(9.0, 9.0, 9.0);
        let mut q = Quaternion::new(9.0, 9.0, 9.0, 9.0);
        let mut s = Vector3::new(9.0, 9.0, 9.0);
        Matrix4::IDENTITY.decompose(&mut p, &mut q, &mut s);
        assert_eq!(p, Vector3::new(0.0, 0.0, 0.0));
        assert_eq!(q, Quaternion::IDENTITY);
        assert_eq!(s, Vector3::new(1.0, 1.0, 1.0));
    }

    #[test]
    fn matrix4_decompose_singular() {
        let mut singular = Matrix4::IDENTITY;
        singular.set_column(1, &[1.0, 0.0, 0.0, 0.0]);
        let mut p = Vector3::new(9.0, 9.0, 9.0);
        let mut q = Quaternion::new(9.0, 9.0, 9.0, 9.0);
        let mut s = Vector3::new(9.0, 9.0, 9.0);
        singular.decompose(&mut p, &mut q, &mut s);
        // position is still extracted; scale/rotation fall back
        assert_eq!(p, Vector3::new(0.0, 0.0, 0.0));
        assert_eq!(q, Quaternion::IDENTITY);
        assert_eq!(s, Vector3::new(1.0, 1.0, 1.0));
    }

    #[test]
    fn matrix4_decompose_negative_determinant() {
        // reflection: scale x = -2 flips the determinant sign
        let m = Matrix4::make_scale(-2.0, 3.0, 4.0);
        let mut p = Vector3::new(0.0, 0.0, 0.0);
        let mut q = Quaternion::default();
        let mut s = Vector3::new(0.0, 0.0, 0.0);
        m.decompose(&mut p, &mut q, &mut s);
        assert!(close(s.x, -2.0));
        assert!(close(s.y, 3.0));
        assert!(close(s.z, 4.0));
    }

    #[test]
    fn matrix4_extract_scale_rotation() {
        let position = Vector3::new(1.0, 2.0, 3.0);
        let quaternion = Quaternion::from_axis_angle(&Vector3::new(0.0, 0.0, 1.0), 0.5);
        let scale = Vector3::new(2.0, 3.0, 4.0);
        let m = Matrix4::compose(&position, &quaternion, &scale);

        assert_eq!(m.extract_position(), position);
        let s = m.extract_scale();
        assert!(close(s.x, 2.0) && close(s.y, 3.0) && close(s.z, 4.0));

        let r = m.extract_rotation_matrix();
        // rotation matrix has unit-length columns and zero translation
        for col in 0..3 {
            let i = col * 4;
            let len = (r.elements[i] * r.elements[i]
                + r.elements[i + 1] * r.elements[i + 1]
                + r.elements[i + 2] * r.elements[i + 2])
                .sqrt();
            assert!(close(len, 1.0), "column {col} length {len}");
        }
        assert_eq!(r.extract_position(), Vector3::new(0.0, 0.0, 0.0));
        assert_eq!(r.elements[15], 1.0);

        // extract_rotation (mutating) agrees
        let mut r2 = Matrix4::new();
        r2.extract_rotation(&m);
        assert_close(&r, &r2);

        // extract_rotation of a singular matrix is identity
        let mut singular = Matrix4::IDENTITY;
        singular.set_column(0, &[0.0; 4]);
        let mut r3 = Matrix4::new();
        r3.extract_rotation(&singular);
        assert_eq!(r3, Matrix4::IDENTITY);
    }

    #[test]
    fn matrix4_extract_basis_make_basis() {
        let x = Vector3::new(1.0, 0.0, 0.0);
        let y = Vector3::new(0.0, 1.0, 0.0);
        let z = Vector3::new(0.0, 0.0, 1.0);
        let m = Matrix4::make_basis(&x, &y, &z);
        assert_eq!(m, Matrix4::IDENTITY);

        let x = Vector3::new(1.0, 2.0, 3.0);
        let y = Vector3::new(4.0, 5.0, 6.0);
        let z = Vector3::new(7.0, 8.0, 10.0);
        let m = Matrix4::make_basis(&x, &y, &z);
        let mut bx = Vector3::new(0.0, 0.0, 0.0);
        let mut by = Vector3::new(0.0, 0.0, 0.0);
        let mut bz = Vector3::new(0.0, 0.0, 0.0);
        m.extract_basis(&mut bx, &mut by, &mut bz);
        assert_eq!(bx, x);
        assert_eq!(by, y);
        assert_eq!(bz, z);

        // singular affine determinant -> identity basis
        let mut singular = Matrix4::IDENTITY;
        singular.set_column(0, &[0.0; 4]);
        let mut bx = Vector3::new(9.0, 9.0, 9.0);
        let mut by = Vector3::new(9.0, 9.0, 9.0);
        let mut bz = Vector3::new(9.0, 9.0, 9.0);
        singular.extract_basis(&mut bx, &mut by, &mut bz);
        assert_eq!(bx, Vector3::new(1.0, 0.0, 0.0));
        assert_eq!(by, Vector3::new(0.0, 1.0, 0.0));
        assert_eq!(bz, Vector3::new(0.0, 0.0, 1.0));
    }

    #[test]
    fn matrix4_apply_to_vector3_array() {
        // translation + scale applied to a run of points
        let m = Matrix4::compose(
            &Vector3::new(1.0, 2.0, 3.0),
            &Quaternion::IDENTITY,
            &Vector3::new(2.0, 2.0, 2.0),
        );
        let mut points = [1.0f32, 1.0, 1.0, 0.0, 0.0, 0.0];
        m.transform_vector3_array(&mut points, 0, 0);
        assert_eq!(points, [3.0, 4.0, 5.0, 1.0, 2.0, 3.0]);

        // offset + explicit length
        let mut points = [99.0f32, 1.0, 1.0, 1.0, 99.0];
        m.transform_vector3_array(&mut points, 1, 3);
        assert_eq!(points, [99.0, 3.0, 4.0, 5.0, 99.0]);

        // perspective divide: a perspective matrix maps (x,y,z,1) with w-divide
        let p = Matrix4::make_perspective(-1.0, 1.0, 1.0, -1.0, 0.1, 100.0);
        let mut points = [0.0f32, 0.0, -1.0];
        p.transform_vector3_array(&mut points, 0, 0);
        // clip w = -z = 1 -> ndc = (0, 0, ...)
        assert!(close(points[0], 0.0) && close(points[1], 0.0));

        // vec4 variant: same point as (x,y,z,1)
        let mut points4 = [0.0f32, 0.0, -1.0, 1.0];
        p.transform_vector4_array(&mut points4, 0, 0);
        assert!(close(points4[0], 0.0) && close(points4[1], 0.0));
        assert!(close(points4[3], 1.0));

        // vec4 with offset
        let mut points4 = [99.0f32, 0.0, 0.0, -1.0, 1.0, 99.0];
        p.transform_vector4_array(&mut points4, 1, 4);
        assert!(close(points4[1], 0.0) && close(points4[4], 1.0));
    }

    #[test]
    fn matrix4_apply_to_vector3_and_transform_direction() {
        let m = Matrix4::make_translation(1.0, 2.0, 3.0);
        let p = m.apply_to_vector3(&Vector3::new(1.0, 1.0, 1.0));
        assert_eq!(p, Vector3::new(2.0, 3.0, 4.0));

        // transform_direction ignores translation and normalizes
        let m = Matrix4::compose(
            &Vector3::new(100.0, 100.0, 100.0),
            &Quaternion::from_axis_angle(&Vector3::new(0.0, 0.0, 1.0), std::f32::consts::FRAC_PI_2),
            &Vector3::new(5.0, 5.0, 5.0),
        );
        let d = m.transform_direction(&Vector3::new(1.0, 0.0, 0.0));
        assert!(close(d.x, 0.0) && close(d.y, 1.0) && close(d.z, 0.0));

        // zero direction stays zero
        let d = m.transform_direction(&Vector3::new(0.0, 0.0, 0.0));
        assert_eq!(d, Vector3::new(0.0, 0.0, 0.0));
    }

    #[test]
    fn matrix4_get_max_scale_on_axis() {
        let m = Matrix4::make_scale(2.0, 3.0, 4.0);
        assert_eq!(m.get_max_scale_on_axis(), 4.0);
        let m = Matrix4::IDENTITY;
        assert_eq!(m.get_max_scale_on_axis(), 1.0);
    }

    #[test]
    fn matrix4_scale_mutating() {
        let mut m = Matrix4::IDENTITY;
        m.scale(&Vector3::new(2.0, 3.0, 4.0));
        assert_eq!(m, Matrix4::make_scale(2.0, 3.0, 4.0));

        // scale does not touch the translation column's w or the bottom row
        let mut m = Matrix4::make_translation(1.0, 2.0, 3.0);
        m.scale(&Vector3::new(2.0, 2.0, 2.0));
        assert_eq!(m.extract_position(), Vector3::new(1.0, 2.0, 3.0));
    }

    #[test]
    fn matrix4_from_glam_mat4() {
        let m = Matrix4::compose(
            &Vector3::new(1.0, 2.0, 3.0),
            &Quaternion::from_axis_angle(&Vector3::new(0.0, 1.0, 0.0), 0.5),
            &Vector3::new(2.0, 3.0, 4.0),
        );
        let g: glam::Mat4 = m.into();
        let back: Matrix4 = g.into();
        assert_eq!(back, m);

        // glam identity converts to our identity
        let gi: Matrix4 = glam::Mat4::IDENTITY.into();
        assert_eq!(gi, Matrix4::IDENTITY);

        // element-for-element agreement with glam's column array
        let g = glam::Mat4::from_cols_array(&m.elements);
        assert_eq!(g.to_cols_array(), m.elements);
    }

    #[test]
    fn matrix4_glam_multiply_parity() {
        // Cross-check multiply / determinant / invert against glam on general
        // (non-affine-friendly) matrices. `a` must be invertible for the
        // inverse check (the first three rows of the old candidate were
        // linearly dependent, i.e. singular).
        let a = Matrix4::from_array(&[
            2.0, 0.0, 1.0, 3.0, 1.0, 4.0, 0.0, 2.0, 3.0, 1.0, 5.0, 0.0, 0.0, 2.0, 1.0, 4.0,
        ]);
        let b = Matrix4::from_array(&[
            0.5, -1.0, 2.0, 0.0, 3.0, 0.25, -2.0, 1.0, -1.0, 4.0, 0.5, 2.0, 2.0, 0.0, -3.0, 1.0,
        ]);

        let mut ab = Matrix4::new();
        ab.multiply_matrices(&a, &b);
        let ga: glam::Mat4 = a.into();
        let gb: glam::Mat4 = b.into();
        let gab: glam::Mat4 = ga * gb;
        assert_close_rel(&ab, &Matrix4::from(gab), 1e-5);

        // determinant parity (relative tolerance: values are large)
        let det = a.determinant();
        let gdet = ga.determinant();
        assert!(
            (det - gdet).abs() <= 1e-4 * gdet.abs(),
            "det {det} vs {gdet}"
        );

        // inverse parity on an invertible matrix
        let mut inv = a;
        inv.invert();
        let ginv = ga.inverse();
        assert_close_rel(&inv, &Matrix4::from(ginv), 1e-4);

        // transpose parity
        let mut tr = a;
        tr.transpose();
        let gtr = ga.transpose();
        assert_close_rel(&tr, &Matrix4::from(gtr), 1e-6);
    }

    #[test]
    fn matrix4_adjoint_general() {
        // m * adjoint(m) == det(m) * I for a general matrix
        let m = Matrix4::from_array(&[
            2.0, 0.0, 1.0, 3.0, 1.0, 4.0, 0.0, 2.0, 3.0, 1.0, 5.0, 0.0, 0.0, 2.0, 1.0, 4.0,
        ]);
        let adj = m.adjoint();
        let mut prod = Matrix4::new();
        prod.multiply_matrices(&m, &adj);
        let det = m.determinant();
        let expected = Matrix4::from_array(&[
            det, 0.0, 0.0, 0.0, 0.0, det, 0.0, 0.0, 0.0, 0.0, det, 0.0, 0.0, 0.0, 0.0, det,
        ]);
        assert_close(&prod, &expected);

        // adjoint(m) == det(m) * inverse(m) for invertible m
        let mut inv = m;
        inv.invert();
        let mut scaled = inv;
        scaled.multiply_scalar(det);
        assert_close(&adj, &scaled);
    }

    #[test]
    fn matrix4_from_cols() {
        let m = Matrix4::from_cols(
            &Vector3::new(1.0, 0.0, 0.0),
            &Vector3::new(0.0, 1.0, 0.0),
            &Vector3::new(0.0, 0.0, 1.0),
            &Vector3::new(0.0, 0.0, 0.0),
        );
        assert_eq!(m, Matrix4::IDENTITY);

        let m = Matrix4::from_cols(
            &Vector3::new(2.0, 0.0, 0.0),
            &Vector3::new(0.0, 3.0, 0.0),
            &Vector3::new(0.0, 0.0, 4.0),
            &Vector3::new(1.0, 2.0, 3.0),
        );
        assert_eq!(
            m,
            Matrix4::compose(
                &Vector3::new(1.0, 2.0, 3.0),
                &Quaternion::IDENTITY,
                &Vector3::new(2.0, 3.0, 4.0),
            )
        );
    }

    #[test]
    fn matrix4_from_to_array() {
        let mut expected = [0.0f32; 16];
        for (i, e) in expected.iter_mut().enumerate() {
            *e = i as f32 + 1.0;
        }
        let mut m = Matrix4::new();
        m.elements = expected;

        let a = m.to_array();
        assert_eq!(a, expected);
        assert_eq!(Matrix4::from_array(&a), m);
        assert_eq!(Matrix4::from_slice(&a), m);

        let mut data = [99.0f32; 20];
        data[2..18].copy_from_slice(&expected);
        assert_eq!(Matrix4::from_array_with_offset(&data, 2), m);

        let mut out = [7.0f32; 20];
        m.copy_into(&mut out, 4);
        let mut exp2 = [7.0f32; 20];
        exp2[4..20].copy_from_slice(&expected);
        assert_eq!(out, exp2);
    }

    #[test]
    fn matrix4_equals() {
        let a = Matrix4::make_translation(1.0, 2.0, 3.0);
        let b = Matrix4::make_translation(1.0, 2.0, 3.0);
        let c = Matrix4::make_translation(1.0, 2.0, 4.0);
        assert!(a.equals(&b));
        assert!(!a.equals(&c));
        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn matrix4_frustum_helpers() {
        // identity view-projection: the six planes collapse to the box
        // [-1, 1]^3 (planes are (+-1, 0, 0, 1), (0, +-1, 0, 1), (0, 0, +-1, 1))
        let m = Matrix4::IDENTITY;
        assert!(m.contains_point(&Vector3::new(0.0, 0.0, 0.0)));
        assert!(m.contains_point(&Vector3::new(0.5, -0.5, 0.5)));
        assert!(!m.contains_point(&Vector3::new(2.0, 0.0, 0.0)));
        assert!(!m.contains_point(&Vector3::new(0.0, 0.0, 2.0)));

        // a real perspective frustum
        let proj = Matrix4::make_perspective(-1.0, 1.0, 1.0, -1.0, 0.1, 100.0);
        let view = Matrix4::IDENTITY;
        let mut vp = Matrix4::new();
        vp.multiply_matrices(&proj, &view);

        // a point in front of the camera inside the frustum
        assert!(vp.contains_point(&Vector3::new(0.0, 0.0, -1.0)));
        // a point behind the camera is outside
        assert!(!vp.contains_point(&Vector3::new(0.0, 0.0, 1.0)));
        // a point far outside the side planes
        assert!(!vp.contains_point(&Vector3::new(100.0, 0.0, -1.0)));

        // sphere at the origin with a small radius is inside
        let sphere = Sphere::new(Vector3::new(0.0, 0.0, -1.0), 0.1);
        assert!(vp.intersects_sphere(&sphere));
        // huge sphere far away is outside
        let sphere = Sphere::new(Vector3::new(1000.0, 0.0, -1.0), 0.1);
        assert!(!vp.intersects_sphere(&sphere));
        // sphere straddling the near plane still intersects
        let sphere = Sphere::new(Vector3::new(0.0, 0.0, 0.0), 1.0);
        assert!(vp.intersects_sphere(&sphere));

        // box inside
        let box_ = Box3::new(Vector3::new(-0.1, -0.1, -1.1), Vector3::new(0.1, 0.1, -0.9));
        assert!(vp.intersects_box(&box_));
        // box outside
        let box_ = Box3::new(
            Vector3::new(10.0, 10.0, 10.0),
            Vector3::new(11.0, 11.0, 11.0),
        );
        assert!(!vp.intersects_box(&box_));

        // ray from the camera into the scene intersects
        let ray = Ray::new(Vector3::new(0.0, 0.0, 0.0), Vector3::new(0.0, 0.0, -1.0));
        assert!(vp.intersects_ray(&ray));
        // ray pointing away from the scene does not
        let ray = Ray::new(Vector3::new(0.0, 0.0, 0.0), Vector3::new(0.0, 0.0, 1.0));
        assert!(!vp.intersects_ray(&ray));
        // ray starting inside the frustum intersects even pointing sideways
        let ray = Ray::new(Vector3::new(0.0, 0.0, -1.0), Vector3::new(1.0, 0.0, 0.0));
        assert!(vp.intersects_ray(&ray));
    }

    #[test]
    fn matrix4_pod_layout() {
        use std::mem::size_of;
        assert_eq!(size_of::<Matrix4>(), 64);
        assert_eq!(size_of::<Matrix4>(), size_of::<[f32; 16]>());
        let z = Matrix4::zeroed();
        assert_eq!(z.elements, [0.0; 16]);
        let bytes = bytemuck::bytes_of(&Matrix4::IDENTITY);
        assert_eq!(bytes.len(), 64);
    }

    #[test]
    fn matrix4_zeroed_and_default_are_distinct() {
        assert_eq!(Matrix4::default(), Matrix4::IDENTITY);
        assert_eq!(Matrix4::zeroed().elements, [0.0; 16]);
    }
}
