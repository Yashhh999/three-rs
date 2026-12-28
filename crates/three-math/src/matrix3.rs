//! 3x3 matrix — a 1:1 Rust port of Three.js r188 `Matrix3`.
//!
//! Upstream reference:
//! [`Matrix3.js`](https://github.com/mrdoob/three.js/blob/dev/src/math/Matrix3.js).
//!
//! # A note on row-major and column-major ordering
//!
//! The constructor and [`Matrix3::set`] take arguments in **row-major** order,
//! while internally the values are stored in [`Matrix3::elements`] in
//! **column-major** order:
//!
//! ```text
//! m.set( 11, 12, 13,
//!        21, 22, 23,
//!        31, 32, 33 );
//! // elements == [ 11, 21, 31, 12, 22, 32, 13, 23, 33 ]
//! ```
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

use crate::matrix4::Matrix4;
use crate::vector2::Vector2;
use crate::vector3::Vector3;
use bytemuck::{Pod, Zeroable};

/// A 3x3 matrix stored in column-major order.
///
/// The default value is the identity matrix, matching the Three.js
/// constructor `new Matrix3()`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Matrix3 {
    /// Column-major elements: `[m11, m21, m31, m12, m22, m32, m13, m23, m33]`.
    pub elements: [f32; 9],
}

// SAFETY: `Matrix3` is `#[repr(C)]`, `Copy`, `'static`, has no padding and
// contains a single `[f32; 9]` field. `f32` is `Zeroable` (an all-zero bit
// pattern is the valid value `0.0`), so an all-zero byte pattern is a valid
// `Matrix3`. This is precisely the contract of `bytemuck::Zeroable`.
unsafe impl Zeroable for Matrix3 {}

// SAFETY: `Matrix3` is `#[repr(C)]`, `Copy`, `'static`, has no padding, and
// every field (`[f32; 9]`) is `Pod`. This is precisely the contract of
// `bytemuck::Pod`.
unsafe impl Pod for Matrix3 {}

impl Matrix3 {
    /// The 3x3 identity matrix.
    pub const IDENTITY: Self = Self {
        elements: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    };

    /// Creates a new identity matrix, matching `new Matrix3()` with no
    /// arguments.
    pub const fn new() -> Self {
        Self::IDENTITY
    }

    /// Creates a new identity matrix.
    ///
    /// This is the associated-function form of the Three.js `identity()`
    /// method (which mutates in JS); use [`Matrix3::set_identity`] for the
    /// mutating form.
    pub const fn identity() -> Self {
        Self::IDENTITY
    }

    /// Sets this matrix to the 3x3 identity matrix.
    ///
    /// Three.js parity: `m.identity()`.
    pub fn set_identity(&mut self) {
        self.elements = Self::IDENTITY.elements;
    }

    /// Sets the elements of the matrix.
    ///
    /// The arguments are in **row-major** order; the storage is column-major.
    /// Three.js parity: `m.set(n11, n12, n13, n21, n22, n23, n31, n32, n33)`.
    pub fn set(
        &mut self,
        n11: f32,
        n12: f32,
        n13: f32,
        n21: f32,
        n22: f32,
        n23: f32,
        n31: f32,
        n32: f32,
        n33: f32,
    ) {
        let te = &mut self.elements;
        te[0] = n11;
        te[1] = n21;
        te[2] = n31;
        te[3] = n12;
        te[4] = n22;
        te[5] = n32;
        te[6] = n13;
        te[7] = n23;
        te[8] = n33;
    }

    /// Copies the values of the given matrix into this one.
    ///
    /// Three.js parity: `m.copy(m)`.
    pub fn copy(&mut self, m: &Matrix3) {
        self.elements = m.elements;
    }

    /// Extracts the basis of this matrix into the three axis vectors
    /// provided (the columns of the matrix).
    ///
    /// Three.js parity: `m.extractBasis(xAxis, yAxis, zAxis)`.
    pub fn extract_basis(&self, x_axis: &mut Vector3, y_axis: &mut Vector3, z_axis: &mut Vector3) {
        let e = &self.elements;
        *x_axis = x_axis.set(e[0], e[1], e[2]);
        *y_axis = y_axis.set(e[3], e[4], e[5]);
        *z_axis = z_axis.set(e[6], e[7], e[8]);
    }

    /// Sets this matrix to the upper 3x3 matrix of the given 4x4 matrix.
    ///
    /// Three.js parity: `m.setFromMatrix4(m)`.
    pub fn set_from_matrix4(&mut self, m: &Matrix4) {
        let me = &m.elements;
        self.set(
            me[0], me[4], me[8], me[1], me[5], me[9], me[2], me[6], me[10],
        );
    }

    /// Post-multiplies this matrix by the given 3x3 matrix (`self = self * m`).
    ///
    /// Three.js parity: `m.multiply(m)`.
    pub fn multiply(&mut self, m: &Matrix3) {
        let this = *self;
        self.multiply_matrices(&this, m);
    }

    /// Pre-multiplies this matrix by the given 3x3 matrix (`self = m * self`).
    ///
    /// Three.js parity: `m.premultiply(m)`.
    pub fn premultiply(&mut self, m: &Matrix3) {
        let this = *self;
        self.multiply_matrices(m, &this);
    }

    /// Multiplies the given 3x3 matrices and stores the result in this one
    /// (`self = a * b`).
    ///
    /// Three.js parity: `m.multiplyMatrices(a, b)`.
    pub fn multiply_matrices(&mut self, a: &Matrix3, b: &Matrix3) {
        let ae = &a.elements;
        let be = &b.elements;
        let te = &mut self.elements;

        let a11 = ae[0];
        let a12 = ae[3];
        let a13 = ae[6];
        let a21 = ae[1];
        let a22 = ae[4];
        let a23 = ae[7];
        let a31 = ae[2];
        let a32 = ae[5];
        let a33 = ae[8];

        let b11 = be[0];
        let b12 = be[3];
        let b13 = be[6];
        let b21 = be[1];
        let b22 = be[4];
        let b23 = be[7];
        let b31 = be[2];
        let b32 = be[5];
        let b33 = be[8];

        te[0] = a11 * b11 + a12 * b21 + a13 * b31;
        te[3] = a11 * b12 + a12 * b22 + a13 * b32;
        te[6] = a11 * b13 + a12 * b23 + a13 * b33;

        te[1] = a21 * b11 + a22 * b21 + a23 * b31;
        te[4] = a21 * b12 + a22 * b22 + a23 * b32;
        te[7] = a21 * b13 + a22 * b23 + a23 * b33;

        te[2] = a31 * b11 + a32 * b21 + a33 * b31;
        te[5] = a31 * b12 + a32 * b22 + a33 * b32;
        te[8] = a31 * b13 + a32 * b23 + a33 * b33;
    }

    /// Multiplies every component of the matrix by the given scalar.
    ///
    /// Three.js parity: `m.multiplyScalar(s)`.
    pub fn multiply_scalar(&mut self, s: f32) {
        let te = &mut self.elements;
        te[0] *= s;
        te[3] *= s;
        te[6] *= s;
        te[1] *= s;
        te[4] *= s;
        te[7] *= s;
        te[2] *= s;
        te[5] *= s;
        te[8] *= s;
    }

    /// Computes and returns the determinant of this matrix.
    ///
    /// Three.js parity: `m.determinant()`.
    pub fn determinant(&self) -> f32 {
        let te = &self.elements;

        let a = te[0];
        let b = te[1];
        let c = te[2];
        let d = te[3];
        let e = te[4];
        let f = te[5];
        let g = te[6];
        let h = te[7];
        let i = te[8];

        a * e * i - a * f * h - b * d * i + b * f * g + c * d * h - c * e * g
    }

    /// Inverts this matrix using the analytic method.
    ///
    /// If the determinant is zero, this matrix becomes the **zero matrix**,
    /// matching the upstream JS (`this.set(0, ..., 0)`). Note that
    /// [`Matrix4::invert`] follows the task-specified identity-matrix
    /// convention instead; see the crate-level documentation.
    ///
    /// Three.js parity: `m.invert()`.
    pub fn invert(&mut self) {
        let te = &mut self.elements;

        let n11 = te[0];
        let n21 = te[1];
        let n31 = te[2];
        let n12 = te[3];
        let n22 = te[4];
        let n32 = te[5];
        let n13 = te[6];
        let n23 = te[7];
        let n33 = te[8];

        let t11 = n33 * n22 - n32 * n23;
        let t12 = n32 * n13 - n33 * n12;
        let t13 = n23 * n12 - n22 * n13;

        let det = n11 * t11 + n21 * t12 + n31 * t13;

        if det == 0.0 {
            self.set(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            return;
        }

        let det_inv = 1.0 / det;

        te[0] = t11 * det_inv;
        te[1] = (n31 * n23 - n33 * n21) * det_inv;
        te[2] = (n32 * n21 - n31 * n22) * det_inv;

        te[3] = t12 * det_inv;
        te[4] = (n33 * n11 - n31 * n13) * det_inv;
        te[5] = (n31 * n12 - n32 * n11) * det_inv;

        te[6] = t13 * det_inv;
        te[7] = (n21 * n13 - n23 * n11) * det_inv;
        te[8] = (n22 * n11 - n21 * n12) * det_inv;
    }

    /// Transposes this matrix in place.
    ///
    /// Three.js parity: `m.transpose()`.
    pub fn transpose(&mut self) {
        let m = &mut self.elements;
        m.swap(1, 3);
        m.swap(2, 6);
        m.swap(5, 7);
    }

    /// Computes the normal matrix: the inverse transpose of the upper 3x3
    /// portion of the given 4x4 matrix.
    ///
    /// Three.js parity: `m.getNormalMatrix(matrix4)`.
    pub fn get_normal_matrix(&mut self, matrix4: &Matrix4) {
        self.set_from_matrix4(matrix4);
        self.invert();
        self.transpose();
    }

    /// Transposes this matrix into the supplied array and returns itself
    /// unchanged.
    ///
    /// Three.js parity: `m.transposeIntoArray(r)`. Panics if `r` is shorter
    /// than 9 elements.
    pub fn transpose_into_array(&self, r: &mut [f32]) {
        assert!(
            r.len() >= 9,
            "Matrix3::transpose_into_array: slice too short (need 9, got {0})",
            r.len()
        );
        let m = &self.elements;
        r[0] = m[0];
        r[1] = m[3];
        r[2] = m[6];
        r[3] = m[1];
        r[4] = m[4];
        r[5] = m[7];
        r[6] = m[2];
        r[7] = m[5];
        r[8] = m[8];
    }

    /// Sets the UV transform matrix from offset, repeat, rotation and center.
    ///
    /// Three.js parity: `m.setUvTransform(tx, ty, sx, sy, rotation, cx, cy)`.
    pub fn set_uv_transform(
        &mut self,
        tx: f32,
        ty: f32,
        sx: f32,
        sy: f32,
        rotation: f32,
        cx: f32,
        cy: f32,
    ) {
        let c = rotation.cos();
        let s = rotation.sin();

        self.set(
            sx * c,
            sx * s,
            -sx * (c * cx + s * cy) + cx + tx,
            -sy * s,
            sy * c,
            -sy * (-s * cx + c * cy) + cy + ty,
            0.0,
            0.0,
            1.0,
        );
    }

    /// Scales this matrix with the given scalar values.
    ///
    /// **Deprecated** in Three.js r185+ (use [`Matrix3::make_scale`] +
    /// [`Matrix3::premultiply`] instead); kept for 1:1 parity. Three.js
    /// parity: `m.scale(sx, sy)`.
    pub fn scale(&mut self, sx: f32, sy: f32) {
        let m = Matrix3::make_scale(sx, sy);
        self.premultiply(&m);
    }

    /// Rotates this matrix by the given angle.
    ///
    /// **Deprecated** in Three.js r185+ (use [`Matrix3::make_rotation`] +
    /// [`Matrix3::premultiply`] instead); kept for 1:1 parity. Three.js
    /// parity: `m.rotate(theta)`.
    pub fn rotate(&mut self, theta: f32) {
        let m = Matrix3::make_rotation(-theta);
        self.premultiply(&m);
    }

    /// Translates this matrix by the given scalar values.
    ///
    /// **Deprecated** in Three.js r185+ (use [`Matrix3::make_translation`] +
    /// [`Matrix3::premultiply`] instead); kept for 1:1 parity. Three.js
    /// parity: `m.translate(tx, ty)`.
    pub fn translate(&mut self, tx: f32, ty: f32) {
        let m = Matrix3::make_translation(tx, ty);
        self.premultiply(&m);
    }

    /// Sets this matrix as a 2D translation transform.
    ///
    /// Three.js parity: `m.makeTranslation(x, y)`.
    pub fn make_translation(x: f32, y: f32) -> Self {
        let mut m = Self::IDENTITY;
        m.set(1.0, 0.0, x, 0.0, 1.0, y, 0.0, 0.0, 1.0);
        m
    }

    /// Sets this matrix as a 2D translation transform from a vector.
    ///
    /// Convenience form of [`Matrix3::make_translation`] taking a
    /// [`Vector2`] (Three.js also accepts a `Vector2` as the first argument).
    pub fn make_translation_vector(v: &Vector2) -> Self {
        Self::make_translation(v.x, v.y)
    }

    /// Sets this matrix as a 2D rotational transformation (counterclockwise).
    ///
    /// Three.js parity: `m.makeRotation(theta)`.
    pub fn make_rotation(theta: f32) -> Self {
        let c = theta.cos();
        let s = theta.sin();
        let mut m = Self::IDENTITY;
        m.set(c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0);
        m
    }

    /// Sets this matrix as a 2D scale transform.
    ///
    /// Three.js parity: `m.makeScale(x, y)`.
    pub fn make_scale(x: f32, y: f32) -> Self {
        let mut m = Self::IDENTITY;
        m.set(x, 0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 1.0);
        m
    }

    /// Applies this matrix to the given 3-vector (linear map, no translation
    /// component beyond what the matrix itself encodes).
    ///
    /// This is the functional counterpart of `Vector3::apply_matrix3`.
    pub fn apply_to_vector3(&self, v: &Vector3) -> Vector3 {
        let e = &self.elements;
        Vector3::new(
            e[0] * v.x + e[3] * v.y + e[6] * v.z,
            e[1] * v.x + e[4] * v.y + e[7] * v.z,
            e[2] * v.x + e[5] * v.y + e[8] * v.z,
        )
    }

    /// Transforms the given direction vector by this matrix and normalizes
    /// the result.
    ///
    /// This is the functional counterpart of `Vector3::transform_direction`.
    pub fn transform_direction(&self, v: &Vector3) -> Vector3 {
        let out = self.apply_to_vector3(v);
        let len = (out.x * out.x + out.y * out.y + out.z * out.z).sqrt();
        if len == 0.0 {
            return Vector3::new(0.0, 0.0, 0.0);
        }
        let inv = 1.0 / len;
        Vector3::new(out.x * inv, out.y * inv, out.z * inv)
    }

    /// Normalizes each column of this matrix to unit length.
    ///
    /// Columns whose length is zero are left unchanged (avoiding `NaN`).
    /// This is a Rust extension: r188 `Matrix3` has no `normalize()` method.
    pub fn normalize(&mut self) {
        let e = &mut self.elements;
        for col in 0..3 {
            let i = col * 3;
            let len = (e[i] * e[i] + e[i + 1] * e[i + 1] + e[i + 2] * e[i + 2]).sqrt();
            if len > 0.0 {
                let inv = 1.0 / len;
                e[i] *= inv;
                e[i + 1] *= inv;
                e[i + 2] *= inv;
            }
        }
    }

    /// Returns `true` if this matrix is equal to the given one.
    ///
    /// Three.js parity: `m.equals(matrix)` — exact component-wise comparison.
    #[allow(clippy::float_cmp)]
    pub fn equals(&self, matrix: &Matrix3) -> bool {
        self.elements == matrix.elements
    }

    /// Sets the elements of the matrix from the given array (column-major).
    ///
    /// Three.js parity: `m.fromArray(array, offset = 0)`. Panics if the slice
    /// is shorter than 9 elements.
    pub fn from_array(array: &[f32]) -> Self {
        Self::from_array_with_offset(array, 0)
    }

    /// Alias of [`Matrix3::from_array`].
    pub fn from_slice(array: &[f32]) -> Self {
        Self::from_array(array)
    }

    /// Sets the elements of the matrix from the given array starting at
    /// `offset` (Three.js `fromArray(array, offset)`).
    ///
    /// Panics if the slice is shorter than `offset + 9`.
    pub fn from_array_with_offset(array: &[f32], offset: usize) -> Self {
        assert!(
            array.len() >= offset + 9,
            "Matrix3::from_array_with_offset: slice too short (need {0}, got {1})",
            offset + 9,
            array.len()
        );
        let mut m = Self::IDENTITY;
        m.elements.copy_from_slice(&array[offset..offset + 9]);
        m
    }

    /// Writes the elements of this matrix in column-major order.
    pub fn to_array(&self) -> [f32; 9] {
        self.elements
    }

    /// Copies the elements of this matrix into `out` starting at `offset`
    /// (Three.js `toArray(array, offset)`).
    ///
    /// Panics if `out` is shorter than `offset + 9`.
    pub fn copy_into(&self, out: &mut [f32], offset: usize) {
        assert!(
            out.len() >= offset + 9,
            "Matrix3::copy_into: slice too short (need {0}, got {1})",
            offset + 9,
            out.len()
        );
        out[offset..offset + 9].copy_from_slice(&self.elements);
    }
}

impl Default for Matrix3 {
    /// The identity matrix, matching `new Matrix3()`.
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl From<Matrix3> for glam::Mat3 {
    /// Converts a `Matrix3` into a `glam::Mat3` (both are column-major).
    fn from(m: Matrix3) -> Self {
        glam::Mat3::from_cols_array(&m.elements)
    }
}

impl From<glam::Mat3> for Matrix3 {
    /// Converts a `glam::Mat3` into a `Matrix3` (both are column-major).
    fn from(m: glam::Mat3) -> Self {
        Self {
            elements: m.to_cols_array(),
        }
    }
}

#[cfg(test)]
mod tests {
    // Exact comparisons of known-exact values are intentional; approximate
    // checks go through `close` with a 1e-6 tolerance.
    #![allow(clippy::float_cmp)]

    use super::*;
    use crate::quaternion::Quaternion;

    /// Float comparison with a 1e-6 tolerance.
    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() <= 1e-6
    }

    /// Length of a 3-vector without depending on Vector3 methods.
    fn len3(v: Vector3) -> f32 {
        (v.x * v.x + v.y * v.y + v.z * v.z).sqrt()
    }

    /// Asserts every element of two matrices is within 1e-6.
    fn assert_close(a: &Matrix3, b: &Matrix3) {
        for i in 0..9 {
            assert!(
                close(a.elements[i], b.elements[i]),
                "element {i} differs: {a:?} vs {b:?}"
            );
        }
    }

    #[test]
    fn matrix3_identity_elements() {
        let m = Matrix3::new();
        assert_eq!(m.elements, [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
        assert_eq!(m, Matrix3::IDENTITY);
        assert_eq!(m, Matrix3::default());
        assert_eq!(Matrix3::identity(), Matrix3::IDENTITY);
    }

    #[test]
    fn matrix3_set_row_major_storage() {
        // JS: m.set(11,12,13, 21,22,23, 31,32,33) -> column-major storage
        let mut m = Matrix3::new();
        m.set(11.0, 12.0, 13.0, 21.0, 22.0, 23.0, 31.0, 32.0, 33.0);
        assert_eq!(
            m.elements,
            [11.0, 21.0, 31.0, 12.0, 22.0, 32.0, 13.0, 23.0, 33.0]
        );
    }

    #[test]
    fn matrix3_set_identity_and_copy() {
        let mut m = Matrix3::from_array(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        m.set_identity();
        assert_eq!(m, Matrix3::IDENTITY);

        let n = Matrix3::from_array(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        let mut c = Matrix3::new();
        c.copy(&n);
        assert_eq!(c, n);
    }

    #[test]
    fn matrix3_set_from_matrix4() {
        let mut m4 = Matrix4::identity();
        m4.set(
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
        );
        let mut m3 = Matrix3::new();
        m3.set_from_matrix4(&m4);
        // upper 3x3, row-major: [1,2,3; 5,6,7; 9,10,11]
        assert_eq!(m3.elements, [1.0, 5.0, 9.0, 2.0, 6.0, 10.0, 3.0, 7.0, 11.0]);
    }

    #[test]
    fn matrix3_multiply_matrices_order() {
        let a = Matrix3::from_array(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        let b = Matrix3::from_array(&[9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0]);

        let mut ab = Matrix3::new();
        ab.multiply_matrices(&a, &b);

        // from_array is column-major, so a has rows [1,4,7; 2,5,8; 3,6,9]
        // and b has rows [9,6,3; 8,5,2; 7,4,1]. a*b (row-major) is:
        // row0 = [90, 54, 18], row1 = [114, 69, 24], row2 = [138, 84, 30]
        let expected =
            Matrix3::from_array(&[90.0, 114.0, 138.0, 54.0, 69.0, 84.0, 18.0, 24.0, 30.0]);
        assert_eq!(ab, expected);

        // b * a is different (non-commutative)
        let mut ba = Matrix3::new();
        ba.multiply_matrices(&b, &a);
        assert_ne!(ab, ba);
    }

    #[test]
    fn matrix3_multiply_and_premultiply() {
        let a = Matrix3::from_array(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        let b = Matrix3::from_array(&[9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0]);

        let mut ab = a;
        ab.multiply(&b);
        let mut ab2 = Matrix3::new();
        ab2.multiply_matrices(&a, &b);
        assert_eq!(ab, ab2);

        let mut ba = a;
        ba.premultiply(&b);
        let mut ba2 = Matrix3::new();
        ba2.multiply_matrices(&b, &a);
        assert_eq!(ba, ba2);

        let mut ms = a;
        ms.multiply_scalar(2.0);
        let expected = Matrix3::from_array(&[2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0]);
        assert_eq!(ms, expected);
    }

    #[test]
    fn matrix3_determinant() {
        assert_eq!(Matrix3::IDENTITY.determinant(), 1.0);
        let mut diag = Matrix3::new();
        diag.set(2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 4.0);
        assert_eq!(diag.determinant(), 24.0);

        // general matrix from the JS docs example
        let m = Matrix3::from_array(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        // det = 1*(5*9-6*8) - 2*(4*9-6*7) + 3*(4*8-5*7) = -3 + 12 - 9 = 0
        assert_eq!(m.determinant(), 0.0);

        let m2 = Matrix3::from_array(&[2.0, 0.0, 1.0, 3.0, 1.0, 0.0, 0.0, 1.0, 4.0]);
        // det = 2*(1*4-0*1) - 0 + 1*(3*1-1*0) = 8 + 3 = 11
        assert_eq!(m2.determinant(), 11.0);
    }

    #[test]
    fn matrix3_invert_roundtrip() {
        let m = Matrix3::from_array(&[2.0, 0.0, 1.0, 3.0, 1.0, 0.0, 0.0, 1.0, 4.0]);
        let mut inv = m;
        inv.invert();
        let mut prod = Matrix3::new();
        prod.multiply_matrices(&m, &inv);
        assert_close(&prod, &Matrix3::IDENTITY);

        // inverse of inverse is the original
        let mut inv2 = inv;
        inv2.invert();
        assert_close(&inv2, &m);
    }

    #[test]
    fn matrix3_invert_singular_is_zero_matrix() {
        // JS behaviour: a singular matrix inverts to the ZERO matrix.
        let mut m = Matrix3::from_array(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        m.invert();
        assert_eq!(m.elements, [0.0; 9]);
    }

    #[test]
    fn matrix3_transpose() {
        let mut m = Matrix3::from_array(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        m.transpose();
        // original column-major [1,2,3, 4,5,6, 7,8,9] -> transposed [1,4,7, 2,5,8, 3,6,9]
        assert_eq!(m.elements, [1.0, 4.0, 7.0, 2.0, 5.0, 8.0, 3.0, 6.0, 9.0]);

        // transpose of identity is identity
        let mut i = Matrix3::IDENTITY;
        i.transpose();
        assert_eq!(i, Matrix3::IDENTITY);
    }

    #[test]
    fn matrix3_transpose_into_array() {
        let m = Matrix3::from_array(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        let mut r = [0.0f32; 9];
        m.transpose_into_array(&mut r);
        assert_eq!(r, [1.0, 4.0, 7.0, 2.0, 5.0, 8.0, 3.0, 6.0, 9.0]);
        // the source matrix is unchanged
        assert_eq!(m.elements, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
    }

    #[test]
    fn matrix3_get_normal_matrix() {
        // pure non-uniform scale: normal matrix = inverse transpose = diag(1/2, 1, 1)
        let m4 = Matrix4::make_scale(2.0, 1.0, 1.0);
        let mut n = Matrix3::new();
        n.get_normal_matrix(&m4);
        assert_close(
            &n,
            &Matrix3::from_array(&[0.5, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
        );

        // pure rotation: normal matrix == the rotation itself ((R^-1)^T == R)
        let m4 = Matrix4::make_rotation_z(std::f32::consts::FRAC_PI_2);
        let mut n = Matrix3::new();
        n.get_normal_matrix(&m4);
        let c = std::f32::consts::FRAC_PI_2.cos();
        let s = std::f32::consts::FRAC_PI_2.sin();
        let expected = Matrix3::from_array(&[c, s, 0.0, -s, c, 0.0, 0.0, 0.0, 1.0]);
        assert_close(&n, &expected);

        // rotation * non-uniform scale: M = R*S, normal = R * S^-1
        // R = rotZ90, S = diag(2,1,1) -> normal = [0,-1,0; 0.5,0,0; 0,0,1]
        let q =
            Quaternion::from_axis_angle(&Vector3::new(0.0, 0.0, 1.0), std::f32::consts::FRAC_PI_2);
        let m4 = Matrix4::compose(
            &Vector3::new(0.0, 0.0, 0.0),
            &q,
            &Vector3::new(2.0, 1.0, 1.0),
        );
        let mut n = Matrix3::new();
        n.get_normal_matrix(&m4);
        let expected = Matrix3::from_array(&[0.0, 0.5, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
        assert_close(&n, &expected);
    }

    #[test]
    fn matrix3_set_uv_transform() {
        // identity-ish case: no rotation, no center, no offset -> diag(sx, sy, 1)
        let mut m = Matrix3::new();
        m.set_uv_transform(0.0, 0.0, 3.0, 4.0, 0.0, 0.0, 0.0);
        assert_eq!(m.elements, [3.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 1.0]);

        // offset only
        let mut m = Matrix3::new();
        m.set_uv_transform(1.0, 2.0, 1.0, 1.0, 0.0, 0.0, 0.0);
        assert_eq!(m.elements, [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 2.0, 1.0]);

        // full transform, computed with the exact JS formula
        let tx = 1.0f32;
        let ty = 2.0f32;
        let sx = 3.0f32;
        let sy = 4.0f32;
        let rotation = std::f32::consts::FRAC_PI_2;
        let cx = 5.0f32;
        let cy = 6.0f32;
        let c = rotation.cos();
        let s = rotation.sin();
        let mut m = Matrix3::new();
        m.set_uv_transform(tx, ty, sx, sy, rotation, cx, cy);
        let expected = Matrix3::from_array(&[
            sx * c,
            -sy * s,
            0.0,
            sx * s,
            sy * c,
            0.0,
            -sx * (c * cx + s * cy) + cx + tx,
            -sy * (-s * cx + c * cy) + cy + ty,
            1.0,
        ]);
        assert_close(&m, &expected);

        // 90deg rotation about the origin with unit repeat: the UV transform
        // matrix is [c,s; -s,c] (transpose of makeRotation), so (1,0) -> (0,-1)
        let mut m = Matrix3::new();
        m.set_uv_transform(0.0, 0.0, 1.0, 1.0, std::f32::consts::FRAC_PI_2, 0.0, 0.0);
        let v = m.apply_to_vector3(&Vector3::new(1.0, 0.0, 0.0));
        assert!(close(v.x, 0.0) && close(v.y, -1.0));
    }

    #[test]
    fn matrix3_extract_basis() {
        let m = Matrix3::from_array(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        let mut x = Vector3::new(0.0, 0.0, 0.0);
        let mut y = Vector3::new(0.0, 0.0, 0.0);
        let mut z = Vector3::new(0.0, 0.0, 0.0);
        m.extract_basis(&mut x, &mut y, &mut z);
        assert_eq!(x, Vector3::new(1.0, 2.0, 3.0));
        assert_eq!(y, Vector3::new(4.0, 5.0, 6.0));
        assert_eq!(z, Vector3::new(7.0, 8.0, 9.0));
    }

    #[test]
    fn matrix3_apply_to_vector3() {
        // 90deg Z rotation maps X -> Y
        let m = Matrix3::make_rotation(std::f32::consts::FRAC_PI_2);
        let v = m.apply_to_vector3(&Vector3::new(1.0, 0.0, 0.0));
        assert!(close(v.x, 0.0) && close(v.y, 1.0) && close(v.z, 0.0));

        // scale(2,3) maps (1,1) -> (2,3)
        let m = Matrix3::make_scale(2.0, 3.0);
        let v = m.apply_to_vector3(&Vector3::new(1.0, 1.0, 0.0));
        assert!(close(v.x, 2.0) && close(v.y, 3.0) && close(v.z, 0.0));
    }

    #[test]
    fn matrix3_transform_direction() {
        let m = Matrix3::make_scale(2.0, 3.0);
        let v = m.transform_direction(&Vector3::new(1.0, 0.0, 0.0));
        // scaled to (2,0,0) then normalized back to (1,0,0)
        assert!(close(v.x, 1.0) && close(v.y, 0.0) && close(v.z, 0.0));
        assert!(close(len3(v), 1.0));

        // zero vector stays zero (no NaN)
        let v = m.transform_direction(&Vector3::new(0.0, 0.0, 0.0));
        assert_eq!(v, Vector3::new(0.0, 0.0, 0.0));
    }

    #[test]
    fn matrix3_normalize() {
        let mut m = Matrix3::make_scale(2.0, 3.0);
        m.normalize();
        assert_eq!(m, Matrix3::IDENTITY);

        // zero columns are left unchanged (no NaN)
        let mut m = Matrix3::from_array(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
        m.normalize();
        assert_eq!(m.elements, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn matrix3_deprecated_scale_rotate_translate() {
        // scale() premultiplies by makeScale
        let mut m = Matrix3::IDENTITY;
        m.scale(2.0, 3.0);
        assert_eq!(m, Matrix3::make_scale(2.0, 3.0));

        // rotate() premultiplies by makeRotation(-theta)
        let mut m = Matrix3::IDENTITY;
        m.rotate(std::f32::consts::FRAC_PI_2);
        assert_close(&m, &Matrix3::make_rotation(-std::f32::consts::FRAC_PI_2));

        // translate() premultiplies by makeTranslation
        let mut m = Matrix3::IDENTITY;
        m.translate(1.0, 2.0);
        assert_eq!(m, Matrix3::make_translation(1.0, 2.0));

        // scale() premultiplies by makeScale: m = S * R
        let mut m = Matrix3::make_rotation(std::f32::consts::FRAC_PI_2);
        m.scale(2.0, 1.0);
        let mut expected = Matrix3::make_rotation(std::f32::consts::FRAC_PI_2);
        expected.premultiply(&Matrix3::make_scale(2.0, 1.0));
        assert_close(&m, &expected);
    }

    #[test]
    fn matrix3_make_translation_rotation_scale() {
        let t = Matrix3::make_translation(1.0, 2.0);
        assert_eq!(t.elements, [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 2.0, 1.0]);
        let tv = Matrix3::make_translation_vector(&Vector2::new(3.0, 4.0));
        assert_eq!(tv, Matrix3::make_translation(3.0, 4.0));

        let r = Matrix3::make_rotation(0.0);
        assert_eq!(r, Matrix3::IDENTITY);

        let s = Matrix3::make_scale(2.0, 3.0);
        assert_eq!(s.elements, [2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn matrix3_equals() {
        let a = Matrix3::from_array(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        let b = Matrix3::from_array(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        let c = Matrix3::from_array(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0]);
        assert!(a.equals(&b));
        assert!(!a.equals(&c));
        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn matrix3_from_to_array() {
        let original = Matrix3::from_array(&[1.5, -2.0, 3.25, 4.0, 5.5, 6.0, 7.0, 8.0, 9.0]);
        let a = original.to_array();
        assert_eq!(a, original.elements);
        assert_eq!(Matrix3::from_array(&a), original);
        assert_eq!(Matrix3::from_slice(&a), original);

        let data = [99.0f32, 1.5, -2.0, 3.25, 4.0, 5.5, 6.0, 7.0, 8.0, 9.0, 99.0];
        assert_eq!(Matrix3::from_array_with_offset(&data, 1), original);

        let mut out = [7.0f32; 12];
        original.copy_into(&mut out, 3);
        let mut expected = [7.0f32; 12];
        expected[3..12].copy_from_slice(&original.elements);
        assert_eq!(out, expected);
    }

    #[test]
    fn matrix3_glam_roundtrip() {
        let m = Matrix3::from_array(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        let g: glam::Mat3 = m.into();
        let back: Matrix3 = g.into();
        assert_eq!(back, m);
        let g2 = glam::Mat3::from_cols_array(&m.elements);
        assert_eq!(g, g2);
    }

    #[test]
    fn matrix3_glam_multiply_parity() {
        let a = Matrix3::from_array(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0]);
        let b = Matrix3::from_array(&[0.5, -1.0, 2.0, 3.0, 0.25, -2.0, -1.0, 4.0, 0.5]);

        let mut ab = Matrix3::new();
        ab.multiply_matrices(&a, &b);
        let ga: glam::Mat3 = a.into();
        let gb: glam::Mat3 = b.into();
        let gab: glam::Mat3 = ga * gb;
        let expected = Matrix3::from(gab);
        for i in 0..9 {
            let scale = ab.elements[i]
                .abs()
                .max(expected.elements[i].abs())
                .max(1.0);
            assert!(
                (ab.elements[i] - expected.elements[i]).abs() <= 1e-5 * scale,
                "element {i} differs: {ab:?} vs {expected:?}"
            );
        }

        // determinant parity
        let det = a.determinant();
        let gdet = ga.determinant();
        assert!(
            (det - gdet).abs() <= 1e-4 * gdet.abs(),
            "det {det} vs {gdet}"
        );

        // invert parity
        let mut inv = a;
        inv.invert();
        let ginv = ga.inverse();
        let expected = Matrix3::from(ginv);
        for i in 0..9 {
            let scale = inv.elements[i]
                .abs()
                .max(expected.elements[i].abs())
                .max(1.0);
            assert!(
                (inv.elements[i] - expected.elements[i]).abs() <= 1e-4 * scale,
                "inv element {i} differs"
            );
        }
    }

    #[test]
    fn matrix3_pod_layout() {
        use std::mem::size_of;
        assert_eq!(size_of::<Matrix3>(), 36);
        assert_eq!(size_of::<Matrix3>(), size_of::<[f32; 9]>());
        let z = Matrix3::zeroed();
        assert_eq!(z.elements, [0.0; 9]);
        let bytes = bytemuck::bytes_of(&Matrix3::IDENTITY);
        assert_eq!(bytes.len(), 36);
    }

    #[test]
    fn matrix3_zeroed_and_default_are_distinct() {
        assert_eq!(Matrix3::default(), Matrix3::IDENTITY);
        assert_eq!(Matrix3::zeroed().elements, [0.0; 9]);
    }
}
