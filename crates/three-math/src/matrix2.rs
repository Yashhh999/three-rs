//! 2x2 matrix — a 1:1 Rust port of Three.js r188 `Matrix2`.
//!
//! Upstream reference:
//! [`Matrix2.js`](https://github.com/mrdoob/three.js/blob/dev/src/math/Matrix2.js).
//!
//! # A note on row-major and column-major ordering
//!
//! The constructor and [`Matrix2::set`] take arguments in **row-major** order,
//! while internally the values are stored in [`Matrix2::elements`] in
//! **column-major** order:
//!
//! ```text
//! m.set( 11, 12,
//!        21, 22 );
//! // elements == [ 11, 21, 12, 22 ]
//! ```
//!
//! Like every mathematical value type in this crate, `Matrix2` is
//! `#[repr(C)]`, `Copy`, [`bytemuck::Pod`] and [`bytemuck::Zeroable`] so it
//! can be uploaded to the GPU zero-copy.
//!
//! # bytemuck derives
//!
//! The frozen workspace manifest enables `bytemuck` without its `derive`
//! feature, so the `Pod`/`Zeroable` derive macros are unavailable. This module
//! therefore writes the two impls out by hand (they are exactly what
//! `#[derive(Pod, Zeroable)]` would generate) and opts out of the
//! workspace-level `unsafe_code` deny for that purpose only. If the manifest
//! gains the `derive` feature, the manual impls can be replaced by derives.

// The `Pod`/`Zeroable` impls below are the manual equivalent of
// `#[derive(Pod, Zeroable)]`; see the SAFETY comment on each impl.
#![allow(unsafe_code)]

use bytemuck::{Pod, Zeroable};

/// A 2x2 matrix stored in column-major order.
///
/// The default value is the identity matrix, matching the Three.js
/// constructor `new Matrix2()`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Matrix2 {
    /// Column-major elements: `[m11, m21, m12, m22]`.
    pub elements: [f32; 4],
}

// SAFETY: `Matrix2` is `#[repr(C)]`, `Copy`, `'static`, has no padding and
// contains a single `[f32; 4]` field. `f32` is `Zeroable` (an all-zero bit
// pattern is the valid value `0.0`), so an all-zero byte pattern is a valid
// `Matrix2`. This is precisely the contract of `bytemuck::Zeroable`.
unsafe impl Zeroable for Matrix2 {}

// SAFETY: `Matrix2` is `#[repr(C)]`, `Copy`, `'static`, has no padding, and
// every field (`[f32; 4]`) is `Pod`. This is precisely the contract of
// `bytemuck::Pod`.
unsafe impl Pod for Matrix2 {}

impl Matrix2 {
    /// The 2x2 identity matrix.
    pub const IDENTITY: Self = Self {
        elements: [1.0, 0.0, 0.0, 1.0],
    };

    /// Creates a new identity matrix, matching `new Matrix2()` with no
    /// arguments.
    pub const fn new() -> Self {
        Self::IDENTITY
    }

    /// Creates a new identity matrix.
    ///
    /// This is the associated-function form of the Three.js `identity()`
    /// method (which mutates in JS); use [`Matrix2::set_identity`] for the
    /// mutating form.
    pub const fn identity() -> Self {
        Self::IDENTITY
    }

    /// Sets this matrix to the 2x2 identity matrix.
    ///
    /// Three.js parity: `m.identity()`.
    pub fn set_identity(&mut self) {
        self.elements = Self::IDENTITY.elements;
    }

    /// Sets the elements of the matrix.
    ///
    /// The arguments are in **row-major** order; the storage is column-major.
    /// Three.js parity: `m.set(n11, n12, n21, n22)`.
    pub fn set(&mut self, n11: f32, n12: f32, n21: f32, n22: f32) {
        let te = &mut self.elements;
        te[0] = n11;
        te[2] = n12;
        te[1] = n21;
        te[3] = n22;
    }

    /// Creates a matrix from row-major arguments.
    ///
    /// Convenience constructor: `Matrix2::new().set(n11, n12, n21, n22)`.
    pub const fn from_row_major(n11: f32, n12: f32, n21: f32, n22: f32) -> Self {
        Self {
            elements: [n11, n21, n12, n22],
        }
    }

    /// Sets the elements of the matrix from the given array.
    ///
    /// The array holds the elements in **column-major** order (Three.js
    /// `fromArray(array, offset = 0)`). Panics if the slice is shorter than
    /// 4 elements.
    pub fn from_array(array: &[f32]) -> Self {
        Self::from_array_with_offset(array, 0)
    }

    /// Alias of [`Matrix2::from_array`].
    pub fn from_slice(array: &[f32]) -> Self {
        Self::from_array(array)
    }

    /// Sets the elements of the matrix from the given array starting at
    /// `offset` (Three.js `fromArray(array, offset)`).
    ///
    /// Panics if the slice is shorter than `offset + 4`.
    pub fn from_array_with_offset(array: &[f32], offset: usize) -> Self {
        assert!(
            array.len() >= offset + 4,
            "Matrix2::from_array_with_offset: slice too short (need {0}, got {1})",
            offset + 4,
            array.len()
        );
        let mut m = Self::IDENTITY;
        m.elements.copy_from_slice(&array[offset..offset + 4]);
        m
    }

    /// Writes the elements of this matrix in column-major order.
    pub fn to_array(&self) -> [f32; 4] {
        self.elements
    }

    /// Copies the elements of this matrix into `out` starting at `offset`
    /// (Three.js `toArray(array, offset)`).
    ///
    /// Panics if `out` is shorter than `offset + 4`.
    pub fn copy_into(&self, out: &mut [f32], offset: usize) {
        assert!(
            out.len() >= offset + 4,
            "Matrix2::copy_into: slice too short (need {0}, got {1})",
            offset + 4,
            out.len()
        );
        out[offset..offset + 4].copy_from_slice(&self.elements);
    }

    /// Returns `true` if this matrix is equal to the given one.
    ///
    /// Three.js parity: `m.equals(matrix)` — exact component-wise comparison
    /// (`===` in JS, `==` on `f32` here; `NaN != NaN` in both).
    #[allow(clippy::float_cmp)]
    pub fn equals(&self, matrix: &Matrix2) -> bool {
        self.elements == matrix.elements
    }
}

impl Default for Matrix2 {
    /// The identity matrix, matching `new Matrix2()`.
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl From<Matrix2> for glam::Mat2 {
    /// Converts a `Matrix2` into a `glam::Mat2` (both are column-major).
    fn from(m: Matrix2) -> Self {
        glam::Mat2::from_cols_array(&m.elements)
    }
}

impl From<glam::Mat2> for Matrix2 {
    /// Converts a `glam::Mat2` into a `Matrix2` (both are column-major).
    fn from(m: glam::Mat2) -> Self {
        Self {
            elements: m.to_cols_array(),
        }
    }
}

#[cfg(test)]
mod tests {
    // Exact `f32` comparisons are intentional in these tests: the expected
    // values are small integers / exact binary fractions, and JS-parity
    // `equals` is defined as an exact comparison.
    #![allow(clippy::float_cmp)]

    use super::*;

    /// Helper: float comparison with a 1e-6 tolerance.
    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() <= 1e-6
    }

    #[test]
    fn matrix2_identity_elements() {
        let m = Matrix2::new();
        assert_eq!(m.elements, [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(m, Matrix2::IDENTITY);
        assert_eq!(m, Matrix2::default());
        assert_eq!(Matrix2::identity(), Matrix2::IDENTITY);
    }

    #[test]
    fn matrix2_set_row_major_storage() {
        // JS: m.set(11, 12, 21, 22) -> elements [11, 21, 12, 22]
        let mut m = Matrix2::new();
        m.set(11.0, 12.0, 21.0, 22.0);
        assert_eq!(m.elements, [11.0, 21.0, 12.0, 22.0]);

        let m2 = Matrix2::from_row_major(11.0, 12.0, 21.0, 22.0);
        assert_eq!(m, m2);
    }

    #[test]
    fn matrix2_set_identity() {
        let mut m = Matrix2::from_row_major(1.0, 2.0, 3.0, 4.0);
        m.set_identity();
        assert_eq!(m.elements, [1.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn matrix2_from_to_array_roundtrip() {
        let original = Matrix2::from_row_major(1.5, -2.0, 3.25, 4.0);
        let a = original.to_array();
        assert_eq!(a, [1.5, 3.25, -2.0, 4.0]);
        let back = Matrix2::from_array(&a);
        assert_eq!(back, original);
        // from_slice is an alias
        assert_eq!(Matrix2::from_slice(&a), original);
    }

    #[test]
    fn matrix2_from_array_with_offset() {
        // padding, then column-major [11, 21, 12, 22], then padding
        let data = [99.0, 11.0, 21.0, 12.0, 22.0, 99.0];
        let m = Matrix2::from_array_with_offset(&data, 1);
        assert_eq!(m, Matrix2::from_row_major(11.0, 12.0, 21.0, 22.0));
    }

    #[test]
    fn matrix2_copy_into() {
        let m = Matrix2::from_row_major(1.0, 2.0, 3.0, 4.0);
        let mut out = [7.0f32; 8];
        m.copy_into(&mut out, 2);
        assert_eq!(out, [7.0, 7.0, 1.0, 3.0, 2.0, 4.0, 7.0, 7.0]);
    }

    #[test]
    fn matrix2_equals() {
        let a = Matrix2::from_row_major(1.0, 2.0, 3.0, 4.0);
        let b = Matrix2::from_row_major(1.0, 2.0, 3.0, 4.0);
        let c = Matrix2::from_row_major(1.0, 2.0, 3.0, 5.0);
        assert!(a.equals(&b));
        assert!(!a.equals(&c));
        // PartialEq is exact, like JS ===
        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn matrix2_glam_roundtrip() {
        let m = Matrix2::from_row_major(1.0, 2.0, 3.0, 4.0);
        let g: glam::Mat2 = m.into();
        let back: Matrix2 = g.into();
        assert_eq!(back, m);
        let g2 = glam::Mat2::from_cols_array(&[1.0, 3.0, 2.0, 4.0]);
        assert_eq!(g, g2);
    }

    #[test]
    fn matrix2_pod_layout() {
        use std::mem::size_of;
        assert_eq!(size_of::<Matrix2>(), 16);
        assert_eq!(size_of::<Matrix2>(), size_of::<[f32; 4]>());
        // Zeroable: all-zero bit pattern is valid
        let z = Matrix2::zeroed();
        assert_eq!(z.elements, [0.0; 4]);
        // Pod: plain old data, no padding
        let bytes = bytemuck::bytes_of(&Matrix2::IDENTITY);
        assert_eq!(bytes.len(), 16);
    }

    #[test]
    fn matrix2_zeroed_and_default_are_distinct() {
        // Default is identity (JS constructor), Zeroable is all zeros.
        assert_eq!(Matrix2::default().elements, [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(Matrix2::zeroed().elements, [0.0; 4]);
    }

    #[test]
    fn matrix2_close_helper_sanity() {
        // Guard for the shared tolerance helper.
        assert!(close(1.0, 1.0 + 1e-7));
        assert!(!close(1.0, 1.0 + 1e-3));
    }
}
