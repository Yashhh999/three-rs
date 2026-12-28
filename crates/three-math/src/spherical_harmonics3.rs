//! Third-order spherical harmonics — 1:1 port of three.js r188
//! [`SphericalHarmonics3.js`](https://github.com/mrdoob/three.js/blob/dev/src/math/SphericalHarmonics3.js).
#![allow(clippy::unreadable_literal)] // upstream SH constants must be copied verbatim
//!
//! Represents a third-order spherical harmonics (SH). Light probes use this
//! class to encode lighting information.
//!
//! * Primary reference: <https://graphics.stanford.edu/papers/envmap/envmap.pdf>
//! * Secondary reference: <https://www.ppsloan.org/publications/StupidSH36.pdf>
//!
//! ```
//! use three_math::{SphericalHarmonics3, Vector3};
//!
//! let sh = SphericalHarmonics3::new();
//! let mut target = Vector3::new(0.0, 0.0, 0.0);
//! let _ = sh.get_at(&Vector3::new(0.0, 1.0, 0.0), &mut target);
//! assert_eq!(target, Vector3::new(0.0, 0.0, 0.0));
//! ```

use bytemuck::{Pod, Zeroable};

use crate::vector3::Vector3;

/// The number of SH coefficients (9 for third order).
pub const COEFFICIENT_COUNT: usize = 9;

/// Third-order spherical harmonics with 9 RGB coefficients.
///
/// The coefficients are stored inline as a `[[Vector3]; 9]` array so the whole
/// type is a `#[repr(C)]` value that can be uploaded to the GPU.
#[derive(Clone, Copy, PartialEq, Debug)]
#[repr(C)]
pub struct SphericalHarmonics3 {
    /// The 9 SH coefficients.
    pub coefficients: [Vector3; COEFFICIENT_COUNT],
}

// SAFETY: `SphericalHarmonics3` is `#[repr(C)]` with a single
// `[Vector3; 9]` field (108 bytes, no padding) and every bit pattern is a
// valid value.
#[expect(unsafe_code)] // workspace denies `unsafe_code`; this is a documented Pod impl
unsafe impl Pod for SphericalHarmonics3 {}

// SAFETY: The all-zero bit pattern is 9 zero `Vector3` coefficients, a valid
// value.
#[expect(unsafe_code)] // workspace denies `unsafe_code`; this is a documented Zeroable impl
unsafe impl Zeroable for SphericalHarmonics3 {}

impl Default for SphericalHarmonics3 {
    fn default() -> Self {
        Self {
            coefficients: [Vector3::ZERO; COEFFICIENT_COUNT],
        }
    }
}

impl SphericalHarmonics3 {
    /// Constructs a new spherical harmonics with all coefficients set to zero.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the given SH coefficients by copying the values.
    pub fn set(&mut self, coefficients: &[Vector3; COEFFICIENT_COUNT]) -> &mut Self {
        self.coefficients = *coefficients;
        self
    }

    /// Sets all SH coefficients to `0`.
    pub fn zero(&mut self) -> &mut Self {
        self.coefficients = [Vector3::ZERO; COEFFICIENT_COUNT];
        self
    }

    /// Returns the radiance in the direction of the given normal.
    ///
    /// `normal` is assumed to be unit length.
    pub fn get_at<'a>(&self, normal: &Vector3, target: &'a mut Vector3) -> &'a mut Vector3 {
        let x = normal.x;
        let y = normal.y;
        let z = normal.z;
        let coeff = &self.coefficients;

        // band 0
        let mut result = coeff[0].multiply_scalar(0.282095);

        // band 1
        result = result.add_scaled_vector(&coeff[1], 0.488603 * y);
        result = result.add_scaled_vector(&coeff[2], 0.488603 * z);
        result = result.add_scaled_vector(&coeff[3], 0.488603 * x);

        // band 2
        result = result.add_scaled_vector(&coeff[4], 1.092548 * (x * y));
        result = result.add_scaled_vector(&coeff[5], 1.092548 * (y * z));
        result = result.add_scaled_vector(&coeff[6], 0.315392 * (3.0 * z * z - 1.0));
        result = result.add_scaled_vector(&coeff[7], 1.092548 * (x * z));
        result = result.add_scaled_vector(&coeff[8], 0.546274 * (x * x - y * y));

        *target = result;
        target
    }

    /// Returns the irradiance (radiance convolved with a cosine lobe) in the
    /// direction of the given normal.
    ///
    /// `normal` is assumed to be unit length.
    pub fn get_irradiance_at<'a>(
        &self,
        normal: &Vector3,
        target: &'a mut Vector3,
    ) -> &'a mut Vector3 {
        let x = normal.x;
        let y = normal.y;
        let z = normal.z;
        let coeff = &self.coefficients;

        // band 0
        let mut result = coeff[0].multiply_scalar(0.886227); // π * 0.282095

        // band 1
        result = result.add_scaled_vector(&coeff[1], 2.0 * 0.511664 * y); // (2π/3) * 0.488603
        result = result.add_scaled_vector(&coeff[2], 2.0 * 0.511664 * z);
        result = result.add_scaled_vector(&coeff[3], 2.0 * 0.511664 * x);

        // band 2
        result = result.add_scaled_vector(&coeff[4], 2.0 * 0.429043 * x * y); // (π/4) * 1.092548
        result = result.add_scaled_vector(&coeff[5], 2.0 * 0.429043 * y * z);
        result = result.add_scaled_vector(&coeff[6], 0.743125 * z * z - 0.247708); // (π/4) * 0.315392 * 3
        result = result.add_scaled_vector(&coeff[7], 2.0 * 0.429043 * x * z);
        result = result.add_scaled_vector(&coeff[8], 0.429043 * (x * x - y * y)); // (π/4) * 0.546274

        *target = result;
        target
    }

    /// Adds the given SH to this instance.
    pub fn add(&mut self, sh: &SphericalHarmonics3) -> &mut Self {
        for (dst, src) in self.coefficients.iter_mut().zip(&sh.coefficients) {
            *dst = (*dst).add(src);
        }
        self
    }

    /// A convenience method for performing [`SphericalHarmonics3::add`] and
    /// [`SphericalHarmonics3::scale`] at once.
    pub fn add_scaled_sh(&mut self, sh: &SphericalHarmonics3, s: f32) -> &mut Self {
        for (dst, src) in self.coefficients.iter_mut().zip(&sh.coefficients) {
            *dst = (*dst).add_scaled_vector(src, s);
        }
        self
    }

    /// Scales this SH by the given scale factor.
    pub fn scale(&mut self, s: f32) -> &mut Self {
        for coefficient in &mut self.coefficients {
            *coefficient = (*coefficient).multiply_scalar(s);
        }
        self
    }

    /// Linearly interpolates between the given SH and this instance by the
    /// given `alpha` factor.
    pub fn lerp(&mut self, sh: &SphericalHarmonics3, alpha: f32) -> &mut Self {
        for (dst, src) in self.coefficients.iter_mut().zip(&sh.coefficients) {
            *dst = (*dst).lerp(src, alpha);
        }
        self
    }

    /// Returns `true` if this spherical harmonics is equal to `sh`.
    #[must_use]
    pub fn equals(&self, sh: &SphericalHarmonics3) -> bool {
        self.coefficients
            .iter()
            .zip(&sh.coefficients)
            .all(|(a, b)| a.equals(b))
    }

    /// Copies the values of `sh` into this instance.
    pub fn copy(&mut self, sh: &SphericalHarmonics3) -> &mut Self {
        self.set(&sh.coefficients)
    }

    /// Returns a new spherical harmonics with copied values from this instance.
    #[must_use]
    pub fn clone(&self) -> Self {
        *self
    }

    /// Sets the SH coefficients of this instance from the given flat array.
    ///
    /// The coefficients are laid out as 9 consecutive RGB triples starting at
    /// `offset`.
    pub fn from_array(&mut self, array: &[f32], offset: usize) -> &mut Self {
        for (i, coefficient) in self.coefficients.iter_mut().enumerate() {
            let base = offset + (i * 3);
            *coefficient = Vector3::new(
                array.get(base).copied().unwrap_or(0.0),
                array.get(base + 1).copied().unwrap_or(0.0),
                array.get(base + 2).copied().unwrap_or(0.0),
            );
        }
        self
    }

    /// Returns the flat SH coefficients (27 numbers) as an array.
    #[must_use]
    pub fn to_array(&self) -> [f32; COEFFICIENT_COUNT * 3] {
        let mut array = [0.0; COEFFICIENT_COUNT * 3];
        for (i, coefficient) in self.coefficients.iter().enumerate() {
            let base = i * 3;
            array[base] = coefficient.x;
            array[base + 1] = coefficient.y;
            array[base + 2] = coefficient.z;
        }
        array
    }

    /// Computes the SH basis for the given normal vector.
    ///
    /// `normal` is assumed to be unit length. `sh_basis` must hold at least 9
    /// elements; shorter slices are left untouched.
    pub fn get_basis_at(normal: &Vector3, sh_basis: &mut [f32]) {
        if sh_basis.len() < COEFFICIENT_COUNT {
            return;
        }

        let x = normal.x;
        let y = normal.y;
        let z = normal.z;

        // band 0
        sh_basis[0] = 0.282095;

        // band 1
        sh_basis[1] = 0.488603 * y;
        sh_basis[2] = 0.488603 * z;
        sh_basis[3] = 0.488603 * x;

        // band 2
        sh_basis[4] = 1.092548 * x * y;
        sh_basis[5] = 1.092548 * y * z;
        sh_basis[6] = 0.315392 * (3.0 * z * z - 1.0);
        sh_basis[7] = 1.092548 * x * z;
        sh_basis[8] = 0.546274 * (x * x - y * y);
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

    fn assert_vec_close(v: &Vector3, expected: [f32; 3]) {
        assert_close(v.x, expected[0]);
        assert_close(v.y, expected[1]);
        assert_close(v.z, expected[2]);
    }

    /// Builds the coefficient set used by the hard-coded three.js cases:
    /// `coefficients[i] = ((i+1)*0.1, (i+2)*0.2, (i+3)*0.3)`.
    fn test_sh() -> SphericalHarmonics3 {
        let mut sh = SphericalHarmonics3::new();
        for (i, coefficient) in sh.coefficients.iter_mut().enumerate() {
            *coefficient = Vector3::new(
                (i as f32 + 1.0) * 0.1,
                (i as f32 + 2.0) * 0.2,
                (i as f32 + 3.0) * 0.3,
            );
        }
        sh
    }

    #[test]
    fn spherical_harmonics3_add_scale() {
        let sh = test_sh();
        let mut sh2 = sh;
        let _ = sh2.copy(&sh).add_scaled_sh(&sh, 2.5);

        // Hard-coded three.js result of copy(sh).addScaledSH(sh, 2.5).
        let expected: [[f32; 3]; 9] = [
            [0.35, 1.4, 3.15],
            [0.7, 2.1, 4.2],
            [1.05, 2.8, 5.25],
            [1.4, 3.5, 6.3],
            [1.75, 4.2, 7.35],
            [2.1, 4.9, 8.4],
            [2.45, 5.6, 9.45],
            [2.8, 6.3, 10.5],
            [3.15, 7.0, 11.55],
        ];
        for (coefficient, expected) in sh2.coefficients.iter().zip(expected) {
            assert_vec_close(coefficient, expected);
        }

        // scale(3)
        let mut scaled = sh;
        let _ = scaled.scale(3.0);
        let expected_scaled: [[f32; 3]; 9] = [
            [0.3, 1.2, 2.7],
            [0.6, 1.8, 3.6],
            [0.9, 2.4, 4.5],
            [1.2, 3.0, 5.4],
            [1.5, 3.6, 6.3],
            [1.8, 4.2, 7.2],
            [2.1, 4.8, 8.1],
            [2.4, 5.4, 9.0],
            [2.7, 6.0, 9.9],
        ];
        for (coefficient, expected) in scaled.coefficients.iter().zip(expected_scaled) {
            assert_vec_close(coefficient, expected);
        }

        // lerp(sh2, 0.25)
        let mut lerped = sh;
        let _ = lerped.lerp(&sh2, 0.25);
        let expected_lerp: [[f32; 3]; 9] = [
            [0.1625, 0.65, 1.4625],
            [0.325, 0.975, 1.95],
            [0.4875, 1.3, 2.4375],
            [0.65, 1.625, 2.925],
            [0.8125, 1.95, 3.4125],
            [0.975, 2.275, 3.9],
            [1.1375, 2.6, 4.3875],
            [1.3, 2.925, 4.875],
            [1.4625, 3.25, 5.3625],
        ];
        for (coefficient, expected) in lerped.coefficients.iter().zip(expected_lerp) {
            assert_vec_close(coefficient, expected);
        }
    }

    #[test]
    fn spherical_harmonics3_get_at() {
        let sh = test_sh();

        // Hard-coded three.js r188 getAt / getIrradianceAt / getBasisAt values.
        let cases: [([f32; 3], [f32; 3], [f32; 3], [f32; 9]); 5] = [
            (
                [1.0, 0.0, 0.0],
                [0.4945229, 1.1893618, 2.0845167],
                [0.710697, 1.839572, 3.386625],
                [
                    0.282095, 0.0, 0.0, 0.488603, 0.0, 0.0, -0.315392, 0.0, 0.546274,
                ],
            ),
            (
                [0.0, 1.0, 0.0],
                [-0.5864909, -1.1911754, -1.8140535],
                [-0.266246, -0.2859312, -0.0590556],
                [
                    0.282095, 0.488603, 0.0, 0.0, 0.0, 0.0, -0.315392, 0.0, -0.546274,
                ],
            ),
            (
                [0.0, 0.0, 1.0],
                [0.6163392, 1.5129748, 2.6899068],
                [0.742413, 1.9658204, 3.6702222],
                [0.282095, 0.0, 0.488603, 0.0, 0.0, 0.0, 0.630784, 0.0, 0.0],
            ),
            (
                [0.3, 0.8, 0.52],
                [0.469086244, 1.258230285, 2.367432122],
                [0.713688082, 2.018865664, 3.915532744],
                [
                    0.282095,
                    0.390804247,
                    0.254022761,
                    0.146551593,
                    0.262106677,
                    0.454318241,
                    -0.059648307,
                    0.17036934,
                    -0.300330568,
                ],
            ),
            (
                [-0.5, 0.25, 0.75],
                [0.065585965, 0.243770187, 0.534552668],
                [0.169258702, 0.628259912, 1.37700363],
                [
                    0.282095,
                    0.130584645,
                    0.391753934,
                    -0.261169289,
                    -0.156078286,
                    0.234117429,
                    0.292864,
                    -0.468234857,
                    0.117058714,
                ],
            ),
        ];

        for (input, at, irr, basis) in cases {
            let normal = Vector3::new(input[0], input[1], input[2]).normalize();
            let mut target = Vector3::ZERO;
            let _ = sh.get_at(&normal, &mut target);
            assert_vec_close(&target, at);

            let mut target = Vector3::ZERO;
            let _ = sh.get_irradiance_at(&normal, &mut target);
            assert_vec_close(&target, irr);

            let mut sh_basis = [0.0; 9];
            SphericalHarmonics3::get_basis_at(&normal, &mut sh_basis);
            for (a, b) in sh_basis.iter().zip(basis) {
                assert_close(*a, b);
            }
        }
    }

    #[test]
    fn spherical_harmonics3_from_to_array() {
        let sh = test_sh();
        let flat = sh.to_array();
        let expected: [f32; 27] = [
            0.1, 0.4, 0.9, 0.2, 0.6, 1.2, 0.3, 0.8, 1.5, 0.4, 1.0, 1.8, 0.5, 1.2, 2.1, 0.6, 1.4,
            2.4, 0.7, 1.6, 2.7, 0.8, 1.8, 3.0, 0.9, 2.0, 3.3,
        ];
        for (a, b) in flat.iter().zip(expected) {
            assert_close(*a, b);
        }

        let mut roundtrip = SphericalHarmonics3::new();
        let _ = roundtrip.from_array(&flat, 0);
        assert!(roundtrip.equals(&sh));

        // Offset support.
        let mut padded = vec![42.0; 30];
        padded[3..30].copy_from_slice(&flat);
        let mut offset = SphericalHarmonics3::new();
        let _ = offset.from_array(&padded, 3);
        assert!(offset.equals(&sh));

        // Short arrays are padded with zeros.
        let mut short = SphericalHarmonics3::new();
        let _ = short.from_array(&[1.0, 2.0], 0);
        assert_eq!(short.coefficients[0], Vector3::new(1.0, 2.0, 0.0));
        assert_eq!(short.coefficients[8], Vector3::ZERO);
    }

    #[test]
    fn spherical_harmonics3_set_zero_copy_equals() {
        let sh = test_sh();

        let mut zero = sh;
        let _ = zero.zero();
        assert!(zero.coefficients.iter().all(|c| *c == Vector3::ZERO));

        let mut copy = SphericalHarmonics3::new();
        let _ = copy.set(&sh.coefficients);
        assert!(copy.equals(&sh));
        assert!(copy.equals(&copy));

        let mut copy2 = SphericalHarmonics3::new();
        let _ = copy2.copy(&sh);
        assert!(copy2.equals(&sh));

        let mut added = sh;
        let _ = added.add(&sh);
        for (a, b) in added.coefficients.iter().zip(&sh.coefficients) {
            assert_vec_close(a, [b.x * 2.0, b.y * 2.0, b.z * 2.0]);
        }

        let mut negated = sh;
        let _ = negated.add_scaled_sh(&sh, -1.0);
        assert!(negated.coefficients.iter().all(|c| *c == Vector3::ZERO));

        assert!(!sh.equals(&SphericalHarmonics3::new()));
        assert_eq!(sh.clone(), sh);
    }

    #[test]
    fn spherical_harmonics3_get_basis_at_short_slice() {
        let normal = Vector3::new(0.0, 1.0, 0.0);
        let mut short = [0.0; 4];
        SphericalHarmonics3::get_basis_at(&normal, &mut short);
        assert_eq!(short, [0.0; 4]);
    }

    #[test]
    fn spherical_harmonics3_pod_layout() {
        use std::mem::{align_of, size_of};

        use bytemuck::Zeroable;

        assert_eq!(size_of::<SphericalHarmonics3>(), 108);
        assert_eq!(align_of::<SphericalHarmonics3>(), 4);
        assert_eq!(
            bytemuck::bytes_of(&SphericalHarmonics3::default()).len(),
            108
        );
        let zero = SphericalHarmonics3::zeroed();
        assert!(zero.coefficients.iter().all(|c| *c == Vector3::ZERO));
    }
}
