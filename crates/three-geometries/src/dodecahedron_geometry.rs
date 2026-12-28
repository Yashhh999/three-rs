//! `DodecahedronGeometry` — 1:1 Rust port of Three.js r188
//! [`DodecahedronGeometry.js`](https://github.com/mrdoob/three.js/blob/dev/src/geometries/DodecahedronGeometry.js).
//!
//! A geometry class for representing a dodecahedron. The twenty corners are
//! the 8 cube corners `(±1, ±1, ±1)` plus the 12 golden-ratio points
//! `(0, ±1/φ, ±φ)`, `(±1/φ, ±φ, 0)` and `(±φ, 0, ±1/φ)`, projected onto a
//! sphere of `radius` and subdivided `detail` times by [`PolyhedronGeometry`].
//!
//! Setting `detail` to a value greater than `0` adds vertices, making the
//! result no longer a dodecahedron.

#![allow(clippy::trivially_copy_pass_by_ref)] // JS-style API: `&Vector3` params are idiomatic.
#![allow(clippy::missing_const_for_fn)] // Parity with the JS source is the goal.
#![allow(clippy::float_cmp)] // 1:1 JS parity requires exact comparisons.
#![allow(clippy::chunks_exact_to_as_chunks)] // MSRV 1.85 < slice::as_chunks (1.88); `chunks_exact` is the MSRV-safe idiom.

use std::ops::{Deref, DerefMut};

use crate::BufferGeometry;
use crate::polyhedron_geometry::build_polyhedron;

/// The golden ratio `φ = (1 + √5) / 2`, matching the upstream `t`.
#[inline]
fn golden_ratio() -> f32 {
    (1.0 + 5.0_f32.sqrt()) / 2.0
}

/// The twenty dodecahedron corners, in upstream order.
fn vertices() -> Vec<f32> {
    let t = golden_ratio();
    let r = 1.0 / t;
    vec![
        // (±1, ±1, ±1)
        -1.0, -1.0, -1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0, -1.0, -1.0, 1.0,
        -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, // (0, ±1/φ, ±φ)
        0.0, -r, -t, 0.0, -r, t, 0.0, r, -t, 0.0, r, t, // (±1/φ, ±φ, 0)
        -r, -t, 0.0, -r, t, 0.0, r, -t, 0.0, r, t, 0.0, // (±φ, 0, ±1/φ)
        -t, 0.0, -r, t, 0.0, -r, -t, 0.0, r, t, 0.0, r,
    ]
}

/// The twelve dodecahedron faces (each pentagon triangulated into 3 triangles),
/// in upstream order. 36 triangles = 108 indices.
const INDICES: [u32; 108] = [
    3, 11, 7, 3, 7, 15, 3, 15, 13, 7, 19, 17, 7, 17, 6, 7, 6, 15, 17, 4, 8, 17, 8, 10, 17, 10, 6,
    8, 0, 16, 8, 16, 2, 8, 2, 10, 0, 12, 1, 0, 1, 18, 0, 18, 16, 6, 10, 2, 6, 2, 13, 6, 13, 15, 2,
    16, 18, 2, 18, 3, 2, 3, 13, 18, 1, 9, 18, 9, 11, 18, 11, 3, 4, 14, 12, 4, 12, 0, 4, 0, 8, 11,
    9, 5, 11, 5, 19, 11, 19, 7, 19, 5, 14, 19, 14, 4, 19, 4, 17, 1, 12, 14, 1, 14, 5, 1, 5, 9,
];

/// Parameters for [`DodecahedronGeometry`].
#[derive(Clone, Debug)]
pub struct DodecahedronParameters {
    /// Radius of the dodecahedron.
    pub radius: f32,
    /// Subdivision level. `0` keeps the dodecahedron; higher values add vertices.
    pub detail: u32,
}

impl Default for DodecahedronParameters {
    /// Returns the upstream constructor defaults: `radius = 1`, `detail = 0`.
    fn default() -> Self {
        Self {
            radius: 1.0,
            detail: 0,
        }
    }
}

/// A dodecahedron geometry.
///
/// The generated [`BufferGeometry`] is non-indexed with
/// `36 * (detail + 1)²` triangles (12 pentagonal faces, each triangulated into
/// 3 triangles). `detail == 0` produces flat normals; `detail > 0` produces
/// smooth (radial) normals.
pub struct DodecahedronGeometry {
    /// Constructor parameters (frozen snapshot).
    pub parameters: DodecahedronParameters,
    geometry: BufferGeometry,
}

impl DodecahedronGeometry {
    /// Builds a new dodecahedron geometry from `parameters`.
    #[must_use]
    pub fn new(parameters: DodecahedronParameters) -> Self {
        let vertices = vertices();
        let geometry = build_polyhedron(&vertices, &INDICES, parameters.radius, parameters.detail);
        Self {
            parameters,
            geometry,
        }
    }

    /// Consumes the geometry and returns the underlying [`BufferGeometry`].
    #[must_use]
    pub fn into_buffer_geometry(self) -> BufferGeometry {
        self.geometry
    }
}

impl Default for DodecahedronGeometry {
    /// Returns a geometry built from [`DodecahedronParameters::default`].
    fn default() -> Self {
        Self::new(DodecahedronParameters::default())
    }
}

impl Deref for DodecahedronGeometry {
    type Target = BufferGeometry;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.geometry
    }
}

impl DerefMut for DodecahedronGeometry {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.geometry
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use three_math::Vector3;

    /// Epsilon used by the frozen contracts for approximate comparisons.
    const EPS: f32 = 1e-6;

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() < EPS
    }

    fn approx_vec(a: Vector3, b: Vector3) -> bool {
        approx(a.x, b.x) && approx(a.y, b.y) && approx(a.z, b.z)
    }

    /// Extracts the flat `f32` array of a named attribute.
    fn f32_array(geometry: &BufferGeometry, name: &str) -> Vec<f32> {
        match geometry.get_attribute(name) {
            Some(crate::Attribute::F32(attr)) => attr.array.clone(),
            _ => panic!("expected F32 attribute {name:?}"),
        }
    }

    /// Collects the distinct vertex positions (rounded to 6 decimals).
    fn unique_positions(geometry: &BufferGeometry) -> Vec<[i32; 3]> {
        let positions = f32_array(geometry, "position");
        let mut out: Vec<[i32; 3]> = Vec::new();
        for chunk in positions.chunks_exact(3) {
            let key = [
                (chunk[0] * 1e6).round() as i32,
                (chunk[1] * 1e6).round() as i32,
                (chunk[2] * 1e6).round() as i32,
            ];
            if !out.contains(&key) {
                out.push(key);
            }
        }
        out
    }

    #[test]
    fn test_dodecahedron_default_parameters() {
        let p = DodecahedronParameters::default();
        assert_eq!(p.radius, 1.0);
        assert_eq!(p.detail, 0);
    }

    #[test]
    fn test_dodecahedron_vertices() {
        // detail = 0 -> 36 triangles * 3 vertices = 108, with exactly 20
        // distinct corners, all on the unit sphere.
        let geometry = DodecahedronGeometry::default();
        assert_eq!(geometry.vertex_count(), 108);
        assert_eq!(geometry.index_count(), 0);
        assert_eq!(geometry.parameters.radius, 1.0);
        assert_eq!(geometry.parameters.detail, 0);

        let unique = unique_positions(&geometry);
        assert_eq!(unique.len(), 20);

        // Every corner lies on the unit sphere.
        let positions = f32_array(&geometry, "position");
        for chunk in positions.chunks_exact(3) {
            let v = Vector3::new(chunk[0], chunk[1], chunk[2]);
            assert!(approx(v.length(), 1.0), "len={} expected=1.0", v.length());
        }

        // The cube corners (±1, ±1, ±1)/√3 are among the 20 corners.
        let s = 3.0_f32.sqrt();
        let corner = [
            ((1.0 / s) * 1e6).round() as i32,
            ((1.0 / s) * 1e6).round() as i32,
            ((1.0 / s) * 1e6).round() as i32,
        ];
        assert!(
            unique.contains(&corner),
            "missing cube corner in {unique:?}"
        );
    }

    #[test]
    fn test_dodecahedron_golden_ratio_corners() {
        // The golden-ratio corners (0, ±1/φ, ±φ)/√3 are among the 20 corners.
        let geometry = DodecahedronGeometry::default();
        let unique = unique_positions(&geometry);
        let t = golden_ratio();
        let r = 1.0 / t;
        let norm = (r * r + t * t).sqrt();
        let key = [
            0_i32,
            ((r / norm) * 1e6).round() as i32,
            ((t / norm) * 1e6).round() as i32,
        ];
        assert!(unique.contains(&key), "missing golden corner in {unique:?}");
    }

    #[test]
    fn test_dodecahedron_detail_subdivision() {
        // 36 triangles * (detail + 1)^2 triangles * 3 vertices.
        for (detail, expected) in [(0_u32, 108_usize), (1, 432), (2, 972), (3, 1728)] {
            let geometry = DodecahedronGeometry::new(DodecahedronParameters {
                radius: 1.0,
                detail,
            });
            assert_eq!(
                geometry.vertex_count() as usize,
                expected,
                "detail={detail}"
            );
        }
    }

    #[test]
    fn test_dodecahedron_radius() {
        let geometry = DodecahedronGeometry::new(DodecahedronParameters {
            radius: 4.0,
            detail: 1,
        });
        let positions = f32_array(&geometry, "position");
        for chunk in positions.chunks_exact(3) {
            let v = Vector3::new(chunk[0], chunk[1], chunk[2]);
            assert!(approx(v.length(), 4.0), "len={} expected=4.0", v.length());
        }
    }

    #[test]
    fn test_dodecahedron_normals() {
        // detail = 0 -> flat normals, all unit length.
        let flat = DodecahedronGeometry::default();
        let normals = f32_array(&flat, "normal");
        assert_eq!(normals.len(), 324);
        for chunk in normals.chunks_exact(3) {
            let n = Vector3::new(chunk[0], chunk[1], chunk[2]);
            assert!(approx(n.length(), 1.0));
        }
        // detail > 0 -> smooth radial normals.
        let smooth = DodecahedronGeometry::new(DodecahedronParameters {
            radius: 1.0,
            detail: 1,
        });
        let positions = f32_array(&smooth, "position");
        let normals = f32_array(&smooth, "normal");
        for (p, n) in positions.chunks_exact(3).zip(normals.chunks_exact(3)) {
            let pos = Vector3::new(p[0], p[1], p[2]);
            let nrm = Vector3::new(n[0], n[1], n[2]);
            assert!(approx_vec(nrm, pos.normalize()));
        }
    }

    #[test]
    fn test_dodecahedron_deref_and_into() {
        let geometry = DodecahedronGeometry::default();
        assert_eq!(geometry.vertex_count(), 108);
        let _: &BufferGeometry = &geometry;
        let into: BufferGeometry = geometry.into_buffer_geometry();
        assert_eq!(into.vertex_count(), 108);
    }
}
