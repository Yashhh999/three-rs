//! `TetrahedronGeometry` — 1:1 Rust port of Three.js r188
//! [`TetrahedronGeometry.js`](https://github.com/mrdoob/three.js/blob/dev/src/geometries/TetrahedronGeometry.js).
//!
//! A geometry class for representing a tetrahedron. The four corners of the
//! regular tetrahedron are `(1, 1, 1)`, `(-1, -1, 1)`, `(-1, 1, -1)` and
//! `(1, -1, -1)`, projected onto a sphere of `radius` and subdivided `detail`
//! times by [`PolyhedronGeometry`].
//!
//! Setting `detail` to a value greater than `0` adds vertices, making the
//! result no longer a tetrahedron.

#![allow(clippy::trivially_copy_pass_by_ref)] // JS-style API: `&Vector3` params are idiomatic.
#![allow(clippy::missing_const_for_fn)] // Parity with the JS source is the goal.
#![allow(clippy::float_cmp)] // 1:1 JS parity requires exact comparisons.
#![allow(clippy::chunks_exact_to_as_chunks)] // MSRV 1.85 < slice::as_chunks (1.88); `chunks_exact` is the MSRV-safe idiom.

use std::ops::{Deref, DerefMut};

use crate::BufferGeometry;
use crate::polyhedron_geometry::build_polyhedron;

/// The four tetrahedron corners, in upstream order.
const VERTICES: [f32; 12] = [
    1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, -1.0,
];

/// The four tetrahedron faces, in upstream order.
const INDICES: [u32; 12] = [2, 1, 0, 0, 3, 2, 1, 3, 0, 2, 3, 1];

/// Parameters for [`TetrahedronGeometry`].
#[derive(Clone, Debug)]
pub struct TetrahedronParameters {
    /// Radius of the tetrahedron.
    pub radius: f32,
    /// Subdivision level. `0` keeps the tetrahedron; higher values add vertices.
    pub detail: u32,
}

impl Default for TetrahedronParameters {
    /// Returns the upstream constructor defaults: `radius = 1`, `detail = 0`.
    fn default() -> Self {
        Self {
            radius: 1.0,
            detail: 0,
        }
    }
}

/// A tetrahedron geometry.
///
/// The generated [`BufferGeometry`] is non-indexed with `4 * (detail + 1)²`
/// triangles. `detail == 0` produces flat normals; `detail > 0` produces smooth
/// (radial) normals.
pub struct TetrahedronGeometry {
    /// Constructor parameters (frozen snapshot).
    pub parameters: TetrahedronParameters,
    geometry: BufferGeometry,
}

impl TetrahedronGeometry {
    /// Builds a new tetrahedron geometry from `parameters`.
    #[must_use]
    pub fn new(parameters: TetrahedronParameters) -> Self {
        let geometry = build_polyhedron(&VERTICES, &INDICES, parameters.radius, parameters.detail);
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

impl Default for TetrahedronGeometry {
    /// Returns a geometry built from [`TetrahedronParameters::default`].
    fn default() -> Self {
        Self::new(TetrahedronParameters::default())
    }
}

impl Deref for TetrahedronGeometry {
    type Target = BufferGeometry;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.geometry
    }
}

impl DerefMut for TetrahedronGeometry {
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
    fn test_tetrahedron_default_parameters() {
        let p = TetrahedronParameters::default();
        assert_eq!(p.radius, 1.0);
        assert_eq!(p.detail, 0);
        assert_eq!(format!("{:?}", p.clone()), format!("{:?}", p));
    }

    #[test]
    fn test_tetrahedron_vertices() {
        // detail = 0 -> 4 faces * 3 vertices = 12, with exactly 4 distinct
        // corners at (±1, ±1, ±1) / sqrt(3).
        let geometry = TetrahedronGeometry::default();
        assert_eq!(geometry.vertex_count(), 12);
        assert_eq!(geometry.index_count(), 0);
        assert_eq!(geometry.parameters.radius, 1.0);
        assert_eq!(geometry.parameters.detail, 0);

        let unique = unique_positions(&geometry);
        assert_eq!(unique.len(), 4);

        // 1 / sqrt(3), computed at runtime (FRAC_1_SQRT_3 is unstable).
        let s = 1.0 / 3.0_f32.sqrt();
        let expected = [[s, s, s], [-s, -s, s], [-s, s, -s], [s, -s, -s]];
        for e in expected {
            let key = [
                (e[0] * 1e6).round() as i32,
                (e[1] * 1e6).round() as i32,
                (e[2] * 1e6).round() as i32,
            ];
            assert!(unique.contains(&key), "missing {key:?} in {unique:?}");
        }
    }

    #[test]
    fn test_tetrahedron_detail_subdivision() {
        // 4 faces * (detail + 1)^2 triangles * 3 vertices.
        for (detail, expected) in [(0_u32, 12_usize), (1, 48), (2, 108), (3, 192)] {
            let geometry = TetrahedronGeometry::new(TetrahedronParameters {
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
    fn test_tetrahedron_radius() {
        let geometry = TetrahedronGeometry::new(TetrahedronParameters {
            radius: 2.5,
            detail: 2,
        });
        let positions = f32_array(&geometry, "position");
        for chunk in positions.chunks_exact(3) {
            let v = Vector3::new(chunk[0], chunk[1], chunk[2]);
            assert!(approx(v.length(), 2.5), "len={} expected=2.5", v.length());
        }
    }

    #[test]
    fn test_tetrahedron_normals() {
        // detail = 0 -> flat normals, all unit length.
        let flat = TetrahedronGeometry::default();
        let normals = f32_array(&flat, "normal");
        assert_eq!(normals.len(), 36);
        for chunk in normals.chunks_exact(3) {
            let n = Vector3::new(chunk[0], chunk[1], chunk[2]);
            assert!(approx(n.length(), 1.0));
        }
        // detail > 0 -> smooth radial normals.
        let smooth = TetrahedronGeometry::new(TetrahedronParameters {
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
    fn test_tetrahedron_deref_and_into() {
        let geometry = TetrahedronGeometry::default();
        assert_eq!(geometry.vertex_count(), 12);
        let _: &BufferGeometry = &geometry;
        let into: BufferGeometry = geometry.into_buffer_geometry();
        assert_eq!(into.vertex_count(), 12);
    }
}
