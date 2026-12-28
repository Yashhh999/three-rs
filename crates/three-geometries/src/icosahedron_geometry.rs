//! `IcosahedronGeometry` — 1:1 Rust port of Three.js r188
//! [`IcosahedronGeometry.js`](https://github.com/mrdoob/three.js/blob/dev/src/geometries/IcosahedronGeometry.js).
//!
//! A geometry class for representing an icosahedron. The twelve corners are
//! `(±1, ±φ, 0)`, `(0, ±1, ±φ)` and `(±φ, 0, ±1)` where
//! `φ = (1 + √5) / 2`, projected onto a sphere of `radius` and subdivided
//! `detail` times by [`PolyhedronGeometry`].
//!
//! Setting `detail` to a value greater than `0` adds vertices, making the
//! result no longer an icosahedron.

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

/// The twelve icosahedron corners, in upstream order.
fn vertices() -> Vec<f32> {
    let t = golden_ratio();
    vec![
        // (-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0)
        -1.0, t, 0.0, 1.0, t, 0.0, -1.0, -t, 0.0, 1.0, -t, 0.0,
        // (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t)
        0.0, -1.0, t, 0.0, 1.0, t, 0.0, -1.0, -t, 0.0, 1.0, -t,
        // (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)
        t, 0.0, -1.0, t, 0.0, 1.0, -t, 0.0, -1.0, -t, 0.0, 1.0,
    ]
}

/// The twenty icosahedron faces, in upstream order.
const INDICES: [u32; 60] = [
    0, 11, 5, 0, 5, 1, 0, 1, 7, 0, 7, 10, 0, 10, 11, 1, 5, 9, 5, 11, 4, 11, 10, 2, 10, 7, 6, 7, 1,
    8, 3, 9, 4, 3, 4, 2, 3, 2, 6, 3, 6, 8, 3, 8, 9, 4, 9, 5, 2, 4, 11, 6, 2, 10, 8, 6, 7, 9, 8, 1,
];

/// Parameters for [`IcosahedronGeometry`].
#[derive(Clone, Debug)]
pub struct IcosahedronParameters {
    /// Radius of the icosahedron.
    pub radius: f32,
    /// Subdivision level. `0` keeps the icosahedron; higher values add vertices.
    pub detail: u32,
}

impl Default for IcosahedronParameters {
    /// Returns the upstream constructor defaults: `radius = 1`, `detail = 0`.
    fn default() -> Self {
        Self {
            radius: 1.0,
            detail: 0,
        }
    }
}

/// An icosahedron geometry.
///
/// The generated [`BufferGeometry`] is non-indexed with `20 * (detail + 1)²`
/// triangles. `detail == 0` produces flat normals; `detail > 0` produces smooth
/// (radial) normals.
pub struct IcosahedronGeometry {
    /// Constructor parameters (frozen snapshot).
    pub parameters: IcosahedronParameters,
    geometry: BufferGeometry,
}

impl IcosahedronGeometry {
    /// Builds a new icosahedron geometry from `parameters`.
    #[must_use]
    pub fn new(parameters: IcosahedronParameters) -> Self {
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

impl Default for IcosahedronGeometry {
    /// Returns a geometry built from [`IcosahedronParameters::default`].
    fn default() -> Self {
        Self::new(IcosahedronParameters::default())
    }
}

impl Deref for IcosahedronGeometry {
    type Target = BufferGeometry;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.geometry
    }
}

impl DerefMut for IcosahedronGeometry {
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
    fn test_icosahedron_default_parameters() {
        let p = IcosahedronParameters::default();
        assert_eq!(p.radius, 1.0);
        assert_eq!(p.detail, 0);
        assert_eq!(format!("{:?}", p.clone()), format!("{:?}", p));
    }

    #[test]
    fn test_icosahedron_vertices() {
        // detail = 0 -> 20 faces * 3 vertices = 60, with exactly 12 distinct
        // corners, all on the unit sphere.
        let geometry = IcosahedronGeometry::default();
        assert_eq!(geometry.vertex_count(), 60);
        assert_eq!(geometry.index_count(), 0);
        assert_eq!(geometry.parameters.radius, 1.0);
        assert_eq!(geometry.parameters.detail, 0);

        let unique = unique_positions(&geometry);
        assert_eq!(unique.len(), 12);

        // Every corner lies on the unit sphere.
        let positions = f32_array(&geometry, "position");
        for chunk in positions.chunks_exact(3) {
            let v = Vector3::new(chunk[0], chunk[1], chunk[2]);
            assert!(approx(v.length(), 1.0), "len={} expected=1.0", v.length());
        }

        // The corner (-1, φ, 0)/|(1, φ, 0)| is among the 12 corners.
        let t = golden_ratio();
        let norm = (1.0 + t * t).sqrt();
        let key = [
            ((-1.0 / norm) * 1e6).round() as i32,
            ((t / norm) * 1e6).round() as i32,
            0_i32,
        ];
        assert!(unique.contains(&key), "missing golden corner in {unique:?}");
    }

    #[test]
    fn test_icosahedron_detail_subdivision() {
        // 20 faces * (detail + 1)^2 triangles * 3 vertices.
        for (detail, expected) in [(0_u32, 60_usize), (1, 240), (2, 540), (3, 960)] {
            let geometry = IcosahedronGeometry::new(IcosahedronParameters {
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
    fn test_icosahedron_radius() {
        let geometry = IcosahedronGeometry::new(IcosahedronParameters {
            radius: 0.5,
            detail: 2,
        });
        let positions = f32_array(&geometry, "position");
        for chunk in positions.chunks_exact(3) {
            let v = Vector3::new(chunk[0], chunk[1], chunk[2]);
            assert!(approx(v.length(), 0.5), "len={} expected=0.5", v.length());
        }
    }

    #[test]
    fn test_icosahedron_normals() {
        // detail = 0 -> flat normals, all unit length.
        let flat = IcosahedronGeometry::default();
        let normals = f32_array(&flat, "normal");
        assert_eq!(normals.len(), 180);
        for chunk in normals.chunks_exact(3) {
            let n = Vector3::new(chunk[0], chunk[1], chunk[2]);
            assert!(approx(n.length(), 1.0));
        }
        // detail > 0 -> smooth radial normals.
        let smooth = IcosahedronGeometry::new(IcosahedronParameters {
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
    fn test_icosahedron_deref_and_into() {
        let geometry = IcosahedronGeometry::default();
        assert_eq!(geometry.vertex_count(), 60);
        let _: &BufferGeometry = &geometry;
        let into: BufferGeometry = geometry.into_buffer_geometry();
        assert_eq!(into.vertex_count(), 60);
    }
}
