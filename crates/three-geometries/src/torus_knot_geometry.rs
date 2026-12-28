//! `TorusKnotGeometry` — 1:1 Rust port of Three.js r188
//! [`TorusKnotGeometry.js`](https://github.com/mrdoob/three.js/blob/dev/src/geometries/TorusKnotGeometry.js).
//!
//! Creates a torus knot, the particular shape of which is defined by a pair of
//! coprime integers, `p` and `q`. If `p` and `q` are not coprime, the result
//! will be a torus link.
//!
//! # Parametric equation
//!
//! The knot curve is the `(p, q)` torus knot
//!
//! ```text
//! P(u) = radius * 0.5 * ( (2 + cos(q/p * u)) * cos(u),
//!                         (2 + cos(q/p * u)) * sin(u),
//!                         sin(q/p * u) )
//! ```
//!
//! sampled at `u = i / tubularSegments * p * 2π`. The tube is extruded around
//! the curve using the orthonormal basis `(N, B)` derived from two nearby
//! curve points (a finite-difference Frenet-like frame).

#![allow(clippy::trivially_copy_pass_by_ref)] // JS-style API: `&Vector3` params are idiomatic.
#![allow(clippy::missing_const_for_fn)] // Parity with the JS source is the goal.
#![allow(clippy::float_cmp)] // 1:1 JS parity requires exact comparisons.

use std::f32::consts::PI;
use std::ops::{Deref, DerefMut};

use three_math::Vector3;

use crate::{Attribute, BufferAttribute, BufferGeometry, IndexArray};

/// Number of scalar components per position / normal vertex.
const COMPONENTS_3: u32 = 3;
/// Number of scalar components per UV vertex.
const COMPONENTS_2: u32 = 2;

/// Parameters for [`TorusKnotGeometry`].
#[derive(Clone, Debug)]
pub struct TorusKnotParameters {
    /// Radius of the torus knot.
    pub radius: f32,
    /// Radius of the tube.
    pub tube: f32,
    /// The number of tubular segments.
    pub tubular_segments: u32,
    /// The number of radial segments.
    pub radial_segments: u32,
    /// How many times the geometry winds around its axis of rotational symmetry.
    pub p: f32,
    /// How many times the geometry winds around a circle in the interior of the torus.
    pub q: f32,
}

impl Default for TorusKnotParameters {
    /// Returns the upstream constructor defaults: `radius = 1`, `tube = 0.4`,
    /// `tubular_segments = 64`, `radial_segments = 8`, `p = 2`, `q = 3`.
    fn default() -> Self {
        Self {
            radius: 1.0,
            tube: 0.4,
            tubular_segments: 64,
            radial_segments: 8,
            p: 2.0,
            q: 3.0,
        }
    }
}

/// A torus knot geometry.
///
/// The generated [`BufferGeometry`] is indexed with
/// `(tubular_segments + 1) * (radial_segments + 1)` vertices and
/// `tubular_segments * radial_segments * 2` triangles.
pub struct TorusKnotGeometry {
    /// Constructor parameters (frozen snapshot).
    pub parameters: TorusKnotParameters,
    geometry: BufferGeometry,
}

impl TorusKnotGeometry {
    /// Builds a new torus knot geometry from `parameters`.
    ///
    /// Segment counts are `u32`, so the upstream `Math.floor` is implicit.
    #[must_use]
    pub fn new(parameters: TorusKnotParameters) -> Self {
        let tubular_segments = parameters.tubular_segments;
        let radial_segments = parameters.radial_segments;
        let radius = parameters.radius;
        let tube = parameters.tube;
        let p = parameters.p;
        let q = parameters.q;

        let mut indices: Vec<u32> = Vec::new();
        let mut vertices: Vec<f32> = Vec::new();
        let mut normals: Vec<f32> = Vec::new();
        let mut uvs: Vec<f32> = Vec::new();

        // Generate vertices, normals and uvs.
        for i in 0..=tubular_segments {
            // The radian "u" is used to calculate the position on the torus
            // curve of the current tubular segment.
            let u = i as f32 / tubular_segments as f32 * p * PI * 2.0;

            // Calculate two points. P1 is our current position on the curve,
            // P2 is a little farther ahead. These points are used to create a
            // special "coordinate space", which is necessary to calculate the
            // correct vertex positions.
            let p1 = calculate_position_on_curve(u, p, q, radius);
            let p2 = calculate_position_on_curve(u + 0.01, p, q, radius);

            // Calculate orthonormal basis.
            let t = p2.sub(&p1);
            let n_sum = p2.add(&p1);
            let b = t.cross(&n_sum);
            let n = b.cross(&t);

            // Normalize B, N. T can be ignored, we don't use it.
            let b = b.normalize();
            let n = n.normalize();

            for j in 0..=radial_segments {
                // Now calculate the vertices. They are nothing more than an
                // extrusion of the torus curve. Because we extrude a shape in
                // the xy-plane, there is no need to calculate a z-value.
                let v = j as f32 / radial_segments as f32 * PI * 2.0;
                let cx = -tube * v.cos();
                let cy = tube * v.sin();

                // Now calculate the final vertex position. First we orient the
                // extrusion with our basis vectors, then we add it to the
                // current position on the curve.
                let vertex = Vector3::new(
                    p1.x + (cx * n.x + cy * b.x),
                    p1.y + (cx * n.y + cy * b.y),
                    p1.z + (cx * n.z + cy * b.z),
                );
                vertices.push(vertex.x);
                vertices.push(vertex.y);
                vertices.push(vertex.z);

                // Normal (P1 is always the center/origin of the extrusion,
                // thus we can use it to calculate the normal).
                let normal = vertex.sub(&p1).normalize();
                normals.push(normal.x);
                normals.push(normal.y);
                normals.push(normal.z);

                // UV.
                uvs.push(i as f32 / tubular_segments as f32);
                uvs.push(j as f32 / radial_segments as f32);
            }
        }

        // Generate indices.
        for j in 1..=tubular_segments {
            for i in 1..=radial_segments {
                let a = (radial_segments + 1) * (j - 1) + (i - 1);
                let b = (radial_segments + 1) * j + (i - 1);
                let c = (radial_segments + 1) * j + i;
                let d = (radial_segments + 1) * (j - 1) + i;

                // Faces.
                indices.push(a);
                indices.push(b);
                indices.push(d);
                indices.push(b);
                indices.push(c);
                indices.push(d);
            }
        }

        let mut geometry = BufferGeometry::new();
        geometry.set_index(make_index_array(indices));
        geometry.set_attribute(
            "position",
            Attribute::F32(BufferAttribute::new(vertices, COMPONENTS_3)),
        );
        geometry.set_attribute(
            "normal",
            Attribute::F32(BufferAttribute::new(normals, COMPONENTS_3)),
        );
        geometry.set_attribute(
            "uv",
            Attribute::F32(BufferAttribute::new(uvs, COMPONENTS_2)),
        );

        Self { parameters, geometry }
    }

    /// Consumes the geometry and returns the underlying [`BufferGeometry`].
    #[must_use]
    pub fn into_buffer_geometry(self) -> BufferGeometry {
        self.geometry
    }
}

impl Default for TorusKnotGeometry {
    /// Returns a geometry built from [`TorusKnotParameters::default`].
    fn default() -> Self {
        Self::new(TorusKnotParameters::default())
    }
}

impl Deref for TorusKnotGeometry {
    type Target = BufferGeometry;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.geometry
    }
}

impl DerefMut for TorusKnotGeometry {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.geometry
    }
}

/// Calculates the current position on the torus curve.
///
/// ```text
/// quOverP = q / p * u
/// x = radius * (2 + cos(quOverP)) * 0.5 * cos(u)
/// y = radius * (2 + cos(quOverP)) * sin(u) * 0.5
/// z = radius * sin(quOverP) * 0.5
/// ```
fn calculate_position_on_curve(u: f32, p: f32, q: f32, radius: f32) -> Vector3 {
    let cu = u.cos();
    let su = u.sin();
    let qu_over_p = q / p * u;
    let cs = qu_over_p.cos();

    Vector3::new(
        radius * (2.0 + cs) * 0.5 * cu,
        radius * (2.0 + cs) * su * 0.5,
        radius * qu_over_p.sin() * 0.5,
    )
}

/// Builds an index buffer, choosing `Uint16` vs `Uint32` like upstream
/// `setIndex` / `arrayNeedsUint32` (indices `>= 65535` require `Uint32`).
fn make_index_array(indices: Vec<u32>) -> IndexArray {
    if indices.iter().any(|&i| i >= 65535) {
        IndexArray::Uint32(BufferAttribute::new(indices, 1))
    } else {
        let widened: Vec<u16> = indices.iter().map(|&i| i as u16).collect();
        IndexArray::Uint16(BufferAttribute::new(widened, 1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
            Some(Attribute::F32(attr)) => attr.array.clone(),
            _ => panic!("expected F32 attribute {name:?}"),
        }
    }

    #[test]
    fn test_torus_knot_default_parameters() {
        let p = TorusKnotParameters::default();
        assert_eq!(p.radius, 1.0);
        assert_eq!(p.tube, 0.4);
        assert_eq!(p.tubular_segments, 64);
        assert_eq!(p.radial_segments, 8);
        assert_eq!(p.p, 2.0);
        assert_eq!(p.q, 3.0);
        assert_eq!(format!("{:?}", p.clone()), format!("{:?}", p));
    }

    #[test]
    fn test_torus_knot_p_q() {
        // The (p, q) parametric equation at u = 0 is (1.5 * radius, 0, 0) for
        // any coprime pair.
        let origin = calculate_position_on_curve(0.0, 2.0, 3.0, 1.0);
        assert!(approx_vec(origin, Vector3::new(1.5, 0.0, 0.0)), "origin={origin:?}");

        // At u = PI with p = 2, q = 3: quOverP = 3PI/2 -> (-1, 0, -0.5).
        let at_pi = calculate_position_on_curve(PI, 2.0, 3.0, 1.0);
        assert!(approx(at_pi.x, -1.0), "at_pi={at_pi:?}");
        assert!(approx(at_pi.y, 0.0));
        assert!(approx(at_pi.z, -0.5));

        // Different (p, q) pairs produce different geometries.
        let pq_23 = TorusKnotGeometry::new(TorusKnotParameters::default());
        let pq_32 = TorusKnotGeometry::new(TorusKnotParameters { p: 3.0, q: 2.0, ..TorusKnotParameters::default() });
        let pq_11 = TorusKnotGeometry::new(TorusKnotParameters { p: 1.0, q: 1.0, ..TorusKnotParameters::default() });
        let pos_23 = f32_array(&pq_23, "position");
        let pos_32 = f32_array(&pq_32, "position");
        let pos_11 = f32_array(&pq_11, "position");
        assert_ne!(pos_23, pos_32, "p=2,q=3 and p=3,q=2 must differ");
        assert_ne!(pos_23, pos_11, "p=2,q=3 and p=1,q=1 must differ");
        assert_eq!(pos_23.len(), pos_32.len());
    }

    #[test]
    fn test_torus_knot_geometry_counts() {
        let geometry = TorusKnotGeometry::default();
        let p = &geometry.parameters;
        let expected_vertices = (p.tubular_segments + 1) * (p.radial_segments + 1);
        let expected_indices = p.tubular_segments * p.radial_segments * 6;
        assert_eq!(geometry.vertex_count(), expected_vertices);
        assert_eq!(geometry.index_count(), expected_indices);
        assert_eq!(expected_vertices, 585);
        assert_eq!(expected_indices, 3072);
    }

    #[test]
    fn test_torus_knot_normals_are_unit() {
        let geometry = TorusKnotGeometry::default();
        let normals = f32_array(&geometry, "normal");
        for chunk in normals.chunks_exact(3) {
            let n = Vector3::new(chunk[0], chunk[1], chunk[2]);
            assert!(approx(n.length(), 1.0), "n={n:?}");
        }
    }

    #[test]
    fn test_torus_knot_uv() {
        let geometry = TorusKnotGeometry::new(TorusKnotParameters {
            tubular_segments: 8,
            radial_segments: 4,
            ..TorusKnotParameters::default()
        });
        let uvs = f32_array(&geometry, "uv");
        assert!(approx(uvs[0], 0.0));
        assert!(approx(uvs[1], 0.0));
        let last = geometry.vertex_count() as usize - 1;
        assert!(approx(uvs[2 * last], 1.0));
        assert!(approx(uvs[2 * last + 1], 1.0));
    }

    #[test]
    fn test_torus_knot_vertices_finite() {
        // Every vertex must be finite for the default (2, 3) knot.
        let geometry = TorusKnotGeometry::default();
        let positions = f32_array(&geometry, "position");
        for chunk in positions.chunks_exact(3) {
            assert!(chunk[0].is_finite() && chunk[1].is_finite() && chunk[2].is_finite());
        }
    }

    #[test]
    fn test_torus_knot_index_uint16() {
        let geometry = TorusKnotGeometry::default();
        assert!(matches!(geometry.index(), Some(IndexArray::Uint16(_))));
        assert!(matches!(make_index_array(vec![0, 1, 65535]), IndexArray::Uint32(_)));
    }

    #[test]
    fn test_torus_knot_degenerate() {
        // radius = 0 collapses the curve to the origin; must not panic.
        let geometry = TorusKnotGeometry::new(TorusKnotParameters {
            radius: 0.0,
            tube: 0.0,
            tubular_segments: 4,
            radial_segments: 4,
            ..TorusKnotParameters::default()
        });
        let positions = f32_array(&geometry, "position");
        for chunk in positions.chunks_exact(3) {
            assert!(chunk[0].is_finite() && chunk[1].is_finite() && chunk[2].is_finite());
        }
    }

    #[test]
    fn test_torus_knot_gpu_upload_bytes() {
        let geometry = TorusKnotGeometry::default();
        match geometry.get_attribute("position") {
            Some(Attribute::F32(attr)) => {
                assert_eq!(attr.as_bytes().len(), attr.array.len() * 4);
                assert_eq!(attr.item_size, 3);
            }
            _ => panic!("expected F32 position attribute"),
        }
    }

    #[test]
    fn test_torus_knot_deref_and_into() {
        let geometry = TorusKnotGeometry::default();
        assert_eq!(geometry.vertex_count(), 585);
        let _: &BufferGeometry = &geometry;
        let into: BufferGeometry = geometry.into_buffer_geometry();
        assert_eq!(into.vertex_count(), 585);
    }
}
