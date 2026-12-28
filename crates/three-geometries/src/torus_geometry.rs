//! `TorusGeometry` — 1:1 Rust port of Three.js r188
//! [`TorusGeometry.js`](https://github.com/mrdoob/three.js/blob/dev/src/geometries/TorusGeometry.js).
//!
//! A geometry class for representing a torus.
//!
//! ```text
//!      radius          tube
//!   <-------->     <--->
//!   ,---.         .-.
//!  /     \       (   )   <- the tube cross-section is swept around the
//!  \     /         '-'     central circle of radius `radius`.
//!   '---'
//! ```
//!
//! The central angle `arc` (default `2π`) sweeps the torus around its axis of
//! symmetry; `theta_start` / `theta_length` (added in r188) sweep the tube's
//! cross-section, so a partial cross-section is possible.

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

/// Parameters for [`TorusGeometry`].
#[derive(Clone, Debug)]
pub struct TorusParameters {
    /// Radius of the torus, from the center of the torus to the center of the tube.
    pub radius: f32,
    /// Radius of the tube. Must be smaller than `radius`.
    pub tube: f32,
    /// The number of radial segments (tube cross-section).
    pub radial_segments: u32,
    /// The number of tubular segments (central circle).
    pub tubular_segments: u32,
    /// Central angle in radians.
    pub arc: f32,
    /// Start angle of the sweep around the tube's cross-section, in radians.
    pub theta_start: f32,
    /// Central angle of the sweep around the tube's cross-section, in radians.
    pub theta_length: f32,
}

impl Default for TorusParameters {
    /// Returns the upstream constructor defaults: `radius = 1`, `tube = 0.4`,
    /// `radial_segments = 12`, `tubular_segments = 48`, `arc = 2π`,
    /// `theta_start = 0`, `theta_length = 2π`.
    fn default() -> Self {
        Self {
            radius: 1.0,
            tube: 0.4,
            radial_segments: 12,
            tubular_segments: 48,
            arc: PI * 2.0,
            theta_start: 0.0,
            theta_length: PI * 2.0,
        }
    }
}

/// A torus geometry.
///
/// The generated [`BufferGeometry`] is indexed with
/// `(radial_segments + 1) * (tubular_segments + 1)` vertices and
/// `radial_segments * tubular_segments * 2` triangles.
pub struct TorusGeometry {
    /// Constructor parameters (frozen snapshot).
    pub parameters: TorusParameters,
    geometry: BufferGeometry,
}

impl TorusGeometry {
    /// Builds a new torus geometry from `parameters`.
    ///
    /// Segment counts are `u32`, so the upstream `Math.floor` is implicit.
    #[must_use]
    pub fn new(parameters: TorusParameters) -> Self {
        let radial_segments = parameters.radial_segments;
        let tubular_segments = parameters.tubular_segments;
        let radius = parameters.radius;
        let tube = parameters.tube;
        let arc = parameters.arc;
        let theta_start = parameters.theta_start;
        let theta_length = parameters.theta_length;

        let mut indices: Vec<u32> = Vec::new();
        let mut vertices: Vec<f32> = Vec::new();
        let mut normals: Vec<f32> = Vec::new();
        let mut uvs: Vec<f32> = Vec::new();

        // Generate vertices, normals and uvs.
        for j in 0..=radial_segments {
            let v = theta_start + (j as f32 / radial_segments as f32) * theta_length;
            let cos_v = v.cos();
            let sin_v = v.sin();
            for i in 0..=tubular_segments {
                let u = i as f32 / tubular_segments as f32 * arc;
                let cos_u = u.cos();
                let sin_u = u.sin();

                // Vertex.
                let vertex = Vector3::new(
                    (radius + tube * cos_v) * cos_u,
                    (radius + tube * cos_v) * sin_u,
                    tube * sin_v,
                );
                vertices.push(vertex.x);
                vertices.push(vertex.y);
                vertices.push(vertex.z);

                // Normal.
                let center = Vector3::new(radius * cos_u, radius * sin_u, 0.0);
                let normal = vertex.sub(&center).normalize();
                normals.push(normal.x);
                normals.push(normal.y);
                normals.push(normal.z);

                // UV.
                uvs.push(i as f32 / tubular_segments as f32);
                uvs.push(j as f32 / radial_segments as f32);
            }
        }

        // Generate indices.
        for j in 1..=radial_segments {
            for i in 1..=tubular_segments {
                let a = (tubular_segments + 1) * j + i - 1;
                let b = (tubular_segments + 1) * (j - 1) + i - 1;
                let c = (tubular_segments + 1) * (j - 1) + i;
                let d = (tubular_segments + 1) * j + i;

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

impl Default for TorusGeometry {
    /// Returns a geometry built from [`TorusParameters::default`].
    fn default() -> Self {
        Self::new(TorusParameters::default())
    }
}

impl Deref for TorusGeometry {
    type Target = BufferGeometry;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.geometry
    }
}

impl DerefMut for TorusGeometry {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.geometry
    }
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
    use std::f32::consts::FRAC_PI_2;

    use super::*;

    /// Epsilon used by the frozen contracts for approximate comparisons.
    const EPS: f32 = 1e-6;

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() < EPS
    }

    /// Extracts the flat `f32` array of a named attribute.
    fn f32_array(geometry: &BufferGeometry, name: &str) -> Vec<f32> {
        match geometry.get_attribute(name) {
            Some(Attribute::F32(attr)) => attr.array.clone(),
            _ => panic!("expected F32 attribute {name:?}"),
        }
    }

    /// Returns the vertex at linear index `i` as a `Vector3`.
    fn vertex(geometry: &BufferGeometry, i: usize) -> Vector3 {
        let positions = f32_array(geometry, "position");
        Vector3::new(positions[3 * i], positions[3 * i + 1], positions[3 * i + 2])
    }

    /// Returns the normal at linear index `i` as a `Vector3`.
    fn normal(geometry: &BufferGeometry, i: usize) -> Vector3 {
        let normals = f32_array(geometry, "normal");
        Vector3::new(normals[3 * i], normals[3 * i + 1], normals[3 * i + 2])
    }

    #[test]
    fn test_torus_default_parameters() {
        let p = TorusParameters::default();
        assert_eq!(p.radius, 1.0);
        assert_eq!(p.tube, 0.4);
        assert_eq!(p.radial_segments, 12);
        assert_eq!(p.tubular_segments, 48);
        assert!(approx(p.arc, PI * 2.0));
        assert_eq!(p.theta_start, 0.0);
        assert!(approx(p.theta_length, PI * 2.0));
        assert_eq!(format!("{:?}", p.clone()), format!("{:?}", p));
    }

    #[test]
    fn test_torus_geometry_arc() {
        // arc = PI sweeps only half of the central circle.
        let geometry = TorusGeometry::new(TorusParameters {
            radius: 2.0,
            tube: 0.5,
            radial_segments: 8,
            tubular_segments: 16,
            arc: PI,
            ..TorusParameters::default()
        });
        // Vertex 0 (u = 0, v = 0): ((r + t) * 1, 0, 0).
        let v0 = vertex(&geometry, 0);
        assert!(approx(v0.x, 2.5), "v0={v0:?}");
        assert!(approx(v0.y, 0.0));
        assert!(approx(v0.z, 0.0));
        // Last tubular vertex (u = PI): (-(r + t), ~0, 0).
        let vlast = vertex(&geometry, 16);
        assert!(approx(vlast.x, -2.5), "vlast={vlast:?}");
        assert!(approx(vlast.y, 0.0));
        assert!(approx(vlast.z, 0.0));
        // The normal at vertex 0 points along +X.
        let n0 = normal(&geometry, 0);
        assert!(approx(n0.x, 1.0), "n0={n0:?}");
        assert!(approx(n0.y, 0.0));
        assert!(approx(n0.z, 0.0));
    }

    #[test]
    fn test_torus_geometry_theta_start() {
        // theta_start = PI/2 rotates the tube cross-section so the first vertex
        // sits at (radius, 0, tube).
        let geometry = TorusGeometry::new(TorusParameters {
            radius: 2.0,
            tube: 0.5,
            radial_segments: 8,
            tubular_segments: 16,
            theta_start: FRAC_PI_2,
            theta_length: FRAC_PI_2,
            ..TorusParameters::default()
        });
        let v0 = vertex(&geometry, 0);
        assert!(approx(v0.x, 2.0), "v0={v0:?}");
        assert!(approx(v0.y, 0.0));
        assert!(approx(v0.z, 0.5));
    }

    #[test]
    fn test_torus_geometry_vertex_index_counts() {
        let geometry = TorusGeometry::default();
        let p = &geometry.parameters;
        let expected_vertices = (p.radial_segments + 1) * (p.tubular_segments + 1);
        let expected_indices = p.radial_segments * p.tubular_segments * 6;
        assert_eq!(geometry.vertex_count(), expected_vertices);
        assert_eq!(geometry.index_count(), expected_indices);
        assert_eq!(f32_array(&geometry, "position").len() as u32, expected_vertices * 3);
        assert_eq!(f32_array(&geometry, "normal").len() as u32, expected_vertices * 3);
        assert_eq!(f32_array(&geometry, "uv").len() as u32, expected_vertices * 2);
    }

    #[test]
    fn test_torus_geometry_uv() {
        let geometry = TorusGeometry::new(TorusParameters {
            radial_segments: 4,
            tubular_segments: 6,
            ..TorusParameters::default()
        });
        let uvs = f32_array(&geometry, "uv");
        // First vertex: (0, 0). Last vertex: (1, 1).
        assert!(approx(uvs[0], 0.0));
        assert!(approx(uvs[1], 0.0));
        let last = geometry.vertex_count() as usize - 1;
        assert!(approx(uvs[2 * last], 1.0));
        assert!(approx(uvs[2 * last + 1], 1.0));
        // u varies along the tubular direction, v along the radial.
        assert!(approx(uvs[2], 1.0 / 6.0));
        assert!(approx(uvs[3], 0.0));
    }

    #[test]
    fn test_torus_geometry_normals_are_unit() {
        let geometry = TorusGeometry::default();
        let normals = f32_array(&geometry, "normal");
        for chunk in normals.chunks_exact(3) {
            let n = Vector3::new(chunk[0], chunk[1], chunk[2]);
            assert!(approx(n.length(), 1.0), "n={n:?}");
        }
    }

    #[test]
    fn test_torus_geometry_index_uint16() {
        // Default geometry stays well below the Uint16 limit.
        let geometry = TorusGeometry::default();
        assert!(matches!(geometry.index(), Some(IndexArray::Uint16(_))));
    }

    #[test]
    fn test_torus_geometry_index_uint32_boundary() {
        // Upstream arrayNeedsUint32 uses >= 65535 (PRIMITIVE_RESTART_FIXED_INDEX).
        assert!(matches!(make_index_array(vec![0, 1, 65534]), IndexArray::Uint16(_)));
        assert!(matches!(make_index_array(vec![0, 1, 65535]), IndexArray::Uint32(_)));
        assert!(matches!(make_index_array(vec![0, 1, 70000]), IndexArray::Uint32(_)));
    }

    #[test]
    fn test_torus_geometry_degenerate() {
        // radius = tube = 0 must not panic; normals stay finite (zero-length
        // normalize is guarded by or_one upstream).
        let geometry = TorusGeometry::new(TorusParameters {
            radius: 0.0,
            tube: 0.0,
            radial_segments: 2,
            tubular_segments: 2,
            ..TorusParameters::default()
        });
        let positions = f32_array(&geometry, "position");
        let normals = f32_array(&geometry, "normal");
        for chunk in positions.chunks_exact(3) {
            assert!(approx(chunk[0], 0.0) && approx(chunk[1], 0.0) && approx(chunk[2], 0.0));
        }
        for chunk in normals.chunks_exact(3) {
            assert!(chunk[0].is_finite() && chunk[1].is_finite() && chunk[2].is_finite());
        }
    }

    #[test]
    fn test_torus_geometry_gpu_upload_bytes() {
        let geometry = TorusGeometry::default();
        match geometry.get_attribute("position") {
            Some(Attribute::F32(attr)) => {
                assert_eq!(attr.as_bytes().len(), attr.array.len() * 4);
                assert_eq!(attr.item_size, 3);
            }
            _ => panic!("expected F32 position attribute"),
        }
    }

    #[test]
    fn test_torus_geometry_deref_and_into() {
        let geometry = TorusGeometry::default();
        assert_eq!(geometry.vertex_count(), 637);
        let _: &BufferGeometry = &geometry;
        let into: BufferGeometry = geometry.into_buffer_geometry();
        assert_eq!(into.vertex_count(), 637);
    }
}
