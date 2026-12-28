//! `LatheGeometry` — 1:1 Rust port of Three.js r188
//! [`LatheGeometry.js`](https://github.com/mrdoob/three.js/blob/dev/src/geometries/LatheGeometry.js).
//!
//! Creates meshes with axial symmetry like vases. The lathe rotates a 2D point
//! profile around the Y axis.
//!
//! ```text
//! profile point (x, y)  ->  vertex (x * sin(phi), y, x * cos(phi))
//! phi = phiStart + i / segments * phiLength
//! ```
//!
//! The x-coordinate of each profile point must be greater than zero (upstream
//! caveat). `phi_length` is clamped to `[0, 2π]`; a full lathe is `2π`, less is
//! a portion.

#![allow(clippy::trivially_copy_pass_by_ref)] // JS-style API: `&Vector3` params are idiomatic.
#![allow(clippy::missing_const_for_fn)] // Parity with the JS source is the goal.
#![allow(clippy::float_cmp)] // 1:1 JS parity requires exact comparisons.

use std::f32::consts::PI;
use std::ops::{Deref, DerefMut};

use three_math::{clamp, Vector2, Vector3};

use crate::{Attribute, BufferAttribute, BufferGeometry, IndexArray};

/// Number of scalar components per position / normal vertex.
const COMPONENTS_3: u32 = 3;
/// Number of scalar components per UV vertex.
const COMPONENTS_2: u32 = 2;

/// Parameters for [`LatheGeometry`].
#[derive(Clone, Debug)]
pub struct LatheParameters {
    /// An array of points in 2D space. The x-coordinate of each point must be
    /// greater than zero.
    pub points: Vec<Vector2>,
    /// The number of circumference segments to generate.
    pub segments: u32,
    /// The starting angle in radians.
    pub phi_start: f32,
    /// The radian (`0` to `2π`) range of the lathed section. `2π` is a closed
    /// lathe, less than `2π` is a portion.
    pub phi_length: f32,
}

impl Default for LatheParameters {
    /// Returns the upstream constructor defaults: the profile
    /// `[(0, -0.5), (0.5, 0), (0, 0.5)]`, `segments = 12`, `phi_start = 0`,
    /// `phi_length = 2π`.
    fn default() -> Self {
        Self {
            points: vec![
                Vector2::new(0.0, -0.5),
                Vector2::new(0.5, 0.0),
                Vector2::new(0.0, 0.5),
            ],
            segments: 12,
            phi_start: 0.0,
            phi_length: PI * 2.0,
        }
    }
}

/// A lathe geometry: a 2D profile rotated around the Y axis.
///
/// The generated [`BufferGeometry`] is indexed with
/// `(segments + 1) * points.len()` vertices and
/// `segments * (points.len() - 1) * 2` triangles.
pub struct LatheGeometry {
    /// Constructor parameters (frozen snapshot).
    pub parameters: LatheParameters,
    geometry: BufferGeometry,
}

impl LatheGeometry {
    /// Builds a new lathe geometry from `parameters`.
    ///
    /// Segment counts are `u32`, so the upstream `Math.floor` is implicit.
    /// `phi_length` is clamped to `[0, 2π]` exactly like upstream; the
    /// original value is preserved in [`LatheParameters`].
    #[must_use]
    pub fn new(parameters: LatheParameters) -> Self {
        let geometry = build_lathe(
            &parameters.points,
            parameters.segments,
            parameters.phi_start,
            parameters.phi_length,
        );
        Self { parameters, geometry }
    }

    /// Consumes the geometry and returns the underlying [`BufferGeometry`].
    #[must_use]
    pub fn into_buffer_geometry(self) -> BufferGeometry {
        self.geometry
    }
}

impl Default for LatheGeometry {
    /// Returns a geometry built from [`LatheParameters::default`].
    fn default() -> Self {
        Self::new(LatheParameters::default())
    }
}

impl Deref for LatheGeometry {
    type Target = BufferGeometry;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.geometry
    }
}

impl DerefMut for LatheGeometry {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.geometry
    }
}

/// Builds the indexed buffer geometry for a lathe.
fn build_lathe(
    points: &[Vector2],
    segments: u32,
    phi_start: f32,
    phi_length: f32,
) -> BufferGeometry {
    // Clamp phiLength so it's in range of [0, 2PI].
    let phi_length = clamp(phi_length, 0.0, PI * 2.0);

    let mut indices: Vec<u32> = Vec::new();
    let mut vertices: Vec<f32> = Vec::new();
    let mut uvs: Vec<f32> = Vec::new();
    let mut init_normals: Vec<f32> = Vec::new();
    let mut normals: Vec<f32> = Vec::new();

    let inverse_segments = 1.0 / segments as f32;
    let point_count = points.len();

    // Pre-compute normals for the initial "meridian".
    let mut prev_normal = Vector3::ZERO;
    for j in 0..point_count {
        if j == 0 {
            // Special handling for 1st vertex on path.
            let (dx, dy) = segment_delta(points, j);
            let normal = Vector3::new(dy * 1.0, -dx, dy * 0.0);
            prev_normal = normal;
            let normal = normal.normalize();
            init_normals.push(normal.x);
            init_normals.push(normal.y);
            init_normals.push(normal.z);
        } else if j == point_count - 1 {
            // Special handling for last vertex on path.
            prev_normal = prev_normal.normalize();
            init_normals.push(prev_normal.x);
            init_normals.push(prev_normal.y);
            init_normals.push(prev_normal.z);
        } else {
            // Default handling for all vertices in between.
            let (dx, dy) = segment_delta(points, j);
            let normal = Vector3::new(dy * 1.0, -dx, dy * 0.0);
            let cur_normal = normal;
            let normal = normal.add(&prev_normal).normalize();
            init_normals.push(normal.x);
            init_normals.push(normal.y);
            init_normals.push(normal.z);
            prev_normal = cur_normal;
        }
    }

    // Generate vertices, uvs and normals.
    for i in 0..=segments {
        let phi = phi_start + i as f32 * inverse_segments * phi_length;
        let sin = phi.sin();
        let cos = phi.cos();

        for j in 0..point_count {
            // Vertex.
            let vertex = Vector3::new(points[j].x * sin, points[j].y, points[j].x * cos);
            vertices.push(vertex.x);
            vertices.push(vertex.y);
            vertices.push(vertex.z);

            // UV.
            let u = i as f32 / segments as f32;
            let v = j as f32 / (point_count - 1) as f32;
            uvs.push(u);
            uvs.push(v);

            // Normal.
            let x = init_normals[3 * j] * sin;
            let y = init_normals[3 * j + 1];
            let z = init_normals[3 * j] * cos;
            normals.push(x);
            normals.push(y);
            normals.push(z);
        }
    }

    // Indices.
    for i in 0..segments {
        for j in 0..point_count.saturating_sub(1) {
            let base = j + i as usize * point_count;
            let a = base;
            let b = base + point_count;
            let c = base + point_count + 1;
            let d = base + 1;

            // Faces.
            indices.push(a as u32);
            indices.push(b as u32);
            indices.push(d as u32);
            indices.push(c as u32);
            indices.push(d as u32);
            indices.push(b as u32);
        }
    }

    let mut geometry = BufferGeometry::new();
    geometry.set_index(make_index_array(indices));
    geometry.set_attribute(
        "position",
        Attribute::F32(BufferAttribute::new(vertices, COMPONENTS_3)),
    );
    geometry.set_attribute(
        "uv",
        Attribute::F32(BufferAttribute::new(uvs, COMPONENTS_2)),
    );
    geometry.set_attribute(
        "normal",
        Attribute::F32(BufferAttribute::new(normals, COMPONENTS_3)),
    );

    geometry
}

/// Returns the segment direction `(dx, dy)` from profile point `j` to `j + 1`.
///
/// Out-of-range `j + 1` (a single-point profile) yields `NaN`, matching the
/// JavaScript behaviour where `undefined` propagates through the subtraction.
fn segment_delta(points: &[Vector2], j: usize) -> (f32, f32) {
    let next = points.get(j + 1);
    let dx = next.map(|p| p.x).unwrap_or(f32::NAN) - points[j].x;
    let dy = next.map(|p| p.y).unwrap_or(f32::NAN) - points[j].y;
    (dx, dy)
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
    use std::f32::consts::{FRAC_1_SQRT_2, FRAC_PI_2};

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

    fn default_params() -> LatheParameters {
        LatheParameters::default()
    }

    #[test]
    fn test_lathe_default_parameters() {
        let p = default_params();
        assert_eq!(p.points, vec![
            Vector2::new(0.0, -0.5),
            Vector2::new(0.5, 0.0),
            Vector2::new(0.0, 0.5),
        ]);
        assert_eq!(p.segments, 12);
        assert_eq!(p.phi_start, 0.0);
        assert!(approx(p.phi_length, PI * 2.0));
        assert_eq!(format!("{:?}", p.clone()), format!("{:?}", p));
    }

    #[test]
    fn test_lathe_geometry_points_phi() {
        // phi_length = PI sweeps only half of the revolution.
        let geometry = LatheGeometry::new(LatheParameters {
            segments: 4,
            phi_length: PI,
            ..default_params()
        });
        // i = 0, phi = 0: vertex j = 0 is (0, -0.5, 0).
        let v0 = vertex(&geometry, 0);
        assert!(approx(v0.x, 0.0), "v0={v0:?}");
        assert!(approx(v0.y, -0.5));
        assert!(approx(v0.z, 0.0));
        // i = 2, phi = PI/2: vertex j = 1 (profile (0.5, 0)) is (0.5, 0, 0).
        let v_mid = vertex(&geometry, 2 * 3 + 1);
        assert!(approx(v_mid.x, 0.5), "v_mid={v_mid:?}");
        assert!(approx(v_mid.y, 0.0));
        assert!(approx(v_mid.z, 0.0));
        // i = 4, phi = PI: vertex j = 0 is (0, -0.5, ~0).
        let v_end = vertex(&geometry, 4 * 3);
        assert!(approx(v_end.x, 0.0));
        assert!(approx(v_end.y, -0.5));
        assert!(approx(v_end.z, 0.0));
    }

    #[test]
    fn test_lathe_geometry_phi_start() {
        // phi_start = PI/2 rotates the whole lathe by a quarter turn.
        let geometry = LatheGeometry::new(LatheParameters {
            segments: 4,
            phi_start: FRAC_PI_2,
            ..default_params()
        });
        // i = 0, phi = PI/2: vertex j = 1 (profile (0.5, 0)) is (0.5, 0, 0).
        let v = vertex(&geometry, 1);
        assert!(approx(v.x, 0.5), "v={v:?}");
        assert!(approx(v.y, 0.0));
        assert!(approx(v.z, 0.0));
    }

    #[test]
    fn test_lathe_geometry_phi_clamp() {
        // phi_length > 2PI is clamped to 2PI for generation, but the original
        // value is preserved in `parameters`.
        let clamped = LatheGeometry::new(LatheParameters {
            phi_length: PI * 3.0,
            ..default_params()
        });
        assert!(approx(clamped.parameters.phi_length, PI * 3.0));
        let full = LatheGeometry::new(LatheParameters {
            phi_length: PI * 2.0,
            ..default_params()
        });
        assert_eq!(
            f32_array(&clamped, "position"),
            f32_array(&full, "position"),
            "phi_length = 3PI must generate the same vertices as 2PI"
        );
        // Negative phi_length clamps to 0.
        let zero = LatheGeometry::new(LatheParameters {
            phi_length: -1.0,
            ..default_params()
        });
        assert_eq!(
            f32_array(&zero, "position"),
            f32_array(&LatheGeometry::new(LatheParameters {
                phi_length: 0.0,
                ..default_params()
            }), "position")
        );
    }

    #[test]
    fn test_lathe_geometry_vertex_index_counts() {
        let geometry = LatheGeometry::default();
        let p = &geometry.parameters;
        let expected_vertices = (p.segments + 1) * p.points.len() as u32;
        let expected_indices = p.segments * (p.points.len() as u32 - 1) * 6;
        assert_eq!(geometry.vertex_count(), expected_vertices);
        assert_eq!(geometry.index_count(), expected_indices);
        assert_eq!(expected_vertices, 39);
        assert_eq!(expected_indices, 144);
    }

    #[test]
    fn test_lathe_geometry_normals() {
        // The precomputed meridian normals for the default profile.
        let geometry = LatheGeometry::default();
        // i = 0 (phi = 0): normal = (0, initNormals.y, initNormals.x).
        let n0 = normal(&geometry, 0);
        assert!(approx(n0.x, 0.0), "n0={n0:?}");
        assert!(approx(n0.y, -FRAC_1_SQRT_2), "n0={n0:?}");
        assert!(approx(n0.z, FRAC_1_SQRT_2));
        let n1 = normal(&geometry, 1);
        assert!(approx(n1.x, 0.0), "n1={n1:?}");
        assert!(approx(n1.y, 0.0));
        assert!(approx(n1.z, 1.0));
        let n2 = normal(&geometry, 2);
        assert!(approx(n2.x, 0.0), "n2={n2:?}");
        assert!(approx(n2.y, FRAC_1_SQRT_2));
        assert!(approx(n2.z, FRAC_1_SQRT_2));
        // At phi = PI/2 (i = 3 for 12 segments): normal = (initNormals.x, y, 0).
        let n3 = normal(&geometry, 3 * 3 + 1);
        assert!(approx(n3.x, 1.0), "n3={n3:?}");
        assert!(approx(n3.y, 0.0));
        assert!(approx(n3.z, 0.0));
    }

    #[test]
    fn test_lathe_geometry_uv() {
        let geometry = LatheGeometry::new(LatheParameters {
            segments: 4,
            ..default_params()
        });
        let uvs = f32_array(&geometry, "uv");
        assert!(approx(uvs[0], 0.0));
        assert!(approx(uvs[1], 0.0));
        let last = geometry.vertex_count() as usize - 1;
        assert!(approx(uvs[2 * last], 1.0));
        assert!(approx(uvs[2 * last + 1], 1.0));
        // uv.y follows the profile index.
        assert!(approx(uvs[3], 0.5));
    }

    #[test]
    fn test_lathe_geometry_empty_points() {
        let geometry = LatheGeometry::new(LatheParameters {
            points: Vec::new(),
            ..default_params()
        });
        assert_eq!(geometry.vertex_count(), 0);
        assert_eq!(geometry.index_count(), 0);
    }

    #[test]
    fn test_lathe_geometry_single_point() {
        // A single-point profile has no segment direction: upstream propagates
        // NaN normals; we must not panic.
        let geometry = LatheGeometry::new(LatheParameters {
            points: vec![Vector2::new(0.5, 0.0)],
            segments: 4,
            ..default_params()
        });
        assert_eq!(geometry.vertex_count(), 5);
        assert_eq!(geometry.index_count(), 0);
        let positions = f32_array(&geometry, "position");
        for chunk in positions.chunks_exact(3) {
            assert!(chunk[0].is_finite() && chunk[1].is_finite() && chunk[2].is_finite());
        }
    }

    #[test]
    fn test_lathe_geometry_zero_segments() {
        // segments = 0 produces a single degenerate row; must not panic.
        let geometry = LatheGeometry::new(LatheParameters {
            segments: 0,
            ..default_params()
        });
        assert_eq!(geometry.vertex_count(), 3);
        assert_eq!(geometry.index_count(), 0);
    }

    #[test]
    fn test_lathe_geometry_index_uint16() {
        let geometry = LatheGeometry::default();
        assert!(matches!(geometry.index(), Some(IndexArray::Uint16(_))));
        assert!(matches!(make_index_array(vec![0, 1, 65535]), IndexArray::Uint32(_)));
    }

    #[test]
    fn test_lathe_geometry_gpu_upload_bytes() {
        let geometry = LatheGeometry::default();
        match geometry.get_attribute("position") {
            Some(Attribute::F32(attr)) => {
                assert_eq!(attr.as_bytes().len(), attr.array.len() * 4);
                assert_eq!(attr.item_size, 3);
            }
            _ => panic!("expected F32 position attribute"),
        }
    }

    #[test]
    fn test_lathe_geometry_deref_and_into() {
        let geometry = LatheGeometry::default();
        assert_eq!(geometry.vertex_count(), 39);
        let _: &BufferGeometry = &geometry;
        let into: BufferGeometry = geometry.into_buffer_geometry();
        assert_eq!(into.vertex_count(), 39);
    }
}
