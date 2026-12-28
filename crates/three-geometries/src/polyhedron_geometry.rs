//! `PolyhedronGeometry` — 1:1 Rust port of Three.js r188
//! [`PolyhedronGeometry.js`](https://github.com/mrdoob/three.js/blob/dev/src/geometries/PolyhedronGeometry.js).
//!
//! A polyhedron is a solid in three dimensions with flat faces. This class
//! takes an array of vertices, projects them onto a sphere, and then divides
//! them up to the desired level of detail.
//!
//! # Algorithm
//!
//! 1. **Subdivide** — every input triangle is split into `(detail + 1)²`
//!    smaller triangles on a barycentric (triangular) grid.
//! 2. **Apply radius** — every generated vertex is normalized onto a sphere of
//!    `radius`.
//! 3. **Generate UVs** — azimuth/inclination unwrap followed by the two
//!    upstream seam corrections (`correctUVs`, `correctSeam`).
//! 4. **Normals** — `detail == 0` computes flat (per-face) normals through
//!    [`BufferGeometry::compute_vertex_normals`]; `detail > 0` normalizes the
//!    radial position copy into smooth normals.
//!
//! The output is always **non-indexed** (triangle soup), exactly like upstream.

#![allow(clippy::trivially_copy_pass_by_ref)] // JS-style API: `&Vector3` params are idiomatic.
#![allow(clippy::missing_const_for_fn)] // Parity with the JS source is the goal.
#![allow(clippy::float_cmp)] // 1:1 JS parity requires exact `== 0.0` / `== 1.0` comparisons.
#![allow(clippy::imprecise_flops)] // `sqrt(x*x + y*y)` must match JS bit-for-bit, not `hypot`.
#![allow(clippy::suboptimal_flops)] // `2.0 * x` etc. mirror the JS source.
#![allow(clippy::chunks_exact_to_as_chunks)] // MSRV 1.85 < slice::as_chunks (1.88); `chunks_exact` is the MSRV-safe idiom.

use std::f32::consts::PI;
use std::ops::{Deref, DerefMut};

use three_math::{Vector2, Vector3};

use crate::{Attribute, BufferGeometry};

/// Number of scalar components per position / normal vertex.
const COMPONENTS_3: u32 = 3;
/// Number of scalar components per UV vertex.
const COMPONENTS_2: u32 = 2;

/// Parameters for [`PolyhedronGeometry`].
///
/// Mirrors the upstream `parameters` object. `vertices` is a flat array of
/// XYZ triples describing the base shape; `indices` is a flat array of triangle
/// indices into `vertices`.
#[derive(Clone, Debug)]
pub struct PolyhedronParameters {
    /// Flat array of vertices (`x, y, z, x, y, z, ...`).
    pub vertices: Vec<f32>,
    /// Flat array of triangle indices into `vertices`.
    pub indices: Vec<u32>,
    /// Radius of the sphere the vertices are projected onto.
    pub radius: f32,
    /// Subdivision level. `0` keeps the base faces; higher values add vertices.
    pub detail: u32,
}

impl Default for PolyhedronParameters {
    /// Returns the upstream constructor defaults: empty buffers, `radius = 1`,
    /// `detail = 0`.
    fn default() -> Self {
        Self {
            vertices: Vec::new(),
            indices: Vec::new(),
            radius: 1.0,
            detail: 0,
        }
    }
}

/// A polyhedron geometry: a flat-faced solid projected onto a sphere.
///
/// The generated [`BufferGeometry`] is non-indexed. With `detail == 0` the
/// normals are flat (one per face); with `detail > 0` they are smooth (radial).
pub struct PolyhedronGeometry {
    /// Constructor parameters (frozen snapshot).
    pub parameters: PolyhedronParameters,
    geometry: BufferGeometry,
}

impl PolyhedronGeometry {
    /// Builds a new polyhedron geometry from `parameters`.
    #[must_use]
    pub fn new(parameters: PolyhedronParameters) -> Self {
        let geometry = build_polyhedron(
            &parameters.vertices,
            &parameters.indices,
            parameters.radius,
            parameters.detail,
        );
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

impl Default for PolyhedronGeometry {
    /// Returns a geometry built from [`PolyhedronParameters::default`].
    fn default() -> Self {
        Self::new(PolyhedronParameters::default())
    }
}

impl Deref for PolyhedronGeometry {
    type Target = BufferGeometry;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.geometry
    }
}

impl DerefMut for PolyhedronGeometry {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.geometry
    }
}

/// Builds the non-indexed buffer geometry shared by [`PolyhedronGeometry`] and
/// the Platonic-solid generators (tetrahedron, octahedron, dodecahedron,
/// icosahedron).
///
/// Out-of-range vertex indices produce `NaN` components, matching the
/// JavaScript behaviour where `undefined` propagates through the math.
pub(crate) fn build_polyhedron(
    vertices: &[f32],
    indices: &[u32],
    radius: f32,
    detail: u32,
) -> BufferGeometry {
    let mut vertex_buffer: Vec<f32> = Vec::new();
    let mut uv_buffer: Vec<f32> = Vec::new();

    subdivide(vertices, indices, detail, &mut vertex_buffer);
    apply_radius(&mut vertex_buffer, radius);
    generate_uvs(&vertex_buffer, &mut uv_buffer);

    let mut geometry = BufferGeometry::new();
    let normals = vertex_buffer.clone();
    geometry.set_attribute("position", Attribute::f32(vertex_buffer, COMPONENTS_3));
    geometry.set_attribute("normal", Attribute::f32(normals, COMPONENTS_3));
    geometry.set_attribute("uv", Attribute::f32(uv_buffer, COMPONENTS_2));

    if detail == 0 {
        // Flat normals: each face's three vertices share the face normal.
        geometry.compute_vertex_normals();
    } else {
        // Smooth normals: normalize the radial position copy.
        geometry.normalize_normals();
    }

    geometry
}

/// Step 1: subdivides every input face `detail` times into `vertex_buffer`.
fn subdivide(vertices: &[f32], indices: &[u32], detail: u32, vertex_buffer: &mut Vec<f32>) {
    for face in indices.chunks_exact(3) {
        let a = get_vertex_by_index(vertices, face[0]);
        let b = get_vertex_by_index(vertices, face[1]);
        let c = get_vertex_by_index(vertices, face[2]);
        subdivide_face(&a, &b, &c, detail, vertex_buffer);
    }
}

/// Reads vertex `index` from the flat `vertices` array.
///
/// Out-of-range indices yield `NaN` components (JavaScript `undefined` parity).
fn get_vertex_by_index(vertices: &[f32], index: u32) -> Vector3 {
    let stride = index as usize * 3;
    Vector3::new(
        vertices.get(stride).copied().unwrap_or(f32::NAN),
        vertices.get(stride + 1).copied().unwrap_or(f32::NAN),
        vertices.get(stride + 2).copied().unwrap_or(f32::NAN),
    )
}

/// Subdivides a single face `(a, b, c)` into `(detail + 1)²` triangles and
/// pushes the result onto `vertex_buffer`.
fn subdivide_face(
    a: &Vector3,
    b: &Vector3,
    c: &Vector3,
    detail: u32,
    vertex_buffer: &mut Vec<f32>,
) {
    let cols = detail as usize + 1;

    // We use this multidimensional array as a data structure for creating the
    // subdivision.
    let mut v: Vec<Vec<Vector3>> = Vec::with_capacity(cols + 1);

    // Construct all of the vertices for this subdivision.
    for i in 0..=cols {
        let mut row: Vec<Vector3> = Vec::with_capacity(cols - i + 1);
        let aj = a.lerp(c, i as f32 / cols as f32);
        let bj = b.lerp(c, i as f32 / cols as f32);
        let rows = cols - i;
        for j in 0..=rows {
            if j == 0 && i == cols {
                row.push(aj);
            } else {
                row.push(aj.lerp(&bj, j as f32 / rows as f32));
            }
        }
        v.push(row);
    }

    // Construct all of the faces.
    for i in 0..cols {
        for j in 0..(2 * (cols - i) - 1) {
            let k = j / 2;
            if j % 2 == 0 {
                push_vertex(&v[i][k + 1], vertex_buffer);
                push_vertex(&v[i + 1][k], vertex_buffer);
                push_vertex(&v[i][k], vertex_buffer);
            } else {
                push_vertex(&v[i][k + 1], vertex_buffer);
                push_vertex(&v[i + 1][k + 1], vertex_buffer);
                push_vertex(&v[i + 1][k], vertex_buffer);
            }
        }
    }
}

/// Pushes one vertex (XYZ) onto the flat buffer.
fn push_vertex(vertex: &Vector3, vertex_buffer: &mut Vec<f32>) {
    vertex_buffer.push(vertex.x);
    vertex_buffer.push(vertex.y);
    vertex_buffer.push(vertex.z);
}

/// Step 2: normalizes every vertex onto a sphere of `radius`.
fn apply_radius(vertex_buffer: &mut [f32], radius: f32) {
    for chunk in vertex_buffer.chunks_exact_mut(3) {
        let vertex = Vector3::new(chunk[0], chunk[1], chunk[2]);
        let vertex = vertex.normalize().multiply_scalar(radius);
        chunk[0] = vertex.x;
        chunk[1] = vertex.y;
        chunk[2] = vertex.z;
    }
}

/// Step 3: azimuth/inclination UV unwrap followed by the seam corrections.
fn generate_uvs(vertex_buffer: &[f32], uv_buffer: &mut Vec<f32>) {
    for chunk in vertex_buffer.chunks_exact(3) {
        let vertex = Vector3::new(chunk[0], chunk[1], chunk[2]);
        let u = azimuth(&vertex) / 2.0 / PI + 0.5;
        let v = inclination(&vertex) / PI + 0.5;
        uv_buffer.push(u);
        uv_buffer.push(1.0 - v);
    }

    correct_uvs(vertex_buffer, uv_buffer);
    correct_seam(uv_buffer);
}

/// Handles the case when a face straddles the seam (upstream issue #3269).
fn correct_seam(uv_buffer: &mut [f32]) {
    for chunk in uv_buffer.chunks_exact_mut(6) {
        // UV data of a single face.
        let x0 = chunk[0];
        let x1 = chunk[2];
        let x2 = chunk[4];

        let max = js_max(x0, js_max(x1, x2));
        let min = js_min(x0, js_min(x1, x2));

        // 0.9 is somewhat arbitrary (upstream comment).
        if max > 0.9 && min < 0.1 {
            if x0 < 0.2 {
                chunk[0] += 1.0;
            }
            if x1 < 0.2 {
                chunk[2] += 1.0;
            }
            if x2 < 0.2 {
                chunk[4] += 1.0;
            }
        }
    }
}

/// Applies the two upstream `correctUV` rules to `uv_buffer[stride]`.
fn correct_uv(uv_buffer: &mut [f32], stride: usize, uv: &Vector2, vector: &Vector3, azimuth: f32) {
    if azimuth < 0.0 && uv.x == 1.0 {
        uv_buffer[stride] = uv.x - 1.0;
    }

    if vector.x == 0.0 && vector.z == 0.0 {
        uv_buffer[stride] = azimuth / 2.0 / PI + 0.5;
    }
}

/// Corrects the U coordinate of faces whose centroid azimuth is negative.
fn correct_uvs(vertex_buffer: &[f32], uv_buffer: &mut [f32]) {
    let mut i = 0;
    let mut j = 0;
    while i < vertex_buffer.len() {
        let a = Vector3::new(vertex_buffer[i], vertex_buffer[i + 1], vertex_buffer[i + 2]);
        let b = Vector3::new(
            vertex_buffer[i + 3],
            vertex_buffer[i + 4],
            vertex_buffer[i + 5],
        );
        let c = Vector3::new(
            vertex_buffer[i + 6],
            vertex_buffer[i + 7],
            vertex_buffer[i + 8],
        );

        let uv_a = Vector2::new(uv_buffer[j], uv_buffer[j + 1]);
        let uv_b = Vector2::new(uv_buffer[j + 2], uv_buffer[j + 3]);
        let uv_c = Vector2::new(uv_buffer[j + 4], uv_buffer[j + 5]);

        let centroid = a.add(&b).add(&c).divide_scalar(3.0);
        let azi = azimuth(&centroid);

        correct_uv(uv_buffer, j, &uv_a, &a, azi);
        correct_uv(uv_buffer, j + 2, &uv_b, &b, azi);
        correct_uv(uv_buffer, j + 4, &uv_c, &c, azi);

        i += 9;
        j += 6;
    }
}

/// Angle around the Y axis, counter-clockwise when looking from above.
fn azimuth(vector: &Vector3) -> f32 {
    vector.z.atan2(-vector.x)
}

/// Angle above the XZ plane.
fn inclination(vector: &Vector3) -> f32 {
    (-vector.y).atan2((vector.x * vector.x + vector.z * vector.z).sqrt())
}

/// JavaScript-compatible `Math.max`: propagates `NaN` and preserves `-0.0`.
fn js_max(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a > b {
        a
    } else if b > a {
        b
    } else if a.is_sign_negative() {
        a
    } else {
        b
    }
}

/// JavaScript-compatible `Math.min`: propagates `NaN` and preserves `-0.0`.
fn js_min(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a < b {
        a
    } else if b < a {
        b
    } else if a.is_sign_negative() {
        a
    } else {
        b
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
    fn test_polyhedron_default_parameters() {
        let p = PolyhedronParameters::default();
        assert!(p.vertices.is_empty());
        assert!(p.indices.is_empty());
        assert_eq!(p.radius, 1.0);
        assert_eq!(p.detail, 0);
        assert_eq!(format!("{:?}", p.clone()), format!("{:?}", p));
        assert_eq!(
            format!("{:?}", p),
            format!("{:?}", PolyhedronParameters::default())
        );
    }

    #[test]
    fn test_polyhedron_empty_geometry() {
        let geometry = PolyhedronGeometry::default();
        assert_eq!(geometry.vertex_count(), 0);
        assert_eq!(geometry.index_count(), 0);
        assert!(f32_array(&geometry, "position").is_empty());
        assert!(f32_array(&geometry, "normal").is_empty());
        assert!(f32_array(&geometry, "uv").is_empty());
        assert_eq!(geometry.parameters.radius, 1.0);
    }

    #[test]
    fn test_polyhedron_subdivide() {
        // A single triangle subdivides into (detail + 1)^2 triangles.
        let vertices = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let indices = [0_u32, 1, 2];
        for (detail, expected) in [(0_u32, 3_usize), (1, 12), (2, 27), (3, 48)] {
            let geometry = PolyhedronGeometry::new(PolyhedronParameters {
                vertices: vertices.to_vec(),
                indices: indices.to_vec(),
                radius: 1.0,
                detail,
            });
            assert_eq!(
                geometry.vertex_count() as usize,
                expected,
                "detail={detail}"
            );
            assert_eq!(geometry.index_count(), 0, "polyhedra are non-indexed");
        }
    }

    #[test]
    fn test_polyhedron_subdivide_face_winding() {
        // detail = 0 emits the face as (b, c, a) — a cyclic permutation of the
        // input winding, exactly like upstream.
        let vertices = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let indices = [0_u32, 1, 2];
        let geometry = PolyhedronGeometry::new(PolyhedronParameters {
            vertices: vertices.to_vec(),
            indices: indices.to_vec(),
            radius: 1.0,
            detail: 0,
        });
        let positions = f32_array(&geometry, "position");
        // (b, c, a) = (0,1,0), (0,0,1), (1,0,0)
        assert!(approx_vec(
            Vector3::new(positions[0], positions[1], positions[2]),
            Vector3::new(0.0, 1.0, 0.0)
        ));
        assert!(approx_vec(
            Vector3::new(positions[3], positions[4], positions[5]),
            Vector3::new(0.0, 0.0, 1.0)
        ));
        assert!(approx_vec(
            Vector3::new(positions[6], positions[7], positions[8]),
            Vector3::new(1.0, 0.0, 0.0)
        ));
    }

    #[test]
    fn test_polyhedron_radius() {
        // Every generated vertex lies on the sphere of the requested radius.
        let vertices = [
            1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, -1.0,
        ];
        let indices = [2_u32, 1, 0, 0, 3, 2, 1, 3, 0, 2, 3, 1];
        for radius in [0.5_f32, 1.0, 3.25] {
            let geometry = PolyhedronGeometry::new(PolyhedronParameters {
                vertices: vertices.to_vec(),
                indices: indices.to_vec(),
                radius,
                detail: 2,
            });
            let positions = f32_array(&geometry, "position");
            for chunk in positions.chunks_exact(3) {
                let v = Vector3::new(chunk[0], chunk[1], chunk[2]);
                assert!(
                    approx(v.length(), radius),
                    "len={} radius={radius}",
                    v.length()
                );
            }
        }
    }

    #[test]
    fn test_polyhedron_compute_vertex_normals() {
        // detail == 0 -> flat normals: each face's three normals are identical
        // and unit length.
        let vertices = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let indices = [0_u32, 1, 2];
        let geometry = PolyhedronGeometry::new(PolyhedronParameters {
            vertices: vertices.to_vec(),
            indices: indices.to_vec(),
            radius: 1.0,
            detail: 0,
        });
        let normals = f32_array(&geometry, "normal");
        assert_eq!(normals.len(), 9);
        let n0 = Vector3::new(normals[0], normals[1], normals[2]);
        let n1 = Vector3::new(normals[3], normals[4], normals[5]);
        let n2 = Vector3::new(normals[6], normals[7], normals[8]);
        assert!(approx_vec(n0, n1));
        assert!(approx_vec(n1, n2));
        assert!(approx(n0.length(), 1.0));
        // The face normal of (1,0,0),(0,1,0),(0,0,1) is (1,1,1)/sqrt(3).
        let expected = Vector3::new(1.0, 1.0, 1.0).normalize();
        assert!(approx_vec(n0, expected), "n0={n0:?} expected={expected:?}");
    }

    #[test]
    fn test_polyhedron_smooth_normals() {
        // detail > 0 -> smooth normals: every normal is the radial unit vector.
        let vertices = [
            1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, -1.0,
        ];
        let indices = [2_u32, 1, 0, 0, 3, 2, 1, 3, 0, 2, 3, 1];
        let geometry = PolyhedronGeometry::new(PolyhedronParameters {
            vertices: vertices.to_vec(),
            indices: indices.to_vec(),
            radius: 2.0,
            detail: 1,
        });
        let positions = f32_array(&geometry, "position");
        let normals = f32_array(&geometry, "normal");
        assert_eq!(positions.len(), normals.len());
        for (p, n) in positions.chunks_exact(3).zip(normals.chunks_exact(3)) {
            let pos = Vector3::new(p[0], p[1], p[2]);
            let nrm = Vector3::new(n[0], n[1], n[2]);
            assert!(approx_vec(nrm, pos.normalize()), "nrm={nrm:?} pos={pos:?}");
        }
    }

    #[test]
    fn test_polyhedron_uv_unwrap() {
        // Known azimuth/inclination cases (radius = 1, single face, no seam).
        // The face (a, b, c) is emitted as (b, c, a) by the subdivision.
        let vertices = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0];
        let indices = [0_u32, 1, 2];
        let geometry = PolyhedronGeometry::new(PolyhedronParameters {
            vertices: vertices.to_vec(),
            indices: indices.to_vec(),
            radius: 1.0,
            detail: 0,
        });
        let uvs = f32_array(&geometry, "uv");
        // The pole vertex (0, 1, 0) has x == z == 0, so correctUV recomputes its
        // u from the *face centroid* azimuth (3PI/4 -> 0.875), not its own
        // atan2(0, 0) == 0. This is upstream issue #3269 behaviour.
        let expected = [
            (0.75, 0.5),  // (0,0,1): azimuth = PI/2 -> u = 0.75
            (0.875, 1.0), // (0,1,0): pole rule -> u = centroid azimuth -> 0.875
            (1.0, 0.5),   // (1,0,0): azimuth = PI -> u = 1
        ];
        for (i, (u, v)) in expected.iter().enumerate() {
            assert!(
                approx(uvs[2 * i], *u),
                "u[{}]={} expected={u}",
                i,
                uvs[2 * i]
            );
            assert!(
                approx(uvs[2 * i + 1], *v),
                "v[{}]={} expected={v}",
                i,
                uvs[2 * i + 1]
            );
        }
    }

    #[test]
    fn test_polyhedron_uv_south_pole() {
        // The south pole (0, -1, 0) has inclination = +PI/2 -> v = 1 ->
        // uv.y = 0, and the pole rule sets u from the centroid azimuth.
        let vertices = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0];
        let indices = [0_u32, 1, 2];
        let geometry = PolyhedronGeometry::new(PolyhedronParameters {
            vertices: vertices.to_vec(),
            indices: indices.to_vec(),
            radius: 1.0,
            detail: 0,
        });
        let uvs = f32_array(&geometry, "uv");
        // Emitted (b, c, a) = (0,0,1), (0,-1,0), (1,0,0). The south pole is
        // vertex 1: centroid azimuth 3PI/4 -> u = 0.875, uv.y = 0.
        assert!(approx(uvs[2], 0.875), "south pole u={}", uvs[2]);
        assert!(approx(uvs[3], 0.0), "south pole v={}", uvs[3]);
    }

    #[test]
    fn test_polyhedron_uv_range() {
        // v is always in [0, 1]; u is in [0, 1] unless the seam correction
        // pushed it above 1.
        let vertices = [
            1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, -1.0,
        ];
        let indices = [2_u32, 1, 0, 0, 3, 2, 1, 3, 0, 2, 3, 1];
        let geometry = PolyhedronGeometry::new(PolyhedronParameters {
            vertices: vertices.to_vec(),
            indices: indices.to_vec(),
            radius: 1.0,
            detail: 3,
        });
        let uvs = f32_array(&geometry, "uv");
        for chunk in uvs.chunks_exact(2) {
            assert!(chunk[0].is_finite());
            assert!(chunk[1].is_finite());
            assert!(chunk[1] >= 0.0 && chunk[1] <= 1.0, "v={}", chunk[1]);
            assert!(chunk[0] >= 0.0 && chunk[0] <= 2.0, "u={}", chunk[0]);
        }
    }

    #[test]
    fn test_polyhedron_azimuth_inclination() {
        assert!(approx(azimuth(&Vector3::new(1.0, 0.0, 0.0)), PI));
        assert!(approx(azimuth(&Vector3::new(-1.0, 0.0, 0.0)), 0.0));
        assert!(approx(azimuth(&Vector3::new(0.0, 0.0, 1.0)), FRAC_PI_2));
        assert!(approx(azimuth(&Vector3::new(0.0, 0.0, -1.0)), -FRAC_PI_2));
        assert!(approx(
            inclination(&Vector3::new(0.0, 1.0, 0.0)),
            -FRAC_PI_2
        ));
        assert!(approx(
            inclination(&Vector3::new(0.0, -1.0, 0.0)),
            FRAC_PI_2
        ));
        assert!(approx(inclination(&Vector3::new(1.0, 0.0, 0.0)), 0.0));
        assert!(approx(inclination(&Vector3::new(0.0, 0.0, 1.0)), 0.0));
    }

    #[test]
    fn test_polyhedron_correct_seam() {
        // Face straddling the seam: u values near 0 and 1 get +1 on the low side.
        let mut uvs = [0.95_f32, 0.5, 0.05, 0.5, 0.5, 0.5];
        correct_seam(&mut uvs);
        assert!(approx(uvs[0], 0.95));
        assert!(approx(uvs[2], 1.05));
        assert!(approx(uvs[4], 0.5));

        // No seam: unchanged.
        let mut uvs = [0.5_f32, 0.5, 0.6, 0.5, 0.7, 0.5];
        correct_seam(&mut uvs);
        assert_eq!(uvs, [0.5, 0.5, 0.6, 0.5, 0.7, 0.5]);

        // max > 0.9 but min >= 0.1: unchanged.
        let mut uvs = [0.95_f32, 0.5, 0.2, 0.5, 0.5, 0.5];
        correct_seam(&mut uvs);
        assert_eq!(uvs, [0.95, 0.5, 0.2, 0.5, 0.5, 0.5]);
    }

    #[test]
    fn test_polyhedron_correct_uv() {
        // azimuth < 0 and uv.x == 1 -> uv.x - 1.
        let mut uvs = [1.0_f32, 0.5];
        correct_uv(
            &mut uvs,
            0,
            &Vector2::new(1.0, 0.5),
            &Vector3::new(1.0, 0.0, 0.0),
            -1.0,
        );
        assert!(approx(uvs[0], 0.0));

        // vector on the Y axis (x == 0 && z == 0) -> recompute from azimuth.
        let mut uvs = [0.3_f32, 0.5];
        correct_uv(
            &mut uvs,
            0,
            &Vector2::new(0.3, 0.5),
            &Vector3::new(0.0, 1.0, 0.0),
            1.0,
        );
        assert!(approx(uvs[0], 1.0 / 2.0 / PI + 0.5));

        // No correction.
        let mut uvs = [0.4_f32, 0.5];
        correct_uv(
            &mut uvs,
            0,
            &Vector2::new(0.4, 0.5),
            &Vector3::new(1.0, 0.0, 0.0),
            1.0,
        );
        assert!(approx(uvs[0], 0.4));
    }

    #[test]
    fn test_polyhedron_out_of_range_index() {
        // Out-of-range vertex indices propagate NaN through the lerp, like JS
        // `undefined` arithmetic (the whole face becomes NaN).
        let geometry = PolyhedronGeometry::new(PolyhedronParameters {
            vertices: vec![1.0, 0.0, 0.0],
            indices: vec![0, 1, 2],
            radius: 1.0,
            detail: 0,
        });
        let positions = f32_array(&geometry, "position");
        assert_eq!(positions.len(), 9);
        assert!(
            positions.iter().all(|v| v.is_nan()),
            "positions={positions:?}"
        );
    }

    #[test]
    fn test_polyhedron_js_max_min() {
        assert_eq!(js_max(1.0, 2.0), 2.0);
        assert_eq!(js_min(1.0, 2.0), 1.0);
        assert!(js_max(f32::NAN, 2.0).is_nan());
        assert!(js_min(f32::NAN, 2.0).is_nan());
        assert!(js_max(-0.0, 0.0).is_sign_negative());
        assert!(js_min(-0.0, 0.0).is_sign_negative());
    }

    #[test]
    fn test_polyhedron_gpu_upload_bytes() {
        // The attribute array is contiguous Pod memory: 4 bytes per f32.
        let geometry = PolyhedronGeometry::default();
        let _ = geometry; // silence unused when the empty case is all we need
        let geometry = PolyhedronGeometry::new(PolyhedronParameters {
            vertices: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            indices: vec![0, 1, 2],
            radius: 1.0,
            detail: 1,
        });
        match geometry.get_attribute("position") {
            Some(Attribute::F32(attr)) => {
                assert_eq!(attr.as_bytes().len(), attr.array.len() * 4);
                assert_eq!(attr.item_size, 3);
            }
            _ => panic!("expected F32 position attribute"),
        }
    }

    #[test]
    fn test_polyhedron_deref_and_into() {
        let geometry = PolyhedronGeometry::new(PolyhedronParameters {
            vertices: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            indices: vec![0, 1, 2],
            radius: 1.0,
            detail: 0,
        });
        // Deref exposes the BufferGeometry surface.
        assert_eq!(geometry.vertex_count(), 3);
        let _: &BufferGeometry = &geometry;
        let into: BufferGeometry = geometry.into_buffer_geometry();
        assert_eq!(into.vertex_count(), 3);
    }

    #[test]
    fn test_polyhedron_unique_vertices_tetrahedron() {
        // The tetrahedron input projected onto the unit sphere has exactly 4
        // distinct corners.
        let vertices = [
            1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, -1.0,
        ];
        let indices = [2_u32, 1, 0, 0, 3, 2, 1, 3, 0, 2, 3, 1];
        let geometry = PolyhedronGeometry::new(PolyhedronParameters {
            vertices: vertices.to_vec(),
            indices: indices.to_vec(),
            radius: 1.0,
            detail: 0,
        });
        let unique = unique_positions(&geometry);
        assert_eq!(unique.len(), 4);
        let s = (3.0_f32).sqrt();
        let expected = [
            [(1.0 / s * 1e6).round() as i32; 3],
            [
                (-1.0 / s * 1e6).round() as i32,
                (-1.0 / s * 1e6).round() as i32,
                (1.0 / s * 1e6).round() as i32,
            ],
            [
                (-1.0 / s * 1e6).round() as i32,
                (1.0 / s * 1e6).round() as i32,
                (-1.0 / s * 1e6).round() as i32,
            ],
            [
                (1.0 / s * 1e6).round() as i32,
                (-1.0 / s * 1e6).round() as i32,
                (-1.0 / s * 1e6).round() as i32,
            ],
        ];
        for e in expected {
            assert!(unique.contains(&e), "missing {e:?} in {unique:?}");
        }
    }
}
