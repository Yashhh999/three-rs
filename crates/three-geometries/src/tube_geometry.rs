//! `TubeGeometry` — 1:1 Rust port of Three.js r188
//! [`TubeGeometry.js`](https://github.com/mrdoob/three.js/blob/dev/src/geometries/TubeGeometry.js).
//!
//! Creates a tube that extrudes along a 3D curve.
//!
//! ```text
//!  path.getPointAt( i / tubularSegments )  ->  P
//!  Frenet frame (N, B) at sample i         ->  cross-section circle
//!  vertex = P + radius * ( cos(v) * N + sin(v) * B )
//! ```
//!
//! # Curve surface
//!
//! [`TubeGeometry`] consumes any type implementing the [`Curve3`] trait. The
//! trait mirrors the generic parts of Three.js `Curve.js`: only [`Curve3::get_point`]
//! is required; arc-length sampling, tangent estimation and
//! [`Curve3::compute_frenet_frames`] are provided as 1:1 default
//! implementations. Note that the upstream per-instance arc-length cache is not
//! reproduced (it requires interior mutability); the sampled values are
//! identical, only recomputed.
//!
//! The crate's [`crate::shape::Curve`] implements [`Curve3`] out of the box, so
//! any upstream curve (Catmull-Rom, Bézier, line, ...) can drive a tube
//! directly: `TubeParameters { path: Arc::new(curve), .. }`.
//!
//! The default path is the upstream
//! `new QuadraticBezierCurve3((-1,-1,0), (-1,1,0), (1,1,0))`.

#![allow(clippy::trivially_copy_pass_by_ref)] // JS-style API: `&Vector3` params are idiomatic.
#![allow(clippy::missing_const_for_fn)] // Parity with the JS source is the goal.
#![allow(clippy::float_cmp)] // 1:1 JS parity requires exact comparisons.
#![allow(clippy::imprecise_flops)] // `sqrt(x*x + y*y)` must match JS bit-for-bit.
#![allow(clippy::suboptimal_flops)] // `2.0 * x` etc. mirror the JS source.
#![allow(clippy::chunks_exact_to_as_chunks)] // MSRV 1.85 < slice::as_chunks (1.88); `chunks_exact` is the MSRV-safe idiom.

use std::f32::consts::PI;
use std::fmt::Debug;
use std::ops::{Deref, DerefMut};
use std::sync::Arc;

use three_math::{Vector3, clamp};

use crate::shape::FrenetFrames;
use crate::{Attribute, BufferGeometry, IndexArray};

/// Number of scalar components per position / normal vertex.
const COMPONENTS_3: u32 = 3;
/// Number of scalar components per UV vertex.
const COMPONENTS_2: u32 = 2;

/// `Number.EPSILON` from JavaScript (`2^-52`), used by the Frenet frame
/// computation. Distinct from `f32::EPSILON` (`2^-23`).
const NUMBER_EPSILON: f32 = f64::EPSILON as f32;

/// The default number of arc-length divisions (upstream `arcLengthDivisions`).
const ARC_LENGTH_DIVISIONS: u32 = 200;

/// A 3D curve that can be extruded into a tube.
///
/// This is the minimal curve surface [`TubeGeometry`] needs. It mirrors the
/// generic parts of Three.js `Curve.js`: [`Curve3::get_point`] is the only
/// required method; arc-length sampling ([`Curve3::get_point_at`]), tangent
/// estimation ([`Curve3::get_tangent_at`]) and Frenet frame computation
/// ([`Curve3::compute_frenet_frames`]) are provided as default implementations
/// ported 1:1 from upstream.
///
/// Any curve type (Catmull-Rom, Bézier, line, ...) can implement this trait
/// with a single [`Curve3::get_point`] method.
pub trait Curve3: Debug + Send + Sync {
    /// Returns a point on the curve at interpolation factor `t` in `[0, 1]`.
    fn get_point(&self, t: f32) -> Vector3;

    /// Returns the point at the arc-length parameter `u` in `[0, 1]`.
    ///
    /// Upstream `getPointAt`: maps `u` through the cumulative arc-length table
    /// and then evaluates [`Curve3::get_point`].
    fn get_point_at(&self, u: f32) -> Vector3 {
        let t = self.get_u_to_t_mapping(u, None);
        self.get_point(t)
    }

    /// Returns a unit tangent vector at `t` (finite difference, `delta = 1e-4`).
    ///
    /// Upstream `getTangent`.
    fn get_tangent(&self, t: f32) -> Vector3 {
        let delta = 0.0001;
        let mut t1 = t - delta;
        let mut t2 = t + delta;

        // Capping in case of danger.
        if t1 < 0.0 {
            t1 = 0.0;
        }
        if t2 > 1.0 {
            t2 = 1.0;
        }

        let pt1 = self.get_point(t1);
        let pt2 = self.get_point(t2);
        pt2.sub(&pt1).normalize()
    }

    /// Returns a unit tangent vector at the arc-length parameter `u`.
    ///
    /// Upstream `getTangentAt`.
    fn get_tangent_at(&self, u: f32) -> Vector3 {
        let t = self.get_u_to_t_mapping(u, None);
        self.get_tangent(t)
    }

    /// Returns the cumulative arc lengths at `divisions + 1` evenly spaced
    /// samples of [`Curve3::get_point`].
    ///
    /// Upstream `getLengths` (without the per-instance cache).
    fn get_lengths(&self, divisions: u32) -> Vec<f32> {
        let mut cache: Vec<f32> = Vec::with_capacity(divisions as usize + 1);
        cache.push(0.0);

        let mut last = self.get_point(0.0);
        let mut sum = 0.0;
        for p in 1..=divisions {
            let current = self.get_point(p as f32 / divisions as f32);
            sum += current.distance_to(&last);
            cache.push(sum);
            last = current;
        }
        cache
    }

    /// Maps an arc-length parameter `u` (or an absolute `distance`) to the
    /// curve parameter `t` via binary search over the arc-length table.
    ///
    /// Upstream `getUtoTmapping`. A `distance` of `0.0` is treated as "not
    /// provided" (JavaScript truthiness parity).
    fn get_u_to_t_mapping(&self, u: f32, distance: Option<f32>) -> f32 {
        let arc_length_s = self.get_lengths(ARC_LENGTH_DIVISIONS);
        let il = arc_length_s.len();

        let target_arc_length = match distance {
            Some(d) if d != 0.0 => d,
            _ => u * arc_length_s[il - 1],
        };

        // Binary search.
        let mut low: i32 = 0;
        let mut high: i32 = il as i32 - 1;
        let mut i: usize;
        while low <= high {
            i = (low + (high - low) / 2) as usize;
            let comparison = arc_length_s[i] - target_arc_length;
            if comparison < 0.0 {
                low = i as i32 + 1;
            } else if comparison > 0.0 {
                high = i as i32 - 1;
            } else {
                high = i as i32;
                break;
            }
        }
        i = high as usize;

        if arc_length_s[i] == target_arc_length {
            return i as f32 / (il - 1) as f32;
        }

        // Interpolate before and after the found index.
        let length_before = arc_length_s[i];
        let length_after = arc_length_s[i + 1];
        let segment_length = length_after - length_before;
        let segment_fraction = (target_arc_length - length_before) / segment_length;
        (i as f32 + segment_fraction) / (il - 1) as f32
    }

    /// Generates the Frenet frames (tangents, normals, binormals).
    ///
    /// Upstream `computeFrenetFrames`, see
    /// <http://www.cs.indiana.edu/pub/techreports/TR425.pdf>.
    fn compute_frenet_frames(&self, segments: u32, closed: bool) -> FrenetFrames {
        let segments = segments as usize;
        let mut tangents: Vec<Vector3> = Vec::with_capacity(segments + 1);
        let mut normals: Vec<Vector3> = Vec::with_capacity(segments + 1);
        let mut binormals: Vec<Vector3> = Vec::with_capacity(segments + 1);

        // Compute the tangent vectors for each segment on the curve.
        for i in 0..=segments {
            let u = i as f32 / segments as f32;
            tangents.push(self.get_tangent_at(u));
        }

        // Select an initial normal vector perpendicular to the first tangent
        // vector, and in the direction of the minimum tangent xyz component.
        let mut normal = Vector3::ZERO;
        let mut min = f32::MAX;
        let tx = tangents[0].x.abs();
        let ty = tangents[0].y.abs();
        let tz = tangents[0].z.abs();

        if tx <= min {
            min = tx;
            normal = Vector3::new(1.0, 0.0, 0.0);
        }
        if ty <= min {
            min = ty;
            normal = Vector3::new(0.0, 1.0, 0.0);
        }
        if tz <= min {
            normal = Vector3::new(0.0, 0.0, 1.0);
        }

        let mut vec = tangents[0].cross(&normal).normalize();
        normals.push(tangents[0].cross(&vec));
        binormals.push(tangents[0].cross(&normals[0]));

        // Compute the slowly-varying normal and binormal vectors for each
        // segment on the curve.
        for i in 1..=segments {
            normals.push(normals[i - 1]);
            binormals.push(binormals[i - 1]);

            vec = tangents[i - 1].cross(&tangents[i]);

            if vec.length() > NUMBER_EPSILON {
                vec = vec.normalize();
                let theta = clamp(tangents[i - 1].dot(&tangents[i]), -1.0, 1.0).acos();
                normals[i] = normals[i].apply_axis_angle(&vec, theta);
            }

            binormals[i] = tangents[i].cross(&normals[i]);
        }

        // If the curve is closed, postprocess the normal vectors so the first
        // and last normal vectors are the same.
        if closed {
            let mut theta = clamp(normals[0].dot(&normals[segments]), -1.0, 1.0).acos();
            theta /= segments as f32;

            let vec = normals[0].cross(&normals[segments]);
            if tangents[0].dot(&vec) > 0.0 {
                theta = -theta;
            }

            for i in 1..=segments {
                // Twist a little...
                normals[i] = normals[i].apply_axis_angle(&tangents[i], theta * i as f32);
                binormals[i] = tangents[i].cross(&normals[i]);
            }
        }

        FrenetFrames {
            tangents,
            normals,
            binormals,
        }
    }
}

/// Implements [`Curve3`] for the crate's [`crate::shape::Curve`] so any
/// upstream curve (Catmull-Rom, Bézier, line, ...) can drive a [`TubeGeometry`]
/// directly. 2D curves are lifted into the XY plane (`z = 0`), and Frenet
/// frames delegate to [`crate::shape::Curve::compute_frenet_frames`].
impl Curve3 for crate::shape::Curve {
    fn get_point(&self, t: f32) -> Vector3 {
        match self.get_point(t) {
            crate::shape::CurvePoint::V3(v) => v,
            crate::shape::CurvePoint::V2(v) => Vector3::new(v.x, v.y, 0.0),
        }
    }

    fn compute_frenet_frames(&self, segments: u32, closed: bool) -> FrenetFrames {
        crate::shape::Curve::compute_frenet_frames(self, segments, closed)
    }
}

/// Parameters for [`TubeGeometry`].
#[derive(Clone, Debug)]
pub struct TubeParameters {
    /// A 3D curve defining the path of the tube.
    pub path: Arc<dyn Curve3>,
    /// The number of segments that make up the tube.
    pub tubular_segments: u32,
    /// The radius of the tube.
    pub radius: f32,
    /// The number of segments that make up the cross-section.
    pub radial_segments: u32,
    /// Whether the tube is closed or not.
    pub closed: bool,
}

impl Default for TubeParameters {
    /// Returns the upstream constructor defaults: the quadratic Bézier path
    /// `((-1,-1,0), (-1,1,0), (1,1,0))`, `tubular_segments = 64`,
    /// `radius = 1`, `radial_segments = 8`, `closed = false`.
    fn default() -> Self {
        Self {
            path: Arc::new(DefaultTubePath::default()),
            tubular_segments: 64,
            radius: 1.0,
            radial_segments: 8,
            closed: false,
        }
    }
}

/// The default tube path: a quadratic Bézier curve matching upstream's
/// `new QuadraticBezierCurve3((-1,-1,0), (-1,1,0), (1,1,0))`.
#[derive(Debug, Clone, Copy)]
struct DefaultTubePath {
    v0: Vector3,
    v1: Vector3,
    v2: Vector3,
}

impl Default for DefaultTubePath {
    fn default() -> Self {
        Self {
            v0: Vector3::new(-1.0, -1.0, 0.0),
            v1: Vector3::new(-1.0, 1.0, 0.0),
            v2: Vector3::new(1.0, 1.0, 0.0),
        }
    }
}

impl Curve3 for DefaultTubePath {
    fn get_point(&self, t: f32) -> Vector3 {
        // QuadraticBezier(t, p0, p1, p2) = (1-t)^2 p0 + 2(1-t)t p1 + t^2 p2.
        let k = 1.0 - t;
        let p0 = k * k;
        let p1 = 2.0 * k * t;
        let p2 = t * t;
        Vector3::new(
            p0 * self.v0.x + p1 * self.v1.x + p2 * self.v2.x,
            p0 * self.v0.y + p1 * self.v1.y + p2 * self.v2.y,
            p0 * self.v0.z + p1 * self.v1.z + p2 * self.v2.z,
        )
    }
}

/// A tube geometry: a circular cross-section extruded along a 3D curve.
///
/// The generated [`BufferGeometry`] is indexed with
/// `(tubular_segments + 1) * (radial_segments + 1)` vertices and
/// `tubular_segments * radial_segments * 2` triangles. When `closed` is true
/// the last row of vertices duplicates the first row (the UVs differ).
pub struct TubeGeometry {
    /// Constructor parameters (frozen snapshot).
    pub parameters: TubeParameters,
    /// The tangents of the Frenet frames along the path.
    pub tangents: Vec<Vector3>,
    /// The normals of the Frenet frames along the path.
    pub normals: Vec<Vector3>,
    /// The binormals of the Frenet frames along the path.
    pub binormals: Vec<Vector3>,
    geometry: BufferGeometry,
}

impl TubeGeometry {
    /// Builds a new tube geometry from `parameters`.
    ///
    /// Segment counts are `u32`, so the upstream `Math.floor` is implicit.
    #[must_use]
    pub fn new(parameters: TubeParameters) -> Self {
        let tubular_segments = parameters.tubular_segments;
        let radius = parameters.radius;
        let radial_segments = parameters.radial_segments;
        let closed = parameters.closed;

        let frames = parameters
            .path
            .compute_frenet_frames(tubular_segments, closed);

        // Buffer data.
        let mut vertices: Vec<f32> = Vec::new();
        let mut normals_buffer: Vec<f32> = Vec::new();
        let mut uvs: Vec<f32> = Vec::new();
        let mut indices: Vec<u32> = Vec::new();

        // Create buffer data.
        for i in 0..tubular_segments {
            generate_segment(
                parameters.path.as_ref(),
                i,
                tubular_segments,
                radial_segments,
                radius,
                &frames,
                &mut vertices,
                &mut normals_buffer,
            );
        }

        // If the geometry is not closed, generate the last row of vertices and
        // normals at the regular position on the given path.
        //
        // If the geometry is closed, duplicate the first row of vertices and
        // normals (uvs will differ).
        let last = if closed { 0 } else { tubular_segments };
        generate_segment(
            parameters.path.as_ref(),
            last,
            tubular_segments,
            radial_segments,
            radius,
            &frames,
            &mut vertices,
            &mut normals_buffer,
        );

        // UVs are generated in a separate function. This makes it easy to
        // compute correct values for closed geometries.
        generate_uvs(tubular_segments, radial_segments, &mut uvs);

        // Finally create faces.
        generate_indices(tubular_segments, radial_segments, &mut indices);

        let mut geometry = BufferGeometry::new();
        geometry.set_index(IndexArray::from_vec(indices));
        geometry.set_attribute("position", Attribute::f32(vertices, COMPONENTS_3));
        geometry.set_attribute("normal", Attribute::f32(normals_buffer, COMPONENTS_3));
        geometry.set_attribute("uv", Attribute::f32(uvs, COMPONENTS_2));

        Self {
            parameters,
            tangents: frames.tangents,
            normals: frames.normals,
            binormals: frames.binormals,
            geometry,
        }
    }

    /// Consumes the geometry and returns the underlying [`BufferGeometry`].
    #[must_use]
    pub fn into_buffer_geometry(self) -> BufferGeometry {
        self.geometry
    }
}

impl Default for TubeGeometry {
    /// Returns a geometry built from [`TubeParameters::default`].
    fn default() -> Self {
        Self::new(TubeParameters::default())
    }
}

impl Deref for TubeGeometry {
    type Target = BufferGeometry;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.geometry
    }
}

impl DerefMut for TubeGeometry {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.geometry
    }
}

/// Generates one row of vertices and normals at path sample `i`.
fn generate_segment(
    path: &dyn Curve3,
    i: u32,
    tubular_segments: u32,
    radial_segments: u32,
    radius: f32,
    frames: &FrenetFrames,
    vertices: &mut Vec<f32>,
    normals_buffer: &mut Vec<f32>,
) {
    // We use getPointAt to sample evenly distributed points from the given path.
    let p = path.get_point_at(i as f32 / tubular_segments as f32);

    // Retrieve corresponding normal and binormal.
    let n = &frames.normals[i as usize];
    let b = &frames.binormals[i as usize];

    // Generate normals and vertices for the current segment.
    for j in 0..=radial_segments {
        let v = j as f32 / radial_segments as f32 * PI * 2.0;

        let sin = v.sin();
        let cos = -v.cos();

        // Normal.
        let normal = Vector3::new(
            cos * n.x + sin * b.x,
            cos * n.y + sin * b.y,
            cos * n.z + sin * b.z,
        )
        .normalize();
        normals_buffer.push(normal.x);
        normals_buffer.push(normal.y);
        normals_buffer.push(normal.z);

        // Vertex.
        let vertex = Vector3::new(
            p.x + radius * normal.x,
            p.y + radius * normal.y,
            p.z + radius * normal.z,
        );
        vertices.push(vertex.x);
        vertices.push(vertex.y);
        vertices.push(vertex.z);
    }
}

/// Generates the UVs for every row of the tube.
fn generate_uvs(tubular_segments: u32, radial_segments: u32, uvs: &mut Vec<f32>) {
    for i in 0..=tubular_segments {
        for j in 0..=radial_segments {
            let u = i as f32 / tubular_segments as f32;
            let v = j as f32 / radial_segments as f32;
            uvs.push(u);
            uvs.push(v);
        }
    }
}

/// Generates the triangle indices of the tube.
fn generate_indices(tubular_segments: u32, radial_segments: u32, indices: &mut Vec<u32>) {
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
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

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

    /// A closed unit circle in the XY plane, used to exercise the closed
    /// Frenet frame postprocessing.
    #[derive(Debug, Clone, Copy)]
    struct CircleCurve;

    impl Curve3 for CircleCurve {
        fn get_point(&self, t: f32) -> Vector3 {
            let angle = t * PI * 2.0;
            Vector3::new(angle.cos(), angle.sin(), 0.0)
        }
    }

    /// A straight line from the origin to (1, 0, 0), used to check that
    /// arc-length mapping is the identity for uniform curves.
    #[derive(Debug, Clone, Copy)]
    struct LineCurve;

    impl Curve3 for LineCurve {
        fn get_point(&self, t: f32) -> Vector3 {
            Vector3::new(t, 0.0, 0.0)
        }
    }

    #[test]
    fn test_tube_default_parameters() {
        let p = TubeParameters::default();
        assert_eq!(p.tubular_segments, 64);
        assert_eq!(p.radius, 1.0);
        assert_eq!(p.radial_segments, 8);
        assert!(!p.closed);
        assert_eq!(format!("{:?}", p.clone()), format!("{:?}", p));
        // The default path is the upstream quadratic Bézier.
        assert!(approx_vec(
            p.path.get_point(0.0),
            Vector3::new(-1.0, -1.0, 0.0)
        ));
        assert!(approx_vec(
            p.path.get_point(1.0),
            Vector3::new(1.0, 1.0, 0.0)
        ));
        assert!(approx_vec(
            p.path.get_point(0.5),
            Vector3::new(-0.5, 0.5, 0.0)
        ));
    }

    #[test]
    fn test_tube_geometry_path_closed() {
        // closed = false: the last row samples the end of the path.
        let open = TubeGeometry::default();
        let rows = open.parameters.tubular_segments as usize + 1;
        let cols = open.parameters.radial_segments as usize + 1;
        let first = vertex(&open, 0);
        let last = vertex(&open, (rows - 1) * cols);
        assert!(
            !approx_vec(first, last),
            "open tube first={first:?} last={last:?}"
        );

        // closed = true: the last row duplicates the first row.
        let closed = TubeGeometry::new(TubeParameters {
            closed: true,
            ..TubeParameters::default()
        });
        let first = vertex(&closed, 0);
        let last = vertex(&closed, (rows - 1) * cols);
        assert!(
            approx_vec(first, last),
            "closed tube first={first:?} last={last:?}"
        );
    }

    #[test]
    fn test_tube_geometry_counts() {
        let geometry = TubeGeometry::default();
        let p = &geometry.parameters;
        let expected_vertices = (p.tubular_segments + 1) * (p.radial_segments + 1);
        let expected_indices = p.tubular_segments * p.radial_segments * 6;
        assert_eq!(geometry.vertex_count(), expected_vertices);
        assert_eq!(geometry.index_count(), expected_indices);
        assert_eq!(expected_vertices, 585);
        assert_eq!(expected_indices, 3072);
    }

    #[test]
    fn test_tube_geometry_frenet_frames() {
        let geometry = TubeGeometry::default();
        let p = &geometry.parameters;
        let expected = p.tubular_segments as usize + 1;
        assert_eq!(geometry.tangents.len(), expected);
        assert_eq!(geometry.normals.len(), expected);
        assert_eq!(geometry.binormals.len(), expected);

        for i in 0..expected {
            let t = geometry.tangents[i];
            let n = geometry.normals[i];
            let b = geometry.binormals[i];
            assert!(approx(t.length(), 1.0), "tangent {i}={t:?}");
            assert!(approx(n.length(), 1.0), "normal {i}={n:?}");
            assert!(approx(b.length(), 1.0), "binormal {i}={b:?}");
            // The frame is orthonormal.
            assert!(approx(t.dot(&n), 0.0), "t.n {i}");
            assert!(approx(t.dot(&b), 0.0), "t.b {i}");
            assert!(approx(n.dot(&b), 0.0), "n.b {i}");
        }
    }

    #[test]
    fn test_tube_geometry_first_vertex() {
        // The first path point is (-1, -1, 0) and the first cross-section
        // normal is -N (v = 0 -> cos = -1, sin = 0).
        let geometry = TubeGeometry::new(TubeParameters {
            tubular_segments: 8,
            radial_segments: 8,
            radius: 2.0,
            ..TubeParameters::default()
        });
        let v0 = vertex(&geometry, 0);
        let n0 = geometry.normals[0];
        let expected = Vector3::new(-1.0, -1.0, 0.0).sub(&n0.multiply_scalar(2.0));
        assert!(approx_vec(v0, expected), "v0={v0:?} expected={expected:?}");
    }

    #[test]
    fn test_tube_geometry_radius() {
        // Every vertex of a row lies at `radius` from the row centre. The
        // centre is the average of the first `radial_segments` vertices, which
        // form a complete circle (the +1-th vertex duplicates the first).
        let geometry = TubeGeometry::new(TubeParameters {
            tubular_segments: 8,
            radial_segments: 16,
            radius: 3.0,
            ..TubeParameters::default()
        });
        let cols = geometry.parameters.radial_segments as usize + 1;
        let unique = geometry.parameters.radial_segments as usize;
        let rows = geometry.parameters.tubular_segments as usize + 1;
        let positions = f32_array(&geometry, "position");
        for row in 0..rows {
            let mut center = Vector3::ZERO;
            for col in 0..unique {
                let idx = row * cols + col;
                center = center.add(&Vector3::new(
                    positions[3 * idx],
                    positions[3 * idx + 1],
                    positions[3 * idx + 2],
                ));
            }
            center = center.multiply_scalar(1.0 / unique as f32);
            for col in 0..cols {
                let idx = row * cols + col;
                let v = Vector3::new(
                    positions[3 * idx],
                    positions[3 * idx + 1],
                    positions[3 * idx + 2],
                );
                assert!(
                    (v.distance_to(&center) - 3.0).abs() < 1e-4,
                    "row {row} col {col}: dist={} v={v:?} center={center:?}",
                    v.distance_to(&center)
                );
            }
        }
    }

    #[test]
    fn test_tube_geometry_uv() {
        let geometry = TubeGeometry::new(TubeParameters {
            tubular_segments: 4,
            radial_segments: 4,
            ..TubeParameters::default()
        });
        let uvs = f32_array(&geometry, "uv");
        assert!(approx(uvs[0], 0.0));
        assert!(approx(uvs[1], 0.0));
        let last = geometry.vertex_count() as usize - 1;
        assert!(approx(uvs[2 * last], 1.0));
        assert!(approx(uvs[2 * last + 1], 1.0));
    }

    #[test]
    fn test_tube_geometry_closed_frenet_frames() {
        // For a closed curve the first and last normals must coincide after
        // the upstream postprocessing.
        let path = CircleCurve;
        let frames = path.compute_frenet_frames(16, true);
        assert_eq!(frames.tangents.len(), 17);
        assert!(
            approx_vec(frames.normals[0], frames.normals[16]),
            "n0={:?} n16={:?}",
            frames.normals[0],
            frames.normals[16]
        );
        // And the tube built on it is closed.
        let geometry = TubeGeometry::new(TubeParameters {
            path: Arc::new(CircleCurve),
            tubular_segments: 16,
            radius: 0.5,
            radial_segments: 8,
            closed: true,
        });
        let cols = 9;
        let first = vertex(&geometry, 0);
        let last = vertex(&geometry, 16 * cols);
        assert!(approx_vec(first, last), "first={first:?} last={last:?}");
    }

    #[test]
    fn test_curve3_get_tangent() {
        let circle = CircleCurve;
        // d/dt (cos 2πt, sin 2πt) at t = 0 is (0, 2π, 0) -> (0, 1, 0).
        // The finite-difference tangent at the clamped endpoint t = 0 is
        // one-sided, so allow a looser epsilon (the chord tilts by ~delta/2).
        let tangent = circle.get_tangent(0.0);
        assert!((tangent.x - 0.0).abs() < 1e-3, "tangent={tangent:?}");
        assert!((tangent.y - 1.0).abs() < 1e-3, "tangent={tangent:?}");
        assert!((tangent.z - 0.0).abs() < 1e-3, "tangent={tangent:?}");
        // At t = 0.25 the tangent is (-1, 0, 0) (symmetric stencil, 2nd order).
        let tangent = circle.get_tangent(0.25);
        assert!(
            approx_vec(tangent, Vector3::new(-1.0, 0.0, 0.0)),
            "tangent={tangent:?}"
        );
    }

    #[test]
    fn test_curve3_get_point_at_endpoints() {
        let circle = CircleCurve;
        assert!(approx_vec(circle.get_point_at(0.0), circle.get_point(0.0)));
        assert!(approx_vec(circle.get_point_at(1.0), circle.get_point(1.0)));
        // A uniform curve maps u == t.
        let line = LineCurve;
        for u in [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0] {
            let t = line.get_u_to_t_mapping(u, None);
            assert!(approx(t, u), "u={u} t={t}");
        }
    }

    #[test]
    fn test_curve3_get_lengths() {
        let line = LineCurve;
        let lengths = line.get_lengths(10);
        assert_eq!(lengths.len(), 11);
        for (i, &l) in lengths.iter().enumerate() {
            assert!(approx(l, i as f32 / 10.0), "i={i} l={l}");
        }
        // The circle circumference is 2π.
        let circle = CircleCurve;
        let lengths = circle.get_lengths(1000);
        let total = lengths[lengths.len() - 1];
        assert!((total - PI * 2.0).abs() < 1e-3, "circumference={total}");
    }

    #[test]
    fn test_curve3_get_u_to_t_mapping_distance() {
        let line = LineCurve;
        // An absolute distance of 0.5 on the unit line maps to t = 0.5.
        let t = line.get_u_to_t_mapping(0.0, Some(0.5));
        assert!(approx(t, 0.5), "t={t}");
        // A distance of 0.0 is treated as "not provided" (JS truthiness).
        let t = line.get_u_to_t_mapping(0.25, Some(0.0));
        assert!(approx(t, 0.25), "t={t}");
    }

    #[test]
    fn test_tube_geometry_index_uint16() {
        let geometry = TubeGeometry::default();
        assert!(matches!(geometry.index(), Some(IndexArray::U16(_))));
        assert!(matches!(
            IndexArray::from_vec(vec![0, 1, 65535]),
            IndexArray::U32(_)
        ));
    }

    #[test]
    fn test_tube_geometry_degenerate() {
        // A zero-length path (all samples at the origin) must not panic.
        #[derive(Debug, Clone, Copy)]
        struct PointCurve;
        impl Curve3 for PointCurve {
            fn get_point(&self, _t: f32) -> Vector3 {
                Vector3::ZERO
            }
        }
        let geometry = TubeGeometry::new(TubeParameters {
            path: Arc::new(PointCurve),
            tubular_segments: 4,
            radius: 1.0,
            radial_segments: 4,
            closed: false,
        });
        let positions = f32_array(&geometry, "position");
        for chunk in positions.chunks_exact(3) {
            assert!(chunk[0].is_finite() && chunk[1].is_finite() && chunk[2].is_finite());
        }
    }

    #[test]
    fn test_tube_geometry_gpu_upload_bytes() {
        let geometry = TubeGeometry::default();
        match geometry.get_attribute("position") {
            Some(Attribute::F32(attr)) => {
                assert_eq!(attr.as_bytes().len(), attr.array.len() * 4);
                assert_eq!(attr.item_size, 3);
            }
            _ => panic!("expected F32 position attribute"),
        }
    }

    #[test]
    fn test_tube_geometry_deref_and_into() {
        let geometry = TubeGeometry::default();
        assert_eq!(geometry.vertex_count(), 585);
        let _: &BufferGeometry = &geometry;
        let into: BufferGeometry = geometry.into_buffer_geometry();
        assert_eq!(into.vertex_count(), 585);
    }

    #[test]
    fn test_frenet_frames_default() {
        let frames = FrenetFrames::default();
        assert!(frames.tangents.is_empty());
        assert!(frames.normals.is_empty());
        assert!(frames.binormals.is_empty());
    }

    #[test]
    fn test_tube_geometry_antipodal_vertices() {
        // With radial_segments = 8, vertex j = 0 and j = 4 sit at opposite ends
        // of a diameter of the cross-section circle.
        let geometry = TubeGeometry::new(TubeParameters {
            tubular_segments: 4,
            radial_segments: 8,
            radius: 1.0,
            ..TubeParameters::default()
        });
        let v0 = vertex(&geometry, 0);
        let v4 = vertex(&geometry, 4);
        assert!(approx(v0.distance_to(&v4), 2.0), "antipodal distance");
    }
}
