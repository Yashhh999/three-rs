//! `RingGeometry` â€” 1:1 Rust port of Three.js r188 `src/geometries/RingGeometry.js`.
//!
//! A two-dimensional ring geometry in the XY plane, facing +Z. Vertices are
//! generated from the inside of the ring to the outside, one row per
//! `phiSegments` step, and each row is a full `thetaSegments` sweep.

#![allow(clippy::trivially_copy_pass_by_ref)] // JS-style API: small value params by ref.
#![allow(clippy::missing_const_for_fn)] // Parity with JS is the goal, not const-ness.
#![allow(clippy::float_cmp)] // 1:1 JS parity requires exact `== 0.0` comparisons.
#![allow(clippy::imprecise_flops)] // `sqrt(x*x + y*y)` must match JS bit-for-bit.
#![allow(clippy::suboptimal_flops)] // `2.0 * x` etc. mirror the JS source.
#![allow(clippy::needless_range_loop)] // Grid indexing mirrors the JS loops.
#![allow(clippy::manual_midpoint)] // `(x / outerRadius + 1) / 2` must match JS bit-for-bit.

use std::f32::consts::PI;
use std::ops::{Deref, DerefMut};

use crate::BufferGeometry;
use crate::box_geometry::{PrimitiveBuffers, build_primitive_geometry};

/// Parameters for [`RingGeometry`].
///
/// Field names match the upstream JavaScript object
/// `{ innerRadius, outerRadius, thetaSegments, phiSegments, thetaStart,
/// thetaLength }`.
///
/// **Note:** [`Default`] is derived and therefore yields all-zero values, as
/// required by the frozen contract. Use [`RingGeometryParameters::new`] for the
/// upstream Three.js defaults (`0.5, 1, 32, 1, 0, 2Ï€`).
#[derive(Default, Clone, Debug)]
pub struct RingGeometryParameters {
    /// The inner radius of the ring.
    pub inner_radius: f32,
    /// The outer radius of the ring.
    pub outer_radius: f32,
    /// Number of segments. A higher number means the ring will be more round.
    /// Minimum is `3`.
    pub theta_segments: u32,
    /// Number of segments per ring segment. Minimum is `1`.
    pub phi_segments: u32,
    /// Starting angle in radians.
    pub theta_start: f32,
    /// Central angle in radians.
    pub theta_length: f32,
}

impl RingGeometryParameters {
    /// Returns the upstream Three.js defaults.
    ///
    /// **Extension:** Three.js expresses these as constructor default
    /// arguments; Rust has no default arguments, so this constructor provides
    /// them explicitly.
    pub fn new() -> Self {
        Self {
            inner_radius: 0.5,
            outer_radius: 1.0,
            theta_segments: 32,
            phi_segments: 1,
            theta_start: 0.0,
            theta_length: PI * 2.0,
        }
    }
}

/// A two-dimensional ring geometry.
///
/// Wraps a [`BufferGeometry`] and exposes it through [`Deref`]. Construct with
/// [`RingGeometry::new`].
pub struct RingGeometry {
    /// The underlying buffer geometry.
    pub geometry: BufferGeometry,
    /// Constructor parameters.
    pub parameters: RingGeometryParameters,
}

impl RingGeometry {
    /// Constructs a new ring geometry from `parameters`.
    pub fn new(parameters: RingGeometryParameters) -> Self {
        let inner_radius = parameters.inner_radius;
        let outer_radius = parameters.outer_radius;
        let theta_segments = parameters.theta_segments.max(3);
        let phi_segments = parameters.phi_segments.max(1);
        let theta_start = parameters.theta_start;
        let theta_length = parameters.theta_length;

        let mut radius = inner_radius;
        let radius_step = (outer_radius - inner_radius) / phi_segments as f32;

        let mut buffers = PrimitiveBuffers::default();

        // generate vertices, normals and uvs

        for _ in 0..=phi_segments {
            for i in 0..=theta_segments {
                // values are generate from the inside of the ring to the outside

                let segment = theta_start + i as f32 / theta_segments as f32 * theta_length;

                // vertex

                let x = radius * segment.cos();
                let y = radius * segment.sin();

                buffers.positions.push([x, y, 0.0]);

                // normal

                buffers.normals.push([0.0, 0.0, 1.0]);

                // uv

                buffers.uvs.push([
                    (x / outer_radius + 1.0) / 2.0,
                    (y / outer_radius + 1.0) / 2.0,
                ]);
            }

            // increase the radius for next row of vertices

            radius += radius_step;
        }

        // indices

        for j in 0..phi_segments {
            let theta_segment_level = j * (theta_segments + 1);

            for i in 0..theta_segments {
                let segment = i + theta_segment_level;

                let a = segment;
                let b = segment + theta_segments + 1;
                let c = segment + theta_segments + 2;
                let d = segment + 1;

                // faces

                buffers.indices.push(a);
                buffers.indices.push(b);
                buffers.indices.push(d);
                buffers.indices.push(b);
                buffers.indices.push(c);
                buffers.indices.push(d);
            }
        }

        let geometry = build_primitive_geometry(buffers);
        Self {
            geometry,
            parameters,
        }
    }

    /// Consumes the geometry and returns the underlying [`BufferGeometry`].
    pub fn into_buffer_geometry(self) -> BufferGeometry {
        self.geometry
    }
}

impl Deref for RingGeometry {
    type Target = BufferGeometry;

    fn deref(&self) -> &Self::Target {
        &self.geometry
    }
}

impl DerefMut for RingGeometry {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.geometry
    }
}

impl AsRef<BufferGeometry> for RingGeometry {
    fn as_ref(&self) -> &BufferGeometry {
        &self.geometry
    }
}

impl AsMut<BufferGeometry> for RingGeometry {
    fn as_mut(&mut self) -> &mut BufferGeometry {
        &mut self.geometry
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::box_geometry::prim_test_support::{indices, normals, positions, uvs};

    const EPSILON: f32 = 1e-5;

    fn assert_close(actual: f32, expected: f32, message: &str) {
        assert!(
            (actual - expected).abs() < EPSILON,
            "{message}: expected {expected}, got {actual}"
        );
    }

    fn assert_vec_close<const N: usize>(actual: [f32; N], expected: [f32; N], message: &str) {
        for (index, (actual, expected)) in actual.iter().zip(expected.iter()).enumerate() {
            assert_close(*actual, *expected, &format!("{message} [{index}]"));
        }
    }

    #[test]
    fn ring_geometry_inner_outer() {
        let geometry = RingGeometry::new(RingGeometryParameters {
            inner_radius: 0.5,
            outer_radius: 1.0,
            theta_segments: 4,
            phi_segments: 1,
            theta_start: 0.0,
            theta_length: PI * 2.0,
        });
        let p = positions(&geometry);

        // (phiSegments + 1) * (thetaSegments + 1) = 2 * 5 = 10 vertices.
        assert_eq!(p.len(), 10);
        assert_eq!(indices(&geometry).len(), 24);

        // First row is the inner radius, second row the outer radius.
        assert_vec_close(p[0], [0.5, 0.0, 0.0], "inner radius first vertex");
        assert_vec_close(p[5], [1.0, 0.0, 0.0], "outer radius first vertex");
    }

    #[test]
    fn ring_geometry_phi_segments() {
        let geometry = RingGeometry::new(RingGeometryParameters {
            inner_radius: 0.5,
            outer_radius: 1.0,
            theta_segments: 4,
            phi_segments: 2,
            theta_start: 0.0,
            theta_length: PI * 2.0,
        });
        let p = positions(&geometry);

        // 3 rows of 5 vertices.
        assert_eq!(p.len(), 15);
        assert_eq!(indices(&geometry).len(), 48);

        // Radii grow linearly from inner to outer.
        let inner = (p[0][0] * p[0][0] + p[0][1] * p[0][1]).sqrt();
        let middle = (p[5][0] * p[5][0] + p[5][1] * p[5][1]).sqrt();
        let outer = (p[10][0] * p[10][0] + p[10][1] * p[10][1]).sqrt();
        assert_close(inner, 0.5, "inner radius");
        assert_close(middle, 0.75, "middle radius");
        assert_close(outer, 1.0, "outer radius");
    }

    #[test]
    fn ring_geometry_uv() {
        let geometry = RingGeometry::new(RingGeometryParameters::new());
        let uv = uvs(&geometry);

        // uv = (vertex / outerRadius + 1) / 2, so the outer radius maps to 1.
        assert_vec_close(uv[0], [0.75, 0.5], "inner radius uv");
        let row = 32 + 1;
        assert_vec_close(uv[row], [1.0, 0.5], "outer radius uv");
    }

    #[test]
    fn ring_geometry_theta_start() {
        let geometry = RingGeometry::new(RingGeometryParameters {
            inner_radius: 0.5,
            outer_radius: 1.0,
            theta_segments: 4,
            phi_segments: 1,
            theta_start: PI / 2.0,
            theta_length: PI,
        });
        let p = positions(&geometry);

        // First vertex at PI/2, last at 3PI/2.
        assert_vec_close(p[0], [0.0, 0.5, 0.0], "theta_start = PI/2 first");
        assert_vec_close(p[4], [0.0, -0.5, 0.0], "theta_start = PI/2 last");
    }

    #[test]
    fn ring_geometry_segments_clamped() {
        let geometry = RingGeometry::new(RingGeometryParameters {
            inner_radius: 0.5,
            outer_radius: 1.0,
            theta_segments: 1,
            phi_segments: 0,
            theta_start: 0.0,
            theta_length: PI * 2.0,
        });
        // thetaSegments clamped to 3, phiSegments to 1 -> 2 * 4 = 8 vertices.
        assert_eq!(positions(&geometry).len(), 8);
        assert_eq!(indices(&geometry).len(), 18);
    }

    #[test]
    fn ring_geometry_normals() {
        let geometry = RingGeometry::new(RingGeometryParameters::new());
        for normal in normals(&geometry) {
            assert_eq!(normal, [0.0, 0.0, 1.0]);
        }
    }

    #[test]
    fn ring_geometry_parameters_default() {
        let default = RingGeometryParameters::default();
        assert_eq!(default.inner_radius, 0.0);
        assert_eq!(default.outer_radius, 0.0);
        assert_eq!(default.theta_segments, 0);
        assert_eq!(default.phi_segments, 0);
        assert_eq!(default.theta_start, 0.0);
        assert_eq!(default.theta_length, 0.0);

        let upstream = RingGeometryParameters::new();
        assert_eq!(upstream.inner_radius, 0.5);
        assert_eq!(upstream.outer_radius, 1.0);
        assert_eq!(upstream.theta_segments, 32);
        assert_eq!(upstream.phi_segments, 1);
        assert_eq!(upstream.theta_start, 0.0);
        assert_close(upstream.theta_length, PI * 2.0, "theta_length");
    }

    #[test]
    fn ring_geometry_bounding_sphere() {
        let mut geometry = RingGeometry::new(RingGeometryParameters::new()).into_buffer_geometry();
        geometry.compute_bounding_sphere();
        let sphere = geometry
            .bounding_sphere
            .as_ref()
            .expect("bounding sphere must be computed");
        assert_close(sphere.radius, 1.0, "ring bounding radius");
        assert_close(sphere.center.x, 0.0, "center x");
        assert_close(sphere.center.y, 0.0, "center y");
        assert_close(sphere.center.z, 0.0, "center z");
    }
}
