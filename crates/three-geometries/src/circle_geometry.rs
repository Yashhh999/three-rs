//! `CircleGeometry` â€” 1:1 Rust port of Three.js r188 `src/geometries/CircleGeometry.js`.
//!
//! A simple shape of Euclidean geometry, built from a number of triangular
//! segments oriented around a central point and extending as far out as a given
//! radius. It is built counter-clockwise from a start angle and a given central
//! angle, and can also be used to create regular polygons.

#![allow(clippy::trivially_copy_pass_by_ref)] // JS-style API: small value params by ref.
#![allow(clippy::missing_const_for_fn)] // Parity with JS is the goal, not const-ness.
#![allow(clippy::float_cmp)] // 1:1 JS parity requires exact `== 0.0` comparisons.
#![allow(clippy::imprecise_flops)] // `sqrt(x*x + y*y)` must match JS bit-for-bit.
#![allow(clippy::suboptimal_flops)] // `2.0 * x` etc. mirror the JS source.
#![allow(clippy::needless_range_loop)] // Grid indexing mirrors the JS loops.
#![allow(clippy::manual_midpoint)] // `(x / radius + 1) / 2` must match JS bit-for-bit.

use std::f32::consts::PI;
use std::ops::{Deref, DerefMut};

use crate::BufferGeometry;
use crate::box_geometry::{PrimitiveBuffers, build_primitive_geometry};

/// Parameters for [`CircleGeometry`].
///
/// Field names match the upstream JavaScript object
/// `{ radius, segments, thetaStart, thetaLength }`.
///
/// **Note:** [`Default`] is derived and therefore yields all-zero values, as
/// required by the frozen contract. Use [`CircleGeometryParameters::new`] for
/// the upstream Three.js defaults (`1, 32, 0, 2Ï€`).
#[derive(Default, Clone, Debug)]
pub struct CircleGeometryParameters {
    /// Radius of the circle.
    pub radius: f32,
    /// Number of segments (triangles), minimum = `3`.
    pub segments: u32,
    /// Start angle for first segment in radians.
    pub theta_start: f32,
    /// The central angle, often called theta, of the circular sector in
    /// radians. The default value results in a complete circle.
    pub theta_length: f32,
}

impl CircleGeometryParameters {
    /// Returns the upstream Three.js defaults.
    ///
    /// **Extension:** Three.js expresses these as constructor default
    /// arguments; Rust has no default arguments, so this constructor provides
    /// them explicitly.
    pub fn new() -> Self {
        Self {
            radius: 1.0,
            segments: 32,
            theta_start: 0.0,
            theta_length: PI * 2.0,
        }
    }
}

/// A circle geometry in the XY plane, facing +Z.
///
/// Wraps a [`BufferGeometry`] and exposes it through [`Deref`]. Construct with
/// [`CircleGeometry::new`].
pub struct CircleGeometry {
    /// The underlying buffer geometry.
    pub geometry: BufferGeometry,
    /// Constructor parameters.
    pub parameters: CircleGeometryParameters,
}

impl CircleGeometry {
    /// Constructs a new circle geometry from `parameters`.
    pub fn new(parameters: CircleGeometryParameters) -> Self {
        let radius = parameters.radius;
        let segments = parameters.segments.max(3);
        let theta_start = parameters.theta_start;
        let theta_length = parameters.theta_length;

        let mut buffers = PrimitiveBuffers::default();

        // center point

        buffers.positions.push([0.0, 0.0, 0.0]);
        buffers.normals.push([0.0, 0.0, 1.0]);
        buffers.uvs.push([0.5, 0.5]);

        for s in 0..=segments {
            let segment = theta_start + s as f32 / segments as f32 * theta_length;

            // vertex

            let x = radius * segment.cos();
            let y = radius * segment.sin();

            buffers.positions.push([x, y, 0.0]);

            // normal

            buffers.normals.push([0.0, 0.0, 1.0]);

            // uvs

            buffers
                .uvs
                .push([(x / radius + 1.0) / 2.0, (y / radius + 1.0) / 2.0]);
        }

        // indices

        for i in 1..=segments {
            buffers.indices.push(i);
            buffers.indices.push(i + 1);
            buffers.indices.push(0);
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

impl Deref for CircleGeometry {
    type Target = BufferGeometry;

    fn deref(&self) -> &Self::Target {
        &self.geometry
    }
}

impl DerefMut for CircleGeometry {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.geometry
    }
}

impl AsRef<BufferGeometry> for CircleGeometry {
    fn as_ref(&self) -> &BufferGeometry {
        &self.geometry
    }
}

impl AsMut<BufferGeometry> for CircleGeometry {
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
    fn circle_geometry_theta_start() {
        // Quarter circle: 4 segments over PI/2.
        let geometry = CircleGeometry::new(CircleGeometryParameters {
            radius: 1.0,
            segments: 4,
            theta_start: 0.0,
            theta_length: PI / 2.0,
        });
        let p = positions(&geometry);

        // 1 center + (segments + 1) rim vertices.
        assert_eq!(p.len(), 6);
        assert_eq!(indices(&geometry).len(), 12);

        // Rim vertex 0 is at angle 0.
        assert_vec_close(p[1], [1.0, 0.0, 0.0], "theta_start = 0 first rim");
        // Rim vertex 4 is at angle PI/2.
        assert_vec_close(p[5], [0.0, 1.0, 0.0], "theta_start = 0 last rim");
    }

    #[test]
    fn circle_geometry_center() {
        let geometry = CircleGeometry::new(CircleGeometryParameters::new());
        let p = positions(&geometry);
        let n = normals(&geometry);
        let uv = uvs(&geometry);

        assert_eq!(p[0], [0.0, 0.0, 0.0]);
        assert_eq!(n[0], [0.0, 0.0, 1.0]);
        assert_eq!(uv[0], [0.5, 0.5]);
    }

    #[test]
    fn circle_geometry_uv() {
        let geometry = CircleGeometry::new(CircleGeometryParameters::new());
        let uv = uvs(&geometry);

        // Rim vertex at angle 0 maps to (1, 0.5); angle PI/2 maps to (0.5, 1).
        assert_vec_close(uv[1], [1.0, 0.5], "uv at angle 0");
        let quarter = 1 + 32 / 4;
        assert_vec_close(uv[quarter], [0.5, 1.0], "uv at angle PI/2");
    }

    #[test]
    fn circle_geometry_full_circle_counts() {
        let geometry = CircleGeometry::new(CircleGeometryParameters::new());
        assert_eq!(positions(&geometry).len(), 34);
        assert_eq!(normals(&geometry).len(), 34);
        assert_eq!(uvs(&geometry).len(), 34);
        assert_eq!(indices(&geometry).len(), 96);
    }

    #[test]
    fn circle_geometry_segments_clamped() {
        let geometry = CircleGeometry::new(CircleGeometryParameters {
            radius: 1.0,
            segments: 1,
            ..CircleGeometryParameters::new()
        });
        // Clamped to 3 segments -> 1 center + 4 rim = 5 vertices, 3 triangles.
        assert_eq!(positions(&geometry).len(), 5);
        assert_eq!(indices(&geometry).len(), 9);
    }

    #[test]
    fn circle_geometry_indices() {
        let geometry = CircleGeometry::new(CircleGeometryParameters {
            radius: 1.0,
            segments: 3,
            ..CircleGeometryParameters::new()
        });
        assert_eq!(indices(&geometry), vec![1, 2, 0, 2, 3, 0, 3, 4, 0]);
    }

    #[test]
    fn circle_geometry_parameters_default() {
        let default = CircleGeometryParameters::default();
        assert_eq!(default.radius, 0.0);
        assert_eq!(default.segments, 0);
        assert_eq!(default.theta_start, 0.0);
        assert_eq!(default.theta_length, 0.0);

        let upstream = CircleGeometryParameters::new();
        assert_eq!(upstream.radius, 1.0);
        assert_eq!(upstream.segments, 32);
        assert_eq!(upstream.theta_start, 0.0);
        assert_close(upstream.theta_length, PI * 2.0, "theta_length");
    }

    #[test]
    fn circle_geometry_bounding_sphere() {
        let mut geometry =
            CircleGeometry::new(CircleGeometryParameters::new()).into_buffer_geometry();
        geometry.compute_bounding_sphere();
        let sphere = geometry
            .bounding_sphere
            .as_ref()
            .expect("bounding sphere must be computed");
        assert_close(sphere.radius, 1.0, "unit circle bounding radius");
        assert_close(sphere.center.x, 0.0, "center x");
        assert_close(sphere.center.y, 0.0, "center y");
        assert_close(sphere.center.z, 0.0, "center z");
    }
}
