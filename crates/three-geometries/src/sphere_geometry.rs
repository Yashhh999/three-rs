//! `SphereGeometry` â€” 1:1 Rust port of Three.js r188 `src/geometries/SphereGeometry.js`.
//!
//! A sphere centred on the origin. The vertex grid is `widthSegments + 1` by
//! `heightSegments + 1`, swept by `phi` (horizontal) and `theta` (vertical).
//! The pole rows use the upstream `uOffset` trick (`Â±0.5 / widthSegments`) to
//! avoid a UV seam, and the first/last triangle of the pole rows is omitted
//! exactly like upstream.

#![allow(clippy::trivially_copy_pass_by_ref)] // JS-style API: small value params by ref.
#![allow(clippy::missing_const_for_fn)] // Parity with JS is the goal, not const-ness.
#![allow(clippy::float_cmp)] // 1:1 JS parity requires exact `== 0.0` comparisons.
#![allow(clippy::imprecise_flops)] // `sqrt(x*x + y*y)` must match JS bit-for-bit.
#![allow(clippy::suboptimal_flops)] // `2.0 * x` etc. mirror the JS source.
#![allow(clippy::needless_range_loop)] // Grid indexing mirrors the JS loops.

use std::f32::consts::PI;
use std::ops::{Deref, DerefMut};

use crate::box_geometry::{build_primitive_geometry, normalize_vec3, PrimitiveBuffers};
use crate::BufferGeometry;

/// Parameters for [`SphereGeometry`].
///
/// Field names match the upstream JavaScript object
/// `{ radius, widthSegments, heightSegments, phiStart, phiLength, thetaStart,
/// thetaLength }`.
///
/// **Note:** [`Default`] is derived and therefore yields all-zero values, as
/// required by the frozen contract. Use [`SphereGeometryParameters::new`] for
/// the upstream Three.js defaults (`1, 32, 16, 0, 2Ï€, 0, Ï€`).
#[derive(Default, Clone, Debug)]
pub struct SphereGeometryParameters {
    /// The sphere radius.
    pub radius: f32,
    /// The number of horizontal segments. Minimum value is `3`.
    pub width_segments: u32,
    /// The number of vertical segments. Minimum value is `2`.
    pub height_segments: u32,
    /// The horizontal starting angle in radians.
    pub phi_start: f32,
    /// The horizontal sweep angle size.
    pub phi_length: f32,
    /// The vertical starting angle in radians.
    pub theta_start: f32,
    /// The vertical sweep angle size.
    pub theta_length: f32,
}

impl SphereGeometryParameters {
    /// Returns the upstream Three.js defaults.
    ///
    /// **Extension:** Three.js expresses these as constructor default
    /// arguments; Rust has no default arguments, so this constructor provides
    /// them explicitly.
    pub fn new() -> Self {
        Self {
            radius: 1.0,
            width_segments: 32,
            height_segments: 16,
            phi_start: 0.0,
            phi_length: PI * 2.0,
            theta_start: 0.0,
            theta_length: PI,
        }
    }
}

/// A sphere geometry.
///
/// Wraps a [`BufferGeometry`] and exposes it through [`Deref`]. Construct with
/// [`SphereGeometry::new`].
pub struct SphereGeometry {
    /// The underlying buffer geometry.
    pub geometry: BufferGeometry,
    /// Constructor parameters.
    pub parameters: SphereGeometryParameters,
}

impl SphereGeometry {
    /// Constructs a new sphere geometry from `parameters`.
    pub fn new(parameters: SphereGeometryParameters) -> Self {
        let radius = parameters.radius;
        let width_segments = parameters.width_segments.max(3);
        let height_segments = parameters.height_segments.max(2);
        let phi_start = parameters.phi_start;
        let phi_length = parameters.phi_length;
        let theta_start = parameters.theta_start;
        let theta_length = parameters.theta_length;

        let theta_end = (theta_start + theta_length).min(PI);

        let mut index = 0_u32;
        let mut grid: Vec<Vec<u32>> = Vec::with_capacity(height_segments as usize + 1);
        let mut buffers = PrimitiveBuffers::default();

        // generate vertices, normals and uvs

        for iy in 0..=height_segments {
            let mut vertices_row = Vec::with_capacity(width_segments as usize + 1);

            let v = iy as f32 / height_segments as f32;
            let theta = theta_start + v * theta_length;

            let y = radius * theta.cos();
            let ring_radius = (radius * radius - y * y).sqrt();

            // special case for the poles

            let u_offset = if iy == 0 && theta_start == 0.0 {
                0.5 / width_segments as f32
            } else if iy == height_segments && theta_end == PI {
                -0.5 / width_segments as f32
            } else {
                0.0
            };

            for ix in 0..=width_segments {
                let u = ix as f32 / width_segments as f32;
                let phi = phi_start + u * phi_length;

                // vertex

                let vertex = [
                    -ring_radius * phi.cos(),
                    y,
                    ring_radius * phi.sin(),
                ];
                buffers.positions.push(vertex);

                // normal

                buffers.normals.push(normalize_vec3(vertex));

                // uv

                buffers.uvs.push([u + u_offset, 1.0 - v]);

                vertices_row.push(index);
                index += 1;
            }

            grid.push(vertices_row);
        }

        // indices

        for iy in 0..height_segments {
            for ix in 0..width_segments {
                let a = grid[iy as usize][ix as usize + 1];
                let b = grid[iy as usize][ix as usize];
                let c = grid[iy as usize + 1][ix as usize];
                let d = grid[iy as usize + 1][ix as usize + 1];

                if iy != 0 || theta_start > 0.0 {
                    buffers.indices.push(a);
                    buffers.indices.push(b);
                    buffers.indices.push(d);
                }
                if iy != height_segments - 1 || theta_end < PI {
                    buffers.indices.push(b);
                    buffers.indices.push(c);
                    buffers.indices.push(d);
                }
            }
        }

        let geometry = build_primitive_geometry(buffers);
        Self { geometry, parameters }
    }

    /// Consumes the geometry and returns the underlying [`BufferGeometry`].
    pub fn into_buffer_geometry(self) -> BufferGeometry {
        self.geometry
    }
}

impl Deref for SphereGeometry {
    type Target = BufferGeometry;

    fn deref(&self) -> &Self::Target {
        &self.geometry
    }
}

impl DerefMut for SphereGeometry {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.geometry
    }
}

impl AsRef<BufferGeometry> for SphereGeometry {
    fn as_ref(&self) -> &BufferGeometry {
        &self.geometry
    }
}

impl AsMut<BufferGeometry> for SphereGeometry {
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
    fn sphere_geometry_vertex_index_counts() {
        let geometry = SphereGeometry::new(SphereGeometryParameters::new());
        // (widthSegments + 1) * (heightSegments + 1) = 33 * 17
        assert_eq!(positions(&geometry).len(), 33 * 17);
        assert_eq!(normals(&geometry).len(), 33 * 17);
        assert_eq!(uvs(&geometry).len(), 33 * 17);
        // widthSegments * heightSegments * 2 triangles, minus the two pole rows.
        assert_eq!(indices(&geometry).len(), 32 * 16 * 6 - 2 * 32 * 3);
    }

    #[test]
    fn sphere_geometry_poles() {
        let geometry = SphereGeometry::new(SphereGeometryParameters::new());
        let p = positions(&geometry);
        let uv = uvs(&geometry);

        // North pole: first vertex, uOffset = +0.5 / widthSegments.
        assert_vec_close(p[0], [0.0, 1.0, 0.0], "north pole");
        assert_vec_close(uv[0], [0.5 / 32.0, 1.0], "north pole uv");

        // South pole: last vertex, uOffset = -0.5 / widthSegments.
        let last = p.len() - 1;
        assert_vec_close(p[last], [0.0, -1.0, 0.0], "south pole");
        assert_vec_close(uv[last], [1.0 - 0.5 / 32.0, 0.0], "south pole uv");
    }

    #[test]
    fn sphere_geometry_phi_theta() {
        // Half sphere: phi in [PI/2, 3PI/2].
        let half = SphereGeometry::new(SphereGeometryParameters {
            radius: 1.0,
            width_segments: 32,
            height_segments: 16,
            phi_start: PI / 2.0,
            phi_length: PI,
            theta_start: 0.0,
            theta_length: PI,
        });
        let p = positions(&half);
        let width_segments = 32;
        let height_segments = 16;

        // Equator row (iy = heightSegments / 2), ix = 0 -> phi = PI / 2.
        let row = (height_segments / 2) as usize;
        let equator_start = row * (width_segments + 1);
        assert_vec_close(
            p[equator_start],
            [0.0, 0.0, 1.0],
            "phi_start = PI/2 equator",
        );

        // Equator row, ix = widthSegments / 2 -> phi = PI.
        let mid = equator_start + (width_segments / 2) as usize;
        assert_vec_close(p[mid], [1.0, 0.0, 0.0], "phi = PI equator");

        // Full sphere: equator row, ix = 0 -> phi = 0 -> (-1, 0, 0).
        let full = SphereGeometry::new(SphereGeometryParameters::new());
        let full_p = positions(&full);
        let full_equator = (height_segments / 2) as usize * (width_segments + 1);
        assert_vec_close(full_p[full_equator], [-1.0, 0.0, 0.0], "phi = 0 equator");
    }

    #[test]
    fn sphere_geometry_theta_start() {
        // Lower hemisphere: theta in [PI/2, PI].
        let hemisphere = SphereGeometry::new(SphereGeometryParameters {
            radius: 1.0,
            width_segments: 8,
            height_segments: 4,
            phi_start: 0.0,
            phi_length: PI * 2.0,
            theta_start: PI / 2.0,
            theta_length: PI / 2.0,
        });
        let p = positions(&hemisphere);

        // First row is the equator.
        assert_vec_close(p[0], [-1.0, 0.0, 0.0], "theta_start = PI/2 first row");
        // Last row is the south pole.
        let last = p.len() - 1;
        assert_vec_close(p[last], [0.0, -1.0, 0.0], "theta_start = PI/2 last row");
    }

    #[test]
    fn sphere_geometry_segments_clamped() {
        // widthSegments < 3 and heightSegments < 2 are clamped upstream.
        let geometry = SphereGeometry::new(SphereGeometryParameters {
            radius: 1.0,
            width_segments: 1,
            height_segments: 1,
            ..SphereGeometryParameters::new()
        });
        // Clamped to 3 x 2 -> 4 * 3 = 12 vertices.
        assert_eq!(positions(&geometry).len(), 4 * 3);
        assert_eq!(indices(&geometry).len(), 18);
    }

    #[test]
    fn sphere_geometry_normals_are_unit() {
        let geometry = SphereGeometry::new(SphereGeometryParameters::new());
        for normal in normals(&geometry) {
            let length = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2])
                .sqrt();
            assert_close(length, 1.0, "sphere normal length");
        }
    }

    #[test]
    fn sphere_geometry_parameters_default() {
        let default = SphereGeometryParameters::default();
        assert_eq!(default.radius, 0.0);
        assert_eq!(default.width_segments, 0);
        assert_eq!(default.height_segments, 0);
        assert_eq!(default.phi_start, 0.0);
        assert_eq!(default.phi_length, 0.0);
        assert_eq!(default.theta_start, 0.0);
        assert_eq!(default.theta_length, 0.0);

        let upstream = SphereGeometryParameters::new();
        assert_eq!(upstream.radius, 1.0);
        assert_eq!(upstream.width_segments, 32);
        assert_eq!(upstream.height_segments, 16);
        assert_eq!(upstream.phi_start, 0.0);
        assert_close(upstream.phi_length, PI * 2.0, "phi_length");
        assert_eq!(upstream.theta_start, 0.0);
        assert_close(upstream.theta_length, PI, "theta_length");
    }

    #[test]
    fn sphere_geometry_bounding_sphere() {
        let mut geometry = SphereGeometry::new(SphereGeometryParameters::new()).into_buffer_geometry();
        geometry.compute_bounding_sphere();
        let sphere = geometry
            .bounding_sphere
            .as_ref()
            .expect("bounding sphere must be computed");
        assert_close(sphere.radius, 1.0, "unit sphere bounding radius");
        assert_close(sphere.center.x, 0.0, "center x");
        assert_close(sphere.center.y, 0.0, "center y");
        assert_close(sphere.center.z, 0.0, "center z");
    }
}
