//! `CapsuleGeometry` â€” 1:1 Rust port of Three.js r188 `src/geometries/CapsuleGeometry.js`.
//!
//! A capsule (a cylinder with hemispherical caps) centred on the origin along
//! the Y axis. r188 generates the surface directly as a
//! `(numVerticalSegments + 1) x (radialSegments + 1)` grid: the bottom cap,
//! the cylindrical middle section and the top cap are three contiguous blocks
//! of rows, and the UV `v` coordinate is arc-length parameterised over the
//! whole profile.
//!
//! **Contract note:** `.three-rs/CONTRACTS.md` Â§5.3 names the middle-section
//! parameter `length` (the historical Three.js name); r188's
//! `CapsuleGeometry.js` renamed it to `height`. This port follows the frozen
//! contract and uses `length`.

#![allow(clippy::trivially_copy_pass_by_ref)] // JS-style API: small value params by ref.
#![allow(clippy::missing_const_for_fn)] // Parity with JS is the goal, not const-ness.
#![allow(clippy::float_cmp)] // 1:1 JS parity requires exact `== 0.0` comparisons.
#![allow(clippy::imprecise_flops)] // `sqrt(x*x + y*y)` must match JS bit-for-bit.
#![allow(clippy::suboptimal_flops)] // `2.0 * x` etc. mirror the JS source.
#![allow(clippy::needless_range_loop)] // Grid indexing mirrors the JS loops.

use std::f32::consts::PI;
use std::ops::{Deref, DerefMut};

use crate::BufferGeometry;
use crate::box_geometry::{PrimitiveBuffers, build_primitive_geometry, normalize_vec3};

/// Parameters for [`CapsuleGeometry`].
///
/// Field names match `.three-rs/CONTRACTS.md` Â§5.3
/// `{ radius, length, capSegments, radialSegments, heightSegments }`.
///
/// **Note:** [`Default`] is derived and therefore yields all-zero values, as
/// required by the frozen contract. Use [`CapsuleGeometryParameters::new`] for
/// the upstream Three.js defaults (`1, 1, 4, 8, 1`).
#[derive(Default, Clone, Debug)]
pub struct CapsuleGeometryParameters {
    /// Radius of the capsule.
    pub radius: f32,
    /// Length of the middle cylindrical section.
    ///
    /// Upstream r188 names this field `height`; the frozen contract specifies
    /// `length`.
    pub length: f32,
    /// Number of curve segments used to build each cap.
    pub cap_segments: u32,
    /// Number of segmented faces around the circumference of the capsule. Must
    /// be an integer >= 3.
    pub radial_segments: u32,
    /// Number of rows of faces along the height of the middle section. Must be
    /// an integer >= 1.
    pub height_segments: u32,
}

impl CapsuleGeometryParameters {
    /// Returns the upstream Three.js defaults.
    ///
    /// **Extension:** Three.js expresses these as constructor default
    /// arguments; Rust has no default arguments, so this constructor provides
    /// them explicitly.
    pub fn new() -> Self {
        Self {
            radius: 1.0,
            length: 1.0,
            cap_segments: 4,
            radial_segments: 8,
            height_segments: 1,
        }
    }
}

/// A capsule geometry.
///
/// Wraps a [`BufferGeometry`] and exposes it through [`Deref`]. Construct with
/// [`CapsuleGeometry::new`].
pub struct CapsuleGeometry {
    /// The underlying buffer geometry.
    pub geometry: BufferGeometry,
    /// Constructor parameters.
    pub parameters: CapsuleGeometryParameters,
}

impl CapsuleGeometry {
    /// Constructs a new capsule geometry from `parameters`.
    pub fn new(parameters: CapsuleGeometryParameters) -> Self {
        let radius = parameters.radius;
        let length = parameters.length.max(0.0);
        let cap_segments = parameters.cap_segments.max(1);
        let radial_segments = parameters.radial_segments.max(3);
        let height_segments = parameters.height_segments.max(1);

        let mut buffers = PrimitiveBuffers::default();

        let half_height = length / 2.0;
        let cap_arc_length = (PI / 2.0) * radius;
        let cylinder_part_length = length;
        let total_arc_length = 2.0 * cap_arc_length + cylinder_part_length;

        let num_vertical_segments = cap_segments * 2 + height_segments;
        let vertices_per_row = radial_segments + 1;

        // generate vertices, normals, and uvs

        for iy in 0..=num_vertical_segments {
            // Each branch computes the profile point and the arc length at the
            // start of the row. The four values are always assigned, so they
            // are produced by a single if/else expression.
            let (current_arc_length, profile_y, profile_radius, normal_y_component) = if iy
                <= cap_segments
            {
                // bottom cap
                let segment_progress = iy as f32 / cap_segments as f32;
                let angle = (segment_progress * PI) / 2.0;
                let profile_y = -half_height - radius * angle.cos();
                let profile_radius = radius * angle.sin();
                let normal_y_component = -radius * angle.cos();
                let current_arc_length = segment_progress * cap_arc_length;
                (
                    current_arc_length,
                    profile_y,
                    profile_radius,
                    normal_y_component,
                )
            } else if iy <= cap_segments + height_segments {
                // middle section
                let segment_progress = (iy - cap_segments) as f32 / height_segments as f32;
                let profile_y = -half_height + segment_progress * length;
                let profile_radius = radius;
                let normal_y_component = 0.0;
                let current_arc_length = cap_arc_length + segment_progress * cylinder_part_length;
                (
                    current_arc_length,
                    profile_y,
                    profile_radius,
                    normal_y_component,
                )
            } else {
                // top cap
                let segment_progress =
                    (iy - cap_segments - height_segments) as f32 / cap_segments as f32;
                let angle = (segment_progress * PI) / 2.0;
                let profile_y = half_height + radius * angle.sin();
                let profile_radius = radius * angle.cos();
                let normal_y_component = radius * angle.sin();
                let current_arc_length =
                    cap_arc_length + cylinder_part_length + segment_progress * cap_arc_length;
                (
                    current_arc_length,
                    profile_y,
                    profile_radius,
                    normal_y_component,
                )
            };

            let v = (current_arc_length / total_arc_length).clamp(0.0, 1.0);

            // special case for the poles

            let u_offset = if iy == 0 {
                -0.5 / radial_segments as f32
            } else if iy == num_vertical_segments {
                0.5 / radial_segments as f32
            } else {
                0.0
            };

            for ix in 0..=radial_segments {
                let u = ix as f32 / radial_segments as f32;
                let theta = u * PI * 2.0;

                let sin_theta = theta.sin();
                let cos_theta = theta.cos();

                // vertex

                let vertex = [
                    -profile_radius * cos_theta,
                    profile_y,
                    profile_radius * sin_theta,
                ];
                buffers.positions.push(vertex);

                // normal

                let normal = normalize_vec3([
                    -profile_radius * cos_theta,
                    normal_y_component,
                    profile_radius * sin_theta,
                ]);
                buffers.normals.push(normal);

                // uv

                buffers.uvs.push([u + u_offset, v]);
            }

            if iy > 0 {
                let prev_index_row = (iy - 1) * vertices_per_row;
                for ix in 0..radial_segments {
                    let i1 = prev_index_row + ix;
                    let i2 = prev_index_row + ix + 1;
                    let i3 = iy * vertices_per_row + ix;
                    let i4 = iy * vertices_per_row + ix + 1;

                    buffers.indices.push(i1);
                    buffers.indices.push(i2);
                    buffers.indices.push(i3);
                    buffers.indices.push(i2);
                    buffers.indices.push(i4);
                    buffers.indices.push(i3);
                }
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

impl Deref for CapsuleGeometry {
    type Target = BufferGeometry;

    fn deref(&self) -> &Self::Target {
        &self.geometry
    }
}

impl DerefMut for CapsuleGeometry {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.geometry
    }
}

impl AsRef<BufferGeometry> for CapsuleGeometry {
    fn as_ref(&self) -> &BufferGeometry {
        &self.geometry
    }
}

impl AsMut<BufferGeometry> for CapsuleGeometry {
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
    fn capsule_geometry_cap_segments() {
        let geometry = CapsuleGeometry::new(CapsuleGeometryParameters::new());
        // numVerticalSegments = capSegments * 2 + heightSegments = 9,
        // rows = 10, verticesPerRow = radialSegments + 1 = 9.
        assert_eq!(positions(&geometry).len(), 10 * 9);
        assert_eq!(normals(&geometry).len(), 10 * 9);
        assert_eq!(uvs(&geometry).len(), 10 * 9);
        // numVerticalSegments * radialSegments * 2 triangles.
        assert_eq!(indices(&geometry).len(), 9 * 8 * 6);
    }

    #[test]
    fn capsule_geometry_cap_segments_sweep() {
        // More cap segments -> more rows, linearly.
        for cap_segments in [1_u32, 2, 4, 8] {
            let geometry = CapsuleGeometry::new(CapsuleGeometryParameters {
                radius: 1.0,
                length: 1.0,
                cap_segments,
                radial_segments: 8,
                height_segments: 1,
            });
            let rows = (cap_segments * 2 + 1) + 1;
            assert_eq!(positions(&geometry).len(), rows as usize * 9);
            assert_eq!(
                indices(&geometry).len(),
                (cap_segments * 2 + 1) as usize * 8 * 6
            );
        }
    }

    #[test]
    fn capsule_geometry_height_zero() {
        // A zero-length middle section is still a valid capsule (two caps).
        let geometry = CapsuleGeometry::new(CapsuleGeometryParameters {
            radius: 1.0,
            length: 0.0,
            cap_segments: 4,
            radial_segments: 8,
            height_segments: 1,
        });
        assert_eq!(positions(&geometry).len(), 10 * 9);
        assert_eq!(indices(&geometry).len(), 9 * 8 * 6);
    }

    #[test]
    fn capsule_geometry_poles() {
        let geometry = CapsuleGeometry::new(CapsuleGeometryParameters::new());
        let p = positions(&geometry);
        let uv = uvs(&geometry);

        // Bottom pole: iy = 0, uOffset = -0.5 / radialSegments.
        assert_vec_close(p[0], [0.0, -1.5, 0.0], "bottom pole");
        assert_vec_close(uv[0], [-0.5 / 8.0, 0.0], "bottom pole uv");

        // Top pole: iy = numVerticalSegments, uOffset = +0.5 / radialSegments,
        // so the last vertex wraps past 1.0 exactly like upstream.
        let last = p.len() - 1;
        assert_vec_close(p[last], [0.0, 1.5, 0.0], "top pole");
        assert_vec_close(uv[last], [1.0 + 0.5 / 8.0, 1.0], "top pole uv");
    }

    #[test]
    fn capsule_geometry_normals_are_unit() {
        let geometry = CapsuleGeometry::new(CapsuleGeometryParameters::new());
        for normal in normals(&geometry) {
            let length =
                (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
            assert_close(length, 1.0, "capsule normal length");
        }
    }

    #[test]
    fn capsule_geometry_uv_v_sweep() {
        let geometry = CapsuleGeometry::new(CapsuleGeometryParameters::new());
        let uv = uvs(&geometry);
        let row = 9;

        // v is arc-length parameterised: 0 at the bottom pole, 1 at the top.
        assert_close(uv[0][1], 0.0, "v at bottom pole");
        assert_close(uv[uv.len() - 1][1], 1.0, "v at top pole");
        assert!(
            uv[row][1] > 0.0 && uv[row][1] < 1.0,
            "v is monotonic inside"
        );
    }

    #[test]
    fn capsule_geometry_parameters_default() {
        let default = CapsuleGeometryParameters::default();
        assert_eq!(default.radius, 0.0);
        assert_eq!(default.length, 0.0);
        assert_eq!(default.cap_segments, 0);
        assert_eq!(default.radial_segments, 0);
        assert_eq!(default.height_segments, 0);

        let upstream = CapsuleGeometryParameters::new();
        assert_eq!(upstream.radius, 1.0);
        assert_eq!(upstream.length, 1.0);
        assert_eq!(upstream.cap_segments, 4);
        assert_eq!(upstream.radial_segments, 8);
        assert_eq!(upstream.height_segments, 1);
    }

    #[test]
    fn capsule_geometry_bounding_sphere() {
        let mut geometry =
            CapsuleGeometry::new(CapsuleGeometryParameters::new()).into_buffer_geometry();
        geometry.compute_bounding_sphere();
        let sphere = geometry
            .bounding_sphere
            .as_ref()
            .expect("bounding sphere must be computed");
        assert_close(sphere.radius, 1.5, "unit capsule bounding radius");
        assert_close(sphere.center.x, 0.0, "center x");
        assert_close(sphere.center.y, 0.0, "center y");
        assert_close(sphere.center.z, 0.0, "center z");
    }
}
