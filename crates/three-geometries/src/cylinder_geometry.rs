//! `CylinderGeometry` â€” 1:1 Rust port of Three.js r188 `src/geometries/CylinderGeometry.js`.
//!
//! A cylinder with independent top/bottom radii, centred on the origin along the
//! Y axis. The torso is generated as a `(radialSegments + 1) x (heightSegments + 1)`
//! grid; the caps are generated only when `openEnded == false` and the
//! corresponding radius is non-zero. Each part gets its own material group
//! (torso = 0, top cap = 1, bottom cap = 2).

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

/// Parameters for [`CylinderGeometry`].
///
/// Field names match the upstream JavaScript object
/// `{ radiusTop, radiusBottom, height, radialSegments, heightSegments,
/// openEnded, thetaStart, thetaLength }`.
///
/// **Note:** [`Default`] is derived and therefore yields all-zero values, as
/// required by the frozen contract. Use [`CylinderGeometryParameters::new`] for
/// the upstream Three.js defaults (`1, 1, 1, 32, 1, false, 0, 2Ï€`).
#[derive(Default, Clone, Debug)]
pub struct CylinderGeometryParameters {
    /// Radius of the cylinder at the top.
    pub radius_top: f32,
    /// Radius of the cylinder at the bottom.
    pub radius_bottom: f32,
    /// Height of the cylinder.
    pub height: f32,
    /// Number of segmented faces around the circumference of the cylinder.
    pub radial_segments: u32,
    /// Number of rows of faces along the height of the cylinder.
    pub height_segments: u32,
    /// Whether the base of the cylinder is open or capped.
    pub open_ended: bool,
    /// Start angle for first segment, in radians.
    pub theta_start: f32,
    /// The central angle, often called theta, of the circular sector, in
    /// radians. The default value results in a complete cylinder.
    pub theta_length: f32,
}

impl CylinderGeometryParameters {
    /// Returns the upstream Three.js defaults.
    ///
    /// **Extension:** Three.js expresses these as constructor default
    /// arguments; Rust has no default arguments, so this constructor provides
    /// them explicitly.
    pub fn new() -> Self {
        Self {
            radius_top: 1.0,
            radius_bottom: 1.0,
            height: 1.0,
            radial_segments: 32,
            height_segments: 1,
            open_ended: false,
            theta_start: 0.0,
            theta_length: PI * 2.0,
        }
    }
}

/// A cylinder geometry.
///
/// Wraps a [`BufferGeometry`] and exposes it through [`Deref`]. Construct with
/// [`CylinderGeometry::new`].
pub struct CylinderGeometry {
    /// The underlying buffer geometry.
    pub geometry: BufferGeometry,
    /// Constructor parameters.
    pub parameters: CylinderGeometryParameters,
}

impl CylinderGeometry {
    /// Constructs a new cylinder geometry from `parameters`.
    pub fn new(parameters: CylinderGeometryParameters) -> Self {
        let radius_top = parameters.radius_top;
        let radius_bottom = parameters.radius_bottom;
        let height = parameters.height;
        let radial_segments = parameters.radial_segments;
        let height_segments = parameters.height_segments;
        let open_ended = parameters.open_ended;
        let theta_start = parameters.theta_start;
        let theta_length = parameters.theta_length;

        let mut index = 0_u32;
        let mut index_array: Vec<Vec<u32>> = Vec::with_capacity(height_segments as usize + 1);
        let half_height = height / 2.0;
        let mut group_start = 0_u32;
        let mut buffers = PrimitiveBuffers::default();

        // generateTorso()

        let mut group_count = 0_u32;

        // this will be used to calculate the normal
        let slope = (radius_bottom - radius_top) / height;

        // generate vertices, normals and uvs

        for y in 0..=height_segments {
            let mut index_row = Vec::with_capacity(radial_segments as usize + 1);

            let v = y as f32 / height_segments as f32;

            // calculate the radius of the current row

            let radius = v * (radius_bottom - radius_top) + radius_top;

            for x in 0..=radial_segments {
                let u = x as f32 / radial_segments as f32;

                let theta = u * theta_length + theta_start;

                let sin_theta = theta.sin();
                let cos_theta = theta.cos();

                // vertex

                let vertex = [
                    radius * sin_theta,
                    -v * height + half_height,
                    radius * cos_theta,
                ];
                buffers.positions.push(vertex);

                // normal

                buffers
                    .normals
                    .push(normalize_vec3([sin_theta, slope, cos_theta]));

                // uv

                buffers.uvs.push([u, 1.0 - v]);

                // save index of vertex in respective row

                index_row.push(index);
                index += 1;
            }

            // now save vertices of the row in our index array

            index_array.push(index_row);
        }

        // generate indices

        for x in 0..radial_segments {
            for y in 0..height_segments {
                // we use the index array to access the correct indices

                let a = index_array[y as usize][x as usize];
                let b = index_array[y as usize + 1][x as usize];
                let c = index_array[y as usize + 1][x as usize + 1];
                let d = index_array[y as usize][x as usize + 1];

                // faces

                if radius_top > 0.0 || y != 0 {
                    buffers.indices.push(a);
                    buffers.indices.push(b);
                    buffers.indices.push(d);
                    group_count += 3;
                }

                if radius_bottom > 0.0 || y != height_segments - 1 {
                    buffers.indices.push(b);
                    buffers.indices.push(c);
                    buffers.indices.push(d);
                    group_count += 3;
                }
            }
        }

        // add a group to the geometry. this will ensure multi material support

        buffers.groups.push((group_start, group_count, 0));

        // calculate new start value for groups

        group_start += group_count;

        if !open_ended {
            if radius_top > 0.0 {
                generate_cap(
                    true,
                    radial_segments,
                    theta_start,
                    theta_length,
                    half_height,
                    radius_top,
                    radius_bottom,
                    &mut index,
                    &mut group_start,
                    &mut buffers,
                );
            }
            if radius_bottom > 0.0 {
                generate_cap(
                    false,
                    radial_segments,
                    theta_start,
                    theta_length,
                    half_height,
                    radius_top,
                    radius_bottom,
                    &mut index,
                    &mut group_start,
                    &mut buffers,
                );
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

impl Deref for CylinderGeometry {
    type Target = BufferGeometry;

    fn deref(&self) -> &Self::Target {
        &self.geometry
    }
}

impl DerefMut for CylinderGeometry {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.geometry
    }
}

impl AsRef<BufferGeometry> for CylinderGeometry {
    fn as_ref(&self) -> &BufferGeometry {
        &self.geometry
    }
}

impl AsMut<BufferGeometry> for CylinderGeometry {
    fn as_mut(&mut self) -> &mut BufferGeometry {
        &mut self.geometry
    }
}

/// Generates one cap of the cylinder.
///
/// Mirrors the inner `generateCap(top)` function of the JavaScript source.
/// Because the geometry needs one set of UVs per face, a separate center
/// vertex is generated for every segment.
#[allow(clippy::too_many_arguments)]
fn generate_cap(
    top: bool,
    radial_segments: u32,
    theta_start: f32,
    theta_length: f32,
    half_height: f32,
    radius_top: f32,
    radius_bottom: f32,
    index: &mut u32,
    group_start: &mut u32,
    buffers: &mut PrimitiveBuffers,
) {
    // save the index of the first center vertex
    let center_index_start = *index;

    let mut group_count = 0_u32;

    let radius = if top { radius_top } else { radius_bottom };
    let sign = if top { 1.0 } else { -1.0 };

    // first we generate the center vertex data of the cap.
    // because the geometry needs one set of uvs per face,
    // we must generate a center vertex per face/segment

    for _ in 1..=radial_segments {
        // vertex

        buffers.positions.push([0.0, half_height * sign, 0.0]);

        // normal

        buffers.normals.push([0.0, sign, 0.0]);

        // uv

        buffers.uvs.push([0.5, 0.5]);

        // increase index

        *index += 1;
    }

    // save the index of the last center vertex
    let center_index_end = *index;

    // now we generate the surrounding vertices, normals and uvs

    for x in 0..=radial_segments {
        let u = x as f32 / radial_segments as f32;
        let theta = u * theta_length + theta_start;

        let cos_theta = theta.cos();
        let sin_theta = theta.sin();

        // vertex

        let vertex = [radius * sin_theta, half_height * sign, radius * cos_theta];
        buffers.positions.push(vertex);

        // normal

        buffers.normals.push([0.0, sign, 0.0]);

        // uv

        buffers
            .uvs
            .push([cos_theta * 0.5 + 0.5, sin_theta * 0.5 * sign + 0.5]);

        // increase index

        *index += 1;
    }

    // generate indices

    for x in 0..radial_segments {
        let c = center_index_start + x;
        let i = center_index_end + x;

        if top {
            // face top

            buffers.indices.push(i);
            buffers.indices.push(i + 1);
            buffers.indices.push(c);
        } else {
            // face bottom

            buffers.indices.push(i + 1);
            buffers.indices.push(i);
            buffers.indices.push(c);
        }

        group_count += 3;
    }

    // add a group to the geometry. this will ensure multi material support

    buffers
        .groups
        .push((*group_start, group_count, if top { 1 } else { 2 }));

    // calculate new start value for groups

    *group_start += group_count;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::box_geometry::prim_test_support::{groups, indices, normals, positions, uvs};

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
    fn cylinder_geometry_open_ended() {
        let open = CylinderGeometry::new(CylinderGeometryParameters {
            open_ended: true,
            ..CylinderGeometryParameters::new()
        });
        // Torso only: one group, no caps.
        assert_eq!(groups(&open).len(), 1);
        assert_eq!(groups(&open), vec![(0, 192, 0)]);
        assert_eq!(positions(&open).len(), 66);

        let closed = CylinderGeometry::new(CylinderGeometryParameters::new());
        assert_eq!(groups(&closed).len(), 3);
        assert_eq!(positions(&closed).len(), 196);
        assert_eq!(indices(&closed).len(), 384);
    }

    #[test]
    fn cylinder_geometry_radius_top_bottom() {
        // radiusTop = 0 suppresses the top cap and the first torso row of
        // triangles, exactly like upstream.
        let cone_like = CylinderGeometry::new(CylinderGeometryParameters {
            radius_top: 0.0,
            radius_bottom: 1.0,
            ..CylinderGeometryParameters::new()
        });
        assert_eq!(groups(&cone_like), vec![(0, 96, 0), (96, 96, 2)]);
        assert_eq!(positions(&cone_like).len(), 131);
        assert_eq!(indices(&cone_like).len(), 192);

        // radiusBottom = 0 suppresses the bottom cap.
        let inverted = CylinderGeometry::new(CylinderGeometryParameters {
            radius_top: 1.0,
            radius_bottom: 0.0,
            ..CylinderGeometryParameters::new()
        });
        assert_eq!(groups(&inverted), vec![(0, 96, 0), (96, 96, 1)]);
        assert_eq!(positions(&inverted).len(), 131);
    }

    #[test]
    fn cylinder_geometry_vertex_counts() {
        let geometry = CylinderGeometry::new(CylinderGeometryParameters::new());
        // torso (32 + 1) * (1 + 1) = 66, top cap 32 + 33 = 65, bottom cap 65.
        assert_eq!(positions(&geometry).len(), 196);
        assert_eq!(normals(&geometry).len(), 196);
        assert_eq!(uvs(&geometry).len(), 196);
        // torso 32 * 6 = 192, caps 32 * 3 = 96 each.
        assert_eq!(indices(&geometry).len(), 384);
    }

    #[test]
    fn cylinder_geometry_groups() {
        let geometry = CylinderGeometry::new(CylinderGeometryParameters::new());
        assert_eq!(
            groups(&geometry),
            vec![(0, 192, 0), (192, 96, 1), (288, 96, 2)]
        );
    }

    #[test]
    fn cylinder_geometry_normals() {
        let geometry = CylinderGeometry::new(CylinderGeometryParameters::new());
        let n = normals(&geometry);

        // Torso normals are unit length and point radially outward.
        for normal in &n[..66] {
            let length =
                (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
            assert_close(length, 1.0, "torso normal length");
        }

        // Cap normals are axis aligned.
        for normal in &n[66..131] {
            assert_eq!(*normal, [0.0, 1.0, 0.0]);
        }
        for normal in &n[131..] {
            assert_eq!(*normal, [0.0, -1.0, 0.0]);
        }
    }

    #[test]
    fn cylinder_geometry_torso_vertices() {
        let geometry = CylinderGeometry::new(CylinderGeometryParameters::new());
        let p = positions(&geometry);

        // v = 0 is the top row, v = 1 the bottom row.
        assert_vec_close(p[0], [0.0, 0.5, 1.0], "top row first vertex");
        assert_vec_close(p[33], [0.0, -0.5, 1.0], "bottom row first vertex");
    }

    #[test]
    fn cylinder_geometry_parameters_default() {
        let default = CylinderGeometryParameters::default();
        assert_eq!(default.radius_top, 0.0);
        assert_eq!(default.radius_bottom, 0.0);
        assert_eq!(default.height, 0.0);
        assert_eq!(default.radial_segments, 0);
        assert_eq!(default.height_segments, 0);
        assert!(!default.open_ended);
        assert_eq!(default.theta_start, 0.0);
        assert_eq!(default.theta_length, 0.0);

        let upstream = CylinderGeometryParameters::new();
        assert_eq!(upstream.radius_top, 1.0);
        assert_eq!(upstream.radius_bottom, 1.0);
        assert_eq!(upstream.height, 1.0);
        assert_eq!(upstream.radial_segments, 32);
        assert_eq!(upstream.height_segments, 1);
        assert!(!upstream.open_ended);
        assert_eq!(upstream.theta_start, 0.0);
        assert_close(upstream.theta_length, PI * 2.0, "theta_length");
    }

    #[test]
    fn cylinder_geometry_bounding_sphere() {
        let mut geometry =
            CylinderGeometry::new(CylinderGeometryParameters::new()).into_buffer_geometry();
        geometry.compute_bounding_sphere();
        let sphere = geometry
            .bounding_sphere
            .as_ref()
            .expect("bounding sphere must be computed");
        assert_close(sphere.radius, 1.118_034, "unit cylinder bounding radius");
        assert_close(sphere.center.x, 0.0, "center x");
        assert_close(sphere.center.y, 0.0, "center y");
        assert_close(sphere.center.z, 0.0, "center z");
    }
}
