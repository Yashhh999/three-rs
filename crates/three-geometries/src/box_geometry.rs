//! `BoxGeometry` â€” 1:1 Rust port of Three.js r188 `src/geometries/BoxGeometry.js`.
//!
//! A rectangular cuboid centred on the origin, with each edge parallel to one
//! of the axes. Six `buildPlane` passes (one per face) produce the vertex
//! buffer, and each face gets its own material group so multi-material boxes
//! work exactly like upstream.
//!
//! The six faces are emitted in the upstream order `px, nx, py, ny, pz, nz`,
//! which become material groups `0..=5`.
//!
//! This module also hosts the crate-internal [`PrimitiveBuffers`],
//! [`build_primitive_geometry`] and [`normalize_vec3`] helpers shared by the
//! other seven primitive generators owned by task 13 (plane, sphere, circle,
//! ring, cylinder, cone, capsule). Keeping the `BufferGeometry` assembly in one
//! place means the parallel implementation of `buffer_geometry.rs` only has to
//! be integrated once.

#![allow(clippy::trivially_copy_pass_by_ref)] // JS-style API: small value params by ref.
#![allow(clippy::missing_const_for_fn)] // Parity with JS is the goal, not const-ness.
#![allow(clippy::float_cmp)] // 1:1 JS parity requires exact `== 0.0` comparisons.
#![allow(clippy::imprecise_flops)] // `sqrt(x*x + y*y)` must match JS bit-for-bit.
#![allow(clippy::suboptimal_flops)] // `2.0 * x` etc. mirror the JS source.
#![allow(clippy::needless_range_loop)] // Grid indexing mirrors the JS loops.
#![allow(clippy::chunks_exact_to_as_chunks)] // `as_chunks` needs Rust 1.88; MSRV is 1.85.

use std::ops::{Deref, DerefMut};

use crate::{Attribute, BufferAttribute, BufferGeometry, IndexArray};

/// Parameters for [`BoxGeometry`].
///
/// Field names match the upstream JavaScript object
/// `{ width, height, depth, widthSegments, heightSegments, depthSegments }`.
///
/// **Note:** [`Default`] returns the upstream Three.js defaults (`1, 1, 1, 1, 1, 1`)
/// via [`BoxGeometryParameters::new`], matching the JS constructor's default
/// arguments. A derived `Default` would yield all-zero values (a degenerate box).
#[derive(Clone, Debug)]
pub struct BoxGeometryParameters {
    /// The width. That is, the length of the edges parallel to the X axis.
    pub width: f32,
    /// The height. That is, the length of the edges parallel to the Y axis.
    pub height: f32,
    /// The depth. That is, the length of the edges parallel to the Z axis.
    pub depth: f32,
    /// Number of segmented rectangular faces along the width of the sides.
    pub width_segments: u32,
    /// Number of segmented rectangular faces along the height of the sides.
    pub height_segments: u32,
    /// Number of segmented rectangular faces along the depth of the sides.
    pub depth_segments: u32,
}

impl BoxGeometryParameters {
    /// Returns the upstream Three.js defaults.
    ///
    /// **Extension:** Three.js expresses these as constructor default
    /// arguments; Rust has no default arguments, so this constructor provides
    /// them explicitly.
    pub fn new() -> Self {
        Self {
            width: 1.0,
            height: 1.0,
            depth: 1.0,
            width_segments: 1,
            height_segments: 1,
            depth_segments: 1,
        }
    }
}

impl Default for BoxGeometryParameters {
    /// The upstream Three.js defaults (`1, 1, 1, 1, 1, 1`).
    fn default() -> Self {
        Self::new()
    }
}

/// A rectangular cuboid geometry.
///
/// Wraps a [`BufferGeometry`] and exposes it through [`Deref`], so every
/// `BufferGeometry` method and field is available directly on the instance.
/// Construct with [`BoxGeometry::new`].
pub struct BoxGeometry {
    /// The underlying buffer geometry.
    pub geometry: BufferGeometry,
    /// Constructor parameters.
    pub parameters: BoxGeometryParameters,
}

impl BoxGeometry {
    /// Constructs a new box geometry from `parameters`.
    ///
    /// The cuboid is centred on the origin. Six material groups are created,
    /// one per face, in the order `px, nx, py, ny, pz, nz`.
    pub fn new(parameters: BoxGeometryParameters) -> Self {
        let width = parameters.width;
        let height = parameters.height;
        let depth = parameters.depth;
        let width_segments = parameters.width_segments;
        let height_segments = parameters.height_segments;
        let depth_segments = parameters.depth_segments;

        let mut buffers = PrimitiveBuffers::default();
        let mut number_of_vertices = 0_u32;
        let mut group_start = 0_u32;

        // buildPlane( u, v, w, udir, vdir, width, height, depth, gridX, gridY, materialIndex )
        build_plane(
            2,
            1,
            0,
            -1.0,
            -1.0,
            depth,
            height,
            width,
            depth_segments,
            height_segments,
            0,
            &mut number_of_vertices,
            &mut group_start,
            &mut buffers,
        ); // px
        build_plane(
            2,
            1,
            0,
            1.0,
            -1.0,
            depth,
            height,
            -width,
            depth_segments,
            height_segments,
            1,
            &mut number_of_vertices,
            &mut group_start,
            &mut buffers,
        ); // nx
        build_plane(
            0,
            2,
            1,
            1.0,
            1.0,
            width,
            depth,
            height,
            width_segments,
            depth_segments,
            2,
            &mut number_of_vertices,
            &mut group_start,
            &mut buffers,
        ); // py
        build_plane(
            0,
            2,
            1,
            1.0,
            -1.0,
            width,
            depth,
            -height,
            width_segments,
            depth_segments,
            3,
            &mut number_of_vertices,
            &mut group_start,
            &mut buffers,
        ); // ny
        build_plane(
            0,
            1,
            2,
            1.0,
            -1.0,
            width,
            height,
            depth,
            width_segments,
            height_segments,
            4,
            &mut number_of_vertices,
            &mut group_start,
            &mut buffers,
        ); // pz
        build_plane(
            0,
            1,
            2,
            -1.0,
            -1.0,
            width,
            height,
            -depth,
            width_segments,
            height_segments,
            5,
            &mut number_of_vertices,
            &mut group_start,
            &mut buffers,
        ); // nz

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

impl Deref for BoxGeometry {
    type Target = BufferGeometry;

    fn deref(&self) -> &Self::Target {
        &self.geometry
    }
}

impl DerefMut for BoxGeometry {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.geometry
    }
}

impl AsRef<BufferGeometry> for BoxGeometry {
    fn as_ref(&self) -> &BufferGeometry {
        &self.geometry
    }
}

impl AsMut<BufferGeometry> for BoxGeometry {
    fn as_mut(&mut self) -> &mut BufferGeometry {
        &mut self.geometry
    }
}

/// Builds one face of the box.
///
/// Mirrors the inner `buildPlane(u, v, w, udir, vdir, width, height, depth,
/// gridX, gridY, materialIndex)` function of the JavaScript source. `u`, `v`
/// and `w` are axis indices (`0 = x`, `1 = y`, `2 = z`); `width` and `height`
/// are the extents along `u` and `v`, and `depth` is the extent along `w`.
fn build_plane(
    u: usize,
    v: usize,
    w: usize,
    udir: f32,
    vdir: f32,
    width: f32,
    height: f32,
    depth: f32,
    grid_x: u32,
    grid_y: u32,
    material_index: u32,
    number_of_vertices: &mut u32,
    group_start: &mut u32,
    buffers: &mut PrimitiveBuffers,
) {
    let segment_width = width / grid_x as f32;
    let segment_height = height / grid_y as f32;

    let width_half = width / 2.0;
    let height_half = height / 2.0;
    let depth_half = depth / 2.0;

    let grid_x1 = grid_x + 1;
    let grid_y1 = grid_y + 1;

    let mut vertex_counter = 0_u32;
    let mut group_count = 0_u32;

    // generate vertices, normals and uvs

    for iy in 0..grid_y1 {
        let y = iy as f32 * segment_height - height_half;

        for ix in 0..grid_x1 {
            let x = ix as f32 * segment_width - width_half;

            // set values to correct vector component

            let mut vector = [0.0_f32; 3];
            vector[u] = x * udir;
            vector[v] = y * vdir;
            vector[w] = depth_half;
            buffers.positions.push(vector);

            // set values to correct vector component

            let mut normal = [0.0_f32; 3];
            normal[w] = if depth > 0.0 { 1.0 } else { -1.0 };
            buffers.normals.push(normal);

            // uvs

            buffers
                .uvs
                .push([ix as f32 / grid_x as f32, 1.0 - iy as f32 / grid_y as f32]);

            // counters

            vertex_counter += 1;
        }
    }

    // indices

    // 1. you need three indices to draw a single face
    // 2. a single segment consists of two faces
    // 3. so we need to generate six (2*3) indices per segment

    for iy in 0..grid_y {
        for ix in 0..grid_x {
            let a = *number_of_vertices + ix + grid_x1 * iy;
            let b = *number_of_vertices + ix + grid_x1 * (iy + 1);
            let c = *number_of_vertices + (ix + 1) + grid_x1 * (iy + 1);
            let d = *number_of_vertices + (ix + 1) + grid_x1 * iy;

            // faces

            buffers.indices.push(a);
            buffers.indices.push(b);
            buffers.indices.push(d);
            buffers.indices.push(b);
            buffers.indices.push(c);
            buffers.indices.push(d);

            // increase counter

            group_count += 6;
        }
    }

    // add a group to the geometry. this will ensure multi material support

    buffers
        .groups
        .push((*group_start, group_count, material_index));

    // calculate new start value for groups

    *group_start += group_count;

    // update total number of vertices

    *number_of_vertices += vertex_counter;
}

/// Intermediate vertex/index data produced by the primitive generators.
///
/// The generators build flat arrays first (mirroring the JavaScript `push`
/// calls) and then hand them to [`build_primitive_geometry`], which assembles
/// the final [`BufferGeometry`].
#[derive(Default)]
pub(crate) struct PrimitiveBuffers {
    /// Triangle indices, always `u32` internally.
    pub(crate) indices: Vec<u32>,
    /// Vertex positions.
    pub(crate) positions: Vec<[f32; 3]>,
    /// Vertex normals.
    pub(crate) normals: Vec<[f32; 3]>,
    /// Texture coordinates.
    pub(crate) uvs: Vec<[f32; 2]>,
    /// `(start, count, material_index)` groups.
    pub(crate) groups: Vec<(u32, u32, u32)>,
}

/// Assembles a [`BufferGeometry`] from [`PrimitiveBuffers`].
///
/// Sets `position`, `normal` and `uv` attributes, the index buffer and the
/// material groups, in that order.
///
/// Upstream stores positions / normals / uvs as flat `Float32Array`s
/// (`new Float32BufferAttribute(vertices, 3)`), so the `[f32; N]` rows the
/// generators produce are flattened here into the 1:1 `Attribute::F32`
/// representation. This is also the layout every consumer (`compute_bounding_sphere`,
/// `compute_vertex_normals`, `to_non_indexed`, the renderer) expects.
pub(crate) fn build_primitive_geometry(buffers: PrimitiveBuffers) -> BufferGeometry {
    let PrimitiveBuffers {
        indices,
        positions,
        normals,
        uvs,
        groups,
    } = buffers;

    let flat_positions: Vec<f32> = positions.into_iter().flatten().collect();
    let flat_normals: Vec<f32> = normals.into_iter().flatten().collect();
    let flat_uvs: Vec<f32> = uvs.into_iter().flatten().collect();

    let mut geometry = BufferGeometry::new();
    geometry.set_index(make_index_array(indices));
    geometry.set_attribute(
        "position",
        Attribute::F32(BufferAttribute::new(flat_positions, 3)),
    );
    geometry.set_attribute(
        "normal",
        Attribute::F32(BufferAttribute::new(flat_normals, 3)),
    );
    geometry.set_attribute("uv", Attribute::F32(BufferAttribute::new(flat_uvs, 2)));

    for (start, count, material_index) in groups {
        geometry.add_group(start, count, material_index);
    }

    geometry
}

/// Builds an [`IndexArray`] from `u32` indices.
///
/// Mirrors upstream `BufferGeometry.setIndex`, which uses a `Uint32BufferAttribute`
/// when any index is `> 65535` (`arrayNeedsUint32`) and a `Uint16BufferAttribute`
/// otherwise.
///
/// Private to this module: it is only called by [`build_primitive_geometry`],
/// which is the single place in the eight primitive modules that constructs an
/// `IndexArray`.
fn make_index_array(indices: Vec<u32>) -> IndexArray {
    if indices.iter().any(|&index| index > u16::MAX as u32) {
        IndexArray::U32(BufferAttribute::new(indices, 1))
    } else {
        let widened: Vec<u16> = indices.into_iter().map(|index| index as u16).collect();
        IndexArray::U16(BufferAttribute::new(widened, 1))
    }
}

/// Normalizes a 3-component vector, mirroring `Vector3.normalize()`.
///
/// JavaScript divides by `length || 1`, so a zero-length (or `NaN`) vector is
/// returned unchanged instead of producing `NaN` from a `0 / 0` division.
pub(crate) fn normalize_vec3(vector: [f32; 3]) -> [f32; 3] {
    let length = (vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]).sqrt();
    let divisor = if length == 0.0 || length.is_nan() {
        1.0
    } else {
        length
    };
    [
        vector[0] / divisor,
        vector[1] / divisor,
        vector[2] / divisor,
    ]
}

/// Test-only helpers shared by the primitive generator unit tests.
#[cfg(test)]
pub(crate) mod prim_test_support {
    use crate::buffer_geometry::BufferGeometry;
    use crate::{Attribute, IndexArray};

    /// Returns the `position` attribute as a list of vertices.
    pub(crate) fn positions(geometry: &BufferGeometry) -> Vec<[f32; 3]> {
        match geometry.get_attribute("position") {
            Some(Attribute::F32(attribute)) => attribute
                .array
                .chunks_exact(3)
                .map(|chunk| [chunk[0], chunk[1], chunk[2]])
                .collect(),
            _ => panic!("missing position attribute"),
        }
    }

    /// Returns the `normal` attribute as a list of normals.
    pub(crate) fn normals(geometry: &BufferGeometry) -> Vec<[f32; 3]> {
        match geometry.get_attribute("normal") {
            Some(Attribute::F32(attribute)) => attribute
                .array
                .chunks_exact(3)
                .map(|chunk| [chunk[0], chunk[1], chunk[2]])
                .collect(),
            _ => panic!("missing normal attribute"),
        }
    }

    /// Returns the `uv` attribute as a list of texture coordinates.
    pub(crate) fn uvs(geometry: &BufferGeometry) -> Vec<[f32; 2]> {
        match geometry.get_attribute("uv") {
            Some(Attribute::F32(attribute)) => attribute
                .array
                .chunks_exact(2)
                .map(|chunk| [chunk[0], chunk[1]])
                .collect(),
            _ => panic!("missing uv attribute"),
        }
    }

    /// Returns the index buffer as `u32` values.
    pub(crate) fn indices(geometry: &BufferGeometry) -> Vec<u32> {
        match geometry.index() {
            Some(IndexArray::U16(array)) => {
                array.array.iter().map(|&index| u32::from(index)).collect()
            }
            Some(IndexArray::U32(array)) => array.array.clone(),
            None => Vec::new(),
        }
    }

    /// Returns the material groups as `(start, count, material_index)` tuples.
    pub(crate) fn groups(geometry: &BufferGeometry) -> Vec<(u32, u32, u32)> {
        geometry
            .groups
            .iter()
            .map(|group| (group.start, group.count, group.material_index))
            .collect()
    }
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

    #[test]
    fn box_geometry_vertex_index_counts() {
        let geometry = BoxGeometry::new(BoxGeometryParameters::new());
        assert_eq!(positions(&geometry).len(), 24);
        assert_eq!(normals(&geometry).len(), 24);
        assert_eq!(uvs(&geometry).len(), 24);
        assert_eq!(indices(&geometry).len(), 36);
        assert_eq!(groups(&geometry).len(), 6);
    }

    #[test]
    fn box_geometry_uv_normals() {
        let geometry = BoxGeometry::new(BoxGeometryParameters::new());
        let p = positions(&geometry);
        let n = normals(&geometry);
        let uv = uvs(&geometry);

        // First face is +X: first vertex (0.5, 0.5, 0.5), normal (1, 0, 0), uv (0, 1).
        assert_eq!(p[0], [0.5, 0.5, 0.5]);
        assert_eq!(n[0], [1.0, 0.0, 0.0]);
        assert_eq!(uv[0], [0.0, 1.0]);

        // Last vertex of the +X face.
        assert_eq!(p[3], [0.5, -0.5, -0.5]);
        assert_eq!(uv[3], [1.0, 0.0]);

        // Each face has a distinct axis-aligned normal.
        assert_eq!(n[4], [-1.0, 0.0, 0.0]);
        assert_eq!(n[8], [0.0, 1.0, 0.0]);
        assert_eq!(n[12], [0.0, -1.0, 0.0]);
        assert_eq!(n[16], [0.0, 0.0, 1.0]);
        assert_eq!(n[20], [0.0, 0.0, -1.0]);
    }

    #[test]
    fn box_geometry_segments() {
        let parameters = BoxGeometryParameters {
            width: 2.0,
            height: 3.0,
            depth: 4.0,
            width_segments: 2,
            height_segments: 3,
            depth_segments: 4,
        };
        let geometry = BoxGeometry::new(parameters);

        // px/nx: (depthSegments + 1) * (heightSegments + 1) = 5 * 4 = 20 each
        // py/ny: (widthSegments + 1) * (depthSegments + 1) = 3 * 5 = 15 each
        // pz/nz: (widthSegments + 1) * (heightSegments + 1) = 3 * 4 = 12 each
        assert_eq!(positions(&geometry).len(), 2 * 20 + 2 * 15 + 2 * 12);
        assert_eq!(
            indices(&geometry).len(),
            2 * (4 * 3 * 6) + 2 * (2 * 4 * 6) + 2 * (2 * 3 * 6)
        );
        assert_eq!(groups(&geometry).len(), 6);
    }

    #[test]
    fn box_geometry_groups() {
        let geometry = BoxGeometry::new(BoxGeometryParameters::new());
        assert_eq!(
            groups(&geometry),
            vec![
                (0, 6, 0),
                (6, 6, 1),
                (12, 6, 2),
                (18, 6, 3),
                (24, 6, 4),
                (30, 6, 5)
            ]
        );
    }

    #[test]
    fn box_geometry_parameters_default() {
        // `Default` returns the upstream Three.js constructor defaults, so
        // `BoxGeometry::new(BoxGeometryParameters::default())` is a unit box.
        let default = BoxGeometryParameters::default();
        assert_eq!(default.width, 1.0);
        assert_eq!(default.height, 1.0);
        assert_eq!(default.depth, 1.0);
        assert_eq!(default.width_segments, 1);
        assert_eq!(default.height_segments, 1);
        assert_eq!(default.depth_segments, 1);

        let upstream = BoxGeometryParameters::new();
        assert_eq!(upstream.width, 1.0);
        assert_eq!(upstream.height, 1.0);
        assert_eq!(upstream.depth, 1.0);
        assert_eq!(upstream.width_segments, 1);
        assert_eq!(upstream.height_segments, 1);
        assert_eq!(upstream.depth_segments, 1);
    }

    #[test]
    fn box_geometry_bounding_sphere() {
        let mut geometry = BoxGeometry::new(BoxGeometryParameters::new()).into_buffer_geometry();
        geometry.compute_bounding_sphere();
        let sphere = geometry
            .bounding_sphere
            .as_ref()
            .expect("bounding sphere must be computed");
        assert_close(sphere.radius, 0.866_025_4, "unit box bounding radius");
        assert_close(sphere.center.x, 0.0, "center x");
        assert_close(sphere.center.y, 0.0, "center y");
        assert_close(sphere.center.z, 0.0, "center z");
    }

    #[test]
    fn box_geometry_deref_exposes_buffer_geometry() {
        let geometry = BoxGeometry::new(BoxGeometryParameters::new());
        // `Deref<Target = BufferGeometry>` exposes both methods and fields.
        assert!(geometry.get_attribute("position").is_some());
        assert!(geometry.get_attribute("normal").is_some());
        assert!(geometry.get_attribute("uv").is_some());
        assert!(geometry.index().is_some());
        assert_eq!(geometry.parameters.width, 1.0);
        assert_eq!(positions(&geometry).len(), 24);
        assert_eq!(indices(&geometry).len(), 36);
    }
}
