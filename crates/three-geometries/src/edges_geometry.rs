//! `EdgesGeometry` — 1:1 Rust port of Three.js r188
//! `src/geometries/EdgesGeometry.js`.
//!
//! Extracts the "feature" edges of a geometry: an edge is kept when the angle
//! between the face normals of the two adjoining faces exceeds
//! `threshold_angle` (in degrees), or when the edge belongs to only one face
//! (a boundary edge). The port is operation-for-operation faithful, including
//! the rounded-coordinate edge hashing (`precision = 4`), the degenerate
//! triangle skip and the insertion-ordered emission of the unmatched edges.

#![allow(clippy::trivially_copy_pass_by_ref)] // JS-style API: small value params by ref.
#![allow(clippy::missing_const_for_fn)] // Parity with JS is the goal, not const-ness.
#![allow(clippy::float_cmp)] // 1:1 JS parity requires exact `== 0.0` comparisons.
#![allow(clippy::imprecise_flops)] // `sqrt(x*x + y*y)` must match JS bit-for-bit.
#![allow(clippy::suboptimal_flops)] // `2.0 * x` etc. mirror the JS source.
#![allow(clippy::needless_range_loop)] // Grid indexing mirrors the JS loops.
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_precision_loss)]
#![allow(clippy::assert_is_empty)] // `assert!(x.is_empty())` reads better in tests than `assert_eq!(x.len(), 0)`.

use std::collections::HashMap;
use std::ops::{Deref, DerefMut};

use three_math::{DEG2RAD, Vector3};

use crate::{Attribute, BufferAttribute, BufferGeometry, IndexArray};

/// Parameters for [`EdgesGeometry`].
///
/// Field names match the upstream JavaScript object `{ geometry, thresholdAngle }`.
///
/// **Note:** [`Default`] is derived and therefore yields an empty geometry and
/// `threshold_angle = 0`, as required by the frozen contract. Use
/// [`EdgesGeometryParameters::new`] for the upstream Three.js defaults.
#[derive(Default, Clone, Debug)]
pub struct EdgesGeometryParameters {
    /// The source geometry.
    pub geometry: BufferGeometry,
    /// An edge is only rendered if the angle (in degrees) between the face
    /// normals of the adjoining faces exceeds this value.
    pub threshold_angle: f32,
}

impl EdgesGeometryParameters {
    /// Returns the upstream Three.js defaults (an empty geometry,
    /// `thresholdAngle = 1`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            geometry: BufferGeometry::new(),
            threshold_angle: 1.0,
        }
    }
}

/// Can be used as a helper object to view the edges of a geometry.
///
/// Port of `src/geometries/EdgesGeometry.js`. Wraps a [`BufferGeometry`] and
/// exposes it through [`Deref`].
pub struct EdgesGeometry {
    /// The underlying buffer geometry.
    pub geometry: BufferGeometry,
    /// Constructor parameters.
    pub parameters: EdgesGeometryParameters,
}

impl EdgesGeometry {
    /// Constructs a new edges geometry from `parameters`.
    pub fn new(parameters: EdgesGeometryParameters) -> Self {
        let geometry = build_edges_geometry(&parameters.geometry, parameters.threshold_angle);
        Self { geometry, parameters }
    }

    /// Constructs a new edges geometry from a source geometry and threshold.
    #[must_use]
    pub fn from_geometry(geometry: BufferGeometry, threshold_angle: f32) -> Self {
        Self::new(EdgesGeometryParameters {
            geometry,
            threshold_angle,
        })
    }

    /// Consumes the geometry and returns the underlying [`BufferGeometry`].
    pub fn into_buffer_geometry(self) -> BufferGeometry {
        self.geometry
    }
}

impl Default for EdgesGeometry {
    /// The upstream default: an empty geometry with `thresholdAngle = 1`.
    fn default() -> Self {
        Self::new(EdgesGeometryParameters::new())
    }
}

impl Deref for EdgesGeometry {
    type Target = BufferGeometry;

    fn deref(&self) -> &Self::Target {
        &self.geometry
    }
}

impl DerefMut for EdgesGeometry {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.geometry
    }
}

impl AsRef<BufferGeometry> for EdgesGeometry {
    fn as_ref(&self) -> &BufferGeometry {
        &self.geometry
    }
}

impl AsMut<BufferGeometry> for EdgesGeometry {
    fn as_mut(&mut self) -> &mut BufferGeometry {
        &mut self.geometry
    }
}

/// A stored edge of the edge map.
#[derive(Clone, Copy, Debug)]
struct EdgeData {
    /// The first vertex index.
    index0: u32,
    /// The second vertex index.
    index1: u32,
    /// The face normal of the triangle that first referenced the edge.
    normal: Vector3,
}

/// Builds the [`BufferGeometry`] for an [`EdgesGeometry`].
fn build_edges_geometry(source: &BufferGeometry, threshold_angle: f32) -> BufferGeometry {
    let mut output = BufferGeometry::new();

    let precision_points = 4;
    let precision = 10f32.powi(precision_points);
    let threshold_dot = (DEG2RAD * threshold_angle).cos();

    let position_attr = match source.get_attribute("position") {
        Some(attribute) => attribute,
        None => return output,
    };
    let index_attr = source.index();
    let index_count = match index_attr {
        Some(index) => index_count(index),
        None => attribute_count(position_attr),
    };

    let mut edge_data: HashMap<String, Option<EdgeData>> = HashMap::new();
    // JavaScript `Map` iterates in insertion order; `HashMap` does not, so the
    // insertion order is tracked explicitly.
    let mut edge_order: Vec<String> = Vec::new();
    let mut vertices: Vec<[f32; 3]> = Vec::new();

    let mut i = 0_u32;
    while i < index_count {
        let (index0, index1, index2) = match index_attr {
            Some(index) => (
                index_get(index, i),
                index_get(index, i + 1),
                index_get(index, i + 2),
            ),
            None => (i, i + 1, i + 2),
        };

        let (Some(a), Some(b), Some(c)) = (
            position_at(position_attr, index0),
            position_at(position_attr, index1),
            position_at(position_attr, index2),
        ) else {
            i += 3;
            continue;
        };

        // _triangle.getNormal( _normal )
        let normal = triangle_normal(a, b, c);

        // create hashes for the edge from the vertices
        let hashes = [
            vertex_hash(a, precision),
            vertex_hash(b, precision),
            vertex_hash(c, precision),
        ];

        // skip degenerate triangles
        if hashes[0] == hashes[1] || hashes[1] == hashes[2] || hashes[2] == hashes[0] {
            i += 3;
            continue;
        }

        // iterate over every edge
        let triangle = [a, b, c];
        let triangle_indices = [index0, index1, index2];
        for j in 0..3_usize {
            // get the first and next vertex making up the edge
            let j_next = (j + 1) % 3;
            let vec_hash0 = &hashes[j];
            let vec_hash1 = &hashes[j_next];
            let v0 = triangle[j];
            let v1 = triangle[j_next];

            let hash = format!("{vec_hash0}_{vec_hash1}");
            let reverse_hash = format!("{vec_hash1}_{vec_hash0}");

            let sibling = edge_data.get(&reverse_hash).copied().flatten();

            if let Some(sibling) = sibling {
                // if we found a sibling edge add it into the vertex array if
                // it meets the angle threshold and delete the edge from the map.
                if normal.dot(&sibling.normal) <= threshold_dot {
                    vertices.push([v0.x, v0.y, v0.z]);
                    vertices.push([v1.x, v1.y, v1.z]);
                }
                edge_data.insert(reverse_hash, None);
            } else if let std::collections::hash_map::Entry::Vacant(entry) = edge_data.entry(hash) {
                // if we've already got an edge here then skip adding a new one
                edge_order.push(entry.key().clone());
                entry.insert(Some(EdgeData {
                    index0: triangle_indices[j],
                    index1: triangle_indices[j_next],
                    normal,
                }));
            }
        }

        i += 3;
    }

    // iterate over all remaining, unmatched edges and add them to the vertex array
    for hash in &edge_order {
        if let Some(Some(edge)) = edge_data.get(hash) {
            let edge = *edge;
            let v0 = position_at(position_attr, edge.index0).unwrap_or(Vector3::ZERO);
            let v1 = position_at(position_attr, edge.index1).unwrap_or(Vector3::ZERO);
            vertices.push([v0.x, v0.y, v0.z]);
            vertices.push([v1.x, v1.y, v1.z]);
        }
    }

    output.set_attribute(
        "position",
        Attribute::F32(BufferAttribute::new(crate::shape::flatten_v3(&vertices), 3)),
    );
    output
}

/// Computes the normal of the triangle `(a, b, c)`.
///
/// Port of `Triangle.getNormal(a, b, c, target)`.
fn triangle_normal(a: Vector3, b: Vector3, c: Vector3) -> Vector3 {
    let mut target = c - b;
    let v0 = a - b;
    target = target.cross(&v0);
    let target_length_sq = target.length_sq();
    if target_length_sq > 0.0 {
        target.multiply_scalar(1.0 / target_length_sq.sqrt())
    } else {
        Vector3::ZERO
    }
}

/// The rounded-coordinate hash of a vertex.
///
/// Port of `` `${Math.round(a.x * precision)},${...}` ``.
fn vertex_hash(vertex: Vector3, precision: f32) -> String {
    format!(
        "{},{},{}",
        js_round(vertex.x * precision),
        js_round(vertex.y * precision),
        js_round(vertex.z * precision)
    )
}

/// JavaScript `Math.round` (ties toward `+Infinity`).
fn js_round(value: f32) -> f32 {
    (value + 0.5).floor()
}

/// Returns the number of vertices of an attribute.
fn attribute_count(attribute: &Attribute) -> u32 {
    match attribute {
        Attribute::F32(buffer) => buffer.count(),
        Attribute::V2(buffer) => buffer.array.len() as u32,
        Attribute::V3(buffer) => buffer.array.len() as u32,
        Attribute::V4(buffer) => buffer.array.len() as u32,
        Attribute::U8(buffer) => buffer.count(),
        Attribute::U16(buffer) => buffer.count(),
        Attribute::U32(buffer) => buffer.count(),
        Attribute::I8(buffer) => buffer.count(),
        Attribute::I16(buffer) => buffer.count(),
        Attribute::I32(buffer) => buffer.count(),
        Attribute::NormU8(buffer) => buffer.count(),
        Attribute::NormU16(buffer) => buffer.count(),
        Attribute::Interleaved(buffer) => buffer.count(),
    }
}

/// Returns the number of indices of an index buffer.
fn index_count(index: &IndexArray) -> u32 {
    match index {
        IndexArray::U16(array) => array.array.len() as u32,
        IndexArray::U32(array) => array.array.len() as u32,
    }
}

/// Returns the `i`-th index.
fn index_get(index: &IndexArray, i: u32) -> u32 {
    match index {
        IndexArray::U16(array) => array
            .array
            .get(i as usize)
            .copied()
            .map_or(0, u32::from),
        IndexArray::U32(array) => array.array.get(i as usize).copied().unwrap_or(0),
    }
}

/// Reads the vertex at `index` from a position attribute.
///
/// Accepts both `Attribute::V3` (the contract representation) and
/// `Attribute::F32` (flat triples), so geometries produced by either
/// convention can be consumed.
fn position_at(attribute: &Attribute, index: u32) -> Option<Vector3> {
    match attribute {
        Attribute::V3(buffer) => buffer
            .array
            .get(index as usize)
            .map(|v| Vector3::new(v[0], v[1], v[2])),
        Attribute::F32(buffer) => {
            let offset = index as usize * 3;
            buffer
                .array
                .get(offset..offset + 3)
                .map(|slice| Vector3::new(slice[0], slice[1], slice[2]))
        }
        _ => None,
    }
}

// ============================================================================
//  Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::box_geometry::{BoxGeometry, BoxGeometryParameters};
    use crate::plane_geometry::PlaneGeometry;
    use crate::plane_geometry::PlaneGeometryParameters;

    const EPSILON: f32 = 1e-5;

    fn assert_close(actual: f32, expected: f32, message: &str) {
        assert!(
            (actual - expected).abs() < EPSILON,
            "{message}: expected {expected}, got {actual}"
        );
    }

    fn positions(geometry: &BufferGeometry) -> Vec<[f32; 3]> {
        match geometry.get_attribute("position") {
            Some(Attribute::F32(attribute)) => attribute
                .array
                .chunks_exact(3)
                .map(|chunk| [chunk[0], chunk[1], chunk[2]])
                .collect(),
            Some(Attribute::V3(attribute)) => attribute.array.clone(),
            // An empty source geometry produces no position attribute at all
            // (mirroring the JavaScript `if (geometry !== null)` guard).
            None => Vec::new(),
            other => panic!("expected position attribute, got {other:?}"),
        }
    }

    #[test]
    fn edges_geometry_threshold_angle() {
        // A box has 12 feature edges (all face angles are 90 degrees).
        let box_geometry = BoxGeometry::new(BoxGeometryParameters::new());
        let edges = EdgesGeometry::from_geometry(box_geometry.into_buffer_geometry(), 1.0);
        let positions = positions(&edges.geometry);
        // 12 edges * 2 vertices
        assert_eq!(positions.len(), 24);
    }

    #[test]
    fn edges_geometry_high_threshold_drops_sharp_edges() {
        // With a threshold above 90 degrees no box edge qualifies.
        let box_geometry = BoxGeometry::new(BoxGeometryParameters::new());
        let edges = EdgesGeometry::from_geometry(box_geometry.into_buffer_geometry(), 100.0);
        let positions = positions(&edges.geometry);
        assert!(positions.is_empty());
    }

    #[test]
    fn edges_geometry_zero_threshold_keeps_all() {
        // A threshold of 0 keeps every edge whose face angle >= 0, including
        // the 6 coplanar face diagonals: 12 box edges + 6 diagonals = 18.
        let box_geometry = BoxGeometry::new(BoxGeometryParameters::new());
        let edges = EdgesGeometry::from_geometry(box_geometry.into_buffer_geometry(), 0.0);
        let positions = positions(&edges.geometry);
        assert_eq!(positions.len(), 36);
    }

    #[test]
    fn edges_geometry_plane() {
        // A single quad (two triangles) has 4 boundary edges and 1 diagonal;
        // the diagonal is shared by two coplanar faces (angle 0) and is dropped
        // for any positive threshold.
        let plane = PlaneGeometry::new(PlaneGeometryParameters::new());
        let edges = EdgesGeometry::from_geometry(plane.into_buffer_geometry(), 1.0);
        let positions = positions(&edges.geometry);
        assert_eq!(positions.len(), 8); // 4 boundary edges * 2
    }

    #[test]
    fn edges_geometry_non_indexed() {
        // A non-indexed geometry (two triangles) is handled by the index-less
        // branch.
        let mut geometry = BufferGeometry::new();
        geometry.set_attribute(
            "position",
            Attribute::V3(BufferAttribute::new(
                vec![
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 1.0, 0.0],
                    [0.0, 1.0, 0.0],
                ],
                3,
            )),
        );
        let edges = EdgesGeometry::from_geometry(geometry, 1.0);
        let positions = positions(&edges.geometry);
        // 4 boundary edges (the shared diagonal is coplanar and dropped).
        assert_eq!(positions.len(), 8);
    }

    #[test]
    fn edges_geometry_empty() {
        let edges = EdgesGeometry::default();
        assert_eq!(positions(&edges.geometry).len(), 0);
    }

    #[test]
    fn edges_geometry_parameters_default() {
        let parameters = EdgesGeometryParameters::default();
        assert_eq!(parameters.threshold_angle, 0.0);
        let upstream = EdgesGeometryParameters::new();
        assert_eq!(upstream.threshold_angle, 1.0);
    }

    #[test]
    fn edges_geometry_deref_exposes_buffer_geometry() {
        let box_geometry = BoxGeometry::new(BoxGeometryParameters::new());
        let edges = EdgesGeometry::from_geometry(box_geometry.into_buffer_geometry(), 1.0);
        let _: &BufferGeometry = &edges;
        assert_eq!(edges.vertex_count(), 24);
        let into: BufferGeometry = edges.into_buffer_geometry();
        assert_eq!(into.vertex_count(), 24);
    }

    #[test]
    fn triangle_normal_unit_length() {
        let normal = triangle_normal(
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(1.0, 0.0, 0.0),
            Vector3::new(0.0, 1.0, 0.0),
        );
        assert_close(normal.x, 0.0, "nx");
        assert_close(normal.y, 0.0, "ny");
        assert_close(normal.z, 1.0, "nz");
    }

    #[test]
    fn triangle_normal_degenerate() {
        let normal = triangle_normal(
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(0.0, 0.0, 0.0),
        );
        assert_eq!(normal, Vector3::ZERO);
    }

    #[test]
    fn js_round_matches_javascript() {
        assert_close(js_round(0.5), 1.0, "0.5");
        assert_close(js_round(-0.5), 0.0, "-0.5");
        assert_close(js_round(-1.5), -1.0, "-1.5");
        assert_close(js_round(2.4), 2.0, "2.4");
        assert_close(js_round(2.6), 3.0, "2.6");
    }

    #[test]
    fn vertex_hash_format() {
        let hash = vertex_hash(Vector3::new(1.0, 2.0, 3.0), 10000.0);
        assert_eq!(hash, "10000,20000,30000");
    }
}
