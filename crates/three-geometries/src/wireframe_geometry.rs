//! `WireframeGeometry` — 1:1 Rust port of Three.js r188
//! `src/geometries/WireframeGeometry.js`.
//!
//! Converts any geometry into a line-segment wireframe: every triangle edge is
//! emitted exactly once (coincident edges are de-duplicated with a string hash
//! of the endpoint coordinates). Both indexed and non-indexed source
//! geometries are supported, and indexed geometries honour their material
//! groups.

#![allow(clippy::trivially_copy_pass_by_ref)] // JS-style API: small value params by ref.
#![allow(clippy::missing_const_for_fn)] // Parity with JS is the goal, not const-ness.
#![allow(clippy::float_cmp)] // 1:1 JS parity requires exact `== 0.0` comparisons.
#![allow(clippy::imprecise_flops)] // `sqrt(x*x + y*y)` must match JS bit-for-bit.
#![allow(clippy::suboptimal_flops)] // `2.0 * x` etc. mirror the JS source.
#![allow(clippy::needless_range_loop)] // Grid indexing mirrors the JS loops.
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::assert_is_empty)] // `assert!(x.is_empty())` reads better in tests than `assert_eq!(x.len(), 0)`.

use std::collections::HashSet;
use std::ops::{Deref, DerefMut};

use three_math::Vector3;

use crate::{Attribute, BufferAttribute, BufferGeometry, IndexArray};

/// Parameters for [`WireframeGeometry`].
///
/// Field names match the upstream JavaScript object `{ geometry }`.
///
/// **Note:** [`Default`] is derived and therefore yields an empty geometry, as
/// required by the frozen contract. Use [`WireframeGeometryParameters::new`]
/// for the upstream Three.js defaults.
#[derive(Default, Clone, Debug)]
pub struct WireframeGeometryParameters {
    /// The source geometry.
    pub geometry: BufferGeometry,
}

impl WireframeGeometryParameters {
    /// Returns the upstream Three.js defaults (an empty geometry).
    #[must_use]
    pub fn new() -> Self {
        Self {
            geometry: BufferGeometry::new(),
        }
    }
}

/// Can be used as a helper object to visualize a geometry as a wireframe.
///
/// Port of `src/geometries/WireframeGeometry.js`. Wraps a [`BufferGeometry`]
/// and exposes it through [`Deref`].
pub struct WireframeGeometry {
    /// The underlying buffer geometry.
    pub geometry: BufferGeometry,
    /// Constructor parameters.
    pub parameters: WireframeGeometryParameters,
}

impl WireframeGeometry {
    /// Constructs a new wireframe geometry from `parameters`.
    pub fn new(parameters: WireframeGeometryParameters) -> Self {
        let geometry = build_wireframe_geometry(&parameters.geometry);
        Self { geometry, parameters }
    }

    /// Constructs a new wireframe geometry from a source geometry.
    #[must_use]
    pub fn from_geometry(geometry: BufferGeometry) -> Self {
        Self::new(WireframeGeometryParameters { geometry })
    }

    /// Consumes the geometry and returns the underlying [`BufferGeometry`].
    pub fn into_buffer_geometry(self) -> BufferGeometry {
        self.geometry
    }
}

impl Default for WireframeGeometry {
    /// The upstream default: an empty geometry.
    fn default() -> Self {
        Self::new(WireframeGeometryParameters::new())
    }
}

impl Deref for WireframeGeometry {
    type Target = BufferGeometry;

    fn deref(&self) -> &Self::Target {
        &self.geometry
    }
}

impl DerefMut for WireframeGeometry {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.geometry
    }
}

impl AsRef<BufferGeometry> for WireframeGeometry {
    fn as_ref(&self) -> &BufferGeometry {
        &self.geometry
    }
}

impl AsMut<BufferGeometry> for WireframeGeometry {
    fn as_mut(&mut self) -> &mut BufferGeometry {
        &mut self.geometry
    }
}

/// Builds the [`BufferGeometry`] for a [`WireframeGeometry`].
fn build_wireframe_geometry(source: &BufferGeometry) -> BufferGeometry {
    let mut output = BufferGeometry::new();

    let Some(position_attr) = source.get_attribute("position") else {
        return output;
    };

    // buffer
    let mut vertices: Vec<[f32; 3]> = Vec::new();
    let mut edges: HashSet<String> = HashSet::new();

    if let Some(index) = source.index() {
        // indexed BufferGeometry
        let mut groups: Vec<(u32, u32)> = source
            .groups
            .iter()
            .map(|group| (group.start, group.count))
            .collect();

        if groups.is_empty() {
            groups.push((0, index_count(index)));
        }

        // create a data structure that contains all edges without duplicates
        for (group_start, group_count) in groups {
            let group_end = index_count(index).min(group_start + group_count);
            let mut i = group_start;
            while i < group_end {
                for j in 0..3_usize {
                    let index1 = index_get(index, i + j as u32);
                    let index2 = index_get(index, i + ((j + 1) % 3) as u32);

                    let (Some(start), Some(end)) = (
                        position_at(position_attr, index1),
                        position_at(position_attr, index2),
                    ) else {
                        continue;
                    };

                    if is_unique_edge(start, end, &mut edges) {
                        vertices.push([start.x, start.y, start.z]);
                        vertices.push([end.x, end.y, end.z]);
                    }
                }
                i += 3;
            }
        }
    } else {
        // non-indexed BufferGeometry
        let count = attribute_count(position_attr);
        let mut i = 0_u32;
        while i < count / 3 {
            for j in 0..3_usize {
                // three edges per triangle, an edge is represented as (index1, index2)
                // e.g. the first triangle has the following edges: (0,1),(1,2),(2,0)
                let index1 = 3 * i + j as u32;
                let index2 = 3 * i + ((j + 1) % 3) as u32;

                let (Some(start), Some(end)) = (
                    position_at(position_attr, index1),
                    position_at(position_attr, index2),
                ) else {
                    continue;
                };

                if is_unique_edge(start, end, &mut edges) {
                    vertices.push([start.x, start.y, start.z]);
                    vertices.push([end.x, end.y, end.z]);
                }
            }
            i += 1;
        }
    }

    // build geometry
    output.set_attribute(
        "position",
        Attribute::F32(BufferAttribute::new(crate::shape::flatten_v3(&vertices), 3)),
    );
    output
}

/// Returns `true` (and records the edge) when the edge has not been seen yet.
///
/// Port of the module-level `isUniqueEdge(start, end, edges)`.
fn is_unique_edge(start: Vector3, end: Vector3, edges: &mut HashSet<String>) -> bool {
    let hash1 = edge_hash(start, end);
    let hash2 = edge_hash(end, start); // coincident edge

    if edges.contains(&hash1) || edges.contains(&hash2) {
        false
    } else {
        edges.insert(hash1);
        edges.insert(hash2);
        true
    }
}

/// The coordinate hash of a directed edge.
fn edge_hash(start: Vector3, end: Vector3) -> String {
    format!(
        "{},{},{}-{},{},{}",
        start.x, start.y, start.z, end.x, end.y, end.z
    )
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
/// `Attribute::F32` (flat triples).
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
    use crate::plane_geometry::{PlaneGeometry, PlaneGeometryParameters};

    fn positions(geometry: &BufferGeometry) -> Vec<[f32; 3]> {
        match geometry.get_attribute("position") {
            Some(Attribute::F32(attribute)) => attribute
                .array
                .chunks_exact(3)
                .map(|chunk| [chunk[0], chunk[1], chunk[2]])
                .collect(),
            Some(Attribute::V3(attribute)) => attribute.array.clone(),
            // An empty source geometry produces no position attribute at all.
            None => Vec::new(),
            other => panic!("expected position attribute, got {other:?}"),
        }
    }

    #[test]
    fn wireframe_geometry_box() {
        // A box has 12 box edges + 6 coplanar face diagonals = 18 unique
        // triangle edges (WireframeGeometry does not threshold by angle).
        let box_geometry = BoxGeometry::new(BoxGeometryParameters::new());
        let wireframe = WireframeGeometry::from_geometry(box_geometry.into_buffer_geometry());
        let positions = positions(&wireframe.geometry);
        assert_eq!(positions.len(), 36); // 18 edges * 2 vertices
    }

    #[test]
    fn wireframe_geometry_plane() {
        // A single quad (two triangles) has 5 unique edges (4 boundary + 1 diagonal).
        let plane = PlaneGeometry::new(PlaneGeometryParameters::new());
        let wireframe = WireframeGeometry::from_geometry(plane.into_buffer_geometry());
        let positions = positions(&wireframe.geometry);
        assert_eq!(positions.len(), 10); // 5 edges * 2
    }

    #[test]
    fn wireframe_geometry_non_indexed() {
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
        let wireframe = WireframeGeometry::from_geometry(geometry);
        let positions = positions(&wireframe.geometry);
        assert_eq!(positions.len(), 10); // 5 unique edges
    }

    #[test]
    fn wireframe_geometry_deduplicates_shared_edges() {
        // Two triangles sharing an edge: the shared edge appears once.
        let mut geometry = BufferGeometry::new();
        geometry.set_attribute(
            "position",
            Attribute::V3(BufferAttribute::new(
                vec![
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 1.0, 0.0],
                ],
                3,
            )),
        );
        let wireframe = WireframeGeometry::from_geometry(geometry);
        let positions = positions(&wireframe.geometry);
        // 5 unique edges: (0,1),(1,2),(2,0),(2,3),(3,1) — the shared (1,2) once.
        assert_eq!(positions.len(), 10);
    }

    #[test]
    fn wireframe_geometry_empty() {
        let wireframe = WireframeGeometry::default();
        assert_eq!(positions(&wireframe.geometry).len(), 0);
    }

    #[test]
    fn wireframe_geometry_parameters_default() {
        let parameters = WireframeGeometryParameters::default();
        assert_eq!(parameters.geometry.vertex_count(), 0);
        let upstream = WireframeGeometryParameters::new();
        assert_eq!(upstream.geometry.vertex_count(), 0);
    }

    #[test]
    fn wireframe_geometry_deref_exposes_buffer_geometry() {
        let box_geometry = BoxGeometry::new(BoxGeometryParameters::new());
        let wireframe = WireframeGeometry::from_geometry(box_geometry.into_buffer_geometry());
        let _: &BufferGeometry = &wireframe;
        assert_eq!(wireframe.vertex_count(), 36);
        let into: BufferGeometry = wireframe.into_buffer_geometry();
        assert_eq!(into.vertex_count(), 36);
    }

    #[test]
    fn edge_hash_format() {
        let hash = edge_hash(
            Vector3::new(1.0, 2.0, 3.0),
            Vector3::new(4.0, 5.0, 6.0),
        );
        assert_eq!(hash, "1,2,3-4,5,6");
    }
}
