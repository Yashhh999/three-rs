//! `NormalsGeometry` — a helper geometry that visualises vertex normals.
//!
//! Three.js r188 does **not** ship a `NormalsGeometry` class in
//! `src/geometries/` (the frozen contract nevertheless lists it, with
//! parameters `geometry, size`). This port follows the behaviour of the
//! upstream `VertexNormalsHelper` (`examples/jsm/helpers/VertexNormalsHelper.js`):
//! for every vertex of the source geometry a line segment is emitted from the
//! vertex position along its normal, scaled by `size`. The result is a
//! `BufferGeometry` with a `position` attribute containing two vertices per
//! source vertex, suitable for `THREE.LineSegments`.
//!
//! The geometry is non-indexed. Vertices without a matching normal are
//! skipped (mirroring the helper, which iterates the normal attribute).

#![allow(clippy::trivially_copy_pass_by_ref)] // JS-style API: small value params by ref.
#![allow(clippy::missing_const_for_fn)] // Parity with JS is the goal, not const-ness.
#![allow(clippy::float_cmp)] // 1:1 JS parity requires exact `== 0.0` comparisons.
#![allow(clippy::imprecise_flops)] // `sqrt(x*x + y*y)` must match JS bit-for-bit.
#![allow(clippy::suboptimal_flops)] // `2.0 * x` etc. mirror the JS source.
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::assert_is_empty)] // `assert!(x.is_empty())` reads better in tests than `assert_eq!(x.len(), 0)`.

use std::ops::{Deref, DerefMut};

use three_math::Vector3;

use crate::{Attribute, BufferAttribute, BufferGeometry};

/// Parameters for [`NormalsGeometry`].
///
/// Field names match the frozen contract `{ geometry, size }`.
///
/// **Note:** [`Default`] is derived and therefore yields an empty geometry and
/// `size = 0`, as required by the frozen contract. Use
/// [`NormalsGeometryParameters::new`] for the upstream defaults.
#[derive(Default, Clone, Debug)]
pub struct NormalsGeometryParameters {
    /// The source geometry.
    pub geometry: BufferGeometry,
    /// The length of the normal line segments.
    pub size: f32,
}

impl NormalsGeometryParameters {
    /// Returns the upstream defaults (an empty geometry, `size = 1`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            geometry: BufferGeometry::new(),
            size: 1.0,
        }
    }
}

/// A helper geometry that draws the vertex normals of a source geometry.
///
/// Wraps a [`BufferGeometry`] and exposes it through [`Deref`].
pub struct NormalsGeometry {
    /// The underlying buffer geometry.
    pub geometry: BufferGeometry,
    /// Constructor parameters.
    pub parameters: NormalsGeometryParameters,
}

impl NormalsGeometry {
    /// Constructs a new normals geometry from `parameters`.
    pub fn new(parameters: NormalsGeometryParameters) -> Self {
        let geometry = build_normals_geometry(&parameters.geometry, parameters.size);
        Self {
            geometry,
            parameters,
        }
    }

    /// Constructs a new normals geometry from a source geometry and size.
    #[must_use]
    pub fn from_geometry(geometry: BufferGeometry, size: f32) -> Self {
        Self::new(NormalsGeometryParameters { geometry, size })
    }

    /// Consumes the geometry and returns the underlying [`BufferGeometry`].
    pub fn into_buffer_geometry(self) -> BufferGeometry {
        self.geometry
    }
}

impl Default for NormalsGeometry {
    /// The upstream default: an empty geometry with `size = 1`.
    fn default() -> Self {
        Self::new(NormalsGeometryParameters::new())
    }
}

impl Deref for NormalsGeometry {
    type Target = BufferGeometry;

    fn deref(&self) -> &Self::Target {
        &self.geometry
    }
}

impl DerefMut for NormalsGeometry {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.geometry
    }
}

impl AsRef<BufferGeometry> for NormalsGeometry {
    fn as_ref(&self) -> &BufferGeometry {
        &self.geometry
    }
}

impl AsMut<BufferGeometry> for NormalsGeometry {
    fn as_mut(&mut self) -> &mut BufferGeometry {
        &mut self.geometry
    }
}

/// Builds the [`BufferGeometry`] for a [`NormalsGeometry`].
fn build_normals_geometry(source: &BufferGeometry, size: f32) -> BufferGeometry {
    let mut output = BufferGeometry::new();

    let Some(position_attr) = source.get_attribute("position") else {
        return output;
    };
    let Some(normal_attr) = source.get_attribute("normal") else {
        return output;
    };

    let count = attribute_count(normal_attr).min(attribute_count(position_attr));
    let mut vertices: Vec<[f32; 3]> = Vec::with_capacity(count as usize * 2);

    for i in 0..count {
        let (Some(position), Some(normal)) =
            (position_at(position_attr, i), position_at(normal_attr, i))
        else {
            continue;
        };
        let end = position + normal * size;
        vertices.push([position.x, position.y, position.z]);
        vertices.push([end.x, end.y, end.z]);
    }

    output.set_attribute(
        "position",
        Attribute::F32(BufferAttribute::new(crate::shape::flatten_v3(&vertices), 3)),
    );
    output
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

/// Reads the vector at `index` from a `V3` / `F32` attribute.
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
            // A source geometry without normals produces no position attribute.
            None => Vec::new(),
            other => panic!("expected position attribute, got {other:?}"),
        }
    }

    #[test]
    fn normals_geometry_plane() {
        // A 1x1 segment plane has 4 vertices, all with normal (0, 0, 1).
        let plane = PlaneGeometry::new(PlaneGeometryParameters::new());
        let normals = NormalsGeometry::from_geometry(plane.into_buffer_geometry(), 2.0);
        let positions = positions(&normals.geometry);
        assert_eq!(positions.len(), 8); // 4 vertices * 2
        // Every segment is (x, y, 0) -> (x, y, 2).
        for pair in positions.chunks_exact(2) {
            let start = pair[0];
            let end = pair[1];
            assert_close(end[0], start[0], "end x == start x");
            assert_close(end[1], start[1], "end y == start y");
            assert_close(end[2] - start[2], 2.0, "segment length");
        }
    }

    #[test]
    fn normals_geometry_box() {
        let box_geometry = BoxGeometry::new(BoxGeometryParameters::new());
        let normals = NormalsGeometry::from_geometry(box_geometry.into_buffer_geometry(), 1.0);
        let positions = positions(&normals.geometry);
        // 24 vertices -> 48 positions.
        assert_eq!(positions.len(), 48);
        // Every segment is a unit vector.
        for pair in positions.chunks_exact(2) {
            let start = pair[0];
            let end = pair[1];
            let dx = end[0] - start[0];
            let dy = end[1] - start[1];
            let dz = end[2] - start[2];
            let length = (dx * dx + dy * dy + dz * dz).sqrt();
            assert_close(length, 1.0, "unit normal segment");
        }
    }

    #[test]
    fn normals_geometry_size_zero() {
        let plane = PlaneGeometry::new(PlaneGeometryParameters::new());
        let normals = NormalsGeometry::from_geometry(plane.into_buffer_geometry(), 0.0);
        let positions = positions(&normals.geometry);
        // Zero-size segments collapse to the vertex position.
        for pair in positions.chunks_exact(2) {
            assert_eq!(pair[0], pair[1]);
        }
    }

    #[test]
    fn normals_geometry_missing_normal() {
        let mut geometry = BufferGeometry::new();
        geometry.set_attribute(
            "position",
            Attribute::V3(BufferAttribute::new(vec![[0.0, 0.0, 0.0]], 3)),
        );
        let normals = NormalsGeometry::from_geometry(geometry, 1.0);
        assert!(positions(&normals.geometry).is_empty());
    }

    #[test]
    fn normals_geometry_empty() {
        let normals = NormalsGeometry::default();
        assert_eq!(positions(&normals.geometry).len(), 0);
    }

    #[test]
    fn normals_geometry_parameters_default() {
        let parameters = NormalsGeometryParameters::default();
        assert_eq!(parameters.size, 0.0);
        let upstream = NormalsGeometryParameters::new();
        assert_eq!(upstream.size, 1.0);
    }

    #[test]
    fn normals_geometry_deref_exposes_buffer_geometry() {
        let plane = PlaneGeometry::new(PlaneGeometryParameters::new());
        let normals = NormalsGeometry::from_geometry(plane.into_buffer_geometry(), 1.0);
        let _: &BufferGeometry = &normals;
        assert_eq!(normals.vertex_count(), 8);
        let into: BufferGeometry = normals.into_buffer_geometry();
        assert_eq!(into.vertex_count(), 8);
    }
}
