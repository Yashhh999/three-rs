//! `PlaneGeometry` â€” 1:1 Rust port of Three.js r188 `src/geometries/PlaneGeometry.js`.
//!
//! A plane in the XY plane, centred on the origin, facing +Z. The vertex grid
//! is generated row by row (`iy` outer, `ix` inner) exactly like upstream, and
//! the `y` component is negated when pushed (`vertices.push(x, -y, 0)`).

#![allow(clippy::trivially_copy_pass_by_ref)] // JS-style API: small value params by ref.
#![allow(clippy::missing_const_for_fn)] // Parity with JS is the goal, not const-ness.
#![allow(clippy::float_cmp)] // 1:1 JS parity requires exact `== 0.0` comparisons.
#![allow(clippy::imprecise_flops)] // `sqrt(x*x + y*y)` must match JS bit-for-bit.
#![allow(clippy::suboptimal_flops)] // `2.0 * x` etc. mirror the JS source.
#![allow(clippy::needless_range_loop)] // Grid indexing mirrors the JS loops.

use std::ops::{Deref, DerefMut};

use crate::BufferGeometry;
use crate::box_geometry::{PrimitiveBuffers, build_primitive_geometry};

/// Parameters for [`PlaneGeometry`].
///
/// Field names match the upstream JavaScript object
/// `{ width, height, widthSegments, heightSegments }`.
///
/// **Note:** [`Default`] is derived and therefore yields all-zero values, as
/// required by the frozen contract. Use [`PlaneGeometryParameters::new`] for
/// the upstream Three.js defaults (`1, 1, 1, 1`).
#[derive(Default, Clone, Debug)]
pub struct PlaneGeometryParameters {
    /// The width along the X axis.
    pub width: f32,
    /// The height along the Y axis.
    pub height: f32,
    /// The number of segments along the X axis.
    pub width_segments: u32,
    /// The number of segments along the Y axis.
    pub height_segments: u32,
}

impl PlaneGeometryParameters {
    /// Returns the upstream Three.js defaults.
    ///
    /// **Extension:** Three.js expresses these as constructor default
    /// arguments; Rust has no default arguments, so this constructor provides
    /// them explicitly.
    pub fn new() -> Self {
        Self {
            width: 1.0,
            height: 1.0,
            width_segments: 1,
            height_segments: 1,
        }
    }
}

/// A plane geometry facing +Z.
///
/// Wraps a [`BufferGeometry`] and exposes it through [`Deref`]. Construct with
/// [`PlaneGeometry::new`].
pub struct PlaneGeometry {
    /// The underlying buffer geometry.
    pub geometry: BufferGeometry,
    /// Constructor parameters.
    pub parameters: PlaneGeometryParameters,
}

impl PlaneGeometry {
    /// Constructs a new plane geometry from `parameters`.
    pub fn new(parameters: PlaneGeometryParameters) -> Self {
        let width = parameters.width;
        let height = parameters.height;

        let width_half = width / 2.0;
        let height_half = height / 2.0;

        let grid_x = parameters.width_segments;
        let grid_y = parameters.height_segments;

        let grid_x1 = grid_x + 1;
        let grid_y1 = grid_y + 1;

        let segment_width = width / grid_x as f32;
        let segment_height = height / grid_y as f32;

        let mut buffers = PrimitiveBuffers::default();

        for iy in 0..grid_y1 {
            let y = iy as f32 * segment_height - height_half;

            for ix in 0..grid_x1 {
                let x = ix as f32 * segment_width - width_half;

                buffers.positions.push([x, -y, 0.0]);
                buffers.normals.push([0.0, 0.0, 1.0]);
                buffers
                    .uvs
                    .push([ix as f32 / grid_x as f32, 1.0 - iy as f32 / grid_y as f32]);
            }
        }

        for iy in 0..grid_y {
            for ix in 0..grid_x {
                let a = ix + grid_x1 * iy;
                let b = ix + grid_x1 * (iy + 1);
                let c = (ix + 1) + grid_x1 * (iy + 1);
                let d = (ix + 1) + grid_x1 * iy;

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

impl Deref for PlaneGeometry {
    type Target = BufferGeometry;

    fn deref(&self) -> &Self::Target {
        &self.geometry
    }
}

impl DerefMut for PlaneGeometry {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.geometry
    }
}

impl AsRef<BufferGeometry> for PlaneGeometry {
    fn as_ref(&self) -> &BufferGeometry {
        &self.geometry
    }
}

impl AsMut<BufferGeometry> for PlaneGeometry {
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

    #[test]
    fn plane_geometry_segments() {
        let geometry = PlaneGeometry::new(PlaneGeometryParameters::new());
        assert_eq!(positions(&geometry).len(), 4);
        assert_eq!(normals(&geometry).len(), 4);
        assert_eq!(uvs(&geometry).len(), 4);
        assert_eq!(indices(&geometry).len(), 6);

        let segmented = PlaneGeometry::new(PlaneGeometryParameters {
            width: 1.0,
            height: 1.0,
            width_segments: 2,
            height_segments: 2,
        });
        assert_eq!(positions(&segmented).len(), 9);
        assert_eq!(indices(&segmented).len(), 24);
    }

    #[test]
    fn plane_geometry_vertex_positions() {
        let geometry = PlaneGeometry::new(PlaneGeometryParameters::new());
        let p = positions(&geometry);

        // y is negated on push, so the first row is at +height / 2.
        assert_eq!(p[0], [-0.5, 0.5, 0.0]);
        assert_eq!(p[1], [0.5, 0.5, 0.0]);
        assert_eq!(p[2], [-0.5, -0.5, 0.0]);
        assert_eq!(p[3], [0.5, -0.5, 0.0]);
    }

    #[test]
    fn plane_geometry_uv_normals() {
        let geometry = PlaneGeometry::new(PlaneGeometryParameters::new());
        let uv = uvs(&geometry);
        let n = normals(&geometry);

        assert_eq!(uv[0], [0.0, 1.0]);
        assert_eq!(uv[1], [1.0, 1.0]);
        assert_eq!(uv[2], [0.0, 0.0]);
        assert_eq!(uv[3], [1.0, 0.0]);

        for normal in &n {
            assert_eq!(*normal, [0.0, 0.0, 1.0]);
        }
    }

    #[test]
    fn plane_geometry_indices() {
        let geometry = PlaneGeometry::new(PlaneGeometryParameters::new());
        assert_eq!(indices(&geometry), vec![0, 2, 1, 2, 3, 1]);
    }

    #[test]
    fn plane_geometry_parameters_default() {
        let default = PlaneGeometryParameters::default();
        assert_eq!(default.width, 0.0);
        assert_eq!(default.height, 0.0);
        assert_eq!(default.width_segments, 0);
        assert_eq!(default.height_segments, 0);

        let upstream = PlaneGeometryParameters::new();
        assert_eq!(upstream.width, 1.0);
        assert_eq!(upstream.height, 1.0);
        assert_eq!(upstream.width_segments, 1);
        assert_eq!(upstream.height_segments, 1);
    }

    #[test]
    fn plane_geometry_bounding_sphere() {
        let mut geometry =
            PlaneGeometry::new(PlaneGeometryParameters::new()).into_buffer_geometry();
        geometry.compute_bounding_sphere();
        let sphere = geometry
            .bounding_sphere
            .as_ref()
            .expect("bounding sphere must be computed");
        assert_close(
            sphere.radius,
            std::f32::consts::FRAC_1_SQRT_2,
            "unit plane bounding radius",
        );
        assert_close(sphere.center.x, 0.0, "center x");
        assert_close(sphere.center.y, 0.0, "center y");
        assert_close(sphere.center.z, 0.0, "center z");
    }
}
