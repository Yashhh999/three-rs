//! The `three-geometries` prelude: one-stop re-exports of every public item.
//!
//! ```rust
//! use three_geometries::prelude::*;
//! use three_math::Vector2;
//!
//! let shape = Shape::from_points(&[
//!     Vector2::new(0.0, 0.0),
//!     Vector2::new(1.0, 0.0),
//!     Vector2::new(0.0, 1.0),
//! ]);
//! let geometry = ShapeGeometry::from_shape(shape, 12);
//! assert_eq!(geometry.vertex_count(), 3);
//! ```
//!
//! Every module of the crate is re-exported through a glob import, so the
//! prelude stays complete as the remaining modules are filled in. The glob
//! imports are annotated with `#[allow(unused_imports)]` because a library
//! crate's public re-exports are not "used" from the compiler's point of view.

#[allow(unused_imports)]
pub use crate::attributes::*;
#[allow(unused_imports)]
pub use crate::box_geometry::*;
#[allow(unused_imports)]
pub use crate::buffer_attribute::*;
#[allow(unused_imports)]
pub use crate::buffer_geometry::*;
#[allow(unused_imports)]
pub use crate::capsule_geometry::*;
#[allow(unused_imports)]
pub use crate::circle_geometry::*;
#[allow(unused_imports)]
pub use crate::cone_geometry::*;
#[allow(unused_imports)]
pub use crate::cylinder_geometry::*;
#[allow(unused_imports)]
pub use crate::dodecahedron_geometry::*;
#[allow(unused_imports)]
pub use crate::edges_geometry::*;
#[allow(unused_imports)]
pub use crate::extrude_geometry::*;
#[allow(unused_imports)]
pub use crate::icosahedron_geometry::*;
#[allow(unused_imports)]
pub use crate::instanced_buffer_geometry::*;
#[allow(unused_imports)]
pub use crate::lathe_geometry::*;
#[allow(unused_imports)]
pub use crate::normals_geometry::*;
#[allow(unused_imports)]
pub use crate::octahedron_geometry::*;
#[allow(unused_imports)]
pub use crate::plane_geometry::*;
#[allow(unused_imports)]
pub use crate::polyhedron_geometry::*;
#[allow(unused_imports)]
pub use crate::ring_geometry::*;
#[allow(unused_imports)]
pub use crate::shape::*;
#[allow(unused_imports)]
pub use crate::sphere_geometry::*;
#[allow(unused_imports)]
pub use crate::tetrahedron_geometry::*;
#[allow(unused_imports)]
pub use crate::torus_geometry::*;
#[allow(unused_imports)]
pub use crate::torus_knot_geometry::*;
#[allow(unused_imports)]
pub use crate::tube_geometry::*;
#[allow(unused_imports)]
pub use crate::wireframe_geometry::*;

#[cfg(test)]
mod tests {
    //! The prelude must re-export every public item of the crate.

    use super::*;
    use three_math::Vector2;

    #[test]
    fn geo_prelude_reexports() {
        // Every item below must be reachable through `three_geometries::prelude::*`.
        let shape = Shape::from_points(&[
            Vector2::new(0.0, 0.0),
            Vector2::new(1.0, 0.0),
            Vector2::new(0.0, 1.0),
        ]);
        let geometry = ShapeGeometry::from_shape(shape, 12);
        assert_eq!(geometry.vertex_count(), 3);

        let _: Option<BufferGeometry> = None;
        let _: ExtrudeGeometryOptions = ExtrudeGeometryOptions::new();
        let _: EdgesGeometryParameters = EdgesGeometryParameters::new();
        let _: WireframeGeometryParameters = WireframeGeometryParameters::new();
        let _: NormalsGeometryParameters = NormalsGeometryParameters::new();
        let _: ShapeGeometryParameters = ShapeGeometryParameters::new();
        let _: ExtrudeGeometryParameters = ExtrudeGeometryParameters::new();
        let _: Curve = Curve::default();
        let _: CurvePath = CurvePath::new();
        let _: Path = Path::new();
        let _: LineCurve = LineCurve::default();
        let _: CatmullRomCurve3 = CatmullRomCurve3::default();
        let _: CubicBezierCurve3 = CubicBezierCurve3::default();
        let _: Earcut = Earcut;
        let _: ShapeUtils = ShapeUtils;
        let _: Attribute = Attribute::F32(BufferAttribute::new(vec![], 3));
        let _: IndexArray = IndexArray::from_vec(vec![0, 1, 2]);
        let _: Group = Group::new(0, 3, 0);
        let _: CurvePoint = CurvePoint::V2(Vector2::ZERO);
        let _: FrenetFrames = FrenetFrames::default();
        let _: ExtractPoints = ExtractPoints::default();
        let _: CatmullRomCurveType = CatmullRomCurveType::Centripetal;
        let _: Box<dyn UVGenerator> = Box::new(WorldUVGenerator);
        let _: Flattened = Earcut::flatten(&[]);
    }
}
