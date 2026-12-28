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
