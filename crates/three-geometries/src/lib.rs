//! # three-geometries
//!
//! `BufferGeometry` / `BufferAttribute` / `InstancedBufferGeometry` plus every
//! primitive generator from Three.js r188's `src/geometries/`.
//!
//! All attribute storage is `bytemuck::Pod` so that a `BufferGeometry` can be
//! uploaded to a `wgpu` vertex buffer with a single `queue.write_buffer` call —
//! no marshalling, no copies.
//!
//! ```
//! use three_geometries::BoxGeometry;
//! use three_math::Vector3;
//!
//! let geo = BoxGeometry::new(1.0, 2.0, 3.0);
//! assert_eq!(geo.attributes().position().count(), 24);
//! assert_eq!(geo.index().unwrap().count(), 36);
//! ```

/// Crate version, mirroring the upstream package.json version.
/// Crate version, mirroring the upstream package.json version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub mod attributes;
pub mod box_geometry;
pub mod buffer_attribute;
pub mod buffer_geometry;
pub mod capsule_geometry;
pub mod circle_geometry;
pub mod cone_geometry;
pub mod cylinder_geometry;
pub mod dodecahedron_geometry;
pub mod edges_geometry;
pub mod extrude_geometry;
pub mod icosahedron_geometry;
pub mod instanced_buffer_geometry;
pub mod lathe_geometry;
pub mod normals_geometry;
pub mod octahedron_geometry;
pub mod plane_geometry;
pub mod polyhedron_geometry;
pub mod prelude;
pub mod ring_geometry;
pub mod shape;
pub mod sphere_geometry;
pub mod tetrahedron_geometry;
pub mod torus_geometry;
pub mod torus_knot_geometry;
pub mod tube_geometry;
pub mod wireframe_geometry;

#[allow(unused_imports)]
pub use attributes::*;
#[allow(unused_imports)]
pub use box_geometry::*;
#[allow(unused_imports)]
pub use buffer_attribute::*;
#[allow(unused_imports)]
pub use buffer_geometry::*;
#[allow(unused_imports)]
pub use capsule_geometry::*;
#[allow(unused_imports)]
pub use circle_geometry::*;
#[allow(unused_imports)]
pub use cone_geometry::*;
#[allow(unused_imports)]
pub use cylinder_geometry::*;
#[allow(unused_imports)]
pub use dodecahedron_geometry::*;
#[allow(unused_imports)]
pub use edges_geometry::*;
#[allow(unused_imports)]
pub use extrude_geometry::*;
#[allow(unused_imports)]
pub use icosahedron_geometry::*;
#[allow(unused_imports)]
pub use instanced_buffer_geometry::*;
#[allow(unused_imports)]
pub use lathe_geometry::*;
#[allow(unused_imports)]
pub use normals_geometry::*;
#[allow(unused_imports)]
pub use octahedron_geometry::*;
#[allow(unused_imports)]
pub use plane_geometry::*;
#[allow(unused_imports)]
pub use polyhedron_geometry::*;
#[allow(unused_imports)]
pub use ring_geometry::*;
#[allow(unused_imports)]
pub use shape::*;
#[allow(unused_imports)]
pub use sphere_geometry::*;
#[allow(unused_imports)]
pub use tetrahedron_geometry::*;
#[allow(unused_imports)]
pub use torus_geometry::*;
#[allow(unused_imports)]
pub use torus_knot_geometry::*;
#[allow(unused_imports)]
pub use tube_geometry::*;
#[allow(unused_imports)]
pub use wireframe_geometry::*;
