//! # three-core prelude
//!
//! The ergonomic entry point for the [`three-core`](crate) crate.
//!
//! Every public item from every module of the crate is re-exported here, so
//! downstream crates can write a single `use three_core::prelude::*;` instead of
//! importing from each module individually. The re-exports are glob-based so
//! that new public items added to a module automatically appear in the prelude
//! without this file needing to be touched.
//!
//! ```rust
//! use three_core::prelude::*;
//!
//! let mut scene = Scene::new();
//! let root = scene.root();
//! let group = scene.create_group();
//! scene.add(group);
//!
//! assert!(scene.object(root).parent.is_none());
//! assert_eq!(scene.object(root).children.len(), 1);
//! ```
//!
//! ## Modules re-exported
//!
//! * [`array_camera`] — `ArrayCamera`
//! * [`camera`] — `Camera`, `CameraKind`, `ViewOffset`, `CoordinateSystem`,
//!   `StereoCamera`
//! * [`clock`] — `Clock`, `Timer`
//! * [`constants`] — engine-wide default constants
//! * [`cube_camera`] — `CubeCamera`, `CubeCameraRenderer`
//! * [`event`] — `Event`, `EventDispatcher`, `ListenerId`
//! * [`handle`] — `Handle`, the typed handles and [`Arena`]
//! * [`layers`] — [`Layers`]
//! * [`object3d`] — [`Object3D`], [`ObjectKind`]
//! * [`orthographic_camera`] — `OrthographicCamera`
//! * [`perspective_camera`] — `PerspectiveCamera`
//! * [`raycaster`] — `Raycaster`, `Intersection`, `Face`, `GeometryRaycast`
//! * [`scene`] — [`Scene`], [`Background`], [`Fog`], `FogExp2`
//! * [`uuid`] — `Uuid`
//! * [`world`] — [`World`], [`DirtyFlags`], [`Resource`], `Mesh`, `Light`

// NOTE: `prelude` itself is intentionally NOT re-exported (that would be a
// self-referential glob). Every other public module is.
#![allow(
    clippy::wildcard_imports,
    reason = "a prelude is by definition a glob re-export of every module"
)]
pub use crate::array_camera::*;
pub use crate::camera::*;
pub use crate::clock::*;
pub use crate::constants::*;
pub use crate::cube_camera::*;
pub use crate::event::*;
pub use crate::handle::*;
pub use crate::layers::*;
pub use crate::object3d::*;
pub use crate::orthographic_camera::*;
pub use crate::perspective_camera::*;
pub use crate::raycaster::*;
pub use crate::scene::*;
pub use crate::uuid::*;
pub use crate::world::*;
