//! # three-core
//!
//! Generational-arena scene graph and core runtime for `three-rs`.
//!
//! This crate replaces Three.js's prototype-based object graph with a
//! **structure-of-arrays arena** addressed by generational handles. There is no
//! `Rc<RefCell<T>>` anywhere: mutation is always explicit through `&mut World`,
//! which makes the borrow checker an ally rather than an obstacle and lets the
//! renderer iterate cache-friendly contiguous arrays.
//!
//! ## Handle ergonomics
//!
//! ```ignore
//! let mut scene = Scene::new();
//! let mesh = scene.create_mesh(geometry, material);
//! scene.add(mesh);
//! scene.object_mut(mesh).set_position(0.0, 1.0, 0.0);
//! scene.traverse(scene.root(), &mut |obj| { ... });
//! ```
//!
//! ## Modules
//!
//! * [`handle`] — generational handle types (`ObjectHandle`, `MeshHandle`, ...)
//! * [`world`] — the arena storage, SoA hot arrays, dirty flags
//! * [`object3d`] — the `Object3D` node: transform, hierarchy, visibility
//! * [`scene`] — the `Scene` root and `add`/`remove`/`traverse` API
//! * [`layers`] — `Layers` bitmask visibility (1:1 with Three.js)
//! * [`camera`], [`perspective_camera`], [`orthographic_camera`],
//!   [`array_camera`], [`cube_camera`]
//! * [`raycaster`] — `Raycaster` with `intersect_object` / `intersect_objects`
//! * [`clock`] — `Clock` for delta-time animation
//! * [`event`] — `EventDispatcher` parity

/// Crate version, mirroring the upstream package.json version.
/// Crate version, mirroring the upstream package.json version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub mod camera;
pub mod clock;
pub mod constants;
pub mod cube_camera;
pub mod event;
pub mod handle;
pub mod layers;
pub mod object3d;
pub mod orthographic_camera;
pub mod perspective_camera;
pub mod prelude;
pub mod raycaster;
pub mod scene;
pub mod uuid;
pub mod world;
pub mod array_camera;

#[allow(unused_imports)]
pub use array_camera::*;
#[allow(unused_imports)]
pub use camera::*;
#[allow(unused_imports)]
pub use clock::*;
#[allow(unused_imports)]
pub use constants::*;
#[allow(unused_imports)]
pub use cube_camera::*;
#[allow(unused_imports)]
pub use event::*;
#[allow(unused_imports)]
pub use handle::*;
#[allow(unused_imports)]
pub use layers::*;
#[allow(unused_imports)]
pub use object3d::*;
#[allow(unused_imports)]
pub use orthographic_camera::*;
#[allow(unused_imports)]
pub use perspective_camera::*;
#[allow(unused_imports)]
pub use raycaster::*;
#[allow(unused_imports)]
pub use scene::*;
#[allow(unused_imports)]
pub use uuid::*;
#[allow(unused_imports)]
pub use world::*;
