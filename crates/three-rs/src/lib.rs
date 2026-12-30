//! # three-rs-engine
//!
//! A high-performance, 1:1 Rust + `wgpu` rewrite of
//! [Three.js](https://github.com/mrdoob/three.js) r188 — math, scene graph,
//! geometries, materials, lights, animation, the TSL shading-language compiler,
//! the WebGPU renderer, loaders, and addons.
//!
//! This umbrella crate re-exports the complete public API of the individual
//! `three-*` workspace crates, so downstream code can depend on a single
//! `three-rs-engine` crate:
//!
//! * [`three_math`] — vectors, matrices, quaternions, Euler angles, boxes,
//!   spheres, frusta, rays, planes, triangles, spherical harmonics, colors
//! * [`three_core`] — generational-arena scene graph and core runtime
//!   (`World`, `Object3D`, `Scene`, cameras, `Raycaster`, `Clock`, ...)
//! * [`three_geometries`] — `BufferGeometry` / `BufferAttribute` plus every
//!   built-in geometry
//! * [`three_materials`] — every material and texture class
//! * [`three_lights`] — light sources and shadow mapping
//! * [`three_animation`] — animation system, `Skeleton`, `Bone`, keyframe tracks
//! * [`three_tsl`] — Three.js Shading Language (TSL) node-graph compiler
//! * [`three_wgpu`] — the `wgpu` WebGPU renderer backend
//! * [`three_loaders`] — asset loaders ported from `examples/jsm/loaders/*`
//! * [`three_addons`] — official addons ported from `examples/jsm/*`
//!
//! ```
//! use three_rs_engine::Vector3;
//!
//! let v = Vector3::new(1.0, 2.0, 3.0);
//! assert_eq!(v.x, 1.0);
//! ```

// Glob re-exports of the 10 `three-*` crates inevitably collide on names that
// several crates export (e.g. `VERSION`, `prelude`, `clamp`, `Shader`); the
// ambiguous names are simply not reachable through the umbrella. Silence the
// lint group so the umbrella builds warning-free, matching the convention used
// by the individual crates' own glob re-exports.
#![allow(unused_imports)]
#![allow(ambiguous_glob_reexports)]

pub use three_math::*;
pub use three_core::*;
pub use three_geometries::*;
pub use three_materials::*;
pub use three_lights::*;
pub use three_animation::*;
pub use three_tsl::*;
pub use three_wgpu::*;
pub use three_loaders::*;
pub use three_addons::*;
