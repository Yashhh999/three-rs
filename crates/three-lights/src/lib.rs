//! # three-lights
//!
//! Light sources and shadow mapping from Three.js r188 (`src/lights/*`).
//!
//! Lights are data + GPU-facing uniform blocks. Each light type exposes the exact
//! fields Three.js exposes (`intensity`, `color`, `distance`, `decay`,
//! `penumbra`, `angle`, `target`, `cast_shadow`, ...) and a `#[repr(C)]` uniform
//! layout that the WGSL lighting nodes consume directly.
//!
//! Shadow support includes directional cascade shadow maps, point-light cube
//! shadows and spot-light perspective shadows, with a shared
//! [`shadow_map`] allocator that manages the render-target atlas.

/// Crate version, mirroring the upstream package.json version.
/// Crate version, mirroring the upstream package.json version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub mod ambient_light;
pub mod directional_light;
pub mod directional_shadow;
pub mod hemisphere_light;
pub mod light;
pub mod light_probe;
pub mod point_light;
pub mod point_shadow;
pub mod prelude;
pub mod rect_area_light;
pub mod shadow;
pub mod shadow_map;
pub mod spot_light;
pub mod spot_shadow;

#[allow(unused_imports)]
pub use ambient_light::*;
#[allow(unused_imports)]
pub use directional_light::*;
#[allow(unused_imports)]
pub use directional_shadow::*;
#[allow(unused_imports)]
pub use hemisphere_light::*;
#[allow(unused_imports)]
pub use light::*;
#[allow(unused_imports)]
pub use light_probe::*;
#[allow(unused_imports)]
pub use point_light::*;
#[allow(unused_imports)]
pub use point_shadow::*;
#[allow(unused_imports)]
pub use rect_area_light::*;
#[allow(unused_imports)]
pub use shadow::*;
#[allow(unused_imports)]
pub use shadow_map::*;
#[allow(unused_imports)]
pub use spot_light::*;
#[allow(unused_imports)]
pub use spot_shadow::*;
