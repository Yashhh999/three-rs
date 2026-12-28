//! # three-materials
//!
//! Every material and texture class from Three.js r188
//! (`src/materials/*`, `src/textures/*`).
//!
//! Materials are plain data: a `Material` trait object is never allocated on the
//! heap per-frame. Instead each concrete material is a `#[repr(C)]` struct whose
//! fields map 1:1 onto the uniform buffers consumed by the WGSL shaders emitted
//! by [`three_tsl`]. This is what makes zero-copy uniform uploads possible.
//!
//! ```
//! use three_materials::{MeshStandardMaterial, MeshStandardMaterialParameters};
//! use three_math::Color;
//!
//! let mat = MeshStandardMaterial::new(MeshStandardMaterialParameters {
//!     color: Color::new_hex(0x888888),
//!     roughness: 0.5,
//!     metalness: 0.0,
//!     ..Default::default()
//! });
//! assert_eq!(mat.color(), Color::new_hex(0x888888));
//! ```

/// Crate version, mirroring the upstream package.json version.
/// Crate version, mirroring the upstream package.json version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub mod line_dashed_material;
pub mod line_material;
pub mod material;
pub mod mesh_basic;
pub mod mesh_depth;
pub mod mesh_distance;
pub mod mesh_lambert;
pub mod mesh_matcap;
pub mod mesh_normal;
pub mod mesh_phong;
pub mod mesh_physical;
pub mod mesh_standard;
pub mod mesh_toon;
pub mod points_material;
pub mod prelude;
pub mod raw_shader_material;
pub mod shader_material;
pub mod shadow_material;
pub mod sprite_material;
pub mod canvas_texture;
pub mod cube_texture;
pub mod data_texture;
pub mod texture;
pub mod texture_source;
pub mod video_texture;

#[allow(unused_imports)]
pub use canvas_texture::*;
#[allow(unused_imports)]
pub use cube_texture::*;
#[allow(unused_imports)]
pub use data_texture::*;
#[allow(unused_imports)]
pub use line_dashed_material::*;
#[allow(unused_imports)]
pub use line_material::*;
#[allow(unused_imports)]
pub use material::*;
#[allow(unused_imports)]
pub use mesh_basic::*;
#[allow(unused_imports)]
pub use mesh_depth::*;
#[allow(unused_imports)]
pub use mesh_distance::*;
#[allow(unused_imports)]
pub use mesh_lambert::*;
#[allow(unused_imports)]
pub use mesh_matcap::*;
#[allow(unused_imports)]
pub use mesh_normal::*;
#[allow(unused_imports)]
pub use mesh_phong::*;
#[allow(unused_imports)]
pub use mesh_physical::*;
#[allow(unused_imports)]
pub use mesh_standard::*;
#[allow(unused_imports)]
pub use mesh_toon::*;
#[allow(unused_imports)]
pub use points_material::*;
#[allow(unused_imports)]
pub use raw_shader_material::*;
#[allow(unused_imports)]
pub use shader_material::*;
#[allow(unused_imports)]
pub use shadow_material::*;
#[allow(unused_imports)]
pub use sprite_material::*;
#[allow(unused_imports)]
pub use texture::*;
#[allow(unused_imports)]
pub use texture_source::*;
#[allow(unused_imports)]
pub use video_texture::*;
