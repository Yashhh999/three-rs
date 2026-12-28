//! # three-math
//!
//! 1:1 Rust port of Three.js r188's [`src/math`](https://github.com/mrdoob/three.js/tree/dev/src/math)
//! module: vectors, matrices, quaternions, Euler angles, boxes, spheres, frusta,
//! rays, planes, triangles, spherical coordinates, spherical harmonics and colors.
//!
//! ## Design goals
//!
//! * **Numerical parity** — every algorithm mirrors the JavaScript source
//!   operation-for-operation, including its floating-point quirks (e.g. the
//!   `1e-6` epsilon in `Quaternion::equals`, `Matrix4::make_perspective`'s
//!   handling of `zfar == znear`, `Ray::intersect_triangle` backface culling).
//! * **`bytemuck`-friendly** — all mathematical value types are `#[repr(C)]`,
//!   `Copy`, `Pod` + `Zeroable`, so they can be uploaded to the GPU directly.
//! * **glam interop** — `From`/`Into` conversions to/from `glam` types are
//!   provided; the renderer uses `glam` internally where it is strictly faster.
//!
//! ```
//! use three_math::{Vector3, Matrix4, Quaternion, Euler};
//!
//! let v = Vector3::new(1.0, 2.0, 3.0);
//! let m = Matrix4::make_translation(1.0, 0.0, 0.0);
//! let out = v.apply_matrix4(&m);
//! assert_eq!(out, Vector3::new(2.0, 2.0, 3.0));
//!
//! let q = Quaternion::from_euler(&Euler::new(0.0, 0.0, std::f32::consts::FRAC_PI_2, "XYZ"));
//! let up = Vector3::UNIT_Y.apply_quaternion(&q);
//! assert!((up.x - -1.0).abs() < 1e-6);
//! ```

/// Crate version, mirroring the upstream package.json version.
/// Crate version, mirroring the upstream package.json version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub mod box2;
pub mod box3;
pub mod color;
pub mod color_management;
pub mod cylindrical;
pub mod euler;
pub mod frustum;
pub mod frustum_array;
pub mod interpolant;
pub mod line3;
pub mod math_utils;
pub mod matrix2;
pub mod matrix3;
pub mod matrix4;
pub mod plane;
pub mod prelude;
pub mod quaternion;
pub mod ray;
pub mod sphere;
pub mod spherical;
pub mod spherical_harmonics3;
pub mod triangle;
pub mod vector2;
pub mod vector3;
pub mod vector4;

#[allow(unused_imports)]
pub use box2::*;
#[allow(unused_imports)]
pub use box3::*;
#[allow(unused_imports)]
pub use color::*;
#[allow(unused_imports)]
pub use color_management::*;
#[allow(unused_imports)]
pub use cylindrical::*;
#[allow(unused_imports)]
pub use euler::*;
#[allow(unused_imports)]
pub use frustum::*;
#[allow(unused_imports)]
pub use frustum_array::*;
#[allow(unused_imports)]
pub use interpolant::*;
#[allow(unused_imports)]
pub use line3::*;
#[allow(unused_imports)]
pub use math_utils::*;
#[allow(unused_imports)]
pub use matrix2::*;
#[allow(unused_imports)]
pub use matrix3::*;
#[allow(unused_imports)]
pub use matrix4::*;
#[allow(unused_imports)]
pub use plane::*;
#[allow(unused_imports)]
pub use quaternion::*;
#[allow(unused_imports)]
pub use ray::*;
#[allow(unused_imports)]
pub use sphere::*;
#[allow(unused_imports)]
pub use spherical::*;
#[allow(unused_imports)]
pub use spherical_harmonics3::*;
#[allow(unused_imports)]
pub use triangle::*;
#[allow(unused_imports)]
pub use vector2::*;
#[allow(unused_imports)]
pub use vector3::*;
#[allow(unused_imports)]
pub use vector4::*;
