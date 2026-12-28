//! The `three-math` prelude: one-stop re-exports of every public item.
//!
//! ```rust
//! use three_math::prelude::*;
//!
//! let color = Color::new_hex(0xff0000);
//! let mut interpolant = LinearInterpolant::new(vec![0.0, 1.0], vec![0.0, 1.0], 1);
//! assert_eq!(color.get_hex_string(), "ff0000");
//! assert_eq!(interpolant.evaluate(0.5), &[0.5]);
//! ```
//!
//! Every module of the crate is re-exported through a glob import, so the
//! prelude stays complete as the remaining modules are filled in. The glob
//! imports are annotated with `#[allow(unused_imports)]` because a library
//! crate's public re-exports are not "used" from the compiler's point of view.

#[allow(unused_imports)]
pub use crate::box2::*;
#[allow(unused_imports)]
pub use crate::box3::*;
#[allow(unused_imports)]
pub use crate::color::*;
#[allow(unused_imports)]
pub use crate::color_management::*;
#[allow(unused_imports)]
pub use crate::cylindrical::*;
#[allow(unused_imports)]
pub use crate::euler::*;
#[allow(unused_imports)]
pub use crate::frustum::*;
#[allow(unused_imports)]
pub use crate::frustum_array::*;
#[allow(unused_imports)]
pub use crate::interpolant::*;
#[allow(unused_imports)]
pub use crate::line3::*;
#[allow(unused_imports)]
pub use crate::math_utils::*;
#[allow(unused_imports)]
pub use crate::matrix2::*;
#[allow(unused_imports)]
pub use crate::matrix3::*;
#[allow(unused_imports)]
pub use crate::matrix4::*;
#[allow(unused_imports)]
pub use crate::plane::*;
#[allow(unused_imports)]
pub use crate::quaternion::*;
#[allow(unused_imports)]
pub use crate::ray::*;
#[allow(unused_imports)]
pub use crate::sphere::*;
#[allow(unused_imports)]
pub use crate::spherical::*;
#[allow(unused_imports)]
pub use crate::spherical_harmonics3::*;
#[allow(unused_imports)]
pub use crate::triangle::*;
#[allow(unused_imports)]
pub use crate::vector2::*;
#[allow(unused_imports)]
pub use crate::vector3::*;
#[allow(unused_imports)]
pub use crate::vector4::*;
