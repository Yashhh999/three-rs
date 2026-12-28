//! The `three-tsl` prelude: one-stop re-exports of every public item.
//!
//! ```rust
//! use three_tsl::prelude::*;
//!
//! let mut arena = NodeArena::new();
//! let uv = uv(&mut arena);
//! let color = vec3(&mut arena, 1.0, 0.5, 0.25);
//! let node = pbr()
//!     .diffuse_color(color)
//!     .metalness(float(&mut arena, 0.0))
//!     .roughness(float(&mut arena, 0.5))
//!     .into_node(&mut arena);
//! let _ = (uv, node);
//! ```
//!
//! Every module of the crate is re-exported through a glob import, so the
//! prelude stays complete as the remaining modules are filled in. The glob
//! imports are annotated with `#[allow(unused_imports)]` because a library
//! crate's public re-exports are not "used" from the compiler's point of view.
//!
//! `math_nodes` and `pbr_nodes` both export CPU-side helpers with the same
//! names (`smoothstep`, `saturate`, `one_minus`, `reciprocal`, `pow2`,
//! `pow4`); the ambiguity is inherent to the frozen crate-root re-exports and
//! is silenced here. Callers that need one of those names should qualify it
//! (`three_tsl::math_nodes::smoothstep` for the node version).

#![allow(ambiguous_glob_reexports)]

#[allow(unused_imports)]
pub use crate::accessors::*;
#[allow(unused_imports)]
pub use crate::context::*;
#[allow(unused_imports)]
pub use crate::fog_nodes::*;
#[allow(unused_imports)]
pub use crate::lighting_nodes::*;
#[allow(unused_imports)]
pub use crate::math_nodes::*;
#[allow(unused_imports)]
pub use crate::node::*;
#[allow(unused_imports)]
pub use crate::pbr_nodes::*;
#[allow(unused_imports)]
pub use crate::skinning_nodes::*;
#[allow(unused_imports)]
pub use crate::tonemapping_nodes::*;
#[allow(unused_imports)]
pub use crate::types::*;
#[allow(unused_imports)]
pub use crate::validate::*;
#[allow(unused_imports)]
pub use crate::wgsl::*;
