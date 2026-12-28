//! # three-tsl
//!
//! A typed port of Three.js Shading Language (TSL) that compiles a node graph
//! directly into **valid WGSL**.
//!
//! ```text
//!   user code                 this crate                 GPU
//! ────────────────   ─────────────────────────   ────────────────
//!   uv().mul(2)  ──►  NodeExpr::Mul(Uv, 2)  ──►  WGSL source
//!   .sin()       ──►  NodeExpr::Sin(...)    ──►       │
//!   .to_color()  ──►  Shader { vert, frag } ──►  naga::Validator
//!                                                (parse_str + validate)
//!                                                     │
//!                                              wgpu::ShaderModule
//! ```
//!
//! Every shader that leaves this crate has been parsed and validated by
//! [`naga`] — no GPU hardware is required to catch shader bugs.
//!
//! ## Nodes
//!
//! * [`node`] — the `NodeExpr` AST (typed, arena-allocated, `Copy` handles)
//! * [`accessors`] — `uv()`, `position()`, `normal()`, `color()`, `time()`, ...
//! * [`math_nodes`] — arithmetic, trigonometry, matrix, vector, noise, ...
//! * [`lighting_nodes`] — `light()`, `hemisphere_light()`, `rect_area_light()`, ...
//! * [`pbr_nodes`] — `pbr()`, `diffuse_color()`, `metalness()`, `roughness()`, ...
//! * [`fog_nodes`] — `fog()`, `fog_exp2()`, ...
//! * [`tonemapping_nodes`] — `tone_mapping()`, `linear_to_output()`, ...
//! * [`skinning_nodes`] — `skinning()`, `morph()`, ...
//! * [`context`] — the `NodeBuilder` code-generation context
//! * [`wgsl`] — the WGSL emitter
//! * [`validate`] — naga parse + validate harness

/// Crate version, mirroring the upstream package.json version.
/// Crate version, mirroring the upstream package.json version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub mod accessors;
pub mod context;
pub mod fog_nodes;
pub mod lighting_nodes;
pub mod math_nodes;
pub mod node;
pub mod pbr_nodes;
pub mod prelude;
pub mod skinning_nodes;
pub mod tonemapping_nodes;
pub mod types;
pub mod validate;
pub mod wgsl;

#[allow(unused_imports)]
pub use accessors::*;
#[allow(unused_imports)]
pub use context::*;
#[allow(unused_imports)]
pub use fog_nodes::*;
#[allow(unused_imports)]
pub use lighting_nodes::*;
#[allow(unused_imports)]
pub use math_nodes::*;
#[allow(unused_imports)]
pub use node::*;
#[allow(unused_imports)]
pub use pbr_nodes::*;
#[allow(unused_imports)]
pub use skinning_nodes::*;
#[allow(unused_imports)]
pub use tonemapping_nodes::*;
#[allow(unused_imports)]
pub use types::*;
#[allow(unused_imports)]
pub use validate::*;
#[allow(unused_imports)]
pub use wgsl::*;
