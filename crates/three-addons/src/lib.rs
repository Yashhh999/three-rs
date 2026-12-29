//! # three-addons
//!
//! Official addons ported from `examples/jsm/*`, plus the headless visual-parity
//! harness.
//!
//! * **Controls** — `OrbitControls`, `TrackballControls`, `PointerLockControls`,
//!   `FlyControls` (input-agnostic: feed them `InputEvent`s and read the camera).
//! * **Post-processing** — `EffectComposer`, `RenderPass`, `ShaderPass`,
//!   `MaskPass`, `UnrealBloomPass`, `FXAAShader`/`SMAAPass`, `SSAOPass`,
//!   `OutputPass`.
//! * **Helpers** — `GridHelper`, `AxesHelper`, `BoxHelper`, `SkeletonHelper`,
//!   `ArrowHelper`, `PlaneHelper`, `VertexNormalsHelper`, `FaceNormalsHelper`.
//! * **Environments** — `RoomEnvironment`.
//! * **Winit adapters** — translate native window / device events into the
//!   `InputEvent`s the controls consume (`WinitEventAdapter`,
//!   `WinitEventApplication`).
//! * **Headless harness** — renders reference scenes offscreen via `wgpu`,
//!   verifies non-blank deterministic framebuffers and records frame-time
//!   metrics. **Native-only**: the harness and the PNG exporter need the
//!   filesystem and the headless `three-wgpu` renderer, so both modules are
//!   gated out on `wasm32-unknown-unknown` (`std::fs` panics there).
//!
//! ```ignore
//! let harness = HeadlessHarness::new(1920, 1080)?;
//! let report = harness.capture("damaged_helmet_gltf", &scene, &camera)?;
//! assert!(report.non_blank);
//! ```

/// Crate version, mirroring the upstream package.json version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub mod arrow_helper;
pub mod axes_helper;
pub mod bloom_pass;
pub mod box_helper;
pub mod effect_composer;
pub mod environments;
pub mod face_normals_helper;
pub mod fly_controls;
pub mod fxaa_pass;
pub mod grid_helper;
// Native-only: the headless visual-parity harness renders offscreen via
// `three-wgpu` and writes PNGs to disk (`std::fs` panics on wasm32).
#[cfg(not(target_arch = "wasm32"))]
pub mod headless_harness;
pub mod mask_pass;
pub mod orbit_controls;
pub mod output_pass;
// Native-only: PNG export writes files (`std::fs` panics on wasm32).
#[cfg(not(target_arch = "wasm32"))]
pub mod png_exporter;
pub mod pointer_lock_controls;
pub mod prelude;
pub mod render_pass;
pub mod shader_pass;
pub mod skeleton_helper;
pub mod smaa_pass;
pub mod ssao_pass;
pub mod trackball_controls;
pub mod transform_controls;
pub mod vertex_normals_helper;
pub mod winit_events;

#[allow(unused_imports)]
pub use arrow_helper::*;
#[allow(unused_imports)]
pub use axes_helper::*;
#[allow(unused_imports)]
pub use bloom_pass::*;
#[allow(unused_imports)]
pub use box_helper::*;
#[allow(unused_imports)]
pub use effect_composer::*;
#[allow(unused_imports)]
pub use environments::*;
#[allow(unused_imports)]
pub use face_normals_helper::*;
#[allow(unused_imports)]
pub use fly_controls::*;
#[allow(unused_imports)]
pub use fxaa_pass::*;
#[allow(unused_imports)]
pub use grid_helper::*;
#[cfg(not(target_arch = "wasm32"))]
#[allow(unused_imports)]
pub use headless_harness::*;
#[allow(unused_imports)]
pub use mask_pass::*;
#[allow(unused_imports)]
pub use orbit_controls::*;
#[allow(unused_imports)]
pub use output_pass::*;
#[cfg(not(target_arch = "wasm32"))]
#[allow(unused_imports)]
pub use png_exporter::*;
#[allow(unused_imports)]
pub use pointer_lock_controls::*;
#[allow(unused_imports)]
pub use render_pass::*;
#[allow(unused_imports)]
pub use shader_pass::*;
#[allow(unused_imports)]
pub use skeleton_helper::*;
#[allow(unused_imports)]
pub use smaa_pass::*;
#[allow(unused_imports)]
pub use ssao_pass::*;
#[allow(unused_imports)]
pub use trackball_controls::*;
#[allow(unused_imports)]
pub use transform_controls::*;
#[allow(unused_imports)]
pub use vertex_normals_helper::*;
#[allow(unused_imports)]
pub use winit_events::*;
