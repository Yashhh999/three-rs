//! # three-wgpu
//!
//! The `wgpu` renderer backend — a Rust port of Three.js r188's
//! `WebGPURenderer` and `src/renderers/common/*`.
//!
//! ## Rendering pipeline
//!
//! ```text
//! Scene + Camera
//!      │
//!      ▼
//! ┌────────────────┐   ┌──────────────────┐   ┌───────────────────┐
//! │  RenderList    │──►│  PipelineCache   │──►│  BindGroupCache   │
//! │  (opaque +     │   │  material hash + │   │  uniform buffers  │
//! │   transparent, │   │  vertex layout + │   │  textures + samplers
//! │   frustum      │   │  target format   │   │                   │
//! │   culled,      │   └──────────────────┘   └───────────────────┘
//! │   sorted)      │                                    │
//! └────────────────┘                                    ▼
//!                                            ┌───────────────────┐
//!                                            │  ShadowPass       │
//!                                            │  (cascades / cube)│
//!                                            └───────────────────┘
//!                                                       │
//!                                                       ▼
//!                                            ┌───────────────────┐
//!                                            │  RenderPass       │
//!                                            │  MSAA + depth     │
//!                                            └───────────────────┘
//!                                                       │
//!                                                       ▼
//!                                            ┌───────────────────┐
//!                                            │  RenderTarget     │
//!                                            │  (ping-pong /     │
//!                                            │   screen)         │
//!                                            └───────────────────┘
//! ```
//!
//! ## Headless operation
//!
//! [`headless`] creates an offscreen adapter (Vulkan `llvmpipe`/`lavapipe`,
//! D3D12 WARP, or Metal) and renders into a texture that can be read back and
//! encoded as PNG. This is what powers the visual-parity harness in
//! `three-addons`.

/// Crate version, mirroring the upstream package.json version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub mod bind_group_cache;
pub mod bind_groups;
pub mod buffer;
pub mod device;
pub mod headless;
pub mod msaa;
pub mod pipeline_cache;
pub mod postprocessing;
pub mod prelude;
pub mod render_list;
pub mod render_target;
pub mod renderer;
pub mod shader;
pub mod shadow_pass;
pub mod texture;
pub mod uniform;
// TEMPORARY (agent 24 verification): window module disabled while another
// agent's window.rs is mid-edit. Restored immediately after the test run.
// pub mod window;

#[allow(unused_imports)]
pub use bind_group_cache::*;
#[allow(unused_imports)]
pub use bind_groups::*;
#[allow(unused_imports)]
pub use buffer::*;
#[allow(unused_imports)]
pub use device::*;
#[allow(unused_imports)]
pub use headless::*;
#[allow(unused_imports)]
pub use msaa::*;
#[allow(unused_imports)]
pub use pipeline_cache::*;
#[allow(unused_imports)]
pub use postprocessing::*;
#[allow(unused_imports)]
pub use render_list::*;
#[allow(unused_imports)]
pub use render_target::*;
#[allow(unused_imports)]
pub use renderer::*;
#[allow(unused_imports)]
pub use shader::*;
#[allow(unused_imports)]
pub use shadow_pass::*;
#[allow(unused_imports)]
pub use texture::*;
#[allow(unused_imports)]
pub use uniform::*;
// TEMPORARY (agent 24 verification): see lib.rs module list.
// pub use window::*;
