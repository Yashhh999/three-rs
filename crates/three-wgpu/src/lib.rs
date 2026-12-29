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

/// Trait alias for `Send` on native targets, and a no-op on `wasm32`.
///
/// `wgpu`'s WebGPU backend is single-threaded: its handles wrap `Rc` /
/// `RefCell` and are therefore neither `Send` nor `Sync`. On native they are
/// `Arc`-backed and `Send + Sync`. Bounds that are only needed for native
/// multi-threading (e.g. `trait Pass: Send`) are expressed against this alias
/// so the same source compiles on both targets: on `wasm32` the bound is
/// dropped entirely (everything lives on one thread anyway).
#[cfg(not(target_arch = "wasm32"))]
pub trait WasmSend: Send {}
#[cfg(not(target_arch = "wasm32"))]
impl<T: Send + ?Sized> WasmSend for T {}

/// No-op marker on `wasm32` (see [`WasmSend`] on native). The blanket impl
/// makes every type satisfy the bound, matching the single-threaded WebGPU
/// backend where `Send` is neither implementable nor required.
#[cfg(target_arch = "wasm32")]
pub trait WasmSend {}
#[cfg(target_arch = "wasm32")]
impl<T: ?Sized> WasmSend for T {}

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
pub mod window;
pub mod windowed;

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
#[allow(unused_imports)]
pub use window::*;
#[allow(unused_imports)]
pub use windowed::*;
