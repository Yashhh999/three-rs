//! # three-wgpu prelude
//!
//! The ergonomic entry point for the [`three-wgpu`](crate) crate.
//!
//! Every public item from every module of the crate is re-exported here, so
//! downstream crates can write a single `use three_wgpu::prelude::*;` instead
//! of importing from each module individually. The re-exports are glob-based
//! so that new public items added to a module automatically appear in the
//! prelude without this file needing to be touched.
//!
//! ```rust
//! use three_wgpu::prelude::*;
//!
//! // Headless offscreen rendering (CONTRACTS.md §10.6).
//! let spec = TriangleSpec::new(64, 64);
//! assert_eq!(spec.width, 64);
//! assert_eq!(resolve_samples(0, true), 4); // Renderer.js MSAA rule
//!
//! // Struct literal (not `Frame::new`) so the example compiles against
//! // either §10.6 Frame implementation.
//! let frame = Frame {
//!     width: 1,
//!     height: 1,
//!     rgba: vec![0, 0, 0, 255],
//!     timestamp_ns: 0,
//! };
//! assert!(frame.is_blank(0));
//! ```
//!
//! ## Modules re-exported
//!
//! * [`bind_group_cache`] — `BindGroupCache`
//! * [`bind_groups`] — `BindGroupLayout`, `BindGroupLayouts`, `BindGroupEntries`
//! * [`buffer`] — `Buffer`, `GpuBuffer`
//! * [`device`] — `Device`, `RendererError`, `RenderInfo`
//! * [`headless`] — [`HeadlessDevice`], [`Frame`], [`TriangleSpec`],
//!   [`render_triangle`], [`resolve_samples`], [`HEADLESS_BACKENDS`]
//! * [`msaa`] — `Msaa`
//! * [`pipeline_cache`] — `PipelineCache`, `PipelineKey`
//! * [`render_list`] — `RenderList`, `RenderItem`
//! * [`render_target`] — `RenderTarget`, `RenderTargetHandle`
//! * [`renderer`] — `WebGpuRenderer`, `RendererConfig`
//! * [`shadow_pass`] — `ShadowPass`, `ShadowMapSlot`, `CascadeConfig`
//! * [`shader`] — `Shader`, `ShaderModule`, `ShaderSource`
//! * [`texture`] — `Texture`, `GpuTexture`
//! * [`uniform`] — `Uniform`, `UniformBuffer`, `StorageBuffer`, `Sampler`
//!
//! Modules that are still empty (Wave 2 is parallel) simply contribute no
//! names yet; the globs pick their items up as soon as they land.

#![allow(
    clippy::wildcard_imports,
    reason = "a prelude is by definition a glob re-export of every module"
)]

// NOTE: like the crate-root re-exports in `lib.rs`, the globs carry
// `#[allow(unused_imports)]` so the prelude stays warning-free while Wave 2
// modules are still empty stubs (D-005). The allow can be removed once every
// module is populated.
#[allow(unused_imports)]
pub use crate::bind_group_cache::*;
#[allow(unused_imports)]
pub use crate::bind_groups::*;
#[allow(unused_imports)]
pub use crate::buffer::*;
#[allow(unused_imports)]
pub use crate::device::*;
#[allow(unused_imports)]
pub use crate::headless::*;
#[allow(unused_imports)]
pub use crate::msaa::*;
#[allow(unused_imports)]
pub use crate::pipeline_cache::*;
#[allow(unused_imports)]
pub use crate::postprocessing::*;
#[allow(unused_imports)]
pub use crate::render_list::*;
#[allow(unused_imports)]
pub use crate::render_target::*;
#[allow(unused_imports)]
pub use crate::renderer::*;
#[allow(unused_imports)]
pub use crate::shader::*;
#[allow(unused_imports)]
pub use crate::shadow_pass::*;
#[allow(unused_imports)]
pub use crate::texture::*;
#[allow(unused_imports)]
pub use crate::uniform::*;
#[allow(unused_imports)]
pub use crate::window::*;
#[allow(unused_imports)]
pub use crate::windowed::*;

#[cfg(test)]
mod tests {
    //! Prelude smoke tests: the contract types must be reachable through the
    //! glob re-exports, and the headless items must be usable unqualified.

    use super::*;

    fn assert_type_exists<T>() {}

    #[test]
    fn test_prelude_reexports_headless_types() {
        assert_type_exists::<HeadlessDevice>();
        assert_type_exists::<Frame>();
        assert_type_exists::<TriangleSpec>();
        let _ = HEADLESS_BACKENDS;
        let _ = resolve_samples;
        let _ = render_triangle;
    }

    #[test]
    fn test_prelude_frame_roundtrip() {
        // 2x2 with two colors: a single-pixel frame would be trivially blank.
        // Constructed with a struct literal (not `Frame::new`) so the test
        // compiles against either §10.6 implementation (headless::Frame or
        // device::Frame) — both share the same four public fields.
        let frame = Frame {
            width: 2,
            height: 2,
            rgba: vec![255, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255],
            timestamp_ns: 0,
        };
        assert!(!frame.is_blank(0));
        assert!(frame.to_png().is_ok());
    }

    #[test]
    fn test_prelude_triangle_spec_builder() {
        // `Color` is a wgpu type, not a three-wgpu item; it is not part of the
        // prelude globs.
        let spec = TriangleSpec::new(8, 8)
            .with_samples(4)
            .with_color(wgpu::Color::RED);
        assert_eq!(spec.samples, 4);
        assert_eq!(spec.color, wgpu::Color::RED);
    }
}
