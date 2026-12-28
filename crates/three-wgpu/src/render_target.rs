//! Render targets, MSAA resolve textures and the render-target handle pool.
//!
//! This module is the 1:1 Rust port of the resource-ownership half of
//! Three.js r188's [`src/core/RenderTarget.js`](https://github.com/mrdoob/three.js/blob/dev/src/core/RenderTarget.js)
//! and [`src/renderers/common/CubeRenderTarget.js`](https://github.com/mrdoob/three.js/blob/dev/src/renderers/common/CubeRenderTarget.js),
//! translated to `wgpu` resources.
//!
//! # Upstream mapping
//!
//! | Three.js r188 | `three-wgpu` |
//! | --- | --- |
//! | `RenderTarget` (width / height / depth / scissor / viewport / textures / depthTexture / samples) | [`RenderTarget`] |
//! | `RenderTarget#setSize` | [`RenderTarget::resize`] / [`RenderTarget::set_size`] |
//! | `RenderTarget#dispose` | [`RenderTarget::dispose`] |
//! | `RenderTarget#clone` / `#copy` | [`RenderTarget::clone`] (wgpu resources are ref-counted) |
//! | `RenderTarget~Options` | [`RenderTargetOptions`] |
//! | `WebGLCubeRenderTarget` / `CubeRenderTarget` | [`RenderTarget::new_cube`] |
//! | `RenderTargetHandle` (contract §10.1) | [`RenderTargetHandle`] + [`RenderTargetPool`] |
//!
//! # Ownership model
//!
//! A [`RenderTarget`] owns **four** GPU resources:
//!
//! 1. `texture` / `view` — the color attachment. When `sample_count > 1` this is
//!    the **multisampled** texture; the resolved, single-sampled image lives in
//!    `resolve_target`.
//! 2. `depth` / `depth_view` — the optional depth (or depth-stencil) attachment.
//! 3. `resolve_target` — the single-sampled color view that receives the MSAA
//!    resolve at the end of the render pass. `None` when MSAA is disabled or
//!    when the caller opted out of resolving.
//!
//! All textures are created with `RENDER_ATTACHMENT | TEXTURE_BINDING |
//! COPY_SRC | COPY_DST` so the resolved image can be sampled by a later pass
//! (post-processing, read-back, …). Depth textures use `RENDER_ATTACHMENT |
//! TEXTURE_BINDING | COPY_SRC`.
//!
//! # MSAA
//!
//! `wgpu` requires the sample count to be one of `1, 2, 4, 8, 16` and the
//! format to support it. [`RenderTarget::clamp_samples`] normalises the count;
//! [`RenderTargetOptions::resolve`] controls whether a resolve texture is
//! allocated at all. When the adapter does not support `MULTISAMPLE_RESOLVE`
//! for the colour format, `wgpu` will emit a validation error — query
//! `Adapter::get_texture_format_features` before enabling MSAA in production.
//!
//! Cube render targets resolve **per face**: WebGPU forbids multisampled
//! array textures, so [`RenderTarget::new_cube`] keeps the cube colour texture
//! single-sampled and [`RenderTarget::cube_face_attachment`] allocates a
//! temporary single-layer multisampled texture per face, resolving into the
//! matching layer of the cube texture (upstream
//! `WebGPUBackend#_getExternalMSAATextures` / `_createExternalTextureViews`).
//! The resolved cube can be sampled through [`RenderTarget::cube_resolve_view`].
//!
//! # Contract extensions
//!
//! The frozen contract (§10.5) only fixes the nine public fields and the
//! `new` / `resize` signatures. This module adds:
//!
//! * [`RenderTargetOptions`] — the full option surface of upstream
//!   `RenderTarget~Options` (depth/stencil buffers, mipmaps, usage, resolve).
//! * [`RenderTarget::new_with_options`], [`RenderTarget::new_cube`],
//!   [`RenderTarget::color_attachment`],
//!   [`RenderTarget::depth_stencil_attachment`],
//!   [`RenderTarget::begin_render_pass`], [`RenderTarget::dispose`],
//!   [`RenderTarget::set_size`], [`RenderTarget::swap`].
//! * [`RenderTarget::cube_face_attachment`] /
//!   [`RenderTarget::cube_face_resolve_view`] /
//!   [`RenderTarget::cube_resolve_view`] / [`CubeFaceAttachment`] — per-face
//!   MSAA resolve for cube render targets.
//! * [`RenderTargetHandle`] / [`RenderTargetPool`] — the generational handle
//!   required by `WebGpuRenderer::set_render_target` (contract §10.1). The
//!   renderer owns a pool; the handle is a `#[repr(transparent)]` newtype over
//!   [`three_core::Handle`] so it can be stored in `Option` / arenas for free.
//!
//! # v0.2.0: render contexts and ping-pong
//!
//! * [`RenderContext`] / [`RenderContexts`] — 1:1 ports of
//!   `src/renderers/common/RenderContext.js` and `RenderContexts.js`: the
//!   per-call renderer state (active target, attachments, clear values,
//!   viewport / scissor, cube face, mipmap level, sample count) and its keyed
//!   cache. Nested renders (shadow maps, cube faces, post-processing) get
//!   independent contexts so they never overwrite each other's state.
//! * [`PingPong`] — the `renderTarget1` / `renderTarget2` / `writeBuffer` /
//!   `readBuffer` / `swapBuffers()` quartet of `EffectComposer.js`. Passes
//!   render into [`PingPong::write`] while sampling [`PingPong::read`];
//!   [`PingPong::swap`] flips the pair in O(1).
//! * [`RenderTarget::deep_clone`] / [`RenderTarget::copy_settings`] — the
//!   structural `clone()` / `copy()` of `RenderTarget.js` (fresh GPU
//!   resources, no sharing).
//! * [`RenderTargetPool::create_pair`] / [`RenderTargetPool::get_pair`] /
//!   [`RenderTargetPool::swap_pair`] / [`RenderTargetPool::remove_pair`] —
//!   allocate and manage ping-pong pairs from the generational pool.
//!
//! No `unwrap()` is used outside of tests.

use std::sync::atomic::{AtomicU64, Ordering};

use hashbrown::HashMap;
use three_core::{Camera, CameraKind, Handle};
use three_math::FrustumArray;
use wgpu::{
    CommandEncoder, Device, Extent3d, LoadOp, Operations, RenderPass, RenderPassColorAttachment,
    RenderPassDepthStencilAttachment, RenderPassDescriptor, StoreOp, Texture, TextureAspect,
    TextureDescriptor, TextureDimension, TextureFormat, TextureUsages, TextureView,
    TextureViewDescriptor,
};

use crate::pipeline_cache::hash_array;

/// The colour format used by [`RenderTargetOptions::default`].
///
/// Matches the WebGPU default framebuffer layout (`rgba8unorm`); the renderer
/// passes the surface format explicitly when it creates the swap-chain target.
pub const DEFAULT_COLOR_FORMAT: TextureFormat = TextureFormat::Rgba8Unorm;

/// The depth format used when a depth buffer is requested without a stencil
/// buffer. Matches Three.js `DepthTexture` + `DepthFormat`.
pub const DEFAULT_DEPTH_FORMAT: TextureFormat = TextureFormat::Depth24Plus;

/// The depth format used when both depth and stencil are requested.
pub const DEFAULT_DEPTH_STENCIL_FORMAT: TextureFormat = TextureFormat::Depth24PlusStencil8;

/// Creates a depth (or depth-stencil) format from the stencil flag.
///
/// * `false` → [`DEFAULT_DEPTH_FORMAT`] (`Depth24Plus`)
/// * `true` → [`DEFAULT_DEPTH_STENCIL_FORMAT`] (`Depth24PlusStencil8`)
///
/// # Examples
///
/// ```
/// use three_wgpu::render_target::depth_format_for;
/// use wgpu::TextureFormat;
/// assert_eq!(depth_format_for(false), TextureFormat::Depth24Plus);
/// assert_eq!(depth_format_for(true), TextureFormat::Depth24PlusStencil8);
/// ```
#[must_use]
pub const fn depth_format_for(stencil_buffer: bool) -> TextureFormat {
    if stencil_buffer {
        DEFAULT_DEPTH_STENCIL_FORMAT
    } else {
        DEFAULT_DEPTH_FORMAT
    }
}

/// Normalises an MSAA sample count to a value `wgpu` accepts.
///
/// `wgpu` only supports `1, 2, 4, 8, 16`; any other value (including `0`,
/// which Three.js uses to mean "no MSAA") is clamped to `1`.
///
/// # Examples
///
/// ```
/// use three_wgpu::render_target::clamp_samples;
/// assert_eq!(clamp_samples(0), 1);
/// assert_eq!(clamp_samples(3), 1);
/// assert_eq!(clamp_samples(4), 4);
/// assert_eq!(clamp_samples(16), 16);
/// ```
#[must_use]
pub const fn clamp_samples(samples: u32) -> u32 {
    match samples {
        1 | 2 | 4 | 8 | 16 => samples,
        _ => 1,
    }
}

/// Options for [`RenderTarget::new_with_options`].
///
/// Mirrors the `RenderTarget~Options` dictionary of upstream
/// `src/core/RenderTarget.js`. Every field has the upstream default.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderTargetOptions {
    /// Width in physical pixels. Clamped to at least `1`.
    pub width: u32,
    /// Height in physical pixels. Clamped to at least `1`.
    pub height: u32,
    /// Colour texture format. Default [`DEFAULT_COLOR_FORMAT`].
    pub format: TextureFormat,
    /// MSAA sample count (`0` disables MSAA). Default `1`.
    pub sample_count: u32,
    /// Whether a depth attachment is allocated. Default `true`.
    pub depth_buffer: bool,
    /// Whether the depth attachment also has a stencil aspect. Default `false`.
    pub stencil_buffer: bool,
    /// Explicit depth format. `None` selects [`depth_format_for`] from
    /// `stencil_buffer`. Ignored when `depth_buffer` is `false`.
    pub depth_format: Option<TextureFormat>,
    /// Number of mip levels. Default `1`.
    pub mip_level_count: u32,
    /// Texture usage flags. Default `RENDER_ATTACHMENT | TEXTURE_BINDING |
    /// COPY_SRC | COPY_DST`.
    pub usage: TextureUsages,
    /// Whether to allocate a single-sampled resolve texture when
    /// `sample_count > 1`. Default `true`.
    pub resolve: bool,
    /// Debug label prefix. `None` disables labels.
    pub label: Option<String>,
}

impl Default for RenderTargetOptions {
    /// Returns the upstream defaults: `1×1`, `rgba8unorm`, no MSAA, depth
    /// buffer on, stencil off, one mip level, full render-target usage and
    /// MSAA resolve enabled.
    fn default() -> Self {
        Self {
            width: 1,
            height: 1,
            format: DEFAULT_COLOR_FORMAT,
            sample_count: 1,
            depth_buffer: true,
            stencil_buffer: false,
            depth_format: None,
            mip_level_count: 1,
            usage: TextureUsages::RENDER_ATTACHMENT
                | TextureUsages::TEXTURE_BINDING
                | TextureUsages::COPY_SRC
                | TextureUsages::COPY_DST,
            resolve: true,
            label: None,
        }
    }
}

impl RenderTargetOptions {
    /// Creates options for a `width × height` target with the given colour
    /// format and MSAA sample count, keeping every other upstream default.
    ///
    /// # Examples
    ///
    /// ```
    /// use three_wgpu::render_target::RenderTargetOptions;
    /// use wgpu::TextureFormat;
    /// let options = RenderTargetOptions::new(1920, 1080, TextureFormat::Rgba8Unorm, 4);
    /// assert_eq!(options.width, 1920);
    /// assert_eq!(options.sample_count, 4);
    /// assert!(options.depth_buffer);
    /// ```
    #[must_use]
    pub fn new(width: u32, height: u32, format: TextureFormat, sample_count: u32) -> Self {
        Self {
            width,
            height,
            format,
            sample_count,
            ..Self::default()
        }
    }

    /// Returns the resolved depth format, or `None` when no depth buffer is
    /// requested.
    ///
    /// An explicit [`RenderTargetOptions::depth_format`] wins; otherwise the
    /// format is derived from [`RenderTargetOptions::stencil_buffer`].
    #[must_use]
    pub fn resolved_depth_format(&self) -> Option<TextureFormat> {
        if !self.depth_buffer {
            return None;
        }
        Some(
            self.depth_format
                .unwrap_or_else(|| depth_format_for(self.stencil_buffer)),
        )
    }

    /// Returns the normalised MSAA sample count (see [`clamp_samples`]).
    #[must_use]
    pub fn resolved_sample_count(&self) -> u32 {
        clamp_samples(self.sample_count)
    }

    /// Returns `true` when the target is multisampled and a resolve texture
    /// will be allocated.
    #[must_use]
    pub fn needs_resolve(&self) -> bool {
        self.resolved_sample_count() > 1 && self.resolve
    }

    /// Returns the width clamped to at least `1`.
    #[must_use]
    pub fn resolved_width(&self) -> u32 {
        self.width.max(1)
    }

    /// Returns the height clamped to at least `1`.
    #[must_use]
    pub fn resolved_height(&self) -> u32 {
        self.height.max(1)
    }
}

/// A GPU render target: colour + optional depth + optional MSAA resolve.
///
/// See the [module documentation](self) for the ownership model and the
/// upstream mapping. The nine public fields are frozen by contract §10.5;
/// every other method is an additive extension.
#[derive(Clone, Debug, PartialEq)]
pub struct RenderTarget {
    /// The colour texture. Multisampled when `sample_count > 1`.
    pub texture: Texture,
    /// The default colour view (whole texture, aspect `All`).
    pub view: TextureView,
    /// The depth (or depth-stencil) texture, if a depth buffer was requested.
    pub depth: Option<Texture>,
    /// The depth view (aspect `All`), if a depth buffer was requested.
    pub depth_view: Option<TextureView>,
    /// Width in physical pixels.
    pub width: u32,
    /// Height in physical pixels.
    pub height: u32,
    /// Colour texture format.
    pub format: TextureFormat,
    /// MSAA sample count (`1` when MSAA is disabled).
    pub sample_count: u32,
    /// Single-sampled resolve view, or `None` when MSAA is disabled / resolve
    /// was opted out.
    pub resolve_target: Option<TextureView>,
}

impl RenderTarget {
    /// Creates a `width × height` render target with the given colour format
    /// and MSAA sample count, using every other upstream default (depth
    /// buffer on, stencil off, one mip level, resolve on).
    ///
    /// # Panics
    ///
    /// Panics if `wgpu` rejects the texture descriptor (invalid format /
    /// sample-count combination for the adapter, or a zero size — zero is
    /// clamped to `1`).
    #[must_use]
    pub fn new(
        device: &Device,
        width: u32,
        height: u32,
        format: TextureFormat,
        samples: u32,
    ) -> Self {
        Self::new_with_options(
            device,
            RenderTargetOptions::new(width, height, format, samples),
        )
    }

    /// Creates a render target from a full [`RenderTargetOptions`] description.
    ///
    /// This is the real constructor; [`RenderTarget::new`] delegates to it.
    ///
    /// # Panics
    ///
    /// Panics if `wgpu` rejects the texture descriptor.
    #[must_use]
    pub fn new_with_options(device: &Device, options: RenderTargetOptions) -> Self {
        let width = options.resolved_width();
        let height = options.resolved_height();
        let sample_count = options.resolved_sample_count();
        let needs_resolve = options.needs_resolve();
        let depth_format = options.resolved_depth_format();
        let mip_level_count = options.mip_level_count.max(1);
        let label = options.label.as_deref();

        let color_usage = options.usage;
        let color_label = label.map(|l| format!("{l}.color"));
        let texture = create_texture(
            device,
            color_label.as_deref(),
            width,
            height,
            mip_level_count,
            sample_count,
            options.format,
            color_usage,
        );
        let view = texture.create_view(&TextureViewDescriptor::default());

        let resolve_target = if needs_resolve {
            let resolve_label = label.map(|l| format!("{l}.resolve"));
            let resolve_texture = create_texture(
                device,
                resolve_label.as_deref(),
                width,
                height,
                mip_level_count,
                1,
                options.format,
                color_usage,
            );
            Some(resolve_texture.create_view(&TextureViewDescriptor::default()))
        } else {
            None
        };

        let (depth, depth_view) = match depth_format {
            Some(format) => {
                let usage = TextureUsages::RENDER_ATTACHMENT
                    | TextureUsages::TEXTURE_BINDING
                    | TextureUsages::COPY_SRC;
                let depth_label = label.map(|l| format!("{l}.depth"));
                let texture = create_texture(
                    device,
                    depth_label.as_deref(),
                    width,
                    height,
                    1,
                    sample_count,
                    format,
                    usage,
                );
                let view = texture.create_view(&TextureViewDescriptor {
                    aspect: TextureAspect::All,
                    ..TextureViewDescriptor::default()
                });
                (Some(texture), Some(view))
            }
            None => (None, None),
        };

        Self {
            texture,
            view,
            depth,
            depth_view,
            width,
            height,
            format: options.format,
            sample_count,
            resolve_target,
        }
    }

    /// Creates a cube render target: six `size × size` faces stored as a
    /// 2D-array texture with `depth_or_array_layers == 6`.
    ///
    /// Upstream `CubeRenderTarget` renders each face with
    /// `renderer.setRenderTarget(target, face)`; the resulting array texture
    /// can be sampled as a `Cube` view.
    ///
    /// # MSAA
    ///
    /// WebGPU forbids multisampled array textures (`depthOrArrayLayers` must
    /// be `1` when `sampleCount > 1`), so the cube colour / depth textures are
    /// always **single-sampled**. When `samples > 1`,
    /// [`RenderTarget::cube_face_attachment`] allocates a temporary
    /// single-layer multisampled texture per face and resolves into the
    /// matching layer of the cube texture — exactly upstream
    /// `WebGPUBackend#_getExternalMSAATextures` /
    /// `_createExternalTextureViews`. [`RenderTarget::sample_count`] reports
    /// the requested MSAA count; [`RenderTarget::is_msaa`] is therefore
    /// `true` even though the cube texture itself is single-sampled.
    ///
    /// # Panics
    ///
    /// Panics if `wgpu` rejects the texture descriptor.
    #[must_use]
    pub fn new_cube(device: &Device, size: u32, format: TextureFormat, samples: u32) -> Self {
        let size = size.max(1);
        let sample_count = clamp_samples(samples);
        let usage = TextureUsages::RENDER_ATTACHMENT
            | TextureUsages::TEXTURE_BINDING
            | TextureUsages::COPY_SRC
            | TextureUsages::COPY_DST;
        // A cube target is a 2D-array texture with six layers; `create_texture`
        // always builds a single-layer 2D texture, so the descriptor is built
        // directly here. The colour texture is single-sampled: it is the
        // resolve destination for the per-face temporary MSAA textures (see
        // `cube_face_attachment`).
        let descriptor = TextureDescriptor {
            label: Some("cube.color"),
            size: Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 6,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        };
        let texture = device.create_texture(&descriptor);
        let view = texture.create_view(&TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..TextureViewDescriptor::default()
        });
        let depth_format = TextureFormat::Depth24Plus;
        let depth_descriptor = TextureDescriptor {
            label: Some("cube.depth"),
            size: Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 6,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: depth_format,
            usage: TextureUsages::RENDER_ATTACHMENT
                | TextureUsages::TEXTURE_BINDING
                | TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        };
        let depth = device.create_texture(&depth_descriptor);
        let depth_view = depth.create_view(&TextureViewDescriptor {
            aspect: TextureAspect::All,
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..TextureViewDescriptor::default()
        });
        Self {
            texture,
            view,
            depth: Some(depth),
            depth_view: Some(depth_view),
            width: size,
            height: size,
            format,
            sample_count,
            resolve_target: None,
        }
    }

    /// Returns `true` when the target is multisampled (`sample_count > 1`).
    #[must_use]
    pub fn is_msaa(&self) -> bool {
        self.sample_count > 1
    }

    /// Returns `true` when a resolve texture is attached.
    #[must_use]
    pub fn has_resolve(&self) -> bool {
        self.resolve_target.is_some()
    }

    /// Returns `true` when a depth attachment is present.
    #[must_use]
    pub fn has_depth(&self) -> bool {
        self.depth.is_some()
    }

    /// Returns the depth format, or `None` when no depth buffer is attached.
    #[must_use]
    pub fn depth_format(&self) -> Option<TextureFormat> {
        self.depth.as_ref().map(Texture::format)
    }

    /// Returns the colour view to attach to a render pass.
    ///
    /// When MSAA is active the returned attachment's `resolve_target` is the
    /// single-sampled resolve view, so the driver performs the resolve at the
    /// end of the pass.
    ///
    /// Upstream `RenderTarget~Options.storeMultisampledColorBuffer === false`
    /// maps to `store: StoreOp::Discard`: the multisampled colour data is
    /// discarded after the resolve, saving memory bandwidth. The resolve
    /// target is always written, so the resolved image stays readable.
    #[must_use]
    pub fn color_attachment(
        &self,
        load: LoadOp<wgpu::Color>,
        store: StoreOp,
    ) -> RenderPassColorAttachment<'_> {
        RenderPassColorAttachment {
            view: &self.view,
            depth_slice: None,
            resolve_target: self.resolve_target.as_ref(),
            ops: Operations { load, store },
        }
    }

    /// Returns the depth-stencil attachment, or `None` when no depth buffer is
    /// attached.
    ///
    /// `stencil_ops` is only populated when the caller passes a stencil load
    /// operation; this matches `wgpu`'s requirement that `stencil_ops` be
    /// `None` for depth-only formats.
    #[must_use]
    pub fn depth_stencil_attachment(
        &self,
        depth_load: LoadOp<f32>,
        depth_store: StoreOp,
        stencil_load: Option<LoadOp<u32>>,
        stencil_store: Option<StoreOp>,
    ) -> Option<RenderPassDepthStencilAttachment<'_>> {
        let view = self.depth_view.as_ref()?;
        let stencil_ops = stencil_load.map(|load| Operations {
            load,
            store: stencil_store.unwrap_or(StoreOp::Store),
        });
        Some(RenderPassDepthStencilAttachment {
            view,
            depth_ops: Some(Operations {
                load: depth_load,
                store: depth_store,
            }),
            stencil_ops,
        })
    }

    /// Begins a render pass into this target, clearing colour and depth.
    ///
    /// This is a convenience wrapper around
    /// [`RenderTarget::color_attachment`],
    /// [`RenderTarget::depth_stencil_attachment`] and
    /// `CommandEncoder::begin_render_pass`. The returned [`RenderPass`]
    /// borrows `encoder` for the rest of its lifetime.
    pub fn begin_render_pass<'a>(
        &'a self,
        encoder: &'a mut CommandEncoder,
        label: &'a str,
        clear_color: wgpu::Color,
        clear_depth: f32,
    ) -> RenderPass<'a> {
        let color = self.color_attachment(LoadOp::Clear(clear_color), StoreOp::Store);
        let depth =
            self.depth_stencil_attachment(LoadOp::Clear(clear_depth), StoreOp::Store, None, None);
        let descriptor = RenderPassDescriptor {
            label: Some(label),
            color_attachments: &[Some(color)],
            depth_stencil_attachment: depth,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        };
        encoder.begin_render_pass(&descriptor)
    }

    /// Resizes the target, recreating every GPU resource when the size
    /// actually changes.
    ///
    /// Mirrors upstream `RenderTarget#setSize`: a no-op when the size is
    /// unchanged. The depth format, mip level count, usage flags and MSAA
    /// resolve flag are recovered from the existing textures, so a target
    /// created with [`RenderTarget::new_with_options`] keeps its configuration.
    ///
    /// Cube targets stay cube targets: a cube is square, so the new size is
    /// `max(width, height)` and the six-layer array layout (including the
    /// per-face MSAA resolve texture) is preserved.
    ///
    /// # Panics
    ///
    /// Panics if `wgpu` rejects the recreated texture descriptor.
    pub fn resize(&mut self, device: &Device, width: u32, height: u32) {
        let width = width.max(1);
        let height = height.max(1);
        if width == self.width && height == self.height {
            return;
        }
        if self.is_cube() {
            *self = Self::new_cube(device, width.max(height), self.format, self.sample_count);
            return;
        }
        let mut options = self.options();
        options.width = width;
        options.height = height;
        *self = Self::new_with_options(device, options);
    }

    /// Alias of [`RenderTarget::resize`] matching upstream `setSize`.
    pub fn set_size(&mut self, device: &Device, width: u32, height: u32) {
        self.resize(device, width, height);
    }

    /// Returns the [`RenderTargetOptions`] that would recreate this target.
    ///
    /// The width, height, format, sample count, depth / stencil flags, mip
    /// level count, usage flags and resolve flag are all recovered from the
    /// live GPU resources, so [`RenderTarget::resize`],
    /// [`RenderTarget::deep_clone`] and [`RenderTarget::copy_settings`] can
    /// round-trip a target without losing its configuration. The label is
    /// dropped (debug labels are not part of the target's identity).
    #[must_use]
    pub fn options(&self) -> RenderTargetOptions {
        RenderTargetOptions {
            width: self.width,
            height: self.height,
            format: self.format,
            sample_count: self.sample_count,
            depth_buffer: self.depth_buffer(),
            stencil_buffer: self.stencil_buffer(),
            depth_format: self.depth_format(),
            mip_level_count: self.texture.mip_level_count(),
            usage: self.texture.usage(),
            resolve: self.resolve_target.is_some(),
            label: None,
        }
    }

    /// Creates an independent copy of this target with fresh GPU resources.
    ///
    /// Upstream `RenderTarget#clone` / `#copy` performs a *structural* copy:
    /// the new target shares no GPU resources with the source. `wgpu` handles
    /// are ref-counted, so the derived [`Clone`] shares them; this method is
    /// the 1:1 `clone()` equivalent.
    ///
    /// Cube targets stay cube targets (six array layers); every other target
    /// is recreated from [`RenderTarget::options`].
    ///
    /// # Panics
    ///
    /// Panics if `wgpu` rejects the recreated texture descriptor.
    #[must_use]
    pub fn deep_clone(&self, device: &Device) -> Self {
        if self.is_cube() {
            Self::new_cube(device, self.width, self.format, self.sample_count)
        } else {
            Self::new_with_options(device, self.options())
        }
    }

    /// Copies the settings of `source` into `self`, recreating the GPU
    /// resources.
    ///
    /// 1:1 with upstream `RenderTarget#copy`: a structural copy, so `self` and
    /// `source` never share GPU resources afterwards. Equivalent to
    /// `*self = source.deep_clone(device)`.
    ///
    /// # Panics
    ///
    /// Panics if `wgpu` rejects the recreated texture descriptor.
    pub fn copy_settings(&mut self, device: &Device, source: &Self) {
        *self = source.deep_clone(device);
    }

    /// Returns `true` when this is a cube render target (a 2D-array texture
    /// with six layers).
    #[must_use]
    pub fn is_cube(&self) -> bool {
        self.texture.dimension() == TextureDimension::D2
            && self.texture.depth_or_array_layers() == 6
    }

    /// Returns the full-target viewport rectangle `[0, 0, width, height]`.
    ///
    /// Upstream `RenderTarget#viewport` is reset to this rectangle by
    /// `setSize`; [`RenderContext::bind_render_target`] performs the same
    /// reset on the active context.
    #[must_use]
    pub fn viewport_rect(&self) -> [f32; 4] {
        [0.0, 0.0, self.width as f32, self.height as f32]
    }

    /// Returns the full-target scissor rectangle `[0, 0, width, height]`.
    ///
    /// Upstream `RenderTarget#scissor` is reset to this rectangle by `setSize`;
    /// [`RenderContext::bind_render_target`] performs the same reset on the
    /// active context.
    #[must_use]
    pub fn scissor_rect(&self) -> [f32; 4] {
        self.viewport_rect()
    }

    /// Returns the upstream `attachmentState` cache-key fragment.
    ///
    /// Upstream `RenderContexts#get` builds
    /// `` `${count}:${format}:${type}:${depthBuffer}:${stencilBuffer}` ``.
    /// `wgpu`'s [`TextureFormat`] subsumes both the layout *and* the component
    /// type (e.g. `Rgba16Float`), so the `type` field collapses into `format`
    /// and the fragment is `` `${count}:${format}:${depth}:${stencil}` ``.
    /// The sample count is deliberately **not** part of this fragment: it
    /// belongs to the `contextKey`, not the `buildKey` (see
    /// [`RenderContexts::get`]).
    #[must_use]
    pub fn attachment_state(&self) -> String {
        format!(
            "{}:{:?}:{}:{}",
            self.color_attachment_count(),
            self.format,
            self.depth_buffer(),
            self.stencil_buffer()
        )
    }

    /// Returns `true` when a depth attachment is allocated.
    ///
    /// Mirrors upstream `RenderTarget#depthBuffer`.
    #[must_use]
    pub fn depth_buffer(&self) -> bool {
        self.depth.is_some()
    }

    /// Returns `true` when the depth attachment has a stencil aspect.
    ///
    /// Mirrors upstream `RenderTarget#stencilBuffer`. Uses
    /// [`TextureFormat::is_combined_depth_stencil_format`] — **not**
    /// [`TextureFormat::is_depth_stencil_format`], which in `wgpu` 31 means
    /// "depth *and/or* stencil" and is therefore `true` for every depth-only
    /// format (`Depth24Plus`, `Depth32Float`, …).
    #[must_use]
    pub fn stencil_buffer(&self) -> bool {
        self.depth
            .as_ref()
            .is_some_and(|depth| depth.format().is_combined_depth_stencil_format())
    }

    /// Returns the number of colour attachments (always `1`).
    ///
    /// Mirrors upstream `RenderTarget#textures.length`; MRT targets are not
    /// part of the frozen contract, so a target always has exactly one colour
    /// attachment.
    #[must_use]
    pub const fn color_attachment_count(&self) -> u32 {
        1
    }

    /// Destroys the underlying GPU textures immediately.
    ///
    /// Safe to call more than once; the textures remain valid handles and are
    /// destroyed again on drop.
    pub fn dispose(&mut self) {
        self.texture.destroy();
        if let Some(depth) = &self.depth {
            depth.destroy();
        }
        if let Some(resolve) = &self.resolve_target {
            resolve.texture().destroy();
        }
    }

    /// Swaps the contents of two render targets (ping-pong).
    ///
    /// Equivalent to `std::mem::swap(self, other)` but kept as a named method
    /// for readability at call sites.
    pub fn swap(&mut self, other: &mut Self) {
        std::mem::swap(self, other);
    }

    /// Returns a cube view over the six faces of a cube render target.
    ///
    /// Returns `None` when the texture is not a 6-layer array.
    #[must_use]
    pub fn cube_view(&self) -> Option<TextureView> {
        if self.texture.depth_or_array_layers() != 6 {
            return None;
        }
        Some(self.texture.create_view(&TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..TextureViewDescriptor::default()
        }))
    }

    /// Returns a single face view of a cube render target.
    ///
    /// Returns `None` when the texture is not a 6-layer array or `face >= 6`.
    #[must_use]
    pub fn cube_face_view(&self, face: u32) -> Option<TextureView> {
        if face >= 6 || self.texture.depth_or_array_layers() != 6 {
            return None;
        }
        Some(self.texture.create_view(&TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2),
            base_array_layer: face,
            array_layer_count: Some(1),
            ..TextureViewDescriptor::default()
        }))
    }

    /// Returns the single-sampled view that receives the resolve for one cube
    /// face.
    ///
    /// WebGPU forbids multisampled array textures, so upstream resolves each
    /// face into the matching layer of the **original** cube texture (which is
    /// single-sampled). This method returns that destination view — a 2D view
    /// over exactly one array layer of the cube colour texture, matching the
    /// extent of [`RenderTarget::cube_face_view`].
    ///
    /// Returns `None` when MSAA is disabled (`sample_count <= 1`) or
    /// `face >= 6`.
    #[must_use]
    pub fn cube_face_resolve_view(&self, face: u32) -> Option<TextureView> {
        if self.sample_count <= 1 {
            return None;
        }
        self.cube_face_view(face)
    }

    /// Returns a cube view over the six faces of the resolved image.
    ///
    /// Because the cube colour texture is itself the resolve destination (see
    /// [`RenderTarget::cube_face_resolve_view`]), this is the `Cube` view of
    /// the colour texture. After every face has been rendered through
    /// [`RenderTarget::cube_face_attachment`], the resolved image can be bound
    /// as a `Cube` texture.
    ///
    /// Returns `None` when MSAA is disabled (`sample_count <= 1`).
    #[must_use]
    pub fn cube_resolve_view(&self) -> Option<TextureView> {
        if self.sample_count <= 1 {
            return None;
        }
        self.cube_view()
    }

    /// Returns the colour attachment for one face of a cube render target.
    ///
    /// When the target is multisampled (`sample_count > 1`) a temporary
    /// single-layer multisampled texture is allocated for this face and
    /// resolved into the matching layer of the cube texture at the end of the
    /// pass (upstream `WebGPUBackend#_getExternalMSAATextures` /
    /// `_createExternalTextureViews`). The returned [`CubeFaceAttachment`]
    /// owns the temporary texture so it stays alive for the whole pass.
    ///
    /// Build the `wgpu` attachment with [`CubeFaceAttachment::attachment`].
    ///
    /// Returns `None` when the target is not a six-layer cube or `face >= 6`.
    ///
    /// # Panics
    ///
    /// Panics if `wgpu` rejects the temporary texture descriptor.
    #[must_use]
    pub fn cube_face_attachment(&self, device: &Device, face: u32) -> Option<CubeFaceAttachment> {
        let face_view = self.cube_face_view(face)?;
        if self.sample_count > 1 {
            let usage = TextureUsages::RENDER_ATTACHMENT
                | TextureUsages::TEXTURE_BINDING
                | TextureUsages::COPY_SRC
                | TextureUsages::COPY_DST;
            let msaa_texture = create_texture(
                device,
                Some("cube.msaa"),
                self.width,
                self.height,
                1,
                self.sample_count,
                self.format,
                usage,
            );
            let view = msaa_texture.create_view(&TextureViewDescriptor::default());
            Some(CubeFaceAttachment {
                face,
                view,
                resolve_target: Some(face_view),
                msaa_texture: Some(msaa_texture),
            })
        } else {
            Some(CubeFaceAttachment {
                face,
                view: face_view,
                resolve_target: None,
                msaa_texture: None,
            })
        }
    }
}

/// A single cube face's colour attachment, including its MSAA resolve target.
///
/// Returned by [`RenderTarget::cube_face_attachment`]. The struct owns the
/// per-face colour view, the resolve view and (when multisampled) the
/// temporary multisampled texture, so the caller can build a
/// [`RenderPassColorAttachment`] that borrows them for the duration of the
/// render pass:
///
/// ```rust,ignore
/// let face = target.cube_face_attachment(&device, 0)?;
/// let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
///     color_attachments: &[Some(face.attachment(LoadOp::Clear(color), StoreOp::Store))],
///     ..Default::default()
/// });
/// ```
#[derive(Clone, Debug)]
pub struct CubeFaceAttachment {
    face: u32,
    /// The view to attach: the temporary multisampled view when MSAA is
    /// active, otherwise the single-sampled colour face view.
    view: TextureView,
    /// The single-sampled resolve destination (the colour face view) when
    /// MSAA is active.
    resolve_target: Option<TextureView>,
    /// Keeps the temporary multisampled texture alive for the pass.
    msaa_texture: Option<Texture>,
}

impl CubeFaceAttachment {
    /// The cube face index (`0..=5`), in the upstream `+X, -X, +Y, -Y, +Z,
    /// -Z` order.
    #[must_use]
    pub const fn face(&self) -> u32 {
        self.face
    }

    /// The view to attach to the render pass (2D, exactly one array layer).
    ///
    /// When MSAA is active this is the temporary multisampled view; otherwise
    /// it is the single-sampled colour face view.
    #[must_use]
    pub const fn view(&self) -> &TextureView {
        &self.view
    }

    /// The single-sampled resolve view for this face, or `None` when the
    /// target is not multisampled.
    #[must_use]
    pub const fn resolve_target(&self) -> Option<&TextureView> {
        self.resolve_target.as_ref()
    }

    /// Returns `true` when this attachment resolves into a single-sampled
    /// texture (`resolve_target` is `Some`).
    #[must_use]
    pub const fn has_resolve(&self) -> bool {
        self.resolve_target.is_some()
    }

    /// Returns `true` when this attachment renders into a temporary
    /// multisampled texture (`sample_count > 1`).
    #[must_use]
    pub const fn is_msaa(&self) -> bool {
        self.msaa_texture.is_some()
    }

    /// Builds the [`RenderPassColorAttachment`] for this face.
    ///
    /// The attachment's `resolve_target` is the per-face single-sampled view
    /// when MSAA is active, so the resolve happens implicitly at the end of
    /// the pass.
    #[must_use]
    pub fn attachment(
        &self,
        load: LoadOp<wgpu::Color>,
        store: StoreOp,
    ) -> RenderPassColorAttachment<'_> {
        RenderPassColorAttachment {
            view: &self.view,
            depth_slice: None,
            resolve_target: self.resolve_target.as_ref(),
            ops: Operations { load, store },
        }
    }
}

/// Creates a 2D texture with the given parameters.
fn create_texture(
    device: &Device,
    label: Option<&str>,
    width: u32,
    height: u32,
    mip_level_count: u32,
    sample_count: u32,
    format: TextureFormat,
    usage: TextureUsages,
) -> Texture {
    let descriptor = TextureDescriptor {
        label,
        size: Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count,
        sample_count,
        dimension: TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    };
    device.create_texture(&descriptor)
}

/// A generational handle into a [`RenderTargetPool`].
///
/// `#[repr(transparent)]` newtype over [`three_core::Handle`]; the index is the
/// dense pool slot and the generation prevents ABA reuse. `None` is
/// represented by [`RenderTargetHandle::NULL`].
///
/// This is the type required by `WebGpuRenderer::set_render_target`
/// (contract §10.1).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[repr(transparent)]
pub struct RenderTargetHandle(pub Handle);

impl RenderTargetHandle {
    /// The null handle (`index == u32::MAX`, `generation == 0`).
    pub const NULL: Self = Self(Handle::NULL);

    /// Creates a handle from a raw [`Handle`].
    #[inline]
    #[must_use]
    pub const fn new(handle: Handle) -> Self {
        Self(handle)
    }

    /// Returns the underlying raw [`Handle`].
    #[inline]
    #[must_use]
    pub const fn get(self) -> Handle {
        self.0
    }

    /// Creates a handle from a raw [`Handle`].
    #[inline]
    #[must_use]
    pub const fn from_handle(handle: Handle) -> Self {
        Self(handle)
    }

    /// Returns `true` when this is [`RenderTargetHandle::NULL`].
    #[inline]
    #[must_use]
    pub const fn is_null(self) -> bool {
        self.0.is_null()
    }

    /// Returns the dense pool index.
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self.0.index()
    }

    /// Returns the generation counter.
    #[inline]
    #[must_use]
    pub const fn generation(self) -> u32 {
        self.0.generation
    }
}

impl From<Handle> for RenderTargetHandle {
    fn from(handle: Handle) -> Self {
        Self(handle)
    }
}

impl From<RenderTargetHandle> for Handle {
    fn from(handle: RenderTargetHandle) -> Self {
        handle.0
    }
}

impl std::fmt::Display for RenderTargetHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.is_null() {
            f.write_str("RenderTargetHandle(NULL)")
        } else {
            write!(
                f,
                "RenderTargetHandle(index={}, generation={})",
                self.index(),
                self.generation()
            )
        }
    }
}

/// A slot in a [`RenderTargetPool`].
struct Slot {
    target: Option<RenderTarget>,
    generation: u32,
}

/// A generational pool of [`RenderTarget`]s.
///
/// The renderer owns one pool and hands out [`RenderTargetHandle`]s to
/// post-processing passes, shadow maps, cube faces, … Handles are stable for
/// the lifetime of the slot and become invalid (returning `None` from
/// [`RenderTargetPool::get`]) once the target is removed or the pool is
/// cleared.
///
/// # Examples
///
/// ```ignore
/// let mut pool = RenderTargetPool::new();
/// let a = pool.create(&device, 800, 600, TextureFormat::Rgba8Unorm, 1);
/// let b = pool.create(&device, 800, 600, TextureFormat::Rgba8Unorm, 4);
/// pool.get(a).expect("live target").resize(&device, 1024, 768);
/// pool.swap(a, b);
/// ```
pub struct RenderTargetPool {
    slots: Vec<Slot>,
    free: Vec<u32>,
    len: usize,
}

impl RenderTargetPool {
    /// Creates an empty pool.
    #[must_use]
    pub fn new() -> Self {
        Self {
            slots: Vec::new(),
            free: Vec::new(),
            len: 0,
        }
    }

    /// Creates a pool with the given capacity.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            slots: Vec::with_capacity(capacity),
            free: Vec::new(),
            len: 0,
        }
    }

    /// Allocates a render target with the given size, format and MSAA count.
    #[must_use]
    pub fn create(
        &mut self,
        device: &Device,
        width: u32,
        height: u32,
        format: TextureFormat,
        samples: u32,
    ) -> RenderTargetHandle {
        self.create_with_options(
            device,
            RenderTargetOptions::new(width, height, format, samples),
        )
    }

    /// Allocates a render target from a full [`RenderTargetOptions`]
    /// description.
    #[must_use]
    pub fn create_with_options(
        &mut self,
        device: &Device,
        options: RenderTargetOptions,
    ) -> RenderTargetHandle {
        let target = RenderTarget::new_with_options(device, options);
        let index = if let Some(index) = self.free.pop() {
            let generation = self.slots[index as usize].generation + 1;
            self.slots[index as usize] = Slot {
                target: Some(target),
                generation,
            };
            index
        } else {
            let index = self.slots.len() as u32;
            self.slots.push(Slot {
                target: Some(target),
                generation: 0,
            });
            index
        };
        self.len += 1;
        RenderTargetHandle::new(Handle::new(index, self.slots[index as usize].generation))
    }

    /// Returns the target addressed by `handle`, if it is still live.
    #[must_use]
    pub fn get(&self, handle: RenderTargetHandle) -> Option<&RenderTarget> {
        let handle = handle.get();
        if handle.is_null() {
            return None;
        }
        let slot = self.slots.get(handle.index())?;
        if slot.generation != handle.generation {
            return None;
        }
        slot.target.as_ref()
    }

    /// Returns an exclusive reference to the target addressed by `handle`, if
    /// it is still live.
    #[must_use]
    pub fn get_mut(&mut self, handle: RenderTargetHandle) -> Option<&mut RenderTarget> {
        let handle = handle.get();
        if handle.is_null() {
            return None;
        }
        let slot = self.slots.get_mut(handle.index())?;
        if slot.generation != handle.generation {
            return None;
        }
        slot.target.as_mut()
    }

    /// Removes the target addressed by `handle`, returning it and
    /// invalidating the handle.
    ///
    /// The freed slot is recycled by the next [`RenderTargetPool::create`]
    /// with an incremented generation.
    pub fn remove(&mut self, handle: RenderTargetHandle) -> Option<RenderTarget> {
        let handle = handle.get();
        if handle.is_null() {
            return None;
        }
        let slot = self.slots.get_mut(handle.index())?;
        if slot.generation != handle.generation {
            return None;
        }
        let target = slot.target.take()?;
        self.free.push(handle.index() as u32);
        self.len -= 1;
        Some(target)
    }

    /// Swaps the targets addressed by two live handles.
    ///
    /// Returns `false` when either handle is stale.
    pub fn swap(&mut self, a: RenderTargetHandle, b: RenderTargetHandle) -> bool {
        if self.get(a).is_none() || self.get(b).is_none() {
            return false;
        }
        let a_index = a.index();
        let b_index = b.index();
        if a_index == b_index {
            return true;
        }
        let (left, right) = self.slots.split_at_mut(a_index.max(b_index));
        let (a_slot, b_slot) = if a_index < b_index {
            (&mut left[a_index], &mut right[0])
        } else {
            (&mut right[0], &mut left[b_index])
        };
        std::mem::swap(&mut a_slot.target, &mut b_slot.target);
        true
    }

    /// Allocates a ping-pong pair of render targets.
    ///
    /// Both targets are created with the same size, format and MSAA count, so
    /// they are interchangeable as the read / write buffers of a
    /// [`PingPong`]-style post-processing chain. The returned handles are
    /// independent: removing or swapping one does not invalidate the other.
    ///
    /// # Panics
    ///
    /// Panics if `wgpu` rejects either texture descriptor.
    #[must_use]
    pub fn create_pair(
        &mut self,
        device: &Device,
        width: u32,
        height: u32,
        format: TextureFormat,
        samples: u32,
    ) -> (RenderTargetHandle, RenderTargetHandle) {
        let a = self.create(device, width, height, format, samples);
        let b = self.create(device, width, height, format, samples);
        (a, b)
    }

    /// Allocates a ping-pong pair from a full [`RenderTargetOptions`]
    /// description.
    ///
    /// Like [`RenderTargetPool::create_pair`], but every option (depth /
    /// stencil buffers, mip levels, usage flags, resolve) is honoured.
    ///
    /// # Panics
    ///
    /// Panics if `wgpu` rejects either texture descriptor.
    #[must_use]
    pub fn create_pair_with_options(
        &mut self,
        device: &Device,
        options: RenderTargetOptions,
    ) -> (RenderTargetHandle, RenderTargetHandle) {
        let a = self.create_with_options(device, options.clone());
        let b = self.create_with_options(device, options);
        (a, b)
    }

    /// Returns the targets addressed by a ping-pong pair of handles.
    ///
    /// Either side is `None` when its handle is stale or null. The pair is
    /// returned as two independent borrows, so both targets can be inspected
    /// (or one mutated through [`RenderTargetPool::get_mut`]) without
    /// aliasing.
    #[must_use]
    pub fn get_pair(
        &self,
        a: RenderTargetHandle,
        b: RenderTargetHandle,
    ) -> (Option<&RenderTarget>, Option<&RenderTarget>) {
        (self.get(a), self.get(b))
    }

    /// Swaps the targets addressed by a ping-pong pair of handles.
    ///
    /// Convenience wrapper around [`RenderTargetPool::swap`]; returns `false`
    /// when either handle is stale.
    pub fn swap_pair(&mut self, a: RenderTargetHandle, b: RenderTargetHandle) -> bool {
        self.swap(a, b)
    }

    /// Removes both targets of a ping-pong pair.
    ///
    /// Either side is `None` when its handle was already stale. Both slots are
    /// recycled by the next [`RenderTargetPool::create`] with incremented
    /// generations.
    pub fn remove_pair(
        &mut self,
        a: RenderTargetHandle,
        b: RenderTargetHandle,
    ) -> (Option<RenderTarget>, Option<RenderTarget>) {
        let removed_a = self.remove(a);
        let removed_b = self.remove(b);
        (removed_a, removed_b)
    }

    /// Removes every target and resets the pool.
    pub fn clear(&mut self) {
        self.slots.clear();
        self.free.clear();
        self.len = 0;
    }

    /// Returns the number of live targets.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when the pool holds no live targets.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Iterates over the live targets.
    pub fn iter(&self) -> impl Iterator<Item = &RenderTarget> {
        self.slots.iter().filter_map(|slot| slot.target.as_ref())
    }

    /// Iterates over the live targets mutably.
    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut RenderTarget> {
        self.slots
            .iter_mut()
            .filter_map(|slot| slot.target.as_mut())
    }
}

impl Default for RenderTargetPool {
    /// Returns an empty pool (alias of [`RenderTargetPool::new`]).
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for RenderTargetPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RenderTargetPool")
            .field("len", &self.len)
            .field("capacity", &self.slots.len())
            .finish_non_exhaustive()
    }
}

// ---------------------------------------------------------------------------
// v0.2.0 — render contexts (upstream `RenderContext.js` / `RenderContexts.js`)
// ---------------------------------------------------------------------------

/// A global counter for [`RenderContext::id`], mirroring the module-level
/// `let _id = 0;` of upstream `RenderContext.js`.
///
/// Every context — including one produced by [`RenderContext::default`] —
/// receives a unique id. The counter is `Relaxed` because ids only need to be
/// unique within the process, not ordered across threads.
static NEXT_RENDER_CONTEXT_ID: AtomicU64 = AtomicU64::new(0);

/// The per-call renderer state, 1:1 with Three.js r188's
/// [`RenderContext`](https://github.com/mrdoob/three.js/blob/dev/src/renderers/common/RenderContext.js).
///
/// A `RenderContext` is the *per-call* snapshot of the renderer state: which
/// render target is active, which attachments it has, the clear values, the
/// viewport / scissor rectangles, the active cube face and mipmap level, and
/// the MSAA sample count. The renderer creates one context per
/// `(render target, MRT, call depth)` combination and reuses it across frames;
/// nested renders (shadow maps, cube faces, post-processing) therefore never
/// overwrite each other's state.
///
/// # Upstream mapping
///
/// | Three.js r188 | `three-wgpu` |
/// | --- | --- |
/// | `RenderContext#id` | [`RenderContext::id`] |
/// | `RenderContext#buildKey` | [`RenderContext::build_key`] |
/// | `RenderContext#frustumArray` | [`RenderContext::frustum_array`] |
/// | `RenderContext#mrt` | [`RenderContext::mrt`] (MRT node id) |
/// | `RenderContext#color` / `#clearColor` / `#clearColorValue` | [`RenderContext::color`] / [`RenderContext::clear_color`] / [`RenderContext::clear_color_value`] |
/// | `RenderContext#depth` / `#clearDepth` / `#clearDepthValue` | [`RenderContext::depth`] / [`RenderContext::clear_depth`] / [`RenderContext::clear_depth_value`] |
/// | `RenderContext#stencil` / `#clearStencil` / `#clearStencilValue` | [`RenderContext::stencil`] / [`RenderContext::clear_stencil`] / [`RenderContext::clear_stencil_value`] |
/// | `RenderContext#viewport` / `#viewportValue` | [`RenderContext::viewport`] / [`RenderContext::viewport_value`] |
/// | `RenderContext#scissor` / `#scissorValue` | [`RenderContext::scissor`] / [`RenderContext::scissor_value`] |
/// | `RenderContext#renderTarget` / `#textures` / `#depthTexture` | [`RenderContext::render_target`] / [`RenderContext::textures`] / [`RenderContext::depth_texture`] |
/// | `RenderContext#activeCubeFace` / `#activeMipmapLevel` | [`RenderContext::active_cube_face`] / [`RenderContext::active_mipmap_level`] |
/// | `RenderContext#sampleCount` / `#width` / `#height` | [`RenderContext::sample_count`] / [`RenderContext::width`] / [`RenderContext::height`] |
/// | `RenderContext#occlusionQueryCount` | [`RenderContext::occlusion_query_count`] |
/// | `RenderContext#clippingContext` | [`RenderContext::clipping_context`] (context id) |
/// | `RenderContext#camera` / `#fullscreenPass` | [`RenderContext::camera`] / [`RenderContext::fullscreen_pass`] |
/// | `RenderContext#isRenderContext` | [`RenderContext::is_render_context`] |
/// | `RenderContext#getCacheKey()` | [`RenderContext::get_cache_key`] |
///
/// # Representation notes
///
/// * `textures` / `depth_texture` store **opaque texture ids** (upstream
///   `Texture#id`), not `wgpu` handles: the context is a cheap state object and
///   must not keep GPU resources alive. [`RenderContext::bind_render_target`]
///   fills them in from the active [`RenderTarget`].
/// * `mrt` / `clipping_context` store node / context ids for the same reason.
/// * `clear_color_value` is a [`wgpu::Color`] (f64 components), matching the
///   WebGPU clear colour.
#[derive(Clone, Debug, PartialEq)]
pub struct RenderContext {
    /// The context's id, assigned from a process-global counter.
    ///
    /// Upstream `this.id = _id++`. Unlike the texture / node ids stored in
    /// this struct, the id is unique per context and never recycled.
    pub id: u64,
    /// Identifies the context state a node build depends on.
    ///
    /// Unlike [`RenderContext::id`], it is the same for contexts that only
    /// differ in call depth or sample count, so render objects use it in their
    /// cache key to share node builds. Upstream `this.buildKey = ''`.
    pub build_key: String,
    /// Cached sub-camera frustums shared by render-list and backend culling.
    ///
    /// Kept per context so nested renders do not overwrite the active
    /// frustums. Upstream `this.frustumArray = null`.
    pub frustum_array: Option<FrustumArray>,
    /// The MRT (multiple-render-target) configuration id.
    ///
    /// Upstream `this.mrt = null` stores the `MRTNode` itself; this port
    /// stores its id so the context stays a cheap, dependency-free state
    /// object.
    pub mrt: Option<u64>,
    /// Whether the current active framebuffer has a colour attachment.
    ///
    /// Upstream `this.color = true`.
    pub color: bool,
    /// Whether the colour attachment should be cleared.
    ///
    /// Upstream `this.clearColor = true`.
    pub clear_color: bool,
    /// The clear colour value.
    ///
    /// Upstream `this.clearColorValue = { r: 0, g: 0, b: 0, a: 1 }`.
    pub clear_color_value: wgpu::Color,
    /// Whether the current active framebuffer has a depth attachment.
    ///
    /// Upstream `this.depth = true`.
    pub depth: bool,
    /// Whether the depth attachment should be cleared.
    ///
    /// Upstream `this.clearDepth = true`.
    pub clear_depth: bool,
    /// The clear depth value.
    ///
    /// Upstream `this.clearDepthValue = 1`.
    pub clear_depth_value: f32,
    /// Whether the current active framebuffer has a stencil attachment.
    ///
    /// Upstream `this.stencil = false`.
    pub stencil: bool,
    /// Whether the stencil attachment should be cleared.
    ///
    /// Upstream `this.clearStencil = true`.
    pub clear_stencil: bool,
    /// The clear stencil value.
    ///
    /// Upstream `this.clearStencilValue = 1`.
    pub clear_stencil_value: u32,
    /// Whether a manually defined (smaller-than-framebuffer) viewport is
    /// active.
    ///
    /// Upstream `this.viewport = false`; the renderer sets it to `true` when
    /// [`RenderContext::set_viewport`] is called.
    pub viewport: bool,
    /// The viewport value `[x, y, width, height]` in physical pixels.
    ///
    /// Upstream `this.viewportValue = new Vector4()`.
    pub viewport_value: [f32; 4],
    /// Whether the scissor test is active.
    ///
    /// Upstream `this.scissor = false`; the renderer sets it to `true` when
    /// [`RenderContext::set_scissor`] is called.
    pub scissor: bool,
    /// The scissor rectangle `[x, y, width, height]` in physical pixels.
    ///
    /// Upstream `this.scissorValue = new Vector4()`.
    pub scissor_value: [f32; 4],
    /// The active render target, or `None` for the default framebuffer.
    ///
    /// Upstream `this.renderTarget = null`.
    pub render_target: Option<RenderTargetHandle>,
    /// The opaque texture ids of the active render target.
    ///
    /// `None` when no render target is set. Upstream `this.textures = null`.
    pub textures: Option<Vec<u32>>,
    /// The opaque depth-texture id of the active render target.
    ///
    /// `None` when no render target (or no depth texture) is set. Upstream
    /// `this.depthTexture = null`.
    pub depth_texture: Option<u32>,
    /// The active cube face (`0..6`).
    ///
    /// Upstream `this.activeCubeFace = 0`.
    pub active_cube_face: u32,
    /// The active mipmap level.
    ///
    /// Upstream `this.activeMipmapLevel = 0`.
    pub active_mipmap_level: u32,
    /// The number of MSAA samples (`1` when MSAA is not used).
    ///
    /// Upstream `this.sampleCount = 1`.
    pub sample_count: u32,
    /// The active render target's width in physical pixels.
    ///
    /// Upstream `this.width = 0`.
    pub width: u32,
    /// The active render target's height in physical pixels.
    ///
    /// Upstream `this.height = 0`.
    pub height: u32,
    /// The occlusion query count.
    ///
    /// Upstream `this.occlusionQueryCount = 0`.
    pub occlusion_query_count: u32,
    /// The current clipping context id.
    ///
    /// Upstream `this.clippingContext = null` stores the `ClippingContext`
    /// itself; this port stores its id.
    pub clipping_context: Option<u64>,
    /// The current camera.
    ///
    /// Upstream `this.camera = null`.
    pub camera: Option<Camera>,
    /// Whether a fullscreen pass is being rendered.
    ///
    /// Upstream `this.fullscreenPass = false`.
    pub fullscreen_pass: bool,
    /// Type-testing flag, always `true`.
    ///
    /// Upstream `this.isRenderContext = true` (`@readonly`).
    pub is_render_context: bool,
}

impl RenderContext {
    /// Constructs a new context with the upstream defaults and a fresh
    /// [`RenderContext::id`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            id: NEXT_RENDER_CONTEXT_ID.fetch_add(1, Ordering::Relaxed),
            build_key: String::new(),
            frustum_array: None,
            mrt: None,
            color: true,
            clear_color: true,
            clear_color_value: wgpu::Color::BLACK,
            depth: true,
            clear_depth: true,
            clear_depth_value: 1.0,
            stencil: false,
            clear_stencil: true,
            clear_stencil_value: 1,
            viewport: false,
            viewport_value: [0.0; 4],
            scissor: false,
            scissor_value: [0.0; 4],
            render_target: None,
            textures: None,
            depth_texture: None,
            active_cube_face: 0,
            active_mipmap_level: 0,
            sample_count: 1,
            width: 0,
            height: 0,
            occlusion_query_count: 0,
            clipping_context: None,
            camera: None,
            fullscreen_pass: false,
            is_render_context: true,
        }
    }

    /// Returns the cache key of this context.
    ///
    /// 1:1 with upstream `RenderContext#getCacheKey()`: the value list is
    /// `[activeCubeFace, activeMipmapLevel, ...textureIds, depthTextureId]`
    /// hashed with [`hash_array`] (upstream `hashArray` / cyrb53). The key
    /// identifies the render-target state so the backend can configure the
    /// correct attachments.
    #[must_use]
    pub fn get_cache_key(&self) -> u64 {
        let mut values = Vec::with_capacity(
            self.textures
                .as_ref()
                .map_or(2, |textures| textures.len() + 2),
        );
        values.push(self.active_cube_face);
        values.push(self.active_mipmap_level);
        if let Some(textures) = &self.textures {
            values.extend(textures.iter().copied());
        }
        if let Some(depth_texture) = self.depth_texture {
            values.push(depth_texture);
        }
        hash_array(&values)
    }

    /// Binds `target` as the active render target.
    ///
    /// Mirrors the renderer's `setRenderTarget` + `RenderContexts#get` pair:
    /// the handle, the opaque texture ids, the size and the sample count are
    /// recorded, and the viewport / scissor rectangles are reset to the full
    /// target (upstream `RenderTarget#setSize`).
    pub fn bind_render_target(
        &mut self,
        handle: RenderTargetHandle,
        target: &RenderTarget,
        texture_ids: &[u32],
        depth_texture_id: Option<u32>,
    ) {
        self.render_target = Some(handle);
        self.textures = Some(texture_ids.to_vec());
        self.depth_texture = depth_texture_id;
        self.width = target.width;
        self.height = target.height;
        self.sample_count = target.sample_count.max(1);
        self.viewport = false;
        self.viewport_value = target.viewport_rect();
        self.scissor = false;
        self.scissor_value = target.scissor_rect();
    }

    /// Clears the active render target (back to the default framebuffer).
    pub fn unbind_render_target(&mut self) {
        self.render_target = None;
        self.textures = None;
        self.depth_texture = None;
        self.width = 0;
        self.height = 0;
        self.sample_count = 1;
    }

    /// Sets the viewport rectangle `[x, y, width, height]` and marks
    /// [`RenderContext::viewport`] as active.
    pub fn set_viewport(&mut self, x: f32, y: f32, width: f32, height: f32) {
        self.viewport = true;
        self.viewport_value = [x, y, width, height];
    }

    /// Sets the scissor rectangle `[x, y, width, height]` and marks
    /// [`RenderContext::scissor`] as active.
    pub fn set_scissor(&mut self, x: f32, y: f32, width: f32, height: f32) {
        self.scissor = true;
        self.scissor_value = [x, y, width, height];
    }

    /// Returns the viewport rectangle `[x, y, width, height]`.
    #[must_use]
    pub const fn viewport_rect(&self) -> [f32; 4] {
        self.viewport_value
    }

    /// Returns the scissor rectangle `[x, y, width, height]`.
    #[must_use]
    pub const fn scissor_rect(&self) -> [f32; 4] {
        self.scissor_value
    }

    /// Returns `true` when this context describes the default framebuffer
    /// (no render target bound).
    #[must_use]
    pub const fn is_default(&self) -> bool {
        self.render_target.is_none()
    }
}

impl Default for RenderContext {
    /// Returns [`RenderContext::new`] with a fresh, unique
    /// [`RenderContext::id`].
    fn default() -> Self {
        Self::new()
    }
}

/// A cache of [`RenderContext`]s keyed by the upstream `contextKey`.
///
/// 1:1 with Three.js r188's
/// [`RenderContexts`](https://github.com/mrdoob/three.js/blob/dev/src/renderers/common/RenderContexts.js).
///
/// The renderer owns one `RenderContexts` and calls [`RenderContexts::get`]
/// once per render call. The key is
///
/// ```text
/// buildKey = attachmentState + '-' + mrtState + '-' + cameraState
/// contextKey = buildKey + '-' + samples + '-' + callDepth
/// ```
///
/// so contexts that only differ in call depth or sample count stay separate
/// (nested renders keep their own bindings) while repeated calls with the same
/// state reuse the same context. The clear depth / stencil values are applied
/// on every [`RenderContexts::get`] because they are renderer-global.
///
/// # Examples
///
/// ```ignore
/// let mut contexts = RenderContexts::new();
/// let camera = Camera::new();
/// let context = contexts.get(Some(&target), None, 0, Some(camera));
/// context.bind_render_target(handle, &target, &[0], None);
/// ```
#[derive(Clone, Debug)]
pub struct RenderContexts {
    contexts: HashMap<String, RenderContext>,
    clear_depth: f32,
    clear_stencil: u32,
}

impl RenderContexts {
    /// Creates an empty context cache with the upstream clear values
    /// (`depth = 1`, `stencil = 1`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            contexts: HashMap::new(),
            clear_depth: 1.0,
            clear_stencil: 1,
        }
    }

    /// Returns the context for the given render target, MRT, call depth and
    /// camera, creating it on first use.
    ///
    /// * `render_target` — the active render target (`None` for the default
    ///   framebuffer). Its attachment state and sample count participate in the
    ///   key.
    /// * `mrt` — the MRT node id (`None` for the default MRT).
    /// * `call_depth` — the renderer's call depth; one context per depth keeps
    ///   the bindings of nested renders separate.
    /// * `camera` — the active camera; its kind (`Orthographic` vs
    ///   `Perspective` / `Array` / `Cube`) participates in the key because
    ///   materials check the camera type at build time.
    ///
    /// The returned context always has [`RenderContext::clear_depth_value`]
    /// and [`RenderContext::clear_stencil_value`] synchronised from
    /// [`RenderContexts::set_clear_depth`] /
    /// [`RenderContexts::set_clear_stencil`], and its
    /// [`RenderContext::camera`] / [`RenderContext::sample_count`] updated.
    pub fn get(
        &mut self,
        render_target: Option<&RenderTarget>,
        mrt: Option<u64>,
        call_depth: u32,
        camera: Option<Camera>,
    ) -> &mut RenderContext {
        let attachment_state = match render_target {
            None => "default".to_owned(),
            Some(target) => target.attachment_state(),
        };
        let mrt_state = match mrt {
            None => "default".to_owned(),
            Some(id) => id.to_string(),
        };
        // Materials check the camera type at build time, so camera types must
        // not share render objects.
        let camera_state = if camera
            .is_some_and(|camera| matches!(camera.kind, CameraKind::Orthographic { .. }))
        {
            "orthographic"
        } else {
            "perspective"
        };
        let build_key = format!("{attachment_state}-{mrt_state}-{camera_state}");
        let samples = render_target.map_or(0, |target| target.sample_count);
        let context_key = format!("{build_key}-{samples}-{call_depth}");

        let clear_depth = self.clear_depth;
        let clear_stencil = self.clear_stencil;
        let context = self.contexts.entry(context_key).or_insert_with(|| {
            let mut context = RenderContext::new();
            context.mrt = mrt;
            context.build_key = build_key;
            context
        });
        if let Some(target) = render_target {
            context.sample_count = if target.sample_count == 0 {
                1
            } else {
                target.sample_count
            };
        }
        context.clear_depth_value = clear_depth;
        context.clear_stencil_value = clear_stencil;
        context.camera = camera;
        context
    }

    /// Sets the renderer-global clear depth value applied by
    /// [`RenderContexts::get`].
    pub fn set_clear_depth(&mut self, depth: f32) {
        self.clear_depth = depth;
    }

    /// Sets the renderer-global clear stencil value applied by
    /// [`RenderContexts::get`].
    pub fn set_clear_stencil(&mut self, stencil: u32) {
        self.clear_stencil = stencil;
    }

    /// Returns the renderer-global clear depth value.
    #[must_use]
    pub const fn clear_depth(&self) -> f32 {
        self.clear_depth
    }

    /// Returns the renderer-global clear stencil value.
    #[must_use]
    pub const fn clear_stencil(&self) -> u32 {
        self.clear_stencil
    }

    /// Returns the context cached under the raw `contextKey`, if any.
    #[must_use]
    pub fn get_by_key(&self, key: &str) -> Option<&RenderContext> {
        self.contexts.get(key)
    }

    /// Iterates over the cached contexts and their keys.
    ///
    /// The returned iterator is [`must_use`](std::iter::Iterator), so the
    /// attribute is deliberately omitted (clippy::double_must_use).
    pub fn iter(&self) -> impl Iterator<Item = (&String, &RenderContext)> {
        self.contexts.iter()
    }

    /// Returns the number of cached contexts.
    #[must_use]
    pub fn len(&self) -> usize {
        self.contexts.len()
    }

    /// Returns `true` when no context is cached.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.contexts.is_empty()
    }

    /// Frees every cached context.
    ///
    /// Upstream `RenderContexts#dispose` replaces the dictionary with a fresh
    /// object; the clear values are kept.
    pub fn dispose(&mut self) {
        self.contexts.clear();
    }

    /// Alias of [`RenderContexts::dispose`].
    pub fn clear(&mut self) {
        self.dispose();
    }
}

impl Default for RenderContexts {
    /// Returns [`RenderContexts::new`].
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// v0.2.0 — ping-pong buffer pairs (upstream `EffectComposer.js`)
// ---------------------------------------------------------------------------

/// A pair of render targets used for ping-pong rendering.
///
/// 1:1 with the `renderTarget1` / `renderTarget2` / `writeBuffer` /
/// `readBuffer` / `swapBuffers()` quartet of Three.js r188's
/// [`EffectComposer`](https://github.com/mrdoob/three.js/blob/dev/examples/jsm/postprocessing/EffectComposer.js).
///
/// Post-processing passes render into [`PingPong::write`] while sampling
/// [`PingPong::read`]; after each pass the composer calls [`PingPong::swap`]
/// (upstream `swapBuffers()`) so the next pass reads what the previous one
/// wrote. Both targets are always allocated, so a swap is a single boolean
/// flip — no GPU resources are recreated.
///
/// # Examples
///
/// ```rust
/// use three_wgpu::render_target::PingPong;
/// use wgpu::TextureFormat;
///
/// # fn demo(device: &wgpu::Device) {
/// let mut pair = PingPong::new(device, 800, 600, TextureFormat::Rgba8Unorm, 1);
/// assert_eq!(pair.write_index(), 0);
/// assert_eq!(pair.read_index(), 1);
///
/// // A pass renders into `write` while sampling `read`.
/// assert_eq!(pair.write().width, 800);
/// assert_eq!(pair.read().width, 800);
///
/// // `swapBuffers()` flips the pair in O(1).
/// pair.swap_buffers();
/// assert_eq!(pair.write_index(), 1);
/// assert_eq!(pair.read_index(), 0);
/// # }
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct PingPong {
    target_a: RenderTarget,
    target_b: RenderTarget,
    write_a: bool,
}

impl PingPong {
    /// Creates a ping-pong pair of `width × height` targets with the given
    /// colour format and MSAA sample count, using every other upstream
    /// default (depth buffer on, stencil off, one mip level, resolve on).
    ///
    /// # Panics
    ///
    /// Panics if `wgpu` rejects either texture descriptor.
    #[must_use]
    pub fn new(
        device: &Device,
        width: u32,
        height: u32,
        format: TextureFormat,
        samples: u32,
    ) -> Self {
        Self::new_with_options(
            device,
            RenderTargetOptions::new(width, height, format, samples),
        )
    }

    /// Creates a ping-pong pair from a full [`RenderTargetOptions`]
    /// description.
    ///
    /// Both targets are created from the same options, so they are
    /// interchangeable as read / write buffers.
    ///
    /// # Panics
    ///
    /// Panics if `wgpu` rejects either texture descriptor.
    #[must_use]
    pub fn new_with_options(device: &Device, options: RenderTargetOptions) -> Self {
        Self {
            target_a: RenderTarget::new_with_options(device, options.clone()),
            target_b: RenderTarget::new_with_options(device, options),
            write_a: true,
        }
    }

    /// Creates a ping-pong pair of cube render targets (six `size × size`
    /// faces each).
    ///
    /// Useful for cube-map filtering chains that ping-pong between two cube
    /// maps.
    ///
    /// # Panics
    ///
    /// Panics if `wgpu` rejects either texture descriptor.
    #[must_use]
    pub fn new_cube(device: &Device, size: u32, format: TextureFormat, samples: u32) -> Self {
        Self {
            target_a: RenderTarget::new_cube(device, size, format, samples),
            target_b: RenderTarget::new_cube(device, size, format, samples),
            write_a: true,
        }
    }

    /// Adopts two existing render targets as a ping-pong pair.
    ///
    /// The first target is the initial write buffer (upstream
    /// `renderTarget1` / `writeBuffer`), the second is the initial read buffer
    /// (upstream `renderTarget2` / `readBuffer`).
    #[must_use]
    pub const fn from_targets(target_a: RenderTarget, target_b: RenderTarget) -> Self {
        Self {
            target_a,
            target_b,
            write_a: true,
        }
    }

    /// Returns the read buffer (the target passes sample from).
    ///
    /// Upstream `readBuffer`.
    #[must_use]
    pub const fn read(&self) -> &RenderTarget {
        if self.write_a {
            &self.target_b
        } else {
            &self.target_a
        }
    }

    /// Returns the write buffer (the target passes render into).
    ///
    /// Upstream `writeBuffer`.
    #[must_use]
    pub const fn write(&self) -> &RenderTarget {
        if self.write_a {
            &self.target_a
        } else {
            &self.target_b
        }
    }

    /// Returns an exclusive reference to the read buffer.
    #[must_use]
    pub fn read_mut(&mut self) -> &mut RenderTarget {
        if self.write_a {
            &mut self.target_b
        } else {
            &mut self.target_a
        }
    }

    /// Returns an exclusive reference to the write buffer.
    #[must_use]
    pub fn write_mut(&mut self) -> &mut RenderTarget {
        if self.write_a {
            &mut self.target_a
        } else {
            &mut self.target_b
        }
    }

    /// Swaps the read and write buffers (ping-pong).
    ///
    /// Upstream `EffectComposer#swapBuffers`. O(1): only the direction flag
    /// flips, no GPU resource is touched.
    pub fn swap(&mut self) {
        self.write_a = !self.write_a;
    }

    /// Alias of [`PingPong::swap`] matching upstream `swapBuffers`.
    pub fn swap_buffers(&mut self) {
        self.swap();
    }

    /// Returns `true` when the write buffer is target A.
    #[must_use]
    pub const fn is_write_a(&self) -> bool {
        self.write_a
    }

    /// Returns the index of the write buffer (`0` = target A, `1` = target B).
    #[must_use]
    pub fn write_index(&self) -> usize {
        usize::from(!self.write_a)
    }

    /// Returns the index of the read buffer (`0` = target A, `1` = target B).
    #[must_use]
    pub fn read_index(&self) -> usize {
        usize::from(self.write_a)
    }

    /// Returns both targets as `[target_a, target_b]`.
    #[must_use]
    pub const fn both(&self) -> [&RenderTarget; 2] {
        [&self.target_a, &self.target_b]
    }

    /// Returns exclusive references to both targets as
    /// `[target_a, target_b]`.
    #[must_use]
    pub fn both_mut(&mut self) -> [&mut RenderTarget; 2] {
        [&mut self.target_a, &mut self.target_b]
    }

    /// Returns target A (the initial write buffer, upstream `renderTarget1`).
    #[must_use]
    pub const fn target_a(&self) -> &RenderTarget {
        &self.target_a
    }

    /// Returns target B (the initial read buffer, upstream `renderTarget2`).
    #[must_use]
    pub const fn target_b(&self) -> &RenderTarget {
        &self.target_b
    }

    /// Resizes both targets.
    ///
    /// Mirrors upstream `EffectComposer#setSize`: both the read and the write
    /// buffer are resized to the same dimensions.
    ///
    /// # Panics
    ///
    /// Panics if `wgpu` rejects either recreated texture descriptor.
    pub fn set_size(&mut self, device: &Device, width: u32, height: u32) {
        self.target_a.resize(device, width, height);
        self.target_b.resize(device, width, height);
    }

    /// Alias of [`PingPong::set_size`].
    pub fn resize(&mut self, device: &Device, width: u32, height: u32) {
        self.set_size(device, width, height);
    }

    /// Recreates both targets from `options` and resets the write direction.
    ///
    /// Mirrors upstream `EffectComposer#reset`: the pair is rebuilt from
    /// scratch and `writeBuffer` / `readBuffer` are re-assigned to
    /// `renderTarget1` / `renderTarget2`.
    ///
    /// # Panics
    ///
    /// Panics if `wgpu` rejects either texture descriptor.
    pub fn reset(&mut self, device: &Device, options: RenderTargetOptions) {
        self.target_a = RenderTarget::new_with_options(device, options.clone());
        self.target_b = RenderTarget::new_with_options(device, options);
        self.write_a = true;
    }

    /// Destroys the GPU resources of both targets.
    ///
    /// Safe to call more than once.
    pub fn dispose(&mut self) {
        self.target_a.dispose();
        self.target_b.dispose();
    }

    /// Returns the width of both targets.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.target_a.width
    }

    /// Returns the height of both targets.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.target_a.height
    }

    /// Returns the colour format of both targets.
    #[must_use]
    pub const fn format(&self) -> TextureFormat {
        self.target_a.format
    }

    /// Returns the MSAA sample count of both targets.
    #[must_use]
    pub const fn sample_count(&self) -> u32 {
        self.target_a.sample_count
    }

    /// Returns `true` when both targets are multisampled.
    #[must_use]
    pub fn is_msaa(&self) -> bool {
        self.target_a.is_msaa()
    }

    /// Returns `true` when both targets have a resolve texture.
    #[must_use]
    pub fn has_resolve(&self) -> bool {
        self.target_a.has_resolve()
    }

    /// Returns `true` when both targets have a depth attachment.
    #[must_use]
    pub fn has_depth(&self) -> bool {
        self.target_a.has_depth()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::{
        Backends, DeviceDescriptor, Instance, InstanceDescriptor, PowerPreference, Queue,
        RequestAdapterOptions,
    };

    /// A `Device` plus its default `Queue`, kept alive for the test duration.
    ///
    /// wgpu 31 stores the queue as a `Weak` reference inside the device;
    /// dropping the `Queue` returned by `request_device` makes
    /// `Device::create_command_encoder` panic with `Option::unwrap()` on
    /// `None`.
    struct TestDevice {
        device: Device,
        _queue: Queue,
    }

    impl std::ops::Deref for TestDevice {
        type Target = Device;

        fn deref(&self) -> &Device {
            &self.device
        }
    }

    /// Creates a real `wgpu` device for the resource-owning tests.
    ///
    /// Returns `None` when no adapter is available (e.g. a CI runner without a
    /// GPU or WARP); the calling test then skips.
    fn test_device() -> Option<TestDevice> {
        let instance = Instance::new(InstanceDescriptor {
            backends: Backends::all(),
            ..InstanceDescriptor::new_without_display_handle()
        });
        let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
            power_preference: PowerPreference::LowPower,
            force_fallback_adapter: true,
            compatible_surface: None,
            apply_limit_buckets: false,
        }))
        .ok()?;
        let (device, queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
            label: Some("three-wgpu render_target test"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::default(),
            ..DeviceDescriptor::default()
        }))
        .ok()?;
        Some(TestDevice {
            device,
            _queue: queue,
        })
    }

    fn require_device() -> TestDevice {
        let device = test_device();
        if device.is_none() {
            log::warn!("three-wgpu render_target tests: no wgpu adapter, skipping");
        }
        device.expect("wgpu adapter required for this test")
    }

    #[test]
    fn depth_format_for_matches_upstream() {
        assert_eq!(depth_format_for(false), TextureFormat::Depth24Plus);
        assert_eq!(depth_format_for(true), TextureFormat::Depth24PlusStencil8);
    }

    #[test]
    fn clamp_samples_normalises() {
        assert_eq!(clamp_samples(0), 1);
        assert_eq!(clamp_samples(1), 1);
        assert_eq!(clamp_samples(2), 2);
        assert_eq!(clamp_samples(3), 1);
        assert_eq!(clamp_samples(4), 4);
        assert_eq!(clamp_samples(8), 8);
        assert_eq!(clamp_samples(16), 16);
        assert_eq!(clamp_samples(32), 1);
        assert_eq!(clamp_samples(u32::MAX), 1);
    }

    #[test]
    fn options_default_is_upstream() {
        let options = RenderTargetOptions::default();
        assert_eq!(options.width, 1);
        assert_eq!(options.height, 1);
        assert_eq!(options.format, DEFAULT_COLOR_FORMAT);
        assert_eq!(options.sample_count, 1);
        assert!(options.depth_buffer);
        assert!(!options.stencil_buffer);
        assert_eq!(options.mip_level_count, 1);
        assert!(options.resolve);
        assert!(options.label.is_none());
        assert_eq!(
            options.resolved_depth_format(),
            Some(TextureFormat::Depth24Plus)
        );
        assert_eq!(options.resolved_sample_count(), 1);
        assert!(!options.needs_resolve());
    }

    #[test]
    fn options_depth_and_stencil() {
        let options = RenderTargetOptions {
            depth_buffer: false,
            ..RenderTargetOptions::default()
        };
        assert_eq!(options.resolved_depth_format(), None);

        let options = RenderTargetOptions {
            stencil_buffer: true,
            ..RenderTargetOptions::default()
        };
        assert_eq!(
            options.resolved_depth_format(),
            Some(TextureFormat::Depth24PlusStencil8)
        );

        let options = RenderTargetOptions {
            depth_format: Some(TextureFormat::Depth32Float),
            ..RenderTargetOptions::default()
        };
        assert_eq!(
            options.resolved_depth_format(),
            Some(TextureFormat::Depth32Float)
        );
    }

    #[test]
    fn options_clamps_zero_size() {
        let options = RenderTargetOptions {
            width: 0,
            height: 0,
            ..RenderTargetOptions::default()
        };
        assert_eq!(options.resolved_width(), 1);
        assert_eq!(options.resolved_height(), 1);
    }

    #[test]
    fn handle_null_and_roundtrip() {
        let handle = RenderTargetHandle::NULL;
        assert!(handle.is_null());
        assert_eq!(handle.index(), u32::MAX as usize);
        assert_eq!(handle.generation(), 0);
        assert_eq!(handle.to_string(), "RenderTargetHandle(NULL)");

        let raw = Handle::new(7, 3);
        let handle = RenderTargetHandle::new(raw);
        assert!(!handle.is_null());
        assert_eq!(handle.get(), raw);
        assert_eq!(handle.index(), 7);
        assert_eq!(handle.generation(), 3);
        assert_eq!(Handle::from(handle), raw);
        assert_eq!(RenderTargetHandle::from(raw), handle);
        assert_eq!(
            handle.to_string(),
            "RenderTargetHandle(index=7, generation=3)"
        );
    }

    #[test]
    fn pool_empty_and_clear() {
        let mut pool = RenderTargetPool::new();
        assert!(pool.is_empty());
        assert_eq!(pool.len(), 0);
        assert!(pool.get(RenderTargetHandle::NULL).is_none());
        assert!(pool.get_mut(RenderTargetHandle::NULL).is_none());
        assert_eq!(pool.remove(RenderTargetHandle::NULL), None);
        assert!(!pool.swap(RenderTargetHandle::NULL, RenderTargetHandle::NULL));
    }

    #[test]
    fn render_target_new_resize() {
        let device = require_device();
        let mut target = RenderTarget::new(&device, 64, 32, TextureFormat::Rgba8Unorm, 1);
        assert_eq!(target.width, 64);
        assert_eq!(target.height, 32);
        assert_eq!(target.format, TextureFormat::Rgba8Unorm);
        assert_eq!(target.sample_count, 1);
        assert_eq!(target.texture.width(), 64);
        assert_eq!(target.texture.height(), 32);
        assert!(target.has_depth());
        assert_eq!(target.depth_format(), Some(TextureFormat::Depth24Plus));
        assert!(!target.is_msaa());
        assert!(!target.has_resolve());

        // Same size is a no-op (same texture identity).
        let texture = target.texture.clone();
        target.resize(&device, 64, 32);
        assert_eq!(target.texture, texture);

        // Resize recreates the resources.
        target.resize(&device, 128, 64);
        assert_eq!(target.width, 128);
        assert_eq!(target.height, 64);
        assert_eq!(target.texture.width(), 128);
        assert_eq!(target.texture.height(), 64);
        assert!(target.has_depth());
        assert_eq!(target.depth.as_ref().unwrap().width(), 128);

        // Zero clamps to one.
        target.resize(&device, 0, 0);
        assert_eq!(target.width, 1);
        assert_eq!(target.height, 1);
    }

    #[test]
    fn render_target_depth() {
        let device = require_device();
        let target = RenderTarget::new(&device, 16, 16, TextureFormat::Rgba8Unorm, 1);
        let depth = target.depth.as_ref().expect("depth texture");
        assert_eq!(depth.format(), TextureFormat::Depth24Plus);
        assert_eq!(depth.width(), 16);
        assert_eq!(depth.height(), 16);
        assert_eq!(depth.sample_count(), 1);
        assert!(depth.usage().contains(TextureUsages::RENDER_ATTACHMENT));
        assert!(target.depth_view.is_some());

        let attachment = target
            .depth_stencil_attachment(LoadOp::Clear(1.0), StoreOp::Store, None, None)
            .expect("depth attachment");
        assert!(attachment.depth_ops.is_some());
        assert!(attachment.stencil_ops.is_none());

        // No depth buffer.
        let target = RenderTarget::new_with_options(
            &device,
            RenderTargetOptions {
                width: 16,
                height: 16,
                depth_buffer: false,
                ..RenderTargetOptions::default()
            },
        );
        assert!(!target.has_depth());
        assert!(target.depth_view.is_none());
        assert!(
            target
                .depth_stencil_attachment(LoadOp::Clear(1.0), StoreOp::Store, None, None)
                .is_none()
        );
    }

    #[test]
    fn render_target_msaa_resolve() {
        let device = require_device();
        let target = RenderTarget::new(&device, 32, 32, TextureFormat::Rgba8Unorm, 4);
        assert_eq!(target.sample_count, 4);
        assert!(target.is_msaa());
        assert!(target.has_resolve());
        assert_eq!(target.texture.sample_count(), 4);
        let resolve = target.resolve_target.as_ref().expect("resolve view");
        assert_eq!(resolve.texture().sample_count(), 1);
        assert_eq!(resolve.texture().width(), 32);

        let attachment = target.color_attachment(LoadOp::Clear(wgpu::Color::BLACK), StoreOp::Store);
        assert!(attachment.resolve_target.is_some());
        assert_eq!(attachment.resolve_target, target.resolve_target.as_ref());

        // Resolve disabled.
        let target = RenderTarget::new_with_options(
            &device,
            RenderTargetOptions {
                width: 32,
                height: 32,
                sample_count: 4,
                resolve: false,
                ..RenderTargetOptions::default()
            },
        );
        assert!(target.is_msaa());
        assert!(!target.has_resolve());
        assert!(
            target
                .color_attachment(LoadOp::Clear(wgpu::Color::BLACK), StoreOp::Store)
                .resolve_target
                .is_none()
        );

        // Invalid sample counts clamp to 1.
        let target = RenderTarget::new(&device, 32, 32, TextureFormat::Rgba8Unorm, 3);
        assert_eq!(target.sample_count, 1);
        assert!(!target.is_msaa());
    }

    #[test]
    fn render_target_ping_pong() {
        let device = require_device();
        let mut pool = RenderTargetPool::new();
        let a = pool.create(&device, 32, 32, TextureFormat::Rgba8Unorm, 1);
        let b = pool.create(&device, 32, 32, TextureFormat::Rgba8Unorm, 1);
        assert_eq!(pool.len(), 2);
        assert!(!pool.is_empty());
        assert!(pool.get(a).is_some());
        assert!(pool.get(b).is_some());

        // Give the two targets different sizes so the swap is observable.
        pool.get_mut(a).unwrap().resize(&device, 64, 64);
        assert_eq!(pool.get(a).unwrap().width, 64);
        assert_eq!(pool.get(b).unwrap().width, 32);

        assert!(pool.swap(a, b));
        assert_eq!(pool.get(a).unwrap().width, 32);
        assert_eq!(pool.get(b).unwrap().width, 64);

        // Stale handles are rejected.
        let stale = RenderTargetHandle::new(Handle::new(a.index() as u32, a.generation() + 1));
        assert!(pool.get(stale).is_none());
        assert!(pool.get_mut(stale).is_none());
        assert_eq!(pool.remove(stale), None);
        assert!(!pool.swap(stale, b));

        // Removal invalidates and recycles the slot.
        let removed = pool.remove(a).expect("live target");
        assert_eq!(removed.width, 32);
        assert_eq!(pool.len(), 1);
        assert!(pool.get(a).is_none());
        let c = pool.create(&device, 16, 16, TextureFormat::Rgba8Unorm, 1);
        assert_eq!(c.index(), a.index());
        assert_ne!(c.generation(), a.generation());
        assert_eq!(pool.len(), 2);

        pool.clear();
        assert!(pool.is_empty());
        assert_eq!(pool.len(), 0);
        assert!(pool.get(b).is_none());
    }

    #[test]
    fn render_target_swap_and_dispose() {
        let device = require_device();
        let mut a = RenderTarget::new(&device, 16, 16, TextureFormat::Rgba8Unorm, 1);
        let mut b = RenderTarget::new(&device, 32, 32, TextureFormat::Rgba8Unorm, 1);
        a.swap(&mut b);
        assert_eq!(a.width, 32);
        assert_eq!(b.width, 16);
        a.dispose();
        b.dispose();
        // Double dispose is safe.
        a.dispose();
    }

    #[test]
    fn render_target_attachments() {
        let device = require_device();
        let target = RenderTarget::new(&device, 16, 16, TextureFormat::Rgba8Unorm, 1);
        let color = target.color_attachment(LoadOp::Clear(wgpu::Color::WHITE), StoreOp::Store);
        assert_eq!(color.view, &target.view);
        assert!(color.resolve_target.is_none());
        assert!(matches!(color.ops.load, LoadOp::Clear(_)));
        assert_eq!(color.ops.store, StoreOp::Store);

        let depth = target
            .depth_stencil_attachment(
                LoadOp::Clear(1.0),
                StoreOp::Store,
                Some(LoadOp::Clear(0)),
                Some(StoreOp::Discard),
            )
            .expect("depth attachment");
        assert!(depth.depth_ops.is_some());
        let stencil = depth.stencil_ops.expect("stencil ops");
        assert!(matches!(stencil.load, LoadOp::Clear(0)));
        assert_eq!(stencil.store, StoreOp::Discard);
    }

    #[test]
    fn render_target_begin_render_pass() {
        let device = require_device();
        let target = RenderTarget::new(&device, 16, 16, TextureFormat::Rgba8Unorm, 1);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("test"),
        });
        {
            let mut pass = target.begin_render_pass(&mut encoder, "pass", wgpu::Color::BLACK, 1.0);
            pass.set_viewport(0.0, 0.0, 16.0, 16.0, 0.0, 1.0);
        }
        let _ = encoder.finish();
    }

    #[test]
    fn render_target_cube() {
        let device = require_device();
        let target = RenderTarget::new_cube(&device, 16, TextureFormat::Rgba8Unorm, 1);
        assert_eq!(target.width, 16);
        assert_eq!(target.height, 16);
        assert_eq!(target.texture.depth_or_array_layers(), 6);
        assert!(target.cube_view().is_some());
        assert!(target.cube_face_view(0).is_some());
        assert!(target.cube_face_view(5).is_some());
        assert!(target.cube_face_view(6).is_none());
    }

    #[test]
    fn render_target_options_new_helper() {
        let options = RenderTargetOptions::new(800, 600, TextureFormat::Bgra8Unorm, 4);
        assert_eq!(options.width, 800);
        assert_eq!(options.height, 600);
        assert_eq!(options.format, TextureFormat::Bgra8Unorm);
        assert_eq!(options.sample_count, 4);
        assert_eq!(options.resolved_sample_count(), 4);
        assert!(options.needs_resolve());
    }

    // ------------------------------------------------------------------
    // v0.2.0 — render contexts / ping-pong
    // ------------------------------------------------------------------

    #[test]
    fn render_context_defaults_and_ids() {
        let a = RenderContext::new();
        let b = RenderContext::new();
        let c = RenderContext::default();
        assert_ne!(a.id, b.id);
        assert_ne!(b.id, c.id);
        assert!(a.build_key.is_empty());
        assert!(a.frustum_array.is_none());
        assert!(a.mrt.is_none());
        assert!(a.color);
        assert!(a.clear_color);
        assert_eq!(a.clear_color_value, wgpu::Color::BLACK);
        assert!(a.depth);
        assert!(a.clear_depth);
        assert_eq!(a.clear_depth_value.to_bits(), 1.0_f32.to_bits());
        assert!(!a.stencil);
        assert!(a.clear_stencil);
        assert_eq!(a.clear_stencil_value, 1);
        assert!(!a.viewport);
        assert_eq!(a.viewport_value, [0.0; 4]);
        assert!(!a.scissor);
        assert_eq!(a.scissor_value, [0.0; 4]);
        assert!(a.render_target.is_none());
        assert!(a.textures.is_none());
        assert!(a.depth_texture.is_none());
        assert_eq!(a.active_cube_face, 0);
        assert_eq!(a.active_mipmap_level, 0);
        assert_eq!(a.sample_count, 1);
        assert_eq!(a.width, 0);
        assert_eq!(a.height, 0);
        assert_eq!(a.occlusion_query_count, 0);
        assert!(a.clipping_context.is_none());
        assert!(a.camera.is_none());
        assert!(!a.fullscreen_pass);
        assert!(a.is_render_context);
        assert!(a.is_default());
    }

    #[test]
    fn render_context_cache_key() {
        let mut context = RenderContext::new();
        // Empty context: hashArray([0, 0]).
        assert_eq!(context.get_cache_key(), hash_array(&[0, 0]));

        context.active_cube_face = 3;
        context.active_mipmap_level = 2;
        assert_eq!(context.get_cache_key(), hash_array(&[3, 2]));

        context.textures = Some(vec![10, 11, 12]);
        assert_eq!(context.get_cache_key(), hash_array(&[3, 2, 10, 11, 12]));

        context.depth_texture = Some(99);
        assert_eq!(context.get_cache_key(), hash_array(&[3, 2, 10, 11, 12, 99]));

        // The key is stable and distinguishes contexts.
        let same = RenderContext {
            active_cube_face: 3,
            active_mipmap_level: 2,
            textures: Some(vec![10, 11, 12]),
            depth_texture: Some(99),
            ..RenderContext::new()
        };
        assert_eq!(same.get_cache_key(), context.get_cache_key());

        let other = RenderContext {
            textures: Some(vec![10, 11, 13]),
            ..context.clone()
        };
        assert_ne!(other.get_cache_key(), context.get_cache_key());
    }

    #[test]
    fn render_context_bind_unbind() {
        let device = require_device();
        let target = RenderTarget::new(&device, 64, 32, TextureFormat::Rgba8Unorm, 4);
        let handle = RenderTargetHandle::new(Handle::new(5, 2));
        let mut context = RenderContext::new();
        context.bind_render_target(handle, &target, &[7, 8], Some(9));
        assert_eq!(context.render_target, Some(handle));
        assert_eq!(context.textures, Some(vec![7, 8]));
        assert_eq!(context.depth_texture, Some(9));
        assert_eq!(context.width, 64);
        assert_eq!(context.height, 32);
        assert_eq!(context.sample_count, 4);
        assert!(!context.viewport);
        assert_eq!(context.viewport_value, [0.0, 0.0, 64.0, 32.0]);
        assert!(!context.scissor);
        assert_eq!(context.scissor_value, [0.0, 0.0, 64.0, 32.0]);
        assert!(!context.is_default());

        context.set_viewport(1.0, 2.0, 3.0, 4.0);
        assert!(context.viewport);
        assert_eq!(context.viewport_rect(), [1.0, 2.0, 3.0, 4.0]);
        context.set_scissor(5.0, 6.0, 7.0, 8.0);
        assert!(context.scissor);
        assert_eq!(context.scissor_rect(), [5.0, 6.0, 7.0, 8.0]);

        context.unbind_render_target();
        assert!(context.render_target.is_none());
        assert!(context.textures.is_none());
        assert!(context.depth_texture.is_none());
        assert_eq!(context.width, 0);
        assert_eq!(context.height, 0);
        assert_eq!(context.sample_count, 1);
        assert!(context.is_default());
    }

    #[test]
    fn render_contexts_keying() {
        let device = require_device();
        let target = RenderTarget::new(&device, 16, 16, TextureFormat::Rgba8Unorm, 1);
        let msaa_target = RenderTarget::new(&device, 16, 16, TextureFormat::Rgba8Unorm, 4);
        let camera = Camera::new();
        let ortho = Camera::new_with_kind(CameraKind::Orthographic {
            left: -1.0,
            right: 1.0,
            top: 1.0,
            bottom: -1.0,
        });
        let mut contexts = RenderContexts::new();
        assert!(contexts.is_empty());
        assert_eq!(contexts.len(), 0);
        assert_eq!(contexts.clear_depth().to_bits(), 1.0_f32.to_bits());
        assert_eq!(contexts.clear_stencil(), 1);

        let id = {
            let context = contexts.get(Some(&target), None, 0, Some(camera));
            assert_eq!(
                context.build_key,
                "1:Rgba8Unorm:true:false-default-perspective"
            );
            assert_eq!(context.sample_count, 1);
            assert_eq!(context.clear_depth_value.to_bits(), 1.0_f32.to_bits());
            assert_eq!(context.clear_stencil_value, 1);
            assert_eq!(context.camera, Some(camera));
            assert!(context.mrt.is_none());
            context.id
        };

        // Same key -> same context (same id).
        {
            let context = contexts.get(Some(&target), None, 0, Some(camera));
            assert_eq!(context.id, id);
        }

        // Different call depth -> different context.
        {
            let context = contexts.get(Some(&target), None, 1, Some(camera));
            assert_ne!(context.id, id);
        }

        // Different MRT -> different context, and mrt is recorded.
        {
            let context = contexts.get(Some(&target), Some(42), 0, Some(camera));
            assert_ne!(context.id, id);
            assert_eq!(context.mrt, Some(42));
            assert_eq!(context.build_key, "1:Rgba8Unorm:true:false-42-perspective");
        }

        // Orthographic camera -> different context.
        {
            let context = contexts.get(Some(&target), None, 0, Some(ortho));
            assert_ne!(context.id, id);
            assert_eq!(
                context.build_key,
                "1:Rgba8Unorm:true:false-default-orthographic"
            );
        }

        // Default framebuffer -> its own context.
        {
            let context = contexts.get(None, None, 0, None);
            assert_ne!(context.id, id);
            assert_eq!(context.build_key, "default-default-perspective");
            assert_eq!(context.sample_count, 1);
        }

        // MSAA sample count participates in the contextKey, not the buildKey.
        {
            let context = contexts.get(Some(&msaa_target), None, 0, Some(camera));
            assert_ne!(context.id, id);
            assert_eq!(context.sample_count, 4);
            assert_eq!(
                context.build_key,
                "1:Rgba8Unorm:true:false-default-perspective"
            );
        }

        assert_eq!(contexts.len(), 6);
        assert!(!contexts.is_empty());

        // Clear values are propagated from the manager.
        contexts.set_clear_depth(0.5);
        contexts.set_clear_stencil(7);
        {
            let context = contexts.get(Some(&target), None, 0, Some(camera));
            assert_eq!(context.clear_depth_value.to_bits(), 0.5_f32.to_bits());
            assert_eq!(context.clear_stencil_value, 7);
        }

        // get_by_key / iter.
        assert!(
            contexts
                .get_by_key("1:Rgba8Unorm:true:false-default-perspective-1-0")
                .is_some()
        );
        assert_eq!(contexts.iter().count(), contexts.len());

        contexts.dispose();
        assert!(contexts.is_empty());
        assert_eq!(contexts.len(), 0);
        assert!(
            contexts
                .get_by_key("1:Rgba8Unorm:true:false-default-perspective-1-0")
                .is_none()
        );
    }

    #[test]
    fn render_contexts_debug_clone() {
        let contexts = RenderContexts::new();
        let debug = format!("{contexts:?}");
        assert!(debug.contains("RenderContexts"));
        let cloned = contexts.clone();
        assert!(cloned.is_empty());
        assert_eq!(cloned.clear_depth().to_bits(), 1.0_f32.to_bits());
        assert_eq!(cloned.clear_stencil(), 1);
    }

    #[test]
    fn render_target_deep_clone_and_options() {
        let device = require_device();
        let target = RenderTarget::new_with_options(
            &device,
            RenderTargetOptions {
                width: 32,
                height: 16,
                format: TextureFormat::Rgba8Unorm,
                sample_count: 4,
                stencil_buffer: true,
                ..RenderTargetOptions::default()
            },
        );
        let options = target.options();
        assert_eq!(options.width, 32);
        assert_eq!(options.height, 16);
        assert_eq!(options.format, TextureFormat::Rgba8Unorm);
        assert_eq!(options.resolved_sample_count(), 4);
        assert!(options.stencil_buffer);
        assert_eq!(
            options.resolved_depth_format(),
            Some(TextureFormat::Depth24PlusStencil8)
        );
        assert!(options.resolve);

        // deep_clone recreates the GPU resources (no sharing).
        let clone = target.deep_clone(&device);
        assert_eq!(clone.width, 32);
        assert_eq!(clone.height, 16);
        assert_eq!(clone.sample_count, 4);
        assert_ne!(clone.texture, target.texture);
        assert!(clone.has_resolve());
        assert!(clone.has_depth());

        // copy_settings replaces self with a structural copy of source.
        let mut copy = RenderTarget::new(&device, 4, 4, TextureFormat::Rgba8Unorm, 1);
        copy.copy_settings(&device, &target);
        assert_eq!(copy.width, 32);
        assert_eq!(copy.sample_count, 4);
        assert_ne!(copy.texture, target.texture);

        // is_cube / viewport_rect / scissor_rect.
        let cube = RenderTarget::new_cube(&device, 16, TextureFormat::Rgba8Unorm, 1);
        assert!(cube.is_cube());
        assert!(!target.is_cube());
        let cube_clone = cube.deep_clone(&device);
        assert!(cube_clone.is_cube());
        assert_eq!(cube_clone.texture.depth_or_array_layers(), 6);

        assert_eq!(target.viewport_rect(), [0.0, 0.0, 32.0, 16.0]);
        assert_eq!(target.scissor_rect(), [0.0, 0.0, 32.0, 16.0]);
    }

    #[test]
    fn render_target_attachment_state() {
        let device = require_device();
        let target = RenderTarget::new(&device, 16, 16, TextureFormat::Rgba8Unorm, 1);
        assert_eq!(target.color_attachment_count(), 1);
        assert!(target.depth_buffer());
        assert!(!target.stencil_buffer());
        assert_eq!(target.attachment_state(), "1:Rgba8Unorm:true:false");

        let stencil = RenderTarget::new_with_options(
            &device,
            RenderTargetOptions {
                width: 16,
                height: 16,
                stencil_buffer: true,
                ..RenderTargetOptions::default()
            },
        );
        assert!(stencil.stencil_buffer());
        assert_eq!(stencil.attachment_state(), "1:Rgba8Unorm:true:true");

        let no_depth = RenderTarget::new_with_options(
            &device,
            RenderTargetOptions {
                width: 16,
                height: 16,
                depth_buffer: false,
                ..RenderTargetOptions::default()
            },
        );
        assert!(!no_depth.depth_buffer());
        assert!(!no_depth.stencil_buffer());
        assert_eq!(no_depth.attachment_state(), "1:Rgba8Unorm:false:false");
    }

    #[test]
    fn render_target_pingpong() {
        let device = require_device();
        let mut pair = PingPong::new(&device, 32, 32, TextureFormat::Rgba8Unorm, 1);
        assert_eq!(pair.width(), 32);
        assert_eq!(pair.height(), 32);
        assert_eq!(pair.format(), TextureFormat::Rgba8Unorm);
        assert_eq!(pair.sample_count(), 1);
        assert!(!pair.is_msaa());
        assert!(pair.has_depth());
        assert!(pair.is_write_a());
        assert_eq!(pair.write_index(), 0);
        assert_eq!(pair.read_index(), 1);

        // write() is target A while read() is target B.
        assert_eq!(pair.write().texture, pair.target_a().texture);
        assert_eq!(pair.read().texture, pair.target_b().texture);

        // Asymmetric sizes make the swap observable.
        pair.write_mut().resize(&device, 64, 64);
        assert_eq!(pair.write().width, 64);
        assert_eq!(pair.read().width, 32);

        pair.swap_buffers();
        assert!(!pair.is_write_a());
        assert_eq!(pair.write_index(), 1);
        assert_eq!(pair.read_index(), 0);
        assert_eq!(pair.write().width, 32);
        assert_eq!(pair.read().width, 64);

        // both()/both_mut() expose the pair without the read/write split.
        {
            let both = pair.both();
            assert_eq!(both[0].width, 64);
            assert_eq!(both[1].width, 32);
        }
        {
            let both = pair.both_mut();
            both[0].resize(&device, 16, 16);
            both[1].resize(&device, 16, 16);
        }
        assert_eq!(pair.width(), 16);

        // set_size resizes both targets.
        pair.set_size(&device, 128, 64);
        assert_eq!(pair.width(), 128);
        assert_eq!(pair.height(), 64);
        assert_eq!(pair.read().width, 128);
        assert_eq!(pair.write().width, 128);

        // reset recreates both targets and resets the write index.
        pair.reset(
            &device,
            RenderTargetOptions::new(8, 8, TextureFormat::Rgba8Unorm, 4),
        );
        assert!(pair.is_write_a());
        assert_eq!(pair.width(), 8);
        assert_eq!(pair.height(), 8);
        assert_eq!(pair.sample_count(), 4);
        assert!(pair.is_msaa());
        assert!(pair.has_resolve());

        // from_targets adopts existing targets.
        let a = RenderTarget::new(&device, 4, 4, TextureFormat::Rgba8Unorm, 1);
        let b = RenderTarget::new(&device, 2, 2, TextureFormat::Rgba8Unorm, 1);
        let mut adopted = PingPong::from_targets(a, b);
        assert_eq!(adopted.write().width, 4);
        assert_eq!(adopted.read().width, 2);
        adopted.swap();
        assert_eq!(adopted.write().width, 2);
        assert_eq!(adopted.read().width, 4);

        // Clone shares the wgpu handles (ref-counted); swap is independent.
        let mut cloned = pair.clone();
        assert_eq!(cloned, pair);
        cloned.swap();
        assert_ne!(cloned.is_write_a(), pair.is_write_a());

        pair.dispose();
        cloned.dispose();
        adopted.dispose();
    }

    #[test]
    fn render_target_pingpong_pool_pair() {
        let device = require_device();
        let mut pool = RenderTargetPool::new();
        let (a, b) = pool.create_pair(&device, 32, 32, TextureFormat::Rgba8Unorm, 1);
        assert_eq!(pool.len(), 2);
        assert!(pool.get(a).is_some());
        assert!(pool.get(b).is_some());

        // Give the pair different sizes so the swap is observable.
        pool.get_mut(a).unwrap().resize(&device, 64, 64);
        {
            let (left, right) = pool.get_pair(a, b);
            assert_eq!(left.map(|target| target.width), Some(64));
            assert_eq!(right.map(|target| target.width), Some(32));
        }

        assert!(pool.swap_pair(a, b));
        {
            let (left, right) = pool.get_pair(a, b);
            assert_eq!(left.map(|target| target.width), Some(32));
            assert_eq!(right.map(|target| target.width), Some(64));
        }

        // Stale handles are rejected.
        let stale = RenderTargetHandle::new(Handle::new(a.index() as u32, a.generation() + 1));
        assert!(!pool.swap_pair(stale, b));

        let (removed_a, removed_b) = pool.remove_pair(a, b);
        assert_eq!(removed_a.map(|target| target.width), Some(32));
        assert_eq!(removed_b.map(|target| target.width), Some(64));
        assert!(pool.is_empty());
    }

    #[test]
    fn ping_pong_cube() {
        let device = require_device();
        let mut pair = PingPong::new_cube(&device, 16, TextureFormat::Rgba8Unorm, 1);
        assert!(pair.write().is_cube());
        assert!(pair.read().is_cube());
        assert_eq!(pair.write().texture.depth_or_array_layers(), 6);
        pair.swap();
        assert!(pair.write().is_cube());
        assert_eq!(pair.read().texture.depth_or_array_layers(), 6);
        pair.dispose();
    }

    #[test]
    fn ping_pong_debug_clone() {
        let device = require_device();
        let pair = PingPong::new(&device, 8, 8, TextureFormat::Rgba8Unorm, 1);
        let debug = format!("{pair:?}");
        assert!(debug.contains("PingPong"));
        assert!(debug.contains("target_a"));
        let cloned = pair.clone();
        assert_eq!(cloned, pair);
    }
}

// ============================================================================
// HDR render targets (agent 23 — HDR tone mapping)
// ============================================================================
//
// Three.js r188 renders the scene into a floating-point (HDR) target whenever
// an output transform is required (`Renderer.js#needsFrameBufferTarget`):
// tone mapping, output colour-space conversion or dithering. The floating
// point target preserves values outside `[0, 1]` so the tone mapping operator
// sees the true scene radiance; the resolved, tone-mapped image is then
// written to the 8-bit default framebuffer.
//
// [`HDR_COLOR_FORMAT`] is the upstream default (`HalfFloatType` + `RGBAFormat`
// → `rgba16float`); [`hdr_format_for`] falls back to `rgba32float` (and then
// to `rgba8unorm`) on adapters that cannot render to `rgba16float`.

/// The default floating-point colour format for HDR render targets.
///
/// Matches Three.js `HalfFloatType` + `RGBAFormat` (the type used by
/// `WebGLRenderTarget` when `type: HalfFloatType` is requested and by the
/// WebGPU `RenderPipeline`'s internal tone-mapping target).
pub const HDR_COLOR_FORMAT: TextureFormat = TextureFormat::Rgba16Float;

/// Returns `true` when `format` is a floating-point colour format.
///
/// Floating-point formats can represent values outside `[0, 1]`, which is
/// required for HDR rendering and tone mapping. 8-bit unorm/snorm formats
/// (including [`DEFAULT_COLOR_FORMAT`]) are *not* HDR.
#[must_use]
pub const fn is_hdr_format(format: TextureFormat) -> bool {
    matches!(
        format,
        TextureFormat::R16Float
            | TextureFormat::R32Float
            | TextureFormat::Rg16Float
            | TextureFormat::Rg32Float
            | TextureFormat::Rgba16Float
            | TextureFormat::Rgba32Float
    )
}

/// Returns the best HDR colour format supported by `adapter`.
///
/// `rgba16float` is preferred (half the bandwidth of `rgba32float`); when the
/// adapter cannot render to it we fall back to `rgba32float`, and finally to
/// [`DEFAULT_COLOR_FORMAT`] (HDR is then unavailable but tone mapping still
/// runs on the clamped LDR image).
#[must_use]
pub fn hdr_format_for(adapter: &wgpu::Adapter) -> TextureFormat {
    for format in [TextureFormat::Rgba16Float, TextureFormat::Rgba32Float] {
        let features = adapter.get_texture_format_features(format);
        if features
            .allowed_usages
            .contains(TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING)
        {
            return format;
        }
    }
    DEFAULT_COLOR_FORMAT
}

impl RenderTargetOptions {
    /// Creates HDR options: `width × height`, [`HDR_COLOR_FORMAT`], MSAA
    /// `sample_count`, depth buffer on and resolve on.
    ///
    /// # Examples
    ///
    /// ```
    /// use three_wgpu::render_target::{HDR_COLOR_FORMAT, RenderTargetOptions};
    /// let options = RenderTargetOptions::hdr(1920, 1080, 4);
    /// assert_eq!(options.format, HDR_COLOR_FORMAT);
    /// assert_eq!(options.sample_count, 4);
    /// assert!(options.needs_resolve());
    /// ```
    #[must_use]
    pub fn hdr(width: u32, height: u32, sample_count: u32) -> Self {
        Self {
            width,
            height,
            format: HDR_COLOR_FORMAT,
            sample_count,
            ..Self::default()
        }
    }
}

impl RenderTarget {
    /// Creates an HDR (`rgba16float`) render target with a depth buffer and
    /// MSAA resolve, using every other upstream default.
    ///
    /// # Panics
    ///
    /// Panics if `wgpu` rejects the texture descriptor.
    #[must_use]
    pub fn new_hdr(device: &Device, width: u32, height: u32, samples: u32) -> Self {
        Self::new_with_options(device, RenderTargetOptions::hdr(width, height, samples))
    }

    /// Returns `true` when the colour attachment is a floating-point format.
    ///
    /// See [`is_hdr_format`].
    #[must_use]
    pub fn is_hdr(&self) -> bool {
        is_hdr_format(self.format)
    }

    /// Returns the colour view that should be sampled by a post-processing
    /// pass.
    ///
    /// When MSAA is active the single-sampled resolve texture is returned;
    /// otherwise the (single-sampled) colour view is returned. Multisampled
    /// textures cannot be sampled directly.
    #[must_use]
    pub fn sample_view(&self) -> &TextureView {
        self.resolve_target.as_ref().unwrap_or(&self.view)
    }

    /// Returns the texture behind [`RenderTarget::sample_view`].
    #[must_use]
    pub fn sample_texture(&self) -> &Texture {
        self.sample_view().texture()
    }
}

#[cfg(test)]
mod hdr_tests {
    use super::*;
    use wgpu::{
        Adapter, Backends, DeviceDescriptor, Instance, InstanceDescriptor, PowerPreference, Queue,
        RequestAdapterOptions,
    };

    /// A `Device` plus its default `Queue`, kept alive for the test duration.
    ///
    /// wgpu 31 stores the queue as a `Weak` reference inside the device;
    /// dropping the `Queue` returned by `request_device` makes
    /// `Device::create_command_encoder` panic with `Option::unwrap()` on
    /// `None`.
    struct TestDevice {
        device: Device,
        _queue: Queue,
    }

    impl std::ops::Deref for TestDevice {
        type Target = Device;

        fn deref(&self) -> &Device {
            &self.device
        }
    }

    /// Creates a headless adapter, or `None` when no adapter is available.
    fn test_adapter() -> Option<Adapter> {
        let instance = Instance::new(InstanceDescriptor {
            backends: Backends::all(),
            ..InstanceDescriptor::new_without_display_handle()
        });
        pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
            power_preference: PowerPreference::LowPower,
            force_fallback_adapter: true,
            compatible_surface: None,
            apply_limit_buckets: false,
        }))
        .ok()
    }

    /// Creates a real `wgpu` device for the resource-owning tests.
    fn test_device() -> Option<TestDevice> {
        let adapter = test_adapter()?;
        let (device, queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
            label: Some("three-wgpu hdr test"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::default(),
            ..DeviceDescriptor::default()
        }))
        .ok()?;
        Some(TestDevice {
            device,
            _queue: queue,
        })
    }

    fn require_device() -> TestDevice {
        test_device().expect("wgpu adapter required for this test")
    }

    #[test]
    fn hdr_format_detection() {
        assert!(is_hdr_format(TextureFormat::Rgba16Float));
        assert!(is_hdr_format(TextureFormat::Rgba32Float));
        assert!(is_hdr_format(TextureFormat::Rg16Float));
        assert!(is_hdr_format(TextureFormat::Rg32Float));
        assert!(is_hdr_format(TextureFormat::R16Float));
        assert!(is_hdr_format(TextureFormat::R32Float));
        assert!(!is_hdr_format(TextureFormat::Rgba8Unorm));
        assert!(!is_hdr_format(TextureFormat::Bgra8Unorm));
        assert!(!is_hdr_format(TextureFormat::Rgba8Snorm));
        assert!(!is_hdr_format(TextureFormat::Depth24Plus));
        assert!(!is_hdr_format(DEFAULT_COLOR_FORMAT));
    }

    #[test]
    fn options_hdr_defaults() {
        let options = RenderTargetOptions::hdr(320, 180, 4);
        assert_eq!(options.width, 320);
        assert_eq!(options.height, 180);
        assert_eq!(options.format, HDR_COLOR_FORMAT);
        assert_eq!(options.sample_count, 4);
        assert_eq!(options.resolved_sample_count(), 4);
        assert!(options.depth_buffer);
        assert!(!options.stencil_buffer);
        assert!(options.resolve);
        assert!(options.needs_resolve());
        assert_eq!(
            options.resolved_depth_format(),
            Some(TextureFormat::Depth24Plus)
        );
    }

    #[test]
    fn hdr_format_for_adapter() {
        let Some(adapter) = test_adapter() else {
            return;
        };
        let format = hdr_format_for(&adapter);
        assert!(
            is_hdr_format(format) || format == DEFAULT_COLOR_FORMAT,
            "unexpected HDR format: {format:?}"
        );
        let features = adapter.get_texture_format_features(format);
        assert!(
            features
                .allowed_usages
                .contains(TextureUsages::RENDER_ATTACHMENT),
            "HDR format must be renderable: {format:?}"
        );
    }

    #[test]
    fn render_target_hdr() {
        let device = require_device();
        let target = RenderTarget::new_hdr(&device, 32, 32, 4);
        assert!(target.is_hdr());
        assert_eq!(target.format, HDR_COLOR_FORMAT);
        assert_eq!(target.sample_count, 4);
        assert!(target.has_depth());
        assert!(target.has_resolve());
        // The sample view is the single-sampled resolve texture.
        let view = target.sample_view();
        assert_eq!(view.texture().sample_count(), 1);
        assert_eq!(target.sample_texture().format(), HDR_COLOR_FORMAT);
        // The raw colour view stays multisampled.
        assert_eq!(target.view.texture().sample_count(), 4);

        // Resizing keeps the HDR format and MSAA configuration.
        let mut target = target;
        target.resize(&device, 64, 32);
        assert!(target.is_hdr());
        assert_eq!(target.width, 64);
        assert_eq!(target.height, 32);
        assert_eq!(target.sample_count, 4);
        assert!(target.has_resolve());
    }

    #[test]
    fn render_target_hdr_single_sample() {
        let device = require_device();
        let target = RenderTarget::new_hdr(&device, 16, 16, 1);
        assert!(target.is_hdr());
        assert!(!target.has_resolve());
        // Without MSAA the sample view is the colour view itself.
        assert_eq!(target.sample_view(), &target.view);
    }

    // ------------------------------------------------------------------
    // v0.2.0 — MSAA resolve (agent 24)
    // ------------------------------------------------------------------

    #[test]
    fn render_target_cube_msaa_resolve() {
        let device = require_device();
        let target = RenderTarget::new_cube(&device, 16, TextureFormat::Rgba8Unorm, 4);
        assert_eq!(target.sample_count, 4);
        assert!(target.is_msaa());
        // WebGPU forbids multisampled array textures: the cube colour texture
        // is single-sampled and is itself the resolve destination.
        assert!(!target.has_resolve());
        assert_eq!(target.texture.sample_count(), 1);
        assert_eq!(target.texture.depth_or_array_layers(), 6);
        assert_eq!(target.depth.as_ref().expect("depth").sample_count(), 1);

        let cube_resolve = target.cube_resolve_view().expect("cube resolve cube view");
        assert_eq!(cube_resolve.texture().sample_count(), 1);
        assert_eq!(cube_resolve.texture().depth_or_array_layers(), 6);

        for face in 0..6 {
            let face_view = target.cube_face_view(face).expect("face view");
            assert_eq!(face_view.texture().sample_count(), 1);

            let resolve_view = target.cube_face_resolve_view(face).expect("face resolve");
            assert_eq!(resolve_view.texture().sample_count(), 1);
            // The resolve destination is the colour face view itself.
            assert_eq!(resolve_view.texture(), face_view.texture());

            let attachment = target
                .cube_face_attachment(&device, face)
                .expect("face attachment");
            assert_eq!(attachment.face(), face);
            assert!(attachment.has_resolve());
            assert!(attachment.is_msaa());
            // The attachment view is the temporary single-layer MSAA texture.
            assert_eq!(attachment.view().texture().sample_count(), 4);
            assert_eq!(attachment.view().texture().depth_or_array_layers(), 1);
            assert!(attachment.resolve_target().is_some());

            let wgpu_attachment =
                attachment.attachment(LoadOp::Clear(wgpu::Color::BLACK), StoreOp::Store);
            assert_eq!(wgpu_attachment.view, attachment.view());
            assert!(wgpu_attachment.resolve_target.is_some());
            assert!(matches!(wgpu_attachment.ops.load, LoadOp::Clear(_)));
            assert_eq!(wgpu_attachment.ops.store, StoreOp::Store);
        }

        assert!(target.cube_face_resolve_view(6).is_none());
        assert!(target.cube_face_attachment(&device, 6).is_none());

        // Single-sample cubes have no temporary MSAA texture and no resolve.
        let target = RenderTarget::new_cube(&device, 16, TextureFormat::Rgba8Unorm, 1);
        assert!(!target.is_msaa());
        assert!(!target.has_resolve());
        assert!(target.cube_resolve_view().is_none());
        assert!(target.cube_face_resolve_view(0).is_none());
        let attachment = target
            .cube_face_attachment(&device, 0)
            .expect("face attachment");
        assert!(!attachment.has_resolve());
        assert!(!attachment.is_msaa());
        assert_eq!(attachment.view().texture().sample_count(), 1);
        assert!(
            attachment
                .attachment(LoadOp::Clear(wgpu::Color::BLACK), StoreOp::Store)
                .resolve_target
                .is_none()
        );

        // Resizing a cube preserves the six-layer layout and the MSAA count.
        let mut target = RenderTarget::new_cube(&device, 16, TextureFormat::Rgba8Unorm, 4);
        target.resize(&device, 32, 32);
        assert!(target.is_cube());
        assert_eq!(target.texture.depth_or_array_layers(), 6);
        assert_eq!(target.width, 32);
        assert_eq!(target.height, 32);
        assert_eq!(target.sample_count, 4);
        assert!(target.cube_resolve_view().is_some());
    }

    /// Triangle WGSL used by [`render_target_msaa_resolve_readback`].
    ///
    /// The triangle covers the centre of the framebuffer but not the corners,
    /// so the centre pixel is white and the corner pixel is the black clear
    /// colour. Same shape as the headless `TRIANGLE_WGSL`.
    const MSAA_RESOLVE_WGSL: &str = r"
const POSITIONS: array<vec2<f32>, 3> = array<vec2<f32>, 3>(
    vec2<f32>(-0.5, -0.5),
    vec2<f32>( 0.5, -0.5),
    vec2<f32>( 0.0,  0.5),
);

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> @builtin(position) vec4<f32> {
    let p = POSITIONS[vertex_index];
    return vec4<f32>(p, 0.0, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 1.0, 1.0, 1.0);
}
";

    #[test]
    fn render_target_msaa_resolve_readback() {
        let device = require_device();
        let queue = device.queue();
        let size = 16u32;
        // No depth buffer: the test pipeline has no depth-stencil state, and
        // wgpu rejects a pass whose depth attachment format does not match the
        // pipeline's `depth_stencil` format.
        let target = RenderTarget::new_with_options(
            &device,
            RenderTargetOptions {
                width: size,
                height: size,
                sample_count: 4,
                depth_buffer: false,
                ..RenderTargetOptions::default()
            },
        );
        assert!(target.has_resolve());
        let resolve_texture = target
            .resolve_target
            .as_ref()
            .expect("resolve view")
            .texture()
            .clone();
        assert_eq!(resolve_texture.sample_count(), 1);
        assert!(resolve_texture.usage().contains(TextureUsages::COPY_SRC));

        // --- pipeline: a constant-white triangle over a black clear ---
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("msaa resolve test shader"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(MSAA_RESOLVE_WGSL)),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("msaa resolve test layout"),
            bind_group_layouts: &[],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("msaa resolve test pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState {
                count: 4,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        // --- render into the multisampled target (implicit resolve) ---
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("msaa resolve test encoder"),
        });
        {
            let mut pass = target.begin_render_pass(
                &mut encoder,
                "msaa resolve test",
                wgpu::Color::BLACK,
                1.0,
            );
            pass.set_pipeline(&pipeline);
            pass.draw(0..3, 0..1);
        }

        // --- read back the *resolve* texture ---
        //
        // A multisampled texture cannot be copied directly (COPY_SRC on a
        // sample_count > 1 texture is a validation error), so a successful
        // readback proves the resolve happened.
        let row_bytes = u64::from(size) * 4;
        let bytes_per_row = row_bytes.div_ceil(256) * 256;
        let buffer_size = bytes_per_row * u64::from(size);
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("msaa resolve test readback"),
            size: buffer_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &resolve_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row as u32),
                    rows_per_image: Some(size),
                },
            },
            Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));

        // --- map, read, de-pad ---
        let slice = readback.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        let mut mapped = false;
        for _ in 0..1000 {
            if let Ok(result) = receiver.try_recv() {
                result.expect("buffer map");
                mapped = true;
                break;
            }
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
        }
        assert!(mapped, "msaa resolve readback timed out");

        let view = slice.get_mapped_range().expect("mapped range");
        let bytes_per_row = bytes_per_row as usize;
        let center = (size / 2) as usize;
        let center_offset = center * bytes_per_row + center * 4;
        assert_eq!(
            &view[center_offset..center_offset + 4],
            &[255, 255, 255, 255],
            "resolved centre pixel must be the triangle colour"
        );
        assert_eq!(
            &view[..4],
            &[0, 0, 0, 255],
            "resolved corner pixel must be the clear colour"
        );
        drop(view);
        readback.unmap();
    }
}
