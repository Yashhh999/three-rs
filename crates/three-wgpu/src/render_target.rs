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
//! * [`RenderTargetHandle`] / [`RenderTargetPool`] — the generational handle
//!   required by `WebGpuRenderer::set_render_target` (contract §10.1). The
//!   renderer owns a pool; the handle is a `#[repr(transparent)]` newtype over
//!   [`three_core::Handle`] so it can be stored in `Option` / arenas for free.
//!
//! No `unwrap()` is used outside of tests.

use three_core::Handle;
use wgpu::{
    CommandEncoder, Device, Extent3d, LoadOp, Operations, RenderPass, RenderPassColorAttachment,
    RenderPassDepthStencilAttachment, RenderPassDescriptor, StoreOp, Texture, TextureAspect,
    TextureDescriptor, TextureDimension, TextureFormat, TextureUsages, TextureView,
    TextureViewDescriptor,
};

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
        // directly here.
        let descriptor = TextureDescriptor {
            label: Some("cube.color"),
            size: Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 6,
            },
            mip_level_count: 1,
            sample_count,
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
            sample_count,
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
    /// # Panics
    ///
    /// Panics if `wgpu` rejects the recreated texture descriptor.
    pub fn resize(&mut self, device: &Device, width: u32, height: u32) {
        let width = width.max(1);
        let height = height.max(1);
        if width == self.width && height == self.height {
            return;
        }
        let options = RenderTargetOptions {
            width,
            height,
            format: self.format,
            sample_count: self.sample_count,
            depth_buffer: self.depth.is_some(),
            stencil_buffer: self
                .depth
                .as_ref()
                .is_some_and(|depth| depth.format().is_depth_stencil_format()),
            depth_format: self.depth_format(),
            mip_level_count: self.texture.mip_level_count(),
            usage: self.texture.usage(),
            resolve: self.resolve_target.is_some(),
            label: None,
        };
        *self = Self::new_with_options(device, options);
    }

    /// Alias of [`RenderTarget::resize`] matching upstream `setSize`.
    pub fn set_size(&mut self, device: &Device, width: u32, height: u32) {
        self.resize(device, width, height);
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
/// pool.get(a).unwrap().resize(&device, 1024, 768);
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
}
