//! Windowed rendering: a `winit` event loop driving a `wgpu::Surface` swapchain.
//!
//! This module is the native equivalent of the browser canvas half of
//! Three.js r188's [`WebGPURenderer`](https://github.com/mrdoob/three.js/blob/r188/src/renderers/webgpu/WebGPURenderer.js)
//! and [`Renderer`](https://github.com/mrdoob/three.js/blob/r188/src/renderers/common/Renderer.js):
//!
//! * `renderer.setSize(width, height)` / `renderer.setPixelRatio(ratio)` →
//!   [`WindowedRenderer::set_size`] / [`WindowedRenderer::set_pixel_ratio`].
//! * `renderer.render(scene, camera)` → [`WindowedRenderer::render_frame`],
//!   which renders into an offscreen [`RenderTarget`] and blits the resolved
//!   image into the swapchain before presenting.
//! * The browser's `requestAnimationFrame` / `resize` DOM events →
//!   [`winit::event::WindowEvent::RedrawRequested`] and
//!   [`winit::event::WindowEvent::SurfaceResized`], translated by
//!   [`WindowedRenderer::handle_window_event`].
//! * `renderer.setAnimationLoop(callback)` → [`WindowedRenderer::run`] plus
//!   [`WindowedRenderer::set_frame_callback`].
//!
//! # Architecture
//!
//! ```text
//! winit::event_loop::EventLoop
//!        │  can_create_surfaces / window_event
//!        ▼
//! WindowedRenderer  ── create_surfaces ──►  winit Window
//!        │                                   wgpu Surface<'static>
//!        │                                   WebGpuRenderer (offscreen)
//!        │
//!        ├─ render_frame(scene, camera)
//!        │     1. acquire swapchain texture
//!        │     2. WebGpuRenderer::render  →  offscreen RenderTarget (+MSAA)
//!        │     3. copy_texture_to_texture (resolve → swapchain)
//!        │     4. Queue::present
//!        │
//!        └─ resize(physical)  →  reconfigure Surface + RenderTarget
//! ```
//!
//! # Why a present blit?
//!
//! [`WebGpuRenderer::render`] renders into its own offscreen
//! [`RenderTarget`](crate::render_target::RenderTarget), which may be
//! multisampled. A swapchain texture is always single-sampled and cannot be
//! the target of an MSAA pipeline, and the renderer's pipeline is created
//! once with the configured sample count. Rather than duplicating the render
//! pass, `render_frame` renders offscreen (with MSAA + depth) and copies the
//! single-sampled resolve view into the swapchain texture. The copy is a
//! single GPU-side `copy_texture_to_texture`; the swapchain is configured
//! with `COPY_DST` usage for this purpose.
//!
//! # `'static` surfaces without leaking
//!
//! [`wgpu::Surface`] is parameterized by the lifetime of the window handle
//! that created it. Winit returns `Box<dyn Window>`, which cannot be borrowed
//! for `'static` without leaking. This module wraps the window in an
//! [`Arc`] and implements the raw-window-handle traits for a
//! [`SharedWindow`] producer: the surface *owns* one `Arc` (keeping the
//! window alive for `'static`) while the renderer keeps a second `Arc` for
//! window access. No `Box::leak`, no `unsafe`.
//!
//! # Example
//!
//! ```no_run
//! use three_core::Scene;
//! use three_wgpu::windowed::{WindowedRenderer, WindowedRendererConfig};
//!
//! fn main() -> Result<(), three_wgpu::windowed::WindowedRendererError> {
//!     let mut renderer = WindowedRenderer::new(WindowedRendererConfig {
//!         title: "three-rs".into(),
//!         ..Default::default()
//!     });
//!     renderer.run()
//! }
//! ```
//!
//! # Relationship to `crate::window`
//!
//! `crate::window` (the winit input layer) translates `WindowEvent`s into
//! Three.js-shaped DOM events. This module owns the *surface / swapchain /
//! render loop* half. They are complementary: an application can drive a
//! [`WindowedRenderer`] from its own `ApplicationHandler` and feed the same
//! events into `crate::window`'s [`InputState`](crate::window::InputState).

use std::fmt;
use std::sync::{Arc, Mutex};

use three_core::{Camera, Scene};
use three_math::Color;
use wgpu::{
    CurrentSurfaceTexture, Extent3d, Surface, SurfaceConfiguration, TextureUsages,
    TexelCopyTextureInfo,
};
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::raw_window_handle::{
    DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle, WindowHandle,
};
use winit::window::{Window, WindowAttributes, WindowId};

use crate::device::{
    create_instance, default_limits, request_device, supported_features, Device, RendererError,
};
use crate::renderer::{RendererConfig, WebGpuRenderer};

/// The default window title.
pub const DEFAULT_WINDOW_TITLE: &str = "three-rs";

/// The default logical window width (CSS pixels).
pub const DEFAULT_WINDOW_WIDTH: u32 = 1280;

/// The default logical window height (CSS pixels).
pub const DEFAULT_WINDOW_HEIGHT: u32 = 720;

/// Configuration for a [`WindowedRenderer`].
///
/// Mirrors the browser half of Three.js `WebGPURenderer` options: the canvas
/// size (`width` / `height`), the device pixel ratio (`pixel_ratio`), the
/// swapchain present mode and the MSAA sample count.
#[derive(Clone, Debug)]
pub struct WindowedRendererConfig {
    /// The window title (default `"three-rs"`).
    pub title: String,
    /// The logical width in CSS pixels (default `1280`).
    ///
    /// The drawing buffer is `width * pixel_ratio` physical pixels.
    pub width: u32,
    /// The logical height in CSS pixels (default `720`).
    ///
    /// The drawing buffer is `height * pixel_ratio` physical pixels.
    pub height: u32,
    /// Whether the window can be resized by the user (default `true`).
    pub resizable: bool,
    /// Whether the window is visible immediately after creation (default `true`).
    ///
    /// Create the window invisible and show it after the first frame to
    /// avoid the compositor displaying garbage (winit's recommendation).
    pub visible: bool,
    /// The device pixel ratio override (default `None`).
    ///
    /// `None` uses the window's scale factor (the native equivalent of
    /// `window.devicePixelRatio`). A value of `Some(ratio)` forces the
    /// ratio, which is useful for deterministic tests.
    pub pixel_ratio: Option<f32>,
    /// The swapchain present mode (default [`wgpu::PresentMode::Fifo`], i.e. vsync).
    pub present_mode: wgpu::PresentMode,
    /// The MSAA sample count for the offscreen render target (default `4`).
    ///
    /// Normalised to a WebGPU-supported count (`1`, `2`, `4`, `8`, `16`)
    /// by [`crate::msaa::Msaa`].
    pub msaa_samples: u32,
    /// The wgpu backends to enable (default [`wgpu::Backends::all`]).
    pub backends: wgpu::Backends,
    /// The adapter power preference (default [`wgpu::PowerPreference::HighPerformance`]).
    pub power_preference: wgpu::PowerPreference,
}

impl Default for WindowedRendererConfig {
    fn default() -> Self {
        Self {
            title: DEFAULT_WINDOW_TITLE.to_string(),
            width: DEFAULT_WINDOW_WIDTH,
            height: DEFAULT_WINDOW_HEIGHT,
            resizable: true,
            visible: true,
            pixel_ratio: None,
            present_mode: wgpu::PresentMode::Fifo,
            msaa_samples: 4,
            backends: wgpu::Backends::all(),
            power_preference: wgpu::PowerPreference::HighPerformance,
        }
    }
}

impl WindowedRendererConfig {
    /// Returns the logical width, clamped to at least `1`.
    #[must_use]
    pub fn resolved_width(&self) -> u32 {
        self.width.max(1)
    }

    /// Returns the logical height, clamped to at least `1`.
    #[must_use]
    pub fn resolved_height(&self) -> u32 {
        self.height.max(1)
    }

    /// Returns the device pixel ratio, clamped to at least `1e-6`.
    ///
    /// `None` (auto) resolves to `1.0` here; the actual ratio is read from
    /// the window's scale factor in [`WindowedRenderer::create_surfaces`].
    #[must_use]
    pub fn resolved_pixel_ratio(&self) -> f32 {
        self.pixel_ratio.unwrap_or(1.0).max(1e-6)
    }
}

/// Errors produced by the windowed rendering layer.
#[derive(Debug, thiserror::Error)]
pub enum WindowedRendererError {
    /// The winit event loop could not be created or run.
    #[error("event loop error: {0}")]
    EventLoop(#[from] winit::error::EventLoopError),
    /// A winit window could not be created.
    #[error("window creation error: {0}")]
    CreateWindow(#[from] winit::error::CreateWindowError),
    /// The inner renderer reported an error.
    #[error("renderer error: {0}")]
    Renderer(#[from] RendererError),
    /// A wgpu surface (swapchain) error occurred.
    #[error("surface error: {0}")]
    Surface(String),
    /// No graphics adapter is compatible with the window surface.
    #[error("not supported: {0}")]
    NotSupported(String),
    /// The renderer was used in an invalid state.
    #[error("invalid window state: {0}")]
    InvalidState(String),
}

/// A `Window` handle producer that can be shared between the renderer and
/// the wgpu surface.
///
/// [`wgpu::Surface`] requires a `'static` window handle producer. Winit
/// returns `Box<dyn Window>`, which cannot be borrowed for `'static` without
/// leaking. Wrapping the window in an [`Arc`] and implementing the
/// raw-window-handle traits lets the surface *own* one `Arc` (keeping the
/// window alive for `'static`) while the renderer keeps a second `Arc` for
/// window access.
struct SharedWindow(Arc<dyn Window>);

impl HasWindowHandle for SharedWindow {
    fn window_handle(&self) -> Result<WindowHandle<'_>, HandleError> {
        self.0.window_handle()
    }
}

impl HasDisplayHandle for SharedWindow {
    fn display_handle(&self) -> Result<DisplayHandle<'_>, HandleError> {
        self.0.display_handle()
    }
}

/// A renderer attached to a winit window and its `wgpu::Surface` swapchain.
///
/// The renderer is a pure state machine: it does **not** own an event loop.
/// Create it with [`WindowedRenderer::new`], then either:
///
/// * drive it from your own [`ApplicationHandler`] by calling
///   [`WindowedRenderer::create_surfaces`] and
///   [`WindowedRenderer::handle_window_event`], or
/// * use [`WindowedRenderer::run`], which owns a winit event loop and drives
///   the renderer until the window is closed.
///
/// The window, surface and inner [`WebGpuRenderer`] are created lazily in
/// [`WindowedRenderer::create_surfaces`] (which winit calls from
/// `can_create_surfaces`), so the constructor is infallible.
pub struct WindowedRenderer {
    config: WindowedRendererConfig,
    window: Option<Arc<dyn Window>>,
    renderer: Option<WebGpuRenderer>,
    /// Per-frame render callback invoked on `WindowEvent::RedrawRequested`.
    frame_callback: Option<Box<dyn FnMut(&mut WindowedRenderer) + Send + Sync + 'static>>,
    /// The number of frames presented since creation (or the last dispose).
    frames: u64,
    /// Whether the window requested close.
    close_requested: bool,
}

impl fmt::Debug for WindowedRenderer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WindowedRenderer")
            .field("config", &self.config)
            .field("is_ready", &self.is_ready())
            .field("frames", &self.frames)
            .field("close_requested", &self.close_requested)
            .finish()
    }
}

impl WindowedRenderer {
    /// Creates a new windowed renderer from a configuration.
    ///
    /// The constructor is infallible: the winit window, the wgpu surface and
    /// the GPU device are created later in [`WindowedRenderer::create_surfaces`]
    /// (which requires a winit [`ActiveEventLoop`]).
    #[must_use]
    pub fn new(config: WindowedRendererConfig) -> Self {
        Self {
            config,
            window: None,
            renderer: None,
            frame_callback: None,
            frames: 0,
            close_requested: false,
        }
    }

    /// Returns the configuration.
    #[must_use]
    pub fn config(&self) -> &WindowedRendererConfig {
        &self.config
    }

    /// Returns `true` once the window, surface and GPU device have been
    /// created (i.e. after [`WindowedRenderer::create_surfaces`] succeeded).
    #[must_use]
    pub fn is_ready(&self) -> bool {
        self.renderer.is_some()
    }

    /// Returns the winit window, if it has been created.
    #[must_use]
    pub fn window(&self) -> Option<&dyn Window> {
        self.window.as_deref()
    }

    /// Returns the wgpu surface, if it has been created.
    ///
    /// The surface is owned by the inner [`WebGpuRenderer`] (it is moved
    /// into [`WebGpuRenderer::from_device`]); this is a convenience accessor.
    #[must_use]
    pub fn surface(&self) -> Option<&Surface<'static>> {
        self.renderer
            .as_ref()
            .and_then(|renderer| renderer.surface.as_ref())
    }

    /// Returns the swapchain configuration, if the surface has been created.
    #[must_use]
    pub fn surface_config(&self) -> Option<&SurfaceConfiguration> {
        self.renderer.as_ref().map(|renderer| &renderer.config)
    }

    /// Returns the inner renderer, if it has been created.
    #[must_use]
    pub fn renderer(&self) -> Option<&WebGpuRenderer> {
        self.renderer.as_ref()
    }

    /// Returns a mutable reference to the inner renderer, if it has been
    /// created.
    #[must_use]
    pub fn renderer_mut(&mut self) -> Option<&mut WebGpuRenderer> {
        self.renderer.as_mut()
    }

    /// Returns the logical window size `(width, height)` in CSS pixels.
    ///
    /// Before the window is created this is the configured size.
    #[must_use]
    pub fn size(&self) -> (u32, u32) {
        match &self.renderer {
            Some(renderer) => (renderer.width, renderer.height),
            None => (self.config.resolved_width(), self.config.resolved_height()),
        }
    }

    /// Returns the device pixel ratio currently in use.
    ///
    /// Before the window is created this is the configured ratio (or `1.0`
    /// when the ratio is auto-detected from the window scale factor).
    #[must_use]
    pub fn pixel_ratio(&self) -> f32 {
        match &self.renderer {
            Some(renderer) => renderer.pixel_ratio,
            None => self.config.resolved_pixel_ratio(),
        }
    }

    /// Returns the number of frames presented since creation (or the last
    /// [`WindowedRenderer::dispose`]).
    #[must_use]
    pub fn frames_rendered(&self) -> u64 {
        self.frames
    }

    /// Returns `true` when the window requested close.
    #[must_use]
    pub fn is_close_requested(&self) -> bool {
        self.close_requested
    }

    /// Creates the winit window, the wgpu surface and the GPU device.
    ///
    /// This is called by winit from
    /// [`ApplicationHandler::can_create_surfaces`]; it is public so that
    /// embedders driving their own event loop can call it directly.
    /// Calling it twice is a no-op.
    ///
    /// # Errors
    ///
    /// Returns [`WindowedRendererError::CreateWindow`] when the window
    /// cannot be created, [`WindowedRendererError::NotSupported`] when no
    /// adapter is compatible with the surface, and
    /// [`WindowedRendererError::Renderer`] when the device or renderer
    /// cannot be created.
    pub fn create_surfaces(
        &mut self,
        event_loop: &dyn ActiveEventLoop,
    ) -> Result<(), WindowedRendererError> {
        if self.is_ready() {
            return Ok(());
        }

        let width = self.config.resolved_width();
        let height = self.config.resolved_height();

        // 1. Resolve the pixel ratio. `None` (auto) uses the primary
        //    monitor's scale factor (the native equivalent of
        //    `window.devicePixelRatio`); an explicit ratio is honoured.
        let monitor_scale = event_loop
            .primary_monitor()
            .map_or(1.0, |monitor| monitor.scale_factor());
        let pixel_ratio = self
            .config
            .pixel_ratio
            .unwrap_or(monitor_scale as f32)
            .max(1e-6);

        // 2. Create the winit window with the *physical* drawing-buffer size
        //    so the window's surface size matches the swapchain exactly.
        //    (A logical size would be scaled by the monitor's DPI, which
        //    desynchronises the window from an explicit pixel ratio.)
        let physical_width = (f64::from(width) * f64::from(pixel_ratio))
            .round()
            .max(1.0) as u32;
        let physical_height = (f64::from(height) * f64::from(pixel_ratio))
            .round()
            .max(1.0) as u32;
        let attributes = WindowAttributes::default()
            .with_title(self.config.title.clone())
            .with_resizable(self.config.resizable)
            .with_visible(self.config.visible)
            .with_surface_size(winit::dpi::PhysicalSize::new(
                physical_width,
                physical_height,
            ));
        let window = event_loop.create_window(attributes)?;

        // 3. The actual physical size (winit may snap it) is authoritative
        //    for the swapchain configuration.
        let physical = window.surface_size();

        // 3. Create the wgpu instance and the surface. The window is wrapped
        //    in an Arc so both the surface (which needs a 'static handle
        //    producer) and the renderer can keep it alive without leaking.
        let window: Arc<dyn Window> = Arc::from(window);
        let instance = create_instance(self.config.backends);
        let surface = instance
            .create_surface(SharedWindow(window.clone()))
            .map_err(|error| WindowedRendererError::Surface(format!("{error}")))?;

        // 4. Request an adapter that is compatible with the surface. The
        //    first attempt prefers hardware; the second forces a software
        //    fallback adapter (D3D12 WARP, Vulkan llvmpipe/lavapipe).
        let adapter = request_adapter_for_surface(&instance, &surface, self.config.power_preference)?;
        let features = supported_features(&adapter);
        let limits = default_limits();
        let (inner, queue) = request_device(&adapter, features, limits.clone())?;
        let info = adapter.get_info();
        let device = Device {
            inner,
            adapter,
            instance,
            queue,
            features,
            limits,
            info,
        };

        // 5. Create the inner renderer. The surface is moved into it.
        let renderer_config = RendererConfig {
            width,
            height,
            pixel_ratio,
            backends: self.config.backends,
            power_preference: self.config.power_preference,
            msaa_samples: self.config.msaa_samples,
            ..RendererConfig::default()
        };
        let mut renderer =
            WebGpuRenderer::from_device(device, renderer_config, Some(surface))?;

        // 6. Configure the swapchain. The surface configuration is always
        //    in physical pixels; the offscreen render target must match it
        //    exactly so the present blit is a same-size copy. The swapchain
        //    also needs COPY_DST usage for the blit.
        renderer.config.usage |= TextureUsages::COPY_DST;
        renderer.config.present_mode = self.config.present_mode;
        renderer.config.width = physical.width.max(1);
        renderer.config.height = physical.height.max(1);
        renderer
            .render_target
            .resize(&renderer.device, physical.width.max(1), physical.height.max(1));
        if let Some(surface) = &renderer.surface {
            let config = renderer.config.clone();
            surface.configure(&renderer.device.inner, &config);
        }

        self.window = Some(window);
        self.renderer = Some(renderer);
        self.frames = 0;
        self.close_requested = false;
        Ok(())
    }

    /// Handles a winit window event.
    ///
    /// This is called by winit from
    /// [`ApplicationHandler::window_event`]; it is public so that embedders
    /// driving their own event loop can call it directly. Events from other
    /// windows are ignored.
    ///
    /// # Errors
    ///
    /// Returns an error when a resize or surface reconfiguration fails.
    pub fn handle_window_event(
        &mut self,
        event_loop: &dyn ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) -> Result<(), WindowedRendererError> {
        // Ignore events from windows we do not own.
        if let Some(window) = &self.window {
            if window.id() != window_id {
                return Ok(());
            }
        }

        match event {
            WindowEvent::CloseRequested => {
                self.close_requested = true;
                event_loop.exit();
            }
            WindowEvent::Destroyed => {
                self.close_requested = true;
            }
            WindowEvent::SurfaceResized(size) => {
                // A zero-sized surface is not renderable; ignore it.
                if size.width > 0 && size.height > 0 {
                    self.resize(size)?;
                }
            }
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                // The DPI changed: update the pixel ratio. The follow-up
                // SurfaceResized event (if any) applies the new physical size.
                self.set_pixel_ratio(scale_factor as f32);
            }
            WindowEvent::RedrawRequested => {
                // Run the application's frame callback (if any). The
                // callback typically calls render_frame and then
                // request_redraw for continuous animation.
                if let Some(mut callback) = self.frame_callback.take() {
                    callback(self);
                    self.frame_callback = Some(callback);
                }
            }
            WindowEvent::Occluded(true) => {
                // The window is fully hidden; the application should skip
                // rendering until Occluded(false) arrives.
                log::debug!("three-rs: window occluded, skipping frames");
            }
            _ => {}
        }
        Ok(())
    }

    /// Renders `scene` with `camera` and presents the result.
    ///
    /// The scene is rendered into the offscreen render target (with MSAA
    /// and depth), then the resolved image is copied into the swapchain
    /// texture and presented. See the [module documentation](self) for the
    /// rationale.
    ///
    /// # Errors
    ///
    /// Returns an error when the renderer has not been created, the scene
    /// render fails, or the surface is lost / in a validation-error state.
    /// A `Timeout` / `Occluded` swapchain is not an error: the frame is
    /// skipped and `Ok(())` is returned.
    pub fn render_frame(
        &mut self,
        scene: &Scene,
        camera: &Camera,
    ) -> Result<(), WindowedRendererError> {
        // 1. Acquire the next swapchain texture. This is done before the
        //    mutable render borrow: the acquired SurfaceTexture is owned, so
        //    it does not keep the surface borrowed.
        let frame = {
            let surface = self.surface().ok_or_else(|| {
                WindowedRendererError::InvalidState(
                    "window not created; call create_surfaces first".to_string(),
                )
            })?;
            surface.get_current_texture()
        };
        let frame = match frame {
            CurrentSurfaceTexture::Success(frame) | CurrentSurfaceTexture::Suboptimal(frame) => {
                Some(frame)
            }
            CurrentSurfaceTexture::Timeout | CurrentSurfaceTexture::Occluded => None,
            CurrentSurfaceTexture::Outdated => {
                // The surface configuration is stale; reconfigure and skip
                // this frame. The next redraw will acquire the new texture.
                self.reconfigure_surface()?;
                None
            }
            CurrentSurfaceTexture::Lost => {
                return Err(WindowedRendererError::Surface(
                    "the swapchain was lost".to_string(),
                ));
            }
            CurrentSurfaceTexture::Validation => {
                return Err(WindowedRendererError::Surface(
                    "swapchain validation error".to_string(),
                ));
            }
        };
        let Some(frame) = frame else {
            return Ok(());
        };

        // 2. Render the scene into the offscreen render target.
        let renderer = self.renderer.as_mut().ok_or_else(|| {
            WindowedRendererError::InvalidState(
                "window not created; call create_surfaces first".to_string(),
            )
        })?;
        renderer.render(scene, camera)?;

        // 3. Blit the resolved (single-sampled) render target into the
        //    swapchain texture.
        let source = renderer
            .render_target
            .resolve_target
            .as_ref()
            .map_or_else(
                || renderer.render_target.texture.clone(),
                |view| view.texture().clone(),
            );
        let size = Extent3d {
            width: renderer.render_target.width.min(frame.texture.width()),
            height: renderer.render_target.height.min(frame.texture.height()),
            depth_or_array_layers: 1,
        };
        let mut encoder = renderer.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("three-rs present"),
        });
        encoder.copy_texture_to_texture(
            TexelCopyTextureInfo {
                texture: &source,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            TexelCopyTextureInfo {
                texture: &frame.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            size,
        );
        renderer.queue.submit(Some(encoder.finish()));

        // 4. Present the frame (wgpu 31: `Queue::present` consumes the
        //    SurfaceTexture).
        renderer.queue.present(frame);
        self.frames = self.frames.wrapping_add(1);
        Ok(())
    }

    /// Sets the logical window size in CSS pixels.
    ///
    /// The drawing buffer is resized to `width * pixel_ratio` ×
    /// `height * pixel_ratio` physical pixels, the offscreen render target
    /// is resized to match, and the swapchain is reconfigured.
    pub fn set_size(&mut self, width: u32, height: u32) {
        let width = width.max(1);
        let height = height.max(1);
        self.config.width = width;
        self.config.height = height;
        if let Some(renderer) = &mut self.renderer {
            renderer.set_size(width, height);
        }
    }

    /// Sets the device pixel ratio.
    ///
    /// The drawing buffer and the offscreen render target are resized to
    /// `width * ratio` × `height * ratio`, and the swapchain is
    /// reconfigured.
    pub fn set_pixel_ratio(&mut self, ratio: f32) {
        let ratio = ratio.max(1e-6);
        self.config.pixel_ratio = Some(ratio);
        if let Some(renderer) = &mut self.renderer {
            renderer.set_pixel_ratio(ratio);
            // Keep the swapchain in sync with the new drawing-buffer size.
            renderer.config.width = renderer.drawing_buffer_width().max(1);
            renderer.config.height = renderer.drawing_buffer_height().max(1);
            if let Some(surface) = renderer.surface.as_ref() {
                let config = renderer.config.clone();
                surface.configure(&renderer.device.inner, &config);
            }
        }
    }

    /// Sets the clear colour and alpha (delegates to
    /// [`WebGpuRenderer::set_clear_color`]).
    pub fn set_clear_color(&mut self, color: Color, alpha: f32) {
        if let Some(renderer) = &mut self.renderer {
            renderer.set_clear_color(color, alpha);
        }
    }

    /// Sets whether to clear automatically before each render (delegates to
    /// [`WebGpuRenderer::set_auto_clear`]).
    pub fn set_auto_clear(&mut self, value: bool) {
        if let Some(renderer) = &mut self.renderer {
            renderer.set_auto_clear(value);
        }
    }

    /// Installs a per-frame callback invoked on
    /// [`winit::event::WindowEvent::RedrawRequested`].
    ///
    /// The callback typically calls [`WindowedRenderer::render_frame`] and
    /// then [`WindowedRenderer::request_redraw`] for continuous animation.
    /// Replaces any previously installed callback.
    pub fn set_frame_callback<F>(&mut self, callback: F)
    where
        F: FnMut(&mut WindowedRenderer) + Send + Sync + 'static,
    {
        self.frame_callback = Some(Box::new(callback));
    }

    /// Requests a redraw from the windowing system.
    ///
    /// This queues a [`winit::event::WindowEvent::RedrawRequested`] event,
    /// which invokes the installed frame callback (if any).
    pub fn request_redraw(&self) {
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }

    /// Makes the window visible.
    pub fn show(&self) {
        if let Some(window) = &self.window {
            window.set_visible(true);
        }
    }

    /// Hides the window.
    pub fn hide(&self) {
        if let Some(window) = &self.window {
            window.set_visible(false);
        }
    }

    /// Returns `true` when the window currently has keyboard focus.
    ///
    /// Returns `false` before the window is created.
    #[must_use]
    pub fn has_focus(&self) -> bool {
        self.window.as_ref().is_some_and(|window| window.has_focus())
    }

    /// Disposes the renderer, freeing GPU resources.
    ///
    /// The window and surface are dropped (the window closes when the last
    /// [`Arc`] reference is released). The renderer can be reused by
    /// calling [`WindowedRenderer::create_surfaces`] again.
    pub fn dispose(&mut self) {
        self.present_clear_frame();
        if let Some(renderer) = &mut self.renderer {
            renderer.dispose();
        }
        self.renderer = None;
        self.window = None;
        self.frames = 0;
    }

    /// Presents a cleared (unrendered) frame.
    ///
    /// D3D12 / WARP crashes when a *configured* swapchain is destroyed
    /// without ever being presented. This is a safety net so that dropping
    /// a [`WindowedRenderer`] that never rendered (or calling
    /// [`WindowedRenderer::dispose`] before the first frame) is safe.
    /// `get_current_texture` is best-effort: `Timeout` / `Occluded` /
    /// `Lost` / `Outdated` all skip the present.
    fn present_clear_frame(&mut self) {
        let Some(renderer) = &mut self.renderer else {
            return;
        };
        let Some(surface) = &renderer.surface else {
            return;
        };
        if let CurrentSurfaceTexture::Success(frame) = surface.get_current_texture() {
            renderer.queue.present(frame);
        }
    }

    /// Runs a winit event loop that drives `self` until the window is closed
    /// or an error occurs.
    ///
    /// The event loop uses [`ControlFlow::Poll`] (continuous). The window is
    /// created in `can_create_surfaces`; frame rendering is driven by the
    /// callback installed with [`WindowedRenderer::set_frame_callback`] (or
    /// by the application calling [`WindowedRenderer::request_redraw`]).
    ///
    /// # Errors
    ///
    /// Returns the first error encountered during surface creation or event
    /// handling, or the event loop's own result.
    pub fn run(self) -> Result<(), WindowedRendererError> {
        let event_loop = EventLoop::new().map_err(WindowedRendererError::from)?;
        event_loop.set_control_flow(ControlFlow::Poll);
        let error: Arc<Mutex<Option<WindowedRendererError>>> = Arc::new(Mutex::new(None));
        let runner = WindowedRunner {
            renderer: self,
            error: error.clone(),
        };
        let result = event_loop.run_app(Box::new(runner));
        if let Ok(mut guard) = error.lock() {
            if let Some(first) = guard.take() {
                return Err(first);
            }
        }
        result.map_err(WindowedRendererError::from)
    }

    /// Reconfigures the swapchain with the current configuration.
    fn reconfigure_surface(&mut self) -> Result<(), WindowedRendererError> {
        let renderer = self.renderer.as_mut().ok_or_else(|| {
            WindowedRendererError::InvalidState(
                "window not created; call create_surfaces first".to_string(),
            )
        })?;
        let surface = renderer.surface.as_ref().ok_or_else(|| {
            WindowedRendererError::InvalidState("surface is missing".to_string())
        })?;
        let config = renderer.config.clone();
        surface.configure(&renderer.device.inner, &config);
        Ok(())
    }

    /// Applies a physical-pixel resize from a `SurfaceResized` event.
    fn resize(&mut self, physical: winit::dpi::PhysicalSize<u32>) -> Result<(), WindowedRendererError> {
        let renderer = self.renderer.as_mut().ok_or_else(|| {
            WindowedRendererError::InvalidState(
                "window not created; call create_surfaces first".to_string(),
            )
        })?;
        let width = physical.width.max(1);
        let height = physical.height.max(1);
        let ratio = renderer.pixel_ratio.max(1e-6);
        // Keep the logical size in sync with the physical size so that
        // set_size / set_pixel_ratio round-trip consistently.
        let logical_width = (f64::from(width) / f64::from(ratio)).round().max(1.0) as u32;
        let logical_height = (f64::from(height) / f64::from(ratio)).round().max(1.0) as u32;
        renderer.width = logical_width;
        renderer.height = logical_height;
        renderer
            .render_target
            .resize(&renderer.device, width, height);
        renderer.config.width = width;
        renderer.config.height = height;
        if let Some(surface) = &renderer.surface {
            let config = renderer.config.clone();
            surface.configure(&renderer.device.inner, &config);
        }
        Ok(())
    }
}

impl Drop for WindowedRenderer {
    fn drop(&mut self) {
        // D3D12 / WARP crashes when a configured swapchain is destroyed
        // without ever being presented. Present a cleared frame as a
        // safety net so dropping a renderer that never rendered is safe.
        self.present_clear_frame();
    }
}

impl ApplicationHandler for WindowedRenderer {
    fn can_create_surfaces(&mut self, event_loop: &dyn ActiveEventLoop) {
        if let Err(error) = self.create_surfaces(event_loop) {
            log::error!("three-rs: failed to create window surfaces: {error}");
            event_loop.exit();
        }
    }

    fn window_event(
        &mut self,
        event_loop: &dyn ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        if let Err(error) = self.handle_window_event(event_loop, window_id, event) {
            log::error!("three-rs: window event failed: {error}");
            event_loop.exit();
        }
    }
}

/// The `ApplicationHandler` used by [`WindowedRenderer::run`].
///
/// It delegates to [`WindowedRenderer::create_surfaces`] and
/// [`WindowedRenderer::handle_window_event`] and captures the first error
/// so that `run` can return it.
struct WindowedRunner {
    renderer: WindowedRenderer,
    error: Arc<Mutex<Option<WindowedRendererError>>>,
}

impl ApplicationHandler for WindowedRunner {
    fn can_create_surfaces(&mut self, event_loop: &dyn ActiveEventLoop) {
        if let Err(error) = self.renderer.create_surfaces(event_loop) {
            if let Ok(mut guard) = self.error.lock() {
                *guard = Some(error);
            }
            event_loop.exit();
        }
    }

    fn window_event(
        &mut self,
        event_loop: &dyn ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        if let Err(error) = self.renderer.handle_window_event(event_loop, window_id, event) {
            if let Ok(mut guard) = self.error.lock() {
                *guard = Some(error);
            }
            event_loop.exit();
        }
    }
}

/// Requests a wgpu adapter compatible with `surface`.
///
/// The first attempt uses the requested power preference; the second forces
/// a software fallback adapter (D3D12 WARP, Vulkan `llvmpipe` / `lavapipe`).
fn request_adapter_for_surface(
    instance: &wgpu::Instance,
    surface: &Surface<'_>,
    power_preference: wgpu::PowerPreference,
) -> Result<wgpu::Adapter, WindowedRendererError> {
    let options = wgpu::RequestAdapterOptions {
        power_preference,
        force_fallback_adapter: false,
        compatible_surface: Some(surface),
        apply_limit_buckets: false,
    };
    if let Ok(adapter) = pollster::block_on(instance.request_adapter(&options)) {
        return Ok(adapter);
    }
    let options = wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::LowPower,
        force_fallback_adapter: true,
        compatible_surface: Some(surface),
        apply_limit_buckets: false,
    };
    if let Ok(adapter) = pollster::block_on(instance.request_adapter(&options)) {
        return Ok(adapter);
    }
    Err(WindowedRendererError::NotSupported(
        "no graphics adapter is compatible with the window surface".to_string(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};
    use three_core::{CameraHandle, ObjectHandle, Scene};
    use three_geometries::{Attribute, BufferGeometry};
    use three_materials::{MeshBasicMaterial, MeshBasicMaterialParameters};
    use winit::dpi::PhysicalSize;

    /// The outcome of a phase body: either a value or a captured panic.
    ///
    /// Panics are caught *inside* the winit event-loop callback (so the event
    /// loop exits cleanly and the process does not leak) and re-raised
    /// outside the loop with [`std::panic::resume_unwind`].
    type PhaseOutcome<T> = Result<T, Box<dyn std::any::Any + Send>>;

    /// Runs `body` inside a real winit event loop with a [`WindowedRenderer`].
    ///
    /// Returns `None` when the platform cannot create an event loop or a
    /// window (headless CI without a display server). The body runs inside
    /// `can_create_surfaces`, after the window / surface / device have been
    /// created, and the event loop exits immediately afterwards. A panic in
    /// the body is re-raised outside the event loop.
    ///
    /// On Windows and Linux the event loop is created with
    /// [`EventLoopBuilderExtWindows::with_any_thread`] /
    /// `EventLoopBuilderExtX11::with_any_thread` so that it can run on
    /// a libtest worker thread (the Rust test harness does not run tests on
    /// the process main thread). On a headless CI runner `build()` returns
    /// `Err` (no display server) and the phase skips.
    fn with_renderer<T, F>(config: WindowedRendererConfig, body: F) -> Option<T>
    where
        T: Send + 'static,
        F: FnOnce(&mut WindowedRenderer, &dyn ActiveEventLoop) -> T + Send + 'static,
    {
        let mut builder = EventLoop::builder();
        #[cfg(windows)]
        {
            use winit::platform::windows::EventLoopBuilderExtWindows;
            let _ = builder.with_any_thread(true);
        }
        #[cfg(target_os = "linux")]
        {
            // winit panics when the event loop is created off the main
            // thread; the libtest harness runs tests on worker threads.
            // With `any_thread` set, a headless runner (no DISPLAY) makes
            // `build()` return Err instead, and the phase skips cleanly.
            use winit::platform::x11::EventLoopBuilderExtX11;
            let _ = builder.with_any_thread(true);
        }
        let event_loop = builder.build().ok()?;
        event_loop.set_control_flow(ControlFlow::Poll);
        let renderer = WindowedRenderer::new(config);
        let outcome: Arc<Mutex<Option<PhaseOutcome<T>>>> = Arc::new(Mutex::new(None));
        let harness = TestHarness {
            renderer,
            body: Some(body),
            outcome: outcome.clone(),
        };
        let _ = event_loop.run_app(Box::new(harness));
        match outcome.lock().ok()?.take() {
            Some(Ok(value)) => Some(value),
            Some(Err(panic)) => std::panic::resume_unwind(panic),
            None => None,
        }
    }

    /// Test harness: creates the renderer, runs the body once, exits.
    struct TestHarness<T, F>
    where
        T: Send + 'static,
        F: FnOnce(&mut WindowedRenderer, &dyn ActiveEventLoop) -> T + Send + 'static,
    {
        renderer: WindowedRenderer,
        body: Option<F>,
        outcome: Arc<Mutex<Option<PhaseOutcome<T>>>>,
    }

    impl<T, F> ApplicationHandler for TestHarness<T, F>
    where
        T: Send + 'static,
        F: FnOnce(&mut WindowedRenderer, &dyn ActiveEventLoop) -> T + Send + 'static,
    {
        fn can_create_surfaces(&mut self, event_loop: &dyn ActiveEventLoop) {
            if let Err(error) = self.renderer.create_surfaces(event_loop) {
                log::error!("test window creation failed: {error}");
                event_loop.exit();
                return;
            }
            if let Some(body) = self.body.take() {
                // Catch panics here so the event loop can exit cleanly; the
                // panic is re-raised outside the loop by `with_renderer`.
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    body(&mut self.renderer, event_loop)
                }));
                if let Ok(mut guard) = self.outcome.lock() {
                    *guard = Some(outcome);
                }
            }
            event_loop.exit();
        }

        fn window_event(
            &mut self,
            _event_loop: &dyn ActiveEventLoop,
            _window_id: WindowId,
            _event: WindowEvent,
        ) {
        }
    }

    /// Builds a scene with a single triangle facing +Z (mirrors the
    /// renderer tests).
    fn build_test_scene() -> (Scene, CameraHandle) {
        let mut scene = Scene::new();
        let mut geometry = BufferGeometry::new();
        geometry.set_attribute(
            "position",
            Attribute::v3(vec![
                [-0.5, -0.5, 0.0],
                [0.5, -0.5, 0.0],
                [0.0, 0.5, 0.0],
            ]),
        );
        geometry.set_attribute(
            "normal",
            Attribute::v3(vec![[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
        );
        geometry.compute_bounding_sphere();
        let geometry_handle = scene.world.insert_geometry(geometry);
        let material = MeshBasicMaterial::new(MeshBasicMaterialParameters {
            color: Color::new_hex(0x00_ff_00),
            ..Default::default()
        });
        let material_handle = scene.world.insert_material(material);
        let mesh_handle = scene.create_mesh(geometry_handle, material_handle);
        scene.add(mesh_handle);
        scene.set_position(mesh_handle, 0.0, 0.0, 0.0);
        let camera_handle = scene.create_camera();
        scene.add(camera_handle);
        {
            let camera = scene.world.camera_mut(camera_handle).unwrap();
            camera.kind = three_core::CameraKind::Perspective { fov: 60.0, aspect: 1.0 };
            camera.near = 0.1;
            camera.far = 100.0;
            camera.update_projection_matrix();
        }
        let object_handle: ObjectHandle = camera_handle.into();
        scene.set_position(object_handle, 0.0, 0.0, 3.0);
        scene.update_matrix_world(true);
        let matrix_world = scene.world.object(object_handle).unwrap().matrix_world;
        scene
            .world
            .camera_mut(camera_handle)
            .unwrap()
            .update_matrix_world_inverse(&matrix_world);
        (scene, camera_handle)
    }

    // ---- config / construction (no window required) ----

    #[test]
    fn test_windowed_config_default() {
        let config = WindowedRendererConfig::default();
        assert_eq!(config.title, DEFAULT_WINDOW_TITLE);
        assert_eq!(config.width, DEFAULT_WINDOW_WIDTH);
        assert_eq!(config.height, DEFAULT_WINDOW_HEIGHT);
        assert!(config.resizable);
        assert!(config.visible);
        assert_eq!(config.pixel_ratio, None);
        assert_eq!(config.present_mode, wgpu::PresentMode::Fifo);
        assert_eq!(config.msaa_samples, 4);
        assert_eq!(config.backends, wgpu::Backends::all());
        assert_eq!(
            config.power_preference,
            wgpu::PowerPreference::HighPerformance
        );
    }

    #[test]
    fn test_windowed_config_resolvers_clamp() {
        let config = WindowedRendererConfig {
            width: 0,
            height: 0,
            pixel_ratio: Some(0.0),
            ..Default::default()
        };
        assert_eq!(config.resolved_width(), 1);
        assert_eq!(config.resolved_height(), 1);
        assert_eq!(config.resolved_pixel_ratio(), 1e-6);
        let auto = WindowedRendererConfig::default();
        assert_eq!(auto.resolved_pixel_ratio(), 1.0);
    }

    #[test]
    fn test_windowed_renderer_new_is_not_ready() {
        let mut renderer = WindowedRenderer::new(WindowedRendererConfig::default());
        assert!(!renderer.is_ready());
        assert!(renderer.window().is_none());
        assert!(renderer.surface().is_none());
        assert!(renderer.surface_config().is_none());
        assert!(renderer.renderer().is_none());
        assert!(renderer.renderer_mut().is_none());
        assert_eq!(renderer.size(), (DEFAULT_WINDOW_WIDTH, DEFAULT_WINDOW_HEIGHT));
        assert_eq!(renderer.pixel_ratio(), 1.0);
        assert_eq!(renderer.frames_rendered(), 0);
        assert!(!renderer.is_close_requested());
        assert!(!renderer.has_focus());
        // Disposing a non-ready renderer is a no-op.
        renderer.dispose();
        assert!(!renderer.is_ready());
    }

    #[test]
    fn test_windowed_renderer_debug() {
        let renderer = WindowedRenderer::new(WindowedRendererConfig::default());
        let debug = format!("{renderer:?}");
        assert!(debug.contains("WindowedRenderer"));
        assert!(debug.contains("is_ready"));
    }

    #[test]
    fn test_windowed_renderer_render_before_ready_errors() {
        let mut renderer = WindowedRenderer::new(WindowedRendererConfig::default());
        let (scene, camera_handle) = build_test_scene();
        let camera = scene.camera(camera_handle);
        let result = renderer.render_frame(&scene, camera);
        assert!(matches!(result, Err(WindowedRendererError::InvalidState(_))));
    }

    #[test]
    fn test_windowed_renderer_set_size_before_ready() {
        let mut renderer = WindowedRenderer::new(WindowedRendererConfig::default());
        renderer.set_size(640, 480);
        assert_eq!(renderer.size(), (640, 480));
        assert_eq!(renderer.config().width, 640);
        assert_eq!(renderer.config().height, 480);
        renderer.set_pixel_ratio(2.0);
        assert_eq!(renderer.pixel_ratio(), 2.0);
        assert_eq!(renderer.config().pixel_ratio, Some(2.0));
        // Zero is clamped to 1.
        renderer.set_size(0, 0);
        assert_eq!(renderer.size(), (1, 1));
    }

    #[test]
    fn test_windowed_renderer_delegators_before_ready() {
        let mut renderer = WindowedRenderer::new(WindowedRendererConfig::default());
        // These must not panic before the window exists.
        renderer.set_clear_color(Color::new_hex(0xff_00_00), 0.5);
        renderer.set_auto_clear(false);
        renderer.request_redraw();
        renderer.show();
        renderer.hide();
        renderer.set_frame_callback(|_| {});
        renderer.dispose();
    }

    #[test]
    fn test_shared_window_is_send_sync() {
        // The surface is Send + Sync and the renderer keeps an Arc<dyn Window>;
        // verify the handle producer is Send + Sync (required by wgpu).
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<SharedWindow>();
    }

    // ---- acceptance tests (real window; skipped on headless CI) ----
    //
    // winit permits only ONE event loop per process (on Windows it also
    // must be created with `with_any_thread` to run on a libtest worker
    // thread). Each acceptance test therefore re-executes the test binary
    // with a phase selector so that `window_create`, `window_resize` and
    // `window_render` each get a fresh process with a fresh event loop.

    /// Runs a window acceptance phase in an isolated subprocess.
    fn run_window_phase(phase: &'static str) {
        let exe = std::env::current_exe().expect("current test executable");
        let output = std::process::Command::new(exe)
            .args([
                "--exact",
                "windowed::tests::window_phase_runner",
                "--nocapture",
            ])
            .env("THREE_RS_WINDOW_PHASE", phase)
            .output()
            .expect("spawn test binary");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "window phase `{phase}` failed\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}"
        );
    }

    #[test]
    fn window_create() {
        run_window_phase("create");
    }

    #[test]
    fn window_resize() {
        run_window_phase("resize");
    }

    #[test]
    fn window_render() {
        run_window_phase("render");
    }

    /// The subprocess entry point: runs exactly one acceptance phase.
    ///
    /// When run under the normal test harness (no `THREE_RS_WINDOW_PHASE`)
    /// this is a no-op.
    #[test]
    fn window_phase_runner() {
        let Ok(phase) = std::env::var("THREE_RS_WINDOW_PHASE") else {
            return;
        };
        match phase.as_str() {
            "create" => phase_create(),
            "resize" => phase_resize(),
            "render" => phase_render(),
            other => panic!("unknown window phase `{other}`"),
        }
    }

    /// A small report returned from the `create` phase body.
    struct WindowReport {
        size: (u32, u32),
        physical: (u32, u32),
        resizable: bool,
        title: String,
        frames: u64,
        msaa: u32,
        format: wgpu::TextureFormat,
    }

    fn phase_create() {
        let config = WindowedRendererConfig {
            title: "three-rs window_create".into(),
            width: 320,
            height: 200,
            visible: false,
            pixel_ratio: Some(1.0),
            ..Default::default()
        };
        let Some(report) = with_renderer(config, |renderer, _event_loop| {
            assert!(
                renderer.is_ready(),
                "renderer must be ready after can_create_surfaces"
            );
            // Present one frame so the swapchain is not destroyed while it
            // still holds an acquired buffer (D3D12/WARP requires the
            // swapchain to be presented before the device is dropped).
            {
                let (scene, camera_handle) = build_test_scene();
                let camera = scene.camera(camera_handle);
                renderer.render_frame(&scene, camera).expect("create-phase render");
            }
            let window = renderer.window().expect("window must exist");
            assert_eq!(window.title(), "three-rs window_create");
            assert!(window.is_resizable());
            assert_eq!(window.surface_size(), PhysicalSize::new(320, 200));
            assert!(renderer.surface().is_some(), "surface must exist");
            let surface_config = renderer.surface_config().expect("surface config");
            assert_eq!(surface_config.width, 320);
            assert_eq!(surface_config.height, 200);
            assert!(
                surface_config.usage.contains(TextureUsages::COPY_DST),
                "swapchain must allow the present blit"
            );
            let inner = renderer.renderer().expect("inner renderer");
            assert_eq!(inner.width, 320);
            assert_eq!(inner.height, 200);
            assert_eq!(inner.pixel_ratio, 1.0);
            assert_eq!(inner.render_target.width, 320);
            assert_eq!(inner.render_target.height, 200);
            assert_eq!(inner.msaa.samples, 4);
            assert_eq!(renderer.size(), (320, 200));
            assert_eq!(renderer.frames_rendered(), 1);
            let physical = window.surface_size();
            WindowReport {
                size: renderer.size(),
                physical: (physical.width, physical.height),
                resizable: window.is_resizable(),
                title: window.title(),
                frames: renderer.frames_rendered(),
                msaa: inner.msaa.samples,
                format: surface_config.format,
            }
        }) else {
            eprintln!("SKIP window_create: no display server available");
            return;
        };
        assert_eq!(report.size, (320, 200));
        assert_eq!(report.physical, (320, 200));
        assert!(report.resizable);
        assert_eq!(report.title, "three-rs window_create");
        assert_eq!(report.frames, 1);
        assert_eq!(report.msaa, 4);
        // The swapchain format must be a renderable 8-bit colour format.
        assert!(matches!(
            report.format,
            wgpu::TextureFormat::Rgba8Unorm
                | wgpu::TextureFormat::Rgba8UnormSrgb
                | wgpu::TextureFormat::Bgra8Unorm
                | wgpu::TextureFormat::Bgra8UnormSrgb
        ));
    }

    fn phase_resize() {
        let config = WindowedRendererConfig {
            width: 320,
            height: 200,
            visible: false,
            pixel_ratio: Some(1.0),
            ..Default::default()
        };
        let Some(()) = with_renderer(config, |renderer, event_loop| {
            assert_eq!(renderer.size(), (320, 200));

            // Resize through the public API (logical pixels).
            renderer.set_size(640, 480);
            assert_eq!(renderer.size(), (640, 480));
            let inner = renderer.renderer().expect("inner");
            assert_eq!(inner.width, 640);
            assert_eq!(inner.height, 480);
            assert_eq!(inner.render_target.width, 640);
            assert_eq!(inner.render_target.height, 480);
            assert_eq!(inner.config.width, 640);
            assert_eq!(inner.config.height, 480);

            // Resize through a synthetic SurfaceResized event (physical pixels).
            let window = renderer.window().expect("window");
            let window_id = window.id();
            renderer
                .handle_window_event(
                    event_loop,
                    window_id,
                    WindowEvent::SurfaceResized(PhysicalSize::new(800, 600)),
                )
                .expect("surface resized");
            let surface_config = renderer.surface_config().expect("surface config");
            assert_eq!(surface_config.width, 800);
            assert_eq!(surface_config.height, 600);
            let inner = renderer.renderer().expect("inner");
            assert_eq!(inner.render_target.width, 800);
            assert_eq!(inner.render_target.height, 600);
            assert_eq!(inner.width, 800);
            assert_eq!(inner.height, 600);

            // Zero-sized resizes are ignored.
            renderer
                .handle_window_event(
                    event_loop,
                    window_id,
                    WindowEvent::SurfaceResized(PhysicalSize::new(0, 0)),
                )
                .expect("zero resize ignored");
            assert_eq!(renderer.surface_config().expect("surface config").width, 800);

            // Events from other windows are ignored.
            renderer
                .handle_window_event(
                    event_loop,
                    WindowId::from_raw(999_999),
                    WindowEvent::SurfaceResized(PhysicalSize::new(10, 10)),
                )
                .expect("foreign window event ignored");
            assert_eq!(renderer.surface_config().expect("surface config").width, 800);

            // ScaleFactorChanged updates the pixel ratio.
            let surface_size = Arc::new(Mutex::new(PhysicalSize::new(800u32, 600u32)));
            renderer
                .handle_window_event(
                    event_loop,
                    window_id,
                    WindowEvent::ScaleFactorChanged {
                        scale_factor: 2.0,
                        surface_size_writer: winit::event::SurfaceSizeWriter::new(
                            Arc::downgrade(&surface_size),
                        ),
                    },
                )
                .expect("scale factor changed");
            assert_eq!(renderer.pixel_ratio(), 2.0);
        }) else {
            eprintln!("SKIP window_resize: no display server available");
            return;
        };
    }

    fn phase_render() {
        let config = WindowedRendererConfig {
            width: 64,
            height: 64,
            visible: false,
            pixel_ratio: Some(1.0),
            msaa_samples: 4,
            ..Default::default()
        };
        let Some(()) = with_renderer(config, |renderer, event_loop| {
            let (scene, camera_handle) = build_test_scene();
            // The scene is shared with the frame callback through an Arc
            // (Scene is not Clone).
            let scene = Arc::new(scene);

            // Render one frame inside a validation error scope: a broken
            // present blit (wrong usage / format / size) is a wgpu
            // validation error and fails the test. The scope is created in
            // an inner block so the immutable device borrow ends before the
            // mutable render_frame call.
            let scope = {
                let device = &renderer.renderer().expect("inner").device;
                device.push_error_scope(wgpu::wgt::error::ErrorFilter::Validation)
            };
            {
                let camera = scene.camera(camera_handle);
                renderer.render_frame(&scene, camera).expect("render_frame");
            }
            let error = pollster::block_on(scope.pop());
            assert!(
                error.is_none(),
                "wgpu validation error during render_frame: {error:?}"
            );
            assert_eq!(renderer.frames_rendered(), 1);

            // The offscreen render target must contain the triangle.
            let pixels = renderer
                .renderer_mut()
                .expect("inner")
                .read_pixels()
                .expect("read_pixels");
            assert!(!pixels.is_empty());
            let blank = pixels.chunks_exact(4).all(|pixel| {
                pixel[0] == 0 && pixel[1] == 0 && pixel[2] == 0 && pixel[3] == 0
            });
            assert!(!blank, "rendered frame must not be blank");

            // Render a second frame to exercise the swapchain acquire path
            // twice (the swapchain has a finite number of buffers).
            {
                let camera = scene.camera(camera_handle);
                renderer.render_frame(&scene, camera).expect("render_frame 2");
            }
            assert_eq!(renderer.frames_rendered(), 2);
            // `info.calls` is the total render-call count since creation
            // (`info.render.calls` is the per-frame count, reset each frame).
            assert!(renderer.renderer().expect("inner").info.calls >= 2);

            // The frame callback fires on RedrawRequested.
            let fired = Arc::new(AtomicU32::new(0));
            let fired_clone = fired.clone();
            let scene_for_callback = scene.clone();
            renderer.set_frame_callback(move |windowed| {
                fired_clone.fetch_add(1, Ordering::Relaxed);
                let camera = scene_for_callback.camera(camera_handle);
                let _ = windowed.render_frame(&scene_for_callback, camera);
            });
            let window = renderer.window().expect("window");
            let window_id = window.id();
            renderer
                .handle_window_event(event_loop, window_id, WindowEvent::RedrawRequested)
                .expect("redraw requested");
            assert_eq!(fired.load(Ordering::Relaxed), 1);
            assert_eq!(renderer.frames_rendered(), 3);
        }) else {
            eprintln!("SKIP window_render: no display server available");
            return;
        };
    }
}
