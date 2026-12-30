//! Headless (offscreen) rendering for `three-wgpu`.
//!
//! Creates a GPU device **without a window, surface or event loop**, renders
//! into an offscreen texture, and reads the pixels back as a [`Frame`] that
//! can be exported as PNG. This is the native equivalent of Three.js r188's
//! worker-based offscreen rendering.
//!
//! # Upstream parity
//!
//! * `examples/jsm/offscreen/offscreen.js` — a worker receives
//!   `{ drawingSurface, width, height, pixelRatio, path }` and calls
//!   `init(...)`. [`HeadlessDevice`] is the native equivalent of the
//!   `OffscreenCanvas` drawing surface: no DOM, no `requestAnimationFrame`,
//!   no image decode (`scene.js` loads a matcap JPEG; the native path reads
//!   pixels back instead).
//! * `examples/jsm/offscreen/scene.js` — `PerspectiveCamera(40, w/h, 1, 1000)`
//!   at `z = 200`, `Fog(0x444466, 100, 400)`, `Color(0x444466)` background,
//!   100 `MeshMatcapMaterial` icosahedra (`IcosahedronGeometry(5, 8)`), and
//!   `WebGLRenderer({ antialias: true, canvas })`.
//!   The `antialias: true` → 4× MSAA default is mirrored by
//!   [`resolve_samples`] and [`TriangleSpec::with_samples`].
//! * `src/renderers/common/Renderer.js` — `autoClear = true`, clear alpha
//!   `alphaClear = alpha === true ? 0 : 1`, and the MSAA rule
//!   `_samples = samples || (antialias === true ? 4 : 0)` (ported 1:1 as
//!   [`resolve_samples`]). [`Frame::is_blank`] implements the "is the
//!   framebuffer still the clear color?" check that the visual-parity harness
//!   uses to reject empty captures (CONTRACTS.md §14.4).
//!
//! # Determinism
//!
//! [`render_triangle`] is fully deterministic: the same [`TriangleSpec`] on
//! the same adapter produces byte-identical [`Frame::rgba`] buffers and
//! byte-identical PNGs. There is no animation, no time uniform and no random
//! number generator in the render path.
//!
//! # Example
//!
//! ```no_run
//! use three_wgpu::headless::{HeadlessDevice, TriangleSpec, HEADLESS_BACKENDS};
//!
//! fn main() -> Result<(), three_wgpu::RendererError> {
//!     let headless = HeadlessDevice::new_sync(HEADLESS_BACKENDS)?;
//!     let frame = headless.render_triangle(&TriangleSpec::new(64, 64))?;
//!     assert!(!frame.is_blank(0));
//!     std::fs::write("frame.png", frame.to_png()?)?;
//!     Ok(())
//! }
//! ```

use std::borrow::Cow;
use std::collections::HashSet;
use std::sync::mpsc;
use web_time::{SystemTime, UNIX_EPOCH};

use wgpu::util::{BufferInitDescriptor, DeviceExt};
use wgpu::{
    Adapter, AdapterInfo, Backends, BindGroupDescriptor, BindGroupEntry, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingType, Buffer, BufferBindingType, BufferDescriptor, BufferUsages,
    Color, ColorTargetState, ColorWrites, CommandEncoderDescriptor, CompareFunction,
    DepthBiasState, DepthStencilState, Device, DeviceDescriptor, Extent3d, FragmentState,
    FrontFace, Instance, InstanceDescriptor, LoadOp, MapMode, MultisampleState, Operations,
    Origin3d, PipelineLayoutDescriptor, PollType, PolygonMode, PowerPreference, PrimitiveState,
    PrimitiveTopology, Queue, QueueDescriptor, RenderPassColorAttachment,
    RenderPassDepthStencilAttachment, RenderPassDescriptor, RenderPipelineDescriptor,
    RequestAdapterOptions, ShaderModuleDescriptor, ShaderSource, ShaderStages, StencilState,
    StoreOp, TexelCopyBufferInfo, TexelCopyBufferLayout, TexelCopyTextureInfo, TextureAspect,
    TextureDescriptor, TextureDimension, TextureFormat, TextureFormatFeatureFlags, TextureUsages,
    TextureViewDescriptor, VertexState,
};

use crate::RendererError;

/// Backends attempted by the headless device, in order of preference.
///
/// CONTRACTS.md §14.4: `Backends::VULKAN | Backends::DX12 | Backends::METAL`,
/// with an automatic `Backends::GL` (llvmpipe / lavapipe / ANGLE) fallback
/// when no primary adapter can be created.
pub const HEADLESS_BACKENDS: Backends = Backends::from_bits_retain(
    Backends::VULKAN.bits() | Backends::DX12.bits() | Backends::METAL.bits(),
);

/// A GPU [`Device`], its [`Queue`] and the [`Adapter`] that created them,
/// obtained **without a window, surface or event loop**.
///
/// This is the native equivalent of the `OffscreenCanvas` drawing surface used
/// by `examples/jsm/offscreen/offscreen.js`: the worker receives a
/// `drawingSurface` and renders into it; here the "surface" is an offscreen
/// texture that is read back into a [`Frame`].
///
/// The struct owns the wgpu handles, so dropping it releases the device.
/// Clone shares the underlying GPU resources (wgpu handles are ref-counted).
#[derive(Clone, Debug)]
pub struct HeadlessDevice {
    /// The logical GPU device.
    pub device: Device,
    /// The default queue of [`device`](Self::device).
    pub queue: Queue,
    /// The physical adapter the device was created from.
    pub adapter: Adapter,
}

impl HeadlessDevice {
    /// Creates a headless device asynchronously.
    ///
    /// Adapter selection (CONTRACTS.md §14.4), in order:
    /// 1. a hardware adapter on `backends` with `PowerPreference::LowPower`;
    /// 2. the software fallback adapter (D3D12 WARP, Vulkan llvmpipe/lavapipe);
    /// 3. an OpenGL adapter (`Backends::GL`) as a last resort.
    ///
    /// The device is requested with the default feature set and default
    /// limits — enough for offscreen RGBA8 rendering and MSAA.
    ///
    /// # Errors
    ///
    /// Returns [`RendererError::NotSupported`] when no adapter can be created
    /// for any of the three strategies, and [`RendererError::Wgpu`] when the
    /// device request fails.
    pub async fn new(backends: Backends) -> Result<Self, RendererError> {
        let instance = Instance::new(InstanceDescriptor {
            backends,
            ..InstanceDescriptor::new_without_display_handle()
        });
        let adapter = request_adapter(&instance, backends).await?;
        let (device, queue) = adapter
            .request_device(&DeviceDescriptor {
                label: Some("three-rs headless device"),
                default_queue: QueueDescriptor {
                    label: Some("three-rs headless queue"),
                },
                ..DeviceDescriptor::default()
            })
            .await
            .map_err(RendererError::Wgpu)?;
        let info = adapter.get_info();
        log::debug!(
            "three-rs headless device: adapter \"{}\" (backend {:?}, device type {:?}, driver \"{}\")",
            info.name,
            info.backend,
            info.device_type,
            info.driver
        );
        Ok(Self {
            device,
            queue,
            adapter,
        })
    }

    /// Synchronous wrapper around [`HeadlessDevice::new`] driven by `pollster`.
    ///
    /// # Panics
    ///
    /// Panics when called from within an async runtime: `pollster` cannot
    /// block a thread that is already being driven by an executor. Use
    /// [`HeadlessDevice::new`] and `.await` it instead.
    pub fn new_sync(backends: Backends) -> Result<Self, RendererError> {
        pollster::block_on(Self::new(backends))
    }

    /// Creates a headless device by trying each compiled-in backend in order:
    /// Vulkan, D3D12, OpenGL, Metal.
    ///
    /// This is the most robust entry point for headless CI: a machine with no
    /// Vulkan driver but a working D3D12 (or GL) still gets a device. The
    /// per-backend `GL` fallback inside [`HeadlessDevice::new`] is kept as a
    /// second safety net.
    ///
    /// # Errors
    ///
    /// [`RendererError::NotSupported`] when no backend yields a device.
    pub fn new_auto() -> Result<Self, RendererError> {
        let mut last_error = None;
        for backends in [
            Backends::VULKAN,
            Backends::DX12,
            Backends::GL,
            Backends::METAL,
        ] {
            match Self::new_sync(backends) {
                Ok(device) => return Ok(device),
                Err(error) => {
                    log::debug!("three-rs headless: backend {backends:?} failed: {error}");
                    last_error = Some(error);
                }
            }
        }
        Err(last_error.unwrap_or_else(|| {
            RendererError::NotSupported("no headless backend available".to_owned())
        }))
    }

    /// Returns information about the adapter (name, backend, driver, ...).
    ///
    /// Mirrors `adapter.getInfo()` from the WebGPU spec.
    #[must_use]
    pub fn info(&self) -> AdapterInfo {
        self.adapter.get_info()
    }

    /// Renders a solid triangle into an offscreen target and reads it back.
    ///
    /// Convenience wrapper around [`render_triangle`]; see there for the
    /// determinism guarantee and the error behaviour.
    ///
    /// # Errors
    ///
    /// Propagates every error of [`render_triangle`].
    pub fn render_triangle(&self, spec: &TriangleSpec) -> Result<Frame, RendererError> {
        render_triangle(&self.device, &self.queue, &self.adapter, spec)
    }
}

/// Selects an adapter for a headless instance, with fallbacks.
///
/// 1. hardware adapter on the instance's backends (`PowerPreference::LowPower`);
/// 2. the forced software fallback adapter (WARP / llvmpipe / lavapipe);
/// 3. a fresh `Backends::GL` instance (llvmpipe / lavapipe / ANGLE).
///
/// # Errors
///
/// [`RendererError::NotSupported`] when all three strategies fail.
async fn request_adapter(
    instance: &Instance,
    backends: Backends,
) -> Result<Adapter, RendererError> {
    if let Ok(adapter) = instance.request_adapter(&adapter_options(false)).await {
        return Ok(adapter);
    }
    if let Ok(adapter) = instance.request_adapter(&adapter_options(true)).await {
        return Ok(adapter);
    }
    if !backends.contains(Backends::GL) {
        let gl_instance = Instance::new(InstanceDescriptor {
            backends: Backends::GL,
            ..InstanceDescriptor::new_without_display_handle()
        });
        if let Ok(adapter) = gl_instance.request_adapter(&adapter_options(false)).await {
            return Ok(adapter);
        }
    }
    Err(RendererError::NotSupported(format!(
        "no headless adapter for backends {backends:?} (tried hardware, software fallback and GL)"
    )))
}

/// Builds the [`RequestAdapterOptions`] used by the headless device.
///
/// `PowerPreference::LowPower` per CONTRACTS.md §14.4 (offscreen rendering
/// should not steal the discrete GPU), no compatible surface (there is no
/// window), no limit bucketing (we are trusted native code).
fn adapter_options(force_fallback_adapter: bool) -> RequestAdapterOptions<'static, 'static> {
    RequestAdapterOptions {
        power_preference: PowerPreference::LowPower,
        force_fallback_adapter,
        compatible_surface: None,
        apply_limit_buckets: false,
    }
}

/// A single RGBA8 frame read back from an offscreen render target.
///
/// `rgba` is tightly packed, row-major, top-to-bottom (the wgpu / D3D / Metal
/// texture convention), one `[r, g, b, a]` quad per pixel — exactly the layout
/// [`Frame::to_png`] expects. Note that WebGL's `readPixels` (and therefore
/// Three.js `readRenderTargetPixels`) is bottom-to-top; consumers porting
/// pixel comparisons from WebGL must flip the rows. `timestamp_ns` is the
/// Unix-epoch nanosecond timestamp of the readback (see
/// [`Frame::timestamp_now`]).
///
/// The [`Default`] implementation is an empty 0×0 frame with a zero
/// timestamp (all fields are zero-defaultable, so it is derived).
///
/// ```
/// use three_wgpu::headless::Frame;
///
/// let frame = Frame::new(2, 2, vec![
///     255, 0, 0, 255,   0, 255, 0, 255,
///     0, 0, 255, 255,   255, 255, 0, 255,
/// ]).unwrap();
/// assert_eq!(frame.width, 2);
/// assert_eq!(frame.pixel(0, 0), Some([255, 0, 0, 255]));
/// assert_eq!(frame.unique_colors(), 4);
/// ```
#[derive(Clone, Default)]
pub struct Frame {
    /// Framebuffer width in pixels.
    pub width: u32,
    /// Framebuffer height in pixels.
    pub height: u32,
    /// Tightly packed RGBA8 pixels (`width * height * 4` bytes).
    pub rgba: Vec<u8>,
    /// Unix-epoch nanosecond timestamp of the readback.
    pub timestamp_ns: u128,
}

/// Process-wide pool of reusable readback buffers. Reusing an already-touched
/// `Vec` avoids re-faulting ~8 MB of freshly zeroed OS pages on every
/// `capture_frame` call (the dominant cost of 1080p frame pacing).
fn frame_buffer_pool() -> &'static std::sync::Mutex<Vec<Vec<u8>>> {
    static POOL: std::sync::OnceLock<std::sync::Mutex<Vec<Vec<u8>>>> =
        std::sync::OnceLock::new();
    POOL.get_or_init(|| std::sync::Mutex::new(Vec::new()))
}

/// Pops a reusable readback buffer from the frame pool, or an empty `Vec` when
/// the pool is empty.
pub(crate) fn acquire_frame_buffer() -> Vec<u8> {
    frame_buffer_pool()
        .lock()
        .ok()
        .and_then(|mut pool| pool.pop())
        .unwrap_or_default()
}

const FRAME_POOL_MAX_BUFFERS: usize = 4;

impl Drop for Frame {
    fn drop(&mut self) {
        let buffer = std::mem::take(&mut self.rgba);
        if buffer.capacity() < 256 * 1024 {
            return;
        }
        if let Ok(mut pool) = frame_buffer_pool().lock()
            && pool.len() < FRAME_POOL_MAX_BUFFERS
        {
            pool.push(buffer);
        }
    }
}

impl Frame {
    /// Constructs a frame, validating that `rgba` holds exactly
    /// `width * height * 4` bytes.
    ///
    /// `timestamp_ns` is set to [`Frame::timestamp_now`].
    ///
    /// # Errors
    ///
    /// [`RendererError::NotSupported`] when the buffer size does not match the
    /// dimensions.
    pub fn new(width: u32, height: u32, rgba: Vec<u8>) -> Result<Self, RendererError> {
        let expected = (width as u128) * (height as u128) * 4;
        if rgba.len() as u128 != expected {
            return Err(RendererError::NotSupported(format!(
                "frame buffer size mismatch: got {} bytes, expected {expected} for {width}x{height}",
                rgba.len()
            )));
        }
        Ok(Self {
            width,
            height,
            rgba,
            timestamp_ns: Self::timestamp_now(),
        })
    }

    /// Returns the current Unix-epoch timestamp in nanoseconds.
    ///
    /// Returns `0` if the system clock is before the epoch.
    #[must_use]
    pub fn timestamp_now() -> u128 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos())
    }

    /// Returns `true` when the frame has no pixels (zero width, zero height or
    /// an empty buffer).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.width == 0 || self.height == 0 || self.rgba.is_empty()
    }

    /// Returns the RGBA quad of the pixel at `(x, y)`, or `None` when the
    /// coordinate is out of bounds or the frame is malformed.
    #[must_use]
    pub fn pixel(&self, x: u32, y: u32) -> Option<[u8; 4]> {
        if self.is_empty() || x >= self.width || y >= self.height {
            return None;
        }
        let expected = (self.width as u128) * (self.height as u128) * 4;
        if self.rgba.len() as u128 != expected {
            return None;
        }
        let offset = (y as usize) * (self.width as usize) * 4 + (x as usize) * 4;
        Some([
            self.rgba[offset],
            self.rgba[offset + 1],
            self.rgba[offset + 2],
            self.rgba[offset + 3],
        ])
    }

    /// Returns `true` when every pixel is within `tolerance` (per-channel
    /// absolute difference) of the first pixel — i.e. the framebuffer never
    /// left the clear color.
    ///
    /// This is the check the visual-parity harness uses to reject empty
    /// captures (CONTRACTS.md §14.4: "asserts `!frame.is_blank()`"). Empty and
    /// malformed frames are blank. `tolerance == 0` requires exact equality.
    ///
    /// ```
    /// use three_wgpu::headless::Frame;
    ///
    /// let uniform = Frame::new(2, 2, vec![10, 20, 30, 255, 10, 20, 30, 255, 10, 20, 30, 255, 10, 20, 30, 255]).unwrap();
    /// assert!(uniform.is_blank(0));
    ///
    /// let mut rgba = vec![10, 20, 30, 255, 10, 20, 30, 255, 10, 20, 30, 255, 10, 20, 30, 255];
    /// rgba[0] = 12; // one pixel, red channel +2
    /// let varied = Frame::new(2, 2, rgba).unwrap();
    /// assert!(!varied.is_blank(0));
    /// assert!(varied.is_blank(2));
    /// ```
    #[must_use]
    pub fn is_blank(&self, tolerance: u8) -> bool {
        if self.is_empty() {
            return true;
        }
        let expected = (self.width as u128) * (self.height as u128) * 4;
        if self.rgba.len() as u128 != expected {
            return true;
        }
        let first = &self.rgba[..4];
        self.rgba.chunks_exact(4).all(|pixel| {
            pixel[0].abs_diff(first[0]) <= tolerance
                && pixel[1].abs_diff(first[1]) <= tolerance
                && pixel[2].abs_diff(first[2]) <= tolerance
                && pixel[3].abs_diff(first[3]) <= tolerance
        })
    }

    /// Encodes the frame as a PNG (`RGBA8`, non-interlaced) using the `png`
    /// crate.
    ///
    /// The returned buffer starts with the 8-byte PNG signature and can be
    /// written to disk or decoded with `png::Decoder`.
    ///
    /// # Errors
    ///
    /// [`RendererError::NotSupported`] for an empty frame, and
    /// [`RendererError::Io`] when the PNG encoder rejects the data.
    pub fn to_png(&self) -> Result<Vec<u8>, RendererError> {
        if self.is_empty() {
            return Err(RendererError::NotSupported(
                "cannot encode an empty frame as PNG".to_owned(),
            ));
        }
        let expected = (self.width as u128) * (self.height as u128) * 4;
        if self.rgba.len() as u128 != expected {
            return Err(RendererError::NotSupported(format!(
                "frame buffer size mismatch: got {} bytes, expected {expected}",
                self.rgba.len()
            )));
        }
        let mut buffer = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut buffer, self.width, self.height);
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_depth(png::BitDepth::Eight);
            encoder.set_compression(png::Compression::Fast);
            let mut writer = encoder.write_header().map_err(|error| {
                RendererError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("png header: {error}"),
                ))
            })?;
            writer.write_image_data(&self.rgba).map_err(|error| {
                RendererError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("png data: {error}"),
                ))
            })?;
        }
        Ok(buffer)
    }

    /// Mean BT.709 luma of the frame in `[0, 1]` (`0.2126 R + 0.7152 G +
    /// 0.0722 B`, normalized by 255). Returns `0.0` for an empty frame.
    ///
    /// Mirrors the `mean_luma` field of `CaptureReport` (CONTRACTS.md §12).
    #[must_use]
    pub fn mean_luma(&self) -> f32 {
        if self.is_empty() {
            return 0.0;
        }
        let mut sum = 0.0_f64;
        let mut count = 0_u64;
        for pixel in self.rgba.chunks_exact(4) {
            sum += luma(pixel[0], pixel[1], pixel[2]);
            count += 1;
        }
        if count == 0 {
            0.0
        } else {
            (sum / count as f64) as f32
        }
    }

    /// Population standard deviation of the BT.709 luma, in `[0, 1]`.
    /// Returns `0.0` for an empty frame.
    ///
    /// The mean is accumulated in f64 (not via the f32 [`Frame::mean_luma`])
    /// so a uniform frame yields exactly `0.0` for power-of-two pixel counts.
    ///
    /// Mirrors the `stddev_luma` field of `CaptureReport` (CONTRACTS.md §12).
    #[must_use]
    pub fn luma_stddev(&self) -> f32 {
        if self.is_empty() {
            return 0.0;
        }
        let mut sum = 0.0_f64;
        let mut count = 0_u64;
        for pixel in self.rgba.chunks_exact(4) {
            sum += luma(pixel[0], pixel[1], pixel[2]);
            count += 1;
        }
        if count == 0 {
            return 0.0;
        }
        let mean = sum / count as f64;
        let mut variance = 0.0_f64;
        for pixel in self.rgba.chunks_exact(4) {
            let deviation = luma(pixel[0], pixel[1], pixel[2]) - mean;
            variance += deviation * deviation;
        }
        (variance / count as f64).sqrt() as f32
    }

    /// Number of distinct RGBA quads in the frame. Returns `0` for an empty
    /// frame.
    ///
    /// Mirrors the `unique_colors` field of `CaptureReport` (CONTRACTS.md §12).
    #[must_use]
    pub fn unique_colors(&self) -> usize {
        if self.is_empty() {
            return 0;
        }
        let mut colors = HashSet::with_capacity(self.rgba.len() / 4);
        for pixel in self.rgba.chunks_exact(4) {
            colors.insert([pixel[0], pixel[1], pixel[2], pixel[3]]);
        }
        colors.len()
    }
}

impl std::fmt::Debug for Frame {
    /// Debug without dumping the pixel buffer.
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Frame")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("rgba_len", &self.rgba.len())
            .field("timestamp_ns", &self.timestamp_ns)
            .finish()
    }
}

/// Specification of the solid triangle rendered by [`render_triangle`].
///
/// The defaults mirror a minimal `examples/jsm/offscreen/scene.js` frame:
/// a 64×64 target, no MSAA, an opaque black clear and a white triangle.
/// `scene.js` itself renders with `antialias: true`; request 4 samples with
/// [`TriangleSpec::with_samples`] to match it.
#[derive(Clone, Debug, PartialEq)]
pub struct TriangleSpec {
    /// Framebuffer width in pixels. Must be greater than zero.
    pub width: u32,
    /// Framebuffer height in pixels. Must be greater than zero.
    pub height: u32,
    /// Requested MSAA sample count. Clamped to the adapter's supported count
    /// (1, 2 or 4); `0` is treated as `1`.
    pub samples: u32,
    /// Clear color written before the triangle is drawn.
    pub clear: Color,
    /// Solid color of the triangle, uploaded as a `vec4<f32>` uniform.
    pub color: Color,
}

impl TriangleSpec {
    /// The color-target format used by every offscreen frame: `Rgba8Unorm`.
    ///
    /// Non-sRGB on purpose: the readback bytes are the raw shader outputs,
    /// which keeps [`render_triangle`] bit-deterministic across adapters.
    pub const FORMAT: TextureFormat = TextureFormat::Rgba8Unorm;

    /// Creates a spec for a `width`×`height` target, single-sample, opaque
    /// black clear, white triangle.
    #[must_use]
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            samples: 1,
            clear: Color::BLACK,
            color: Color::WHITE,
        }
    }

    /// Sets the requested MSAA sample count (builder).
    #[must_use]
    pub fn with_samples(mut self, samples: u32) -> Self {
        self.samples = samples;
        self
    }

    /// Sets the clear color (builder).
    #[must_use]
    pub fn with_clear(mut self, clear: Color) -> Self {
        self.clear = clear;
        self
    }

    /// Sets the triangle color (builder).
    #[must_use]
    pub fn with_color(mut self, color: Color) -> Self {
        self.color = color;
        self
    }
}

impl Default for TriangleSpec {
    /// A 64×64, single-sample spec (see [`TriangleSpec::new`]).
    fn default() -> Self {
        Self::new(64, 64)
    }
}

/// Resolves the MSAA sample count exactly the way
/// `src/renderers/common/Renderer.js` does:
///
/// ```js
/// this._samples = samples || (antialias === true ? 4 : 0);
/// ```
///
/// * `samples != 0` wins (the JS `||` short-circuit);
/// * otherwise `antialias == true` selects `4`;
/// * otherwise `0` (MSAA disabled).
///
/// ```
/// use three_wgpu::headless::resolve_samples;
///
/// assert_eq!(resolve_samples(0, false), 0);
/// assert_eq!(resolve_samples(0, true), 4);
/// assert_eq!(resolve_samples(2, false), 2);
/// assert_eq!(resolve_samples(4, true), 4);
/// ```
#[must_use]
pub fn resolve_samples(samples: u32, antialias: bool) -> u32 {
    if samples != 0 {
        samples
    } else if antialias {
        4
    } else {
        0
    }
}

/// Renders a solid triangle over a clear color into a fresh offscreen target
/// and reads the pixels back as a [`Frame`].
///
/// The triangle covers the centre of the framebuffer (NDC vertices
/// `(-0.5, -0.5)`, `(0.5, -0.5)`, `(0.0, 0.5)`), so the corners of the frame
/// always show the clear color and the centre always shows [`TriangleSpec::color`].
///
/// # Determinism
///
/// The same `spec` on the same adapter produces byte-identical
/// [`Frame::rgba`] buffers and byte-identical PNGs: the shader has no time or
/// random inputs, the pipeline uses no blending, and the readback is a plain
/// texture copy.
///
/// # Errors
///
/// * [`RendererError::NotSupported`] for zero dimensions, dimensions beyond
///   the device's 2D texture limit, or a readback/poll failure.
/// * [`RendererError::Wgpu`] is not returned directly; wgpu validation errors
///   are logged by wgpu and surface as a blank frame instead.
pub fn render_triangle(
    device: &Device,
    queue: &Queue,
    adapter: &Adapter,
    spec: &TriangleSpec,
) -> Result<Frame, RendererError> {
    if spec.width == 0 || spec.height == 0 {
        return Err(RendererError::NotSupported(
            "TriangleSpec width and height must be greater than zero".to_owned(),
        ));
    }
    let max_dimension = device.limits().max_texture_dimension_2d;
    if spec.width > max_dimension || spec.height > max_dimension {
        return Err(RendererError::NotSupported(format!(
            "frame {}x{} exceeds the device 2D texture limit of {max_dimension}",
            spec.width, spec.height
        )));
    }

    let samples = clamp_samples(adapter, TriangleSpec::FORMAT, spec.samples);
    let clear = sanitize_color(spec.clear);
    let color = sanitize_color(spec.color);
    let extent = Extent3d {
        width: spec.width,
        height: spec.height,
        depth_or_array_layers: 1,
    };

    // --- offscreen color target (+ MSAA resolve texture) ---
    let color_usage = if samples > 1 {
        TextureUsages::RENDER_ATTACHMENT
    } else {
        TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC
    };
    let color_texture = device.create_texture(&TextureDescriptor {
        label: Some("three-rs headless color"),
        size: extent,
        mip_level_count: 1,
        sample_count: samples,
        dimension: TextureDimension::D2,
        format: TriangleSpec::FORMAT,
        usage: color_usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let color_view = color_texture.create_view(&TextureViewDescriptor::default());

    let (resolve_texture, resolve_view) = if samples > 1 {
        let texture = device.create_texture(&TextureDescriptor {
            label: Some("three-rs headless resolve"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TriangleSpec::FORMAT,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&TextureViewDescriptor::default());
        (Some(texture), Some(view))
    } else {
        (None, None)
    };

    // --- depth target (never sampled; discarded after the pass) ---
    let depth_texture = device.create_texture(&TextureDescriptor {
        label: Some("three-rs headless depth"),
        size: extent,
        mip_level_count: 1,
        sample_count: samples,
        dimension: TextureDimension::D2,
        format: TextureFormat::Depth32Float,
        usage: TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let depth_view = depth_texture.create_view(&TextureViewDescriptor {
        aspect: TextureAspect::DepthOnly,
        ..TextureViewDescriptor::default()
    });

    // --- triangle color uniform ---
    let color_f32 = [
        color.r as f32,
        color.g as f32,
        color.b as f32,
        color.a as f32,
    ];
    let uniform = device.create_buffer_init(&BufferInitDescriptor {
        label: Some("three-rs headless color uniform"),
        contents: bytemuck::bytes_of(&color_f32),
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
    });

    // --- shader, bind group and pipeline ---
    let shader = device.create_shader_module(ShaderModuleDescriptor {
        label: Some("three-rs headless triangle shader"),
        source: ShaderSource::Wgsl(Cow::Borrowed(TRIANGLE_WGSL)),
    });
    let bind_group_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("three-rs headless bind group layout"),
        entries: &[BindGroupLayoutEntry {
            binding: 0,
            visibility: ShaderStages::FRAGMENT,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: Some("three-rs headless pipeline layout"),
        bind_group_layouts: &[Some(&bind_group_layout)],
        immediate_size: 0,
    });
    let bind_group = device.create_bind_group(&BindGroupDescriptor {
        label: Some("three-rs headless bind group"),
        layout: &bind_group_layout,
        entries: &[BindGroupEntry {
            binding: 0,
            resource: uniform.as_entire_binding(),
        }],
    });
    let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("three-rs headless triangle pipeline"),
        layout: Some(&pipeline_layout),
        vertex: VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: PrimitiveState {
            topology: PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: FrontFace::Ccw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(DepthStencilState {
            format: TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(CompareFunction::Less),
            stencil: StencilState::default(),
            bias: DepthBiasState::default(),
        }),
        multisample: MultisampleState {
            count: samples,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        fragment: Some(FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(ColorTargetState {
                format: TriangleSpec::FORMAT,
                blend: None,
                write_mask: ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    });

    // --- readback staging buffer (rows padded to 256 bytes) ---
    let row_bytes = spec.width as u64 * 4;
    let padded_row_bytes = row_bytes.next_multiple_of(256);
    let buffer_size = (padded_row_bytes as u128) * (spec.height as u128);
    if buffer_size > u64::MAX as u128 {
        return Err(RendererError::NotSupported(
            "frame dimensions are too large for the readback buffer".to_owned(),
        ));
    }
    let readback = device.create_buffer(&BufferDescriptor {
        label: Some("three-rs headless readback"),
        size: buffer_size as u64,
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    // --- render pass + texture-to-buffer copy ---
    let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
        label: Some("three-rs headless encoder"),
    });
    {
        // The color attachment is always the color texture (multisampled when
        // samples > 1); the resolve texture is written implicitly by the pass
        // via `resolve_target`. All attachments in one pass must share the
        // same sample count, so the resolve view must NOT be the attachment.
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("three-rs headless pass"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: &color_view,
                depth_slice: None,
                resolve_target: resolve_view.as_ref(),
                ops: Operations {
                    load: LoadOp::Clear(clear),
                    store: StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                view: &depth_view,
                depth_ops: Some(Operations {
                    load: LoadOp::Clear(1.0),
                    store: StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
    let source_texture = resolve_texture.as_ref().unwrap_or(&color_texture);
    encoder.copy_texture_to_buffer(
        TexelCopyTextureInfo {
            texture: source_texture,
            mip_level: 0,
            origin: Origin3d::ZERO,
            aspect: TextureAspect::All,
        },
        TexelCopyBufferInfo {
            buffer: &readback,
            layout: TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row_bytes as u32),
                rows_per_image: Some(spec.height),
            },
        },
        extent,
    );
    queue.submit(Some(encoder.finish()));

    // --- map, read, strip row padding ---
    let bytes = read_back(device, &readback)?;
    let rgba = pack_rows(
        &bytes,
        spec.height,
        padded_row_bytes as usize,
        row_bytes as usize,
    );
    Ok(Frame {
        width: spec.width,
        height: spec.height,
        rgba,
        timestamp_ns: Frame::timestamp_now(),
    })
}

/// Clamps `requested` MSAA samples to what `format` supports on `adapter`.
///
/// The WebGPU spec guarantees sample counts **1 and 4** for renderable color
/// formats; 2 (and 8) are adapter-specific and may require
/// `TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES`. We therefore only ever emit 1
/// or 4. Mirrors the agent-40 rule "MSAA samples must be supported by the
/// adapter; fall back to 1."
fn clamp_samples(adapter: &Adapter, format: TextureFormat, requested: u32) -> u32 {
    let requested = requested.max(1);
    if requested < 4 {
        if requested != 1 {
            log::warn!(
                "three-rs headless: clamping MSAA samples {requested} -> 1 (WebGPU guarantees only 1 and 4)"
            );
        }
        return 1;
    }
    let features = adapter.get_texture_format_features(format);
    let supports_msaa = features
        .flags
        .contains(TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE);
    if !supports_msaa {
        log::warn!(
            "three-rs headless: {format:?} does not support MSAA resolve; falling back to 1 sample"
        );
        return 1;
    }
    if requested != 4 {
        log::warn!(
            "three-rs headless: clamping MSAA samples {requested} -> 4 (WebGPU guarantees only 1 and 4)"
        );
    }
    4
}

/// Clamps a `wgpu::Color` into `[0, 1]` and replaces NaN with `0.0`.
///
/// Guarantees the uniform buffer and the clear value are finite, which is
/// required for cross-adapter determinism.
fn sanitize_color(color: Color) -> Color {
    fn component(value: f64) -> f64 {
        if value.is_nan() {
            0.0
        } else {
            value.clamp(0.0, 1.0)
        }
    }
    Color {
        r: component(color.r),
        g: component(color.g),
        b: component(color.b),
        a: component(color.a),
    }
}

/// Submits the readback buffer and blocks until the GPU has mapped it.
///
/// Uses the canonical wgpu pattern: `map_async` with a channel callback, then
/// `Device::poll(PollType::wait_indefinitely())` until the callback fires.
///
/// # Errors
///
/// [`RendererError::NotSupported`] when the poll or the map fails, or when the
/// map does not complete within 1000 poll iterations.
fn read_back(device: &Device, readback: &Buffer) -> Result<Vec<u8>, RendererError> {
    let slice = readback.slice(..);
    let (sender, receiver) = mpsc::channel();
    slice.map_async(MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    let mut mapped = false;
    for _ in 0..1000 {
        if let Ok(result) = receiver.try_recv() {
            result.map_err(|error| {
                RendererError::NotSupported(format!("headless readback map failed: {error}"))
            })?;
            mapped = true;
            break;
        }
        device
            .poll(PollType::wait_indefinitely())
            .map_err(|error| {
                RendererError::NotSupported(format!("headless device poll failed: {error}"))
            })?;
    }
    if !mapped {
        return Err(RendererError::NotSupported(
            "headless readback timed out waiting for the buffer map".to_owned(),
        ));
    }
    let view = readback
        .slice(..)
        .get_mapped_range()
        .map_err(|error| RendererError::NotSupported(format!("headless readback: {error}")))?;
    let bytes = view.to_vec();
    drop(view);
    readback.unmap();
    Ok(bytes)
}

/// Strips the 256-byte row padding of a `copy_texture_to_buffer` readback.
///
/// `bytes` is the raw staging-buffer contents (`padded_row_bytes * height`);
/// the returned vector is tightly packed (`row_bytes * height`).
fn pack_rows(bytes: &[u8], height: u32, padded_row_bytes: usize, row_bytes: usize) -> Vec<u8> {
    let mut rgba = Vec::with_capacity(row_bytes * height as usize);
    for y in 0..height as usize {
        let start = y * padded_row_bytes;
        rgba.extend_from_slice(&bytes[start..start + row_bytes]);
    }
    rgba
}

/// BT.709 luma of an 8-bit RGB triple, normalized to `[0, 1]`.
fn luma(r: u8, g: u8, b: u8) -> f64 {
    (0.2126 * f64::from(r) + 0.7152 * f64::from(g) + 0.0722 * f64::from(b)) / 255.0
}

/// The solid-triangle smoke-test shader.
///
/// Solid-colour stand-in for the 100 matcap-shaded icosahedra in
/// `examples/jsm/offscreen/scene.js`: a uniform `vec4<f32>` color, no
/// lighting, no time input. Validated with naga in the unit tests.
const TRIANGLE_WGSL: &str = r"
// three-rs headless solid triangle (parity: examples/jsm/offscreen/scene.js)
struct Uniforms {
    color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;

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
    return uniforms.color;
}
";

#[cfg(test)]
mod tests {
    use super::*;

    fn solid_frame(width: u32, height: u32, pixel: [u8; 4]) -> Frame {
        Frame::new(
            width,
            height,
            vec![pixel; (width * height) as usize]
                .into_iter()
                .flatten()
                .collect(),
        )
        .unwrap()
    }

    // ---- construction ----

    #[test]
    fn test_frame_new_ok() {
        let frame = Frame::new(
            2,
            2,
            vec![[1u8, 2, 3, 4]; 4].into_iter().flatten().collect(),
        )
        .unwrap();
        assert_eq!(frame.width, 2);
        assert_eq!(frame.height, 2);
        assert_eq!(frame.rgba.len(), 16);
        assert!(frame.timestamp_ns > 0);
    }

    #[test]
    fn test_frame_new_size_mismatch() {
        let err = Frame::new(2, 2, vec![0; 15]).unwrap_err();
        assert!(matches!(err, RendererError::NotSupported(_)));
        let err = Frame::new(0, 0, vec![0]).unwrap_err();
        assert!(matches!(err, RendererError::NotSupported(_)));
    }

    #[test]
    fn test_frame_zero_sized_is_valid() {
        let frame = Frame::new(0, 0, Vec::new()).unwrap();
        assert!(frame.is_empty());
        assert!(frame.is_blank(0));
        assert_eq!(frame.unique_colors(), 0);
        assert_eq!(frame.mean_luma(), 0.0);
    }

    #[test]
    fn test_frame_default_is_empty() {
        let frame = Frame::default();
        assert!(frame.is_empty());
        assert_eq!(frame.timestamp_ns, 0);
        assert_eq!(
            format!("{frame:?}"),
            "Frame { width: 0, height: 0, rgba_len: 0, timestamp_ns: 0 }"
        );
    }

    #[test]
    fn test_frame_debug_hides_pixels() {
        let frame = solid_frame(2, 2, [9, 9, 9, 9]);
        let debug = format!("{frame:?}");
        assert!(debug.contains("rgba_len: 16"));
        assert!(!debug.contains("9, 9, 9, 9"));
    }

    // ---- is_blank ----

    #[test]
    fn test_frame_is_blank_uniform() {
        let frame = solid_frame(4, 4, [10, 20, 30, 255]);
        assert!(frame.is_blank(0));
        assert!(frame.is_blank(255));
    }

    #[test]
    fn test_frame_is_blank_non_uniform() {
        let mut rgba = vec![[10u8, 20, 30, 255]; 4];
        rgba[3] = [10, 20, 30, 254]; // alpha differs by 1
        let frame = Frame::new(2, 2, rgba.into_iter().flatten().collect()).unwrap();
        assert!(!frame.is_blank(0));
        assert!(frame.is_blank(1));
    }

    #[test]
    fn test_frame_is_blank_tolerance_is_per_channel() {
        let mut rgba = vec![[0u8, 0, 0, 255]; 4];
        rgba[0] = [3, 0, 0, 255];
        let frame = Frame::new(2, 2, rgba.into_iter().flatten().collect()).unwrap();
        assert!(!frame.is_blank(2));
        assert!(frame.is_blank(3));
    }

    #[test]
    fn test_frame_is_blank_malformed_is_blank() {
        let frame = Frame {
            width: 2,
            height: 2,
            rgba: vec![0; 8],
            timestamp_ns: 0,
        };
        assert!(frame.is_blank(0));
        assert_eq!(frame.pixel(0, 0), None);
    }

    // ---- pixel access ----

    #[test]
    fn test_frame_pixel() {
        let frame = Frame::new(
            2,
            2,
            vec![
                255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 0, 255,
            ],
        )
        .unwrap();
        assert_eq!(frame.pixel(0, 0), Some([255, 0, 0, 255]));
        assert_eq!(frame.pixel(1, 0), Some([0, 255, 0, 255]));
        assert_eq!(frame.pixel(0, 1), Some([0, 0, 255, 255]));
        assert_eq!(frame.pixel(1, 1), Some([255, 255, 0, 255]));
        assert_eq!(frame.pixel(2, 0), None);
        assert_eq!(frame.pixel(0, 2), None);
    }

    // ---- PNG ----

    #[test]
    fn test_frame_to_png_signature() {
        let frame = solid_frame(2, 2, [1, 2, 3, 4]);
        let png = frame.to_png().unwrap();
        assert_eq!(&png[..8], &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    }

    #[test]
    fn test_frame_to_png_roundtrip() {
        let mut rgba = Vec::new();
        for y in 0..4 {
            for x in 0..4 {
                rgba.extend_from_slice(&[x * 16, y * 16, (x + y) * 8, 255]);
            }
        }
        let frame = Frame::new(4, 4, rgba.clone()).unwrap();
        let png = frame.to_png().unwrap();

        // png 0.18 requires `BufRead + Seek`; a `Cursor` over the slice
        // provides both.
        let mut decoder = png::Decoder::new(std::io::Cursor::new(&png[..]));
        {
            let info = decoder.read_header_info().unwrap();
            assert_eq!(info.width, 4);
            assert_eq!(info.height, 4);
            assert_eq!(info.color_type, png::ColorType::Rgba);
            assert_eq!(info.bit_depth, png::BitDepth::Eight);
        }
        let mut reader = decoder.read_info().unwrap();
        let mut decoded = vec![0u8; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut decoded).unwrap();
        decoded.truncate(info.buffer_size());
        assert_eq!(decoded, rgba);
    }

    #[test]
    fn test_frame_to_png_empty_errors() {
        let err = Frame::default().to_png().unwrap_err();
        assert!(matches!(err, RendererError::NotSupported(_)));
    }

    #[test]
    fn test_frame_to_png_size_mismatch_errors() {
        let frame = Frame {
            width: 2,
            height: 2,
            rgba: vec![0; 8],
            timestamp_ns: 0,
        };
        assert!(matches!(
            frame.to_png().unwrap_err(),
            RendererError::NotSupported(_)
        ));
    }

    // ---- luma / colors ----

    #[test]
    fn test_frame_mean_luma() {
        let white = solid_frame(1, 1, [255, 255, 255, 255]);
        assert!((white.mean_luma() - 1.0).abs() < 1e-6);
        let black = solid_frame(1, 1, [0, 0, 0, 255]);
        assert_eq!(black.mean_luma(), 0.0);
        let red = solid_frame(1, 1, [255, 0, 0, 255]);
        assert!((red.mean_luma() - 0.2126).abs() < 1e-6);
        let green = solid_frame(1, 1, [0, 255, 0, 255]);
        assert!((green.mean_luma() - 0.7152).abs() < 1e-6);
        let blue = solid_frame(1, 1, [0, 0, 255, 255]);
        assert!((blue.mean_luma() - 0.0722).abs() < 1e-6);
    }

    #[test]
    fn test_frame_luma_stddev() {
        let uniform = solid_frame(4, 4, [128, 128, 128, 255]);
        assert!(uniform.luma_stddev() < 1e-6);
        let half = Frame::new(2, 1, vec![0, 0, 0, 255, 255, 255, 255, 255]).unwrap();
        // luma 0.0 and 1.0 -> mean 0.5, population stddev 0.5
        assert!((half.mean_luma() - 0.5).abs() < 1e-6);
        assert!((half.luma_stddev() - 0.5).abs() < 1e-6);
    }

    #[test]
    fn test_frame_unique_colors() {
        let frame = Frame::new(
            2,
            2,
            vec![1, 1, 1, 255, 1, 1, 1, 255, 2, 2, 2, 255, 1, 1, 1, 255],
        )
        .unwrap();
        assert_eq!(frame.unique_colors(), 2);
        assert_eq!(Frame::default().unique_colors(), 0);
    }

    #[test]
    fn test_frame_timestamp_monotonic() {
        let first = Frame::timestamp_now();
        let second = Frame::timestamp_now();
        assert!(first > 0);
        assert!(second >= first);
    }

    // ---- TriangleSpec ----

    #[test]
    fn test_triangle_spec_defaults() {
        let spec = TriangleSpec::default();
        assert_eq!(spec.width, 64);
        assert_eq!(spec.height, 64);
        assert_eq!(spec.samples, 1);
        assert_eq!(spec.clear, Color::BLACK);
        assert_eq!(spec.color, Color::WHITE);
        assert_eq!(TriangleSpec::FORMAT, TextureFormat::Rgba8Unorm);
    }

    #[test]
    fn test_triangle_spec_builders() {
        let spec = TriangleSpec::new(32, 16)
            .with_samples(4)
            .with_clear(Color::TRANSPARENT)
            .with_color(Color::RED);
        assert_eq!(spec.width, 32);
        assert_eq!(spec.height, 16);
        assert_eq!(spec.samples, 4);
        assert_eq!(spec.clear, Color::TRANSPARENT);
        assert_eq!(spec.color, Color::RED);
    }

    #[test]
    fn test_triangle_spec_new_preserves_dimensions() {
        let spec = TriangleSpec::new(0, 0);
        assert_eq!(spec.width, 0);
        assert_eq!(spec.height, 0);
    }

    // ---- resolve_samples (Renderer.js parity) ----

    #[test]
    fn test_resolve_samples_truth_table() {
        // `_samples = samples || (antialias === true ? 4 : 0)`
        assert_eq!(resolve_samples(0, false), 0);
        assert_eq!(resolve_samples(0, true), 4);
        assert_eq!(resolve_samples(1, false), 1);
        assert_eq!(resolve_samples(2, true), 2);
        assert_eq!(resolve_samples(4, false), 4);
        assert_eq!(resolve_samples(4, true), 4);
        assert_eq!(resolve_samples(8, true), 8);
    }

    // ---- color sanitization ----

    #[test]
    fn test_sanitize_color_clamps_and_replaces_nan() {
        let sanitized = sanitize_color(Color {
            r: -0.5,
            g: 1.5,
            b: f64::NAN,
            a: 0.25,
        });
        assert_eq!(sanitized.r, 0.0);
        assert_eq!(sanitized.g, 1.0);
        assert_eq!(sanitized.b, 0.0);
        assert_eq!(sanitized.a, 0.25);
        let identity = Color::RED;
        assert_eq!(sanitize_color(identity), identity);
    }

    // ---- row packing ----

    #[test]
    fn test_pack_rows_strips_padding() {
        // 3x2 image: row_bytes = 12, padded_row_bytes = 256.
        let row_bytes = 12usize;
        let padded = 256usize;
        let mut bytes = vec![0u8; padded * 2];
        for y in 0..2 {
            for x in 0..row_bytes {
                bytes[y * padded + x] = (y * 100 + x) as u8;
            }
        }
        let packed = pack_rows(&bytes, 2, padded, row_bytes);
        assert_eq!(packed.len(), row_bytes * 2);
        for y in 0..2 {
            for x in 0..row_bytes {
                assert_eq!(packed[y * row_bytes + x], (y * 100 + x) as u8);
            }
        }
    }

    #[test]
    fn test_pack_rows_tight_rows() {
        // When row_bytes is already a multiple of 256 there is no padding.
        let row_bytes = 256usize;
        let mut bytes = vec![0u8; row_bytes * 2];
        for (index, byte) in bytes.iter_mut().enumerate() {
            *byte = (index % 251) as u8;
        }
        let packed = pack_rows(&bytes, 2, row_bytes, row_bytes);
        assert_eq!(packed, bytes);
    }

    // ---- constants / options ----

    #[test]
    fn test_headless_backends() {
        assert!(HEADLESS_BACKENDS.contains(Backends::VULKAN));
        assert!(HEADLESS_BACKENDS.contains(Backends::DX12));
        assert!(HEADLESS_BACKENDS.contains(Backends::METAL));
        assert!(!HEADLESS_BACKENDS.contains(Backends::GL));
    }

    #[test]
    fn test_adapter_options() {
        let options = adapter_options(false);
        assert_eq!(options.power_preference, PowerPreference::LowPower);
        assert!(!options.force_fallback_adapter);
        assert!(options.compatible_surface.is_none());
        assert!(!options.apply_limit_buckets);
        let fallback = adapter_options(true);
        assert!(fallback.force_fallback_adapter);
    }

    // ---- WGSL validation (CONTRACTS.md §0.4) ----

    #[test]
    fn test_triangle_wgsl_validates() {
        let module = naga::front::wgsl::parse_str(TRIANGLE_WGSL).expect("triangle WGSL must parse");
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .expect("triangle WGSL must validate");
        assert_eq!(module.entry_points.len(), 2);
        let names: Vec<&str> = module
            .entry_points
            .iter()
            .map(|entry| entry.name.as_str())
            .collect();
        assert!(names.contains(&"vs_main"));
        assert!(names.contains(&"fs_main"));
    }

    #[test]
    fn test_triangle_wgsl_rejects_garbage() {
        assert!(naga::front::wgsl::parse_str("this is not wgsl").is_err());
    }
}
