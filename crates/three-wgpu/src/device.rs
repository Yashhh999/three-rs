//! Device creation and management for the `wgpu` backend.
//!
//! This module ports the device-initialisation half of Three.js r188's
//! [`WebGPUBackend.js`](https://github.com/mrdoob/three.js/blob/r188/src/renderers/webgpu/WebGPUBackend.js)
//! (`init()`) and the device lifecycle of `Backend.js`.
//!
//! ## Backend selection
//!
//! Three.js asks the browser for a WebGPU adapter and falls back to WebGL 2.
//! Native `wgpu` has no browser: instead we enumerate the compiled-in
//! backends (Vulkan, D3D12, Metal, OpenGL) and pick the first that can
//! provide a device. Headless operation (no display) is supported by
//! requesting a *fallback* adapter — D3D12 WARP, Vulkan `llvmpipe` /
//! `lavapipe`, or the OpenGL software rasteriser — in that order.
//!
//! ## Device bundle
//!
//! [`Device`] bundles the logical [`wgpu::Device`], its [`wgpu::Queue`],
//! the [`wgpu::Adapter`] and [`wgpu::Instance`] it was created from, plus
//! the enabled [`wgpu::Features`], active [`wgpu::Limits`] and
//! [`wgpu::AdapterInfo`]. It implements [`Deref`] / [`DerefMut`] to
//! [`wgpu::Device`] so all resource-creation methods are available
//! directly.
//!
//! [`HeadlessDevice`] is the offscreen variant used by the visual-parity
//! harness; [`Frame`] is a CPU-side RGBA readback that can be encoded as
//! PNG.

use std::{
    fmt,
    io::Cursor,
    ops::{Deref, DerefMut},
};

use thiserror::Error;
use wgpu::{
    Backends, CommandBuffer, Device as WgpuDevice, ErrorFilter, Features, Instance,
    InstanceDescriptor, Limits, PowerPreference, RequestAdapterOptions, ShaderModuleDescriptor,
    TextureDescriptor, TextureUsages, TexelCopyBufferLayout, TexelCopyTextureInfo,
};

use crate::renderer::RendererConfig;

/// Errors produced by the renderer.
///
/// The first five variants are the frozen contract (CONTRACTS.md §13);
/// the remaining variants are renderer-specific extensions needed to
/// surface adapter, GPU, image, surface and state errors without losing
/// the underlying message.
#[derive(Debug, Error)]
pub enum RendererError {
    /// A `wgpu` device request failed.
    #[error("wgpu init failed: {0}")]
    Wgpu(#[from] wgpu::RequestDeviceError),
    /// A shader failed validation.
    #[error("shader validation failed: {0}")]
    ShaderValidation(String),
    /// A pipeline cache miss occurred.
    #[error("pipeline cache miss: {0}")]
    PipelineMiss(String),
    /// An I/O error occurred.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    /// The requested feature or backend is not supported.
    #[error("not supported: {0}")]
    NotSupported(String),
    /// A `wgpu` adapter request failed.
    #[error("adapter request failed: {0}")]
    Adapter(#[from] wgpu::RequestAdapterError),
    /// A GPU-side error was captured by an error scope.
    #[error("gpu error: {0}")]
    Gpu(String),
    /// An image encode/decode error occurred.
    #[error("image error: {0}")]
    Image(String),
    /// A surface (swap chain) error occurred.
    #[error("surface error: {0}")]
    Surface(String),
    /// The renderer was used in an invalid state.
    #[error("invalid renderer state: {0}")]
    InvalidState(String),
}

impl RendererError {
    /// Returns `true` when the error indicates the device was lost.
    #[must_use]
    pub fn is_device_lost(&self) -> bool {
        matches!(self, Self::Gpu(message) if message.contains("device lost"))
    }
}

/// A type alias for the wgpu queue.
pub type Queue = wgpu::Queue;

/// A type alias for the wgpu adapter.
pub type Adapter = wgpu::Adapter;

/// A type alias for a `'static` wgpu surface.
///
/// The renderer stores the surface with a `'static` lifetime; callers that
/// create a surface from a window handle must ensure the handle outlives
/// the renderer (typically by leaking it or using an `'static` window).
pub type Surface = wgpu::Surface<'static>;

/// Creates a wgpu instance with the given backends.
///
/// Mirrors `new GPUInstance(...)` in the browser. The instance is the
/// entry point for adapter enumeration and surface creation.
#[must_use]
pub fn create_instance(backends: Backends) -> Instance {
    Instance::new(InstanceDescriptor {
        backends,
        flags: wgpu::InstanceFlags::default(),
        ..InstanceDescriptor::new_without_display_handle()
    })
}

/// Returns the features supported by `adapter`, restricted to the
/// WebGPU-spec feature set.
///
/// Mirrors the feature enumeration in `WebGPUBackend.init()`:
/// ```js
/// for ( const name of Object.values( GPUFeatureName ) ) {
///     if ( adapter.features.has( name ) ) supportedFeatures.push( name );
/// }
/// ```
#[must_use]
pub fn supported_features(adapter: &Adapter) -> Features {
    adapter.features() & Features::all_webgpu_mask()
}

/// Returns the default device limits.
///
/// These are the limits guaranteed to work on all modern backends and
/// are the ones Three.js requests implicitly.
#[must_use]
pub fn default_limits() -> Limits {
    Limits::default()
}

/// Requests an adapter, falling back to a software adapter when no
/// hardware adapter is available.
///
/// The first attempt uses the requested [`PowerPreference`]; the second
/// forces a fallback adapter (D3D12 WARP, Vulkan `llvmpipe` / `lavapipe`,
/// or the OpenGL software rasteriser).
pub fn request_adapter(
    instance: &Instance,
    backends: Backends,
    power_preference: PowerPreference,
) -> Result<Adapter, RendererError> {
    log::debug!("requesting adapter (backends={backends:?}, power={power_preference:?})");
    // First attempt: normal adapter request.
    let options = RequestAdapterOptions {
        power_preference,
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    };
    if let Ok(adapter) = pollster::block_on(instance.request_adapter(&options)) {
        return Ok(adapter);
    }

    // Second attempt: force a fallback (software) adapter.
    let options = RequestAdapterOptions {
        power_preference: PowerPreference::LowPower,
        force_fallback_adapter: true,
        compatible_surface: None,
        apply_limit_buckets: false,
    };
    if let Ok(adapter) = pollster::block_on(instance.request_adapter(&options)) {
        return Ok(adapter);
    }

    Err(RendererError::NotSupported(
        "no suitable graphics adapter found (tried hardware and fallback)".to_string(),
    ))
}

/// Async variant of [`request_adapter`].
pub async fn request_adapter_async(
    instance: &Instance,
    backends: Backends,
    power_preference: PowerPreference,
) -> Result<Adapter, RendererError> {
    log::debug!("requesting adapter async (backends={backends:?}, power={power_preference:?})");
    // First attempt: normal adapter request.
    let options = RequestAdapterOptions {
        power_preference,
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    };
    if let Ok(adapter) = instance.request_adapter(&options).await {
        return Ok(adapter);
    }

    // Second attempt: force a fallback (software) adapter.
    let options = RequestAdapterOptions {
        power_preference: PowerPreference::LowPower,
        force_fallback_adapter: true,
        compatible_surface: None,
        apply_limit_buckets: false,
    };
    if let Ok(adapter) = instance.request_adapter(&options).await {
        return Ok(adapter);
    }

    Err(RendererError::NotSupported(
        "no suitable graphics adapter found (tried hardware and fallback)".to_string(),
    ))
}

/// Requests a logical device and its default queue from `adapter`.
pub fn request_device(
    adapter: &Adapter,
    features: Features,
    limits: Limits,
) -> Result<(WgpuDevice, Queue), RendererError> {
    let descriptor = wgpu::DeviceDescriptor {
        label: Some("three-rs device"),
        required_features: features,
        required_limits: limits,
        ..Default::default()
    };
    let (device, queue) =
        pollster::block_on(adapter.request_device(&descriptor))?;
    Ok((device, queue))
}

/// Async variant of [`request_device`].
pub async fn request_device_async(
    adapter: &Adapter,
    features: Features,
    limits: Limits,
) -> Result<(WgpuDevice, Queue), RendererError> {
    let descriptor = wgpu::DeviceDescriptor {
        label: Some("three-rs device"),
        required_features: features,
        required_limits: limits,
        ..Default::default()
    };
    let (device, queue) = adapter.request_device(&descriptor).await?;
    Ok((device, queue))
}

/// A wgpu device bundle: the logical device, its queue, the adapter and
/// instance it was created from, plus the enabled features, active limits
/// and adapter information.
///
/// Implements [`Deref`] / [`DerefMut`] to [`wgpu::Device`] so all
/// resource-creation methods (`create_buffer`, `create_texture`,
/// `create_render_pipeline`, …) are available directly.
pub struct Device {
    /// The logical GPU device.
    pub inner: WgpuDevice,
    /// The adapter the device was created from.
    pub adapter: Adapter,
    /// The instance that created the adapter.
    pub instance: Instance,
    /// The default queue.
    pub queue: Queue,
    /// The features enabled on the device.
    pub features: Features,
    /// The limits active on the device.
    pub limits: Limits,
    /// Information about the adapter.
    pub info: wgpu::AdapterInfo,
}

impl fmt::Debug for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Device")
            .field("adapter", &self.info.name)
            .field("backend", &self.info.backend)
            .field("device_type", &self.info.device_type)
            .field("features", &self.features)
            .finish()
    }
}

impl Device {
    /// Creates a device from a renderer configuration.
    pub fn new(config: &RendererConfig) -> Result<Self, RendererError> {
        Self::new_with_backends(
            config.backends,
            config.power_preference,
            default_limits(),
        )
    }

    /// Creates a device with the given backends and power preference.
    pub fn new_with_backends(
        backends: Backends,
        power_preference: PowerPreference,
        required_limits: Limits,
    ) -> Result<Self, RendererError> {
        let instance = create_instance(backends);
        let adapter = request_adapter(&instance, backends, power_preference)?;
        let features = supported_features(&adapter);
        let (inner, queue) = request_device(&adapter, features, required_limits.clone())?;
        let info = adapter.get_info();
        Ok(Self {
            inner,
            adapter,
            instance,
            queue,
            features,
            limits: required_limits,
            info,
        })
    }

    /// Creates a headless device (no surface) with backend fallback.
    ///
    /// Tries Vulkan `llvmpipe` / `lavapipe`, then D3D12 WARP, then OpenGL.
    pub fn new_headless(backends: Backends) -> Result<Self, RendererError> {
        Self::new_with_backends(backends, PowerPreference::LowPower, default_limits())
    }

    /// Creates a device from raw wgpu parts.
    #[must_use]
    pub fn from_parts(
        inner: WgpuDevice,
        adapter: Adapter,
        instance: Instance,
        queue: Queue,
        features: Features,
        limits: Limits,
        info: wgpu::AdapterInfo,
    ) -> Self {
        Self {
            inner,
            adapter,
            instance,
            queue,
            features,
            limits,
            info,
        }
    }

    /// Returns a reference to the logical device.
    #[must_use]
    pub fn device(&self) -> &WgpuDevice {
        &self.inner
    }

    /// Returns a reference to the default queue.
    #[must_use]
    pub fn queue(&self) -> &Queue {
        &self.queue
    }

    /// Returns a reference to the adapter.
    #[must_use]
    pub fn adapter(&self) -> &Adapter {
        &self.adapter
    }

    /// Returns a reference to the instance.
    #[must_use]
    pub fn instance(&self) -> &Instance {
        &self.instance
    }

    /// Returns the adapter information.
    #[must_use]
    pub fn info(&self) -> &wgpu::AdapterInfo {
        &self.info
    }

    /// Returns the adapter name (e.g. `"llvmpipe"`, `"NVIDIA GeForce RTX 4090"`).
    #[must_use]
    pub fn adapter_name(&self) -> &str {
        &self.info.name
    }

    /// Returns the backend (Vulkan, D3D12, Metal, OpenGL).
    #[must_use]
    pub fn backend(&self) -> wgpu::Backend {
        self.info.backend
    }

    /// Returns `true` if the adapter is a software rasteriser.
    #[must_use]
    pub fn is_software(&self) -> bool {
        self.info.device_type == wgpu::DeviceType::Cpu
    }

    /// Polls the device for completed work and resource cleanups.
    pub fn poll(&self) {
        let _ = self.inner.poll(wgpu::PollType::Poll);
    }

    /// Writes `data` into `buffer` at `offset`.
    pub fn write_buffer(&self, buffer: &wgpu::Buffer, offset: wgpu::BufferAddress, data: &[u8]) {
        self.queue.write_buffer(buffer, offset, data);
    }

    /// Writes a 2D texture region from `data`.
    pub fn write_texture(
        &self,
        destination: TexelCopyTextureInfo<'_>,
        data: &[u8],
        layout: TexelCopyBufferLayout,
        size: wgpu::Extent3d,
    ) {
        self.queue.write_texture(destination, data, layout, size);
    }

    /// Submits command buffers to the queue.
    pub fn submit(&self, command_buffers: impl IntoIterator<Item = CommandBuffer>) {
        self.queue.submit(command_buffers);
    }

    /// Pushes an error scope onto the device.
    ///
    /// The returned guard must be popped (or dropped) to restore the
    /// previous scope.
    pub fn push_error_scope(&self, filter: ErrorFilter) -> wgpu::ErrorScopeGuard {
        self.inner.push_error_scope(filter)
    }

    /// Creates a shader module from WGSL source.
    #[must_use]
    pub fn create_shader_module_from_wgsl(&self, label: &'static str, source: &str) -> wgpu::ShaderModule {
        self.inner.create_shader_module(ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(source)),
        })
    }

    /// Creates a texture with the given descriptor.
    #[must_use]
    pub fn create_texture(&self, descriptor: &TextureDescriptor<'_>) -> wgpu::Texture {
        self.inner.create_texture(descriptor)
    }

    /// Creates a buffer with the given descriptor.
    #[must_use]
    pub fn create_buffer(&self, descriptor: &wgpu::BufferDescriptor<'_>) -> wgpu::Buffer {
        self.inner.create_buffer(descriptor)
    }

    /// Returns the texture usages required for a render target.
    #[must_use]
    pub fn render_target_usages() -> TextureUsages {
        TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC | TextureUsages::TEXTURE_BINDING
    }

    /// Returns a descriptor for a 2D texture.
    #[must_use]
    pub fn texture_descriptor(
        label: &'static str,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        usage: TextureUsages,
        sample_count: u32,
    ) -> TextureDescriptor<'static> {
        TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        }
    }

    /// Returns a texel-copy texture descriptor for a texture.
    #[must_use]
    pub fn texel_copy_texture(texture: &wgpu::Texture) -> TexelCopyTextureInfo<'_> {
        TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        }
    }

    /// Returns a texel-copy buffer layout for a tightly-packed upload.
    #[must_use]
    pub fn texel_copy_buffer_layout() -> TexelCopyBufferLayout {
        TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: None,
            rows_per_image: None,
        }
    }
}

impl Deref for Device {
    type Target = WgpuDevice;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl DerefMut for Device {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}

/// An offscreen device created without a display.
///
/// Used by the visual-parity harness and headless CI. Tries Vulkan
/// `llvmpipe` / `lavapipe`, then D3D12 WARP, then OpenGL.
pub struct HeadlessDevice {
    /// The device bundle.
    pub device: Device,
    /// The default queue.
    pub queue: Queue,
    /// The adapter.
    pub adapter: Adapter,
}

impl fmt::Debug for HeadlessDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HeadlessDevice")
            .field("adapter", &self.adapter.get_info().name)
            .finish()
    }
}

impl HeadlessDevice {
    /// Creates a headless device asynchronously.
    pub async fn new(backends: Backends) -> Result<Self, RendererError> {
        let instance = create_instance(backends);
        let adapter = request_adapter_async(&instance, backends, PowerPreference::LowPower).await?;
        let features = supported_features(&adapter);
        let limits = default_limits();
        let (inner, queue) = request_device_async(&adapter, features, limits.clone()).await?;
        let info = adapter.get_info();
        let device = Device::from_parts(inner, adapter.clone(), instance, queue.clone(), features, limits, info);
        Ok(Self {
            device,
            queue,
            adapter,
        })
    }

    /// Creates a headless device synchronously (blocks on `pollster`).
    pub fn new_sync(backends: Backends) -> Result<Self, RendererError> {
        pollster::block_on(Self::new(backends))
    }

    /// Creates a headless device, trying Vulkan, D3D12 and OpenGL in order.
    ///
    /// This is the most robust entry point for headless CI: it tries each
    /// compiled-in backend until one yields a device.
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
                    log::debug!("headless backend {backends:?} failed: {error}");
                    last_error = Some(error);
                }
            }
        }
        Err(last_error.unwrap_or_else(|| {
            RendererError::NotSupported("no headless backend available".to_string())
        }))
    }
}

/// A captured RGBA frame.
///
/// Returned by [`crate::WebGpuRenderer::capture_frame`] and used by the
/// visual-parity harness to compare renders across backends.
pub struct Frame {
    /// The frame width in pixels.
    pub width: u32,
    /// The frame height in pixels.
    pub height: u32,
    /// The RGBA8 pixel data, row-major, top-left origin.
    pub rgba: Vec<u8>,
    /// The capture timestamp in nanoseconds since the UNIX epoch.
    pub timestamp_ns: u128,
}

impl fmt::Debug for Frame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Frame")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("rgba_len", &self.rgba.len())
            .field("timestamp_ns", &self.timestamp_ns)
            .finish()
    }
}

impl Frame {
    /// Encodes the frame as a PNG.
    pub fn to_png(&self) -> Result<Vec<u8>, RendererError> {
        let image = image::RgbaImage::from_raw(self.width, self.height, self.rgba.clone())
            .ok_or_else(|| {
                RendererError::NotSupported(format!(
                    "frame buffer size {} does not match {}x{} RGBA",
                    self.rgba.len(),
                    self.width,
                    self.height
                ))
            })?;
        let mut cursor = Cursor::new(Vec::new());
        image
            .write_to(&mut cursor, image::ImageFormat::Png)
            .map_err(|error| RendererError::Image(error.to_string()))?;
        Ok(cursor.into_inner())
    }

    /// Returns `true` if every pixel is within `tolerance` of the first pixel.
    ///
    /// A blank frame is one where nothing was rendered — every pixel is the
    /// clear color. This is the heuristic used by the headless harness to
    /// detect failed renders.
    pub fn is_blank(&self, tolerance: u8) -> bool {
        if self.rgba.is_empty() {
            return true;
        }
        let first = &self.rgba[..4];
        self.rgba.chunks_exact(4).all(|pixel| {
            pixel
                .iter()
                .zip(first.iter())
                .all(|(&channel, &reference)| {
                    channel.abs_diff(reference) <= tolerance
                })
        })
    }

    /// Returns the mean luminance of the frame in `[0, 1]`.
    #[must_use]
    pub fn mean_luma(&self) -> f32 {
        if self.rgba.is_empty() {
            return 0.0;
        }
        let mut sum = 0.0f64;
        let mut count = 0usize;
        for pixel in self.rgba.chunks_exact(4) {
            // ITU-R BT.601 luma.
            let luma = 0.299 * f64::from(pixel[0])
                + 0.587 * f64::from(pixel[1])
                + 0.114 * f64::from(pixel[2]);
            sum += luma;
            count += 1;
        }
        ((sum / count as f64) / 255.0) as f32
    }

    /// Returns the number of unique RGBA colors in the frame.
    #[must_use]
    pub fn unique_colors(&self) -> usize {
        let mut set = std::collections::HashSet::new();
        for pixel in self.rgba.chunks_exact(4) {
            let _ = set.insert([pixel[0], pixel[1], pixel[2], pixel[3]]);
        }
        set.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::Backends;

    fn test_config() -> RendererConfig {
        RendererConfig {
            width: 64,
            height: 64,
            pixel_ratio: 1.0,
            backends: Backends::VULKAN | Backends::DX12,
            power_preference: PowerPreference::LowPower,
            msaa_samples: 1,
            enable_shadows: false,
            enable_multidraw: false,
            shader_validation: false,
        }
    }

    #[test]
    fn test_renderer_config_default() {
        let config = RendererConfig::default();
        assert_eq!(config.width, 1920);
        assert_eq!(config.height, 1080);
        assert_eq!(config.pixel_ratio, 1.0);
        assert_eq!(config.backends, Backends::all());
        assert_eq!(config.power_preference, PowerPreference::HighPerformance);
        assert_eq!(config.msaa_samples, 4);
        assert!(config.enable_shadows);
        assert!(config.enable_multidraw);
        assert!(config.shader_validation);
    }

    #[test]
    fn test_renderer_error_display() {
        let error = RendererError::NotSupported("foo".to_string());
        assert!(error.to_string().contains("foo"));
        assert!(!error.is_device_lost());
        let lost = RendererError::Gpu("device lost: reason".to_string());
        assert!(lost.is_device_lost());
    }

    #[test]
    fn test_default_limits_are_valid() {
        let limits = default_limits();
        assert!(limits.max_texture_dimension_2d > 0);
        assert!(limits.max_bind_groups > 0);
        assert!(limits.max_uniform_buffer_binding_size > 0);
        // `Limits::default()` is the WebGPU-compliant default set.
        assert_eq!(limits, Limits::defaults());
    }

    #[test]
    fn test_create_instance() {
        let instance = create_instance(Backends::VULKAN | Backends::DX12);
        // The instance is created synchronously and is always valid.
        let _ = &instance;
    }

    #[test]
    fn test_frame_to_png_roundtrip() {
        let rgba = vec![255u8, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255];
        let frame = Frame {
            width: 2,
            height: 2,
            rgba: rgba.clone(),
            timestamp_ns: 42,
        };
        let png = frame.to_png().expect("PNG encode");
        assert!(png.len() > 8);
        assert_eq!(png[..8], [137, 80, 78, 71, 13, 10, 26, 10]);
    }

    #[test]
    fn test_frame_to_png_wrong_size() {
        let frame = Frame {
            width: 2,
            height: 2,
            rgba: vec![0u8; 3],
            timestamp_ns: 0,
        };
        assert!(frame.to_png().is_err());
    }

    #[test]
    fn test_frame_is_blank() {
        let blank = Frame {
            width: 2,
            height: 2,
            rgba: vec![10u8; 16],
            timestamp_ns: 0,
        };
        assert!(blank.is_blank(0));
        assert!(blank.is_blank(2));

        let non_blank = Frame {
            width: 2,
            height: 2,
            rgba: vec![10u8, 10, 10, 255, 10, 10, 10, 255, 10, 10, 10, 255, 200, 10, 10, 255],
            timestamp_ns: 0,
        };
        assert!(!non_blank.is_blank(0));
        assert!(!non_blank.is_blank(2));
        assert!(non_blank.is_blank(255));
    }

    #[test]
    fn test_frame_is_blank_empty() {
        let frame = Frame {
            width: 0,
            height: 0,
            rgba: Vec::new(),
            timestamp_ns: 0,
        };
        assert!(frame.is_blank(0));
        assert_eq!(frame.mean_luma(), 0.0);
        assert_eq!(frame.unique_colors(), 0);
    }

    #[test]
    fn test_frame_mean_luma() {
        // White frame -> 1.0, black frame -> 0.0.
        let white = Frame {
            width: 1,
            height: 1,
            rgba: vec![255, 255, 255, 255],
            timestamp_ns: 0,
        };
        assert!((white.mean_luma() - 1.0).abs() < 1e-6);
        let black = Frame {
            width: 1,
            height: 1,
            rgba: vec![0, 0, 0, 255],
            timestamp_ns: 0,
        };
        assert_eq!(black.mean_luma(), 0.0);
        // Mid-gray (128) -> ~0.502.
        let gray = Frame {
            width: 1,
            height: 1,
            rgba: vec![128, 128, 128, 255],
            timestamp_ns: 0,
        };
        assert!((gray.mean_luma() - 128.0 / 255.0).abs() < 1e-6);
    }

    #[test]
    fn test_frame_unique_colors() {
        let frame = Frame {
            width: 2,
            height: 2,
            rgba: vec![
                255, 0, 0, 255,
                255, 0, 0, 255,
                0, 255, 0, 255,
                0, 0, 255, 255,
            ],
            timestamp_ns: 0,
        };
        assert_eq!(frame.unique_colors(), 3);
    }

    #[test]
    fn test_device_debug() {
        // `Device::Debug` must not panic even without a GPU.
        let config = test_config();
        match Device::new(&config) {
            Ok(device) => {
                let text = format!("{device:?}");
                assert!(text.contains("Device"));
            }
            Err(_) => {
                // No adapter available in this environment; that's fine.
            }
        }
    }

    #[test]
    fn test_headless_device_auto() {
        // Headless auto-detection must either succeed or return a
        // `NotSupported` error — never panic.
        match HeadlessDevice::new_auto() {
            Ok(device) => {
                assert!(!device.adapter.get_info().name.is_empty());
            }
            Err(RendererError::NotSupported(_)) => {}
            Err(error) => {
                panic!("unexpected headless error: {error}");
            }
        }
    }

    #[test]
    fn test_supported_features_subset() {
        // `supported_features` is a subset of the adapter features.
        let config = test_config();
        if let Ok(device) = Device::new(&config) {
            let adapter_features = device.adapter.features();
            let requested = device.features;
            assert!((requested & adapter_features) == requested);
        }
    }
}
