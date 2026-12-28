//! Multi-sample anti-aliasing (MSAA) configuration and capability queries.
//!
//! 1:1 with the MSAA half of Three.js r188's `WebGPURenderer` /
//! `WebGPUBackend` (`src/renderers/webgpu/WebGPUBackend.js`,
//! `src/renderers/common/Renderer.js`): the renderer picks a sample count
//! from the adapter's capabilities, allocates a multisampled colour texture
//! plus a single-sampled resolve texture, and the render pass resolves
//! automatically through `GPURenderPassColorAttachment.resolveTarget`.
//!
//! # Upstream reference
//!
//! * `src/renderers/common/PostProcessing.js` — deprecated since r183 (renamed
//!   to `RenderPipeline`); it carries no MSAA logic of its own. The resolve
//!   semantics documented here follow the WebGPU `resolveTarget` contract that
//!   `RenderPipeline` / `WebGPUBackend` implement.
//! * `src/renderers/webgpu/WebGPUBackend.js` — `_getDefaultRenderPassDescriptor`
//!   (canvas MSAA resolve), `_getExternalMSAATextures` /
//!   `_createExternalTextureViews` (per-face MSAA resolve) and
//!   `_getRenderPassDescriptor` (render-target MSAA resolve).
//! * `src/renderers/webgpu/utils/WebGPUUtils.js#getSampleCount` — the
//!   upstream 1-or-4 sample-count rule (see the parity note below).
//! * `src/renderers/webgpu/utils/WebGPUTextureUtils.js#getColorBuffer` /
//!   `getDepthBuffer` — the multisampled colour / depth texture allocation.
//! * `src/core/RenderTarget.js` — `samples`, `resolveColorBuffer`,
//!   `resolveDepthBuffer`, `resolveStencilBuffer`, `storeMultisampled*`.
//! * `src/renderers/common/CubeRenderTarget.js` — the cube render target.
//!
//! # Sample counts
//!
//! WebGPU only permits `1, 2, 4, 8, 16` samples. [`Msaa::new`] normalises any
//! other value (including `0`, which Three.js uses to mean "no MSAA") to an
//! accepted count, and [`Msaa::supported`] / [`Msaa::supported_for_format`]
//! query the device / adapter so the renderer can fall back to `1` when MSAA
//! is unavailable.
//!
//! # Upstream parity note
//!
//! Three.js r188's `WebGPUUtils#getSampleCount` is deliberately conservative:
//! `sampleCount >= 4 ? 4 : 1` (only `1` or `4`). This port accepts the full
//! WebGPU set because `wgpu` exposes all five counts; the headless path
//! (`headless::clamp_samples`) still applies the upstream 1-or-4 rule for
//! bit-determinism. Call [`Msaa::clamp_to`] with `4` when exact
//! `WebGPUUtils#getSampleCount` parity is required.
//!
//! # Resolve
//!
//! [`Msaa::resolve`] is `true` whenever `samples > 1`: a multisampled colour
//! attachment must be resolved into a single-sampled texture before a later
//! pass can sample it. The resolve texture is owned by
//! [`crate::render_target::RenderTarget`]; this module only describes the
//! sample count and produces the [`wgpu::MultisampleState`].
//!
//! A format can support multisampling *without* supporting the resolve
//! operation (the `MULTISAMPLE_RESOLVE` format-feature flag). Query
//! [`Msaa::resolve_supported`] / [`Msaa::max_resolve_sample_count`] (or the
//! adapter-level [`Msaa::resolve_supported_for_format`]) before requesting
//! `samples > 1`; when resolve is unavailable the renderer must fall back to
//! `1` sample, exactly like Three.js `WebGPUBackend` does.
//!
//! ```rust
//! use three_wgpu::msaa::Msaa;
//! let msaa = Msaa::new(4);
//! assert_eq!(msaa.samples, 4);
//! assert!(msaa.resolve);
//! assert_eq!(msaa.multisample_state().count, 4);
//! ```

#![allow(clippy::missing_const_for_fn)] // const-ness depends on dependency crates

use wgpu::{Adapter, Device, MultisampleState, TextureFormat, TextureFormatFeatureFlags};

/// The default colour format used for MSAA capability queries.
///
/// Re-exported from [`crate::render_target::DEFAULT_COLOR_FORMAT`] (the
/// canonical definition) so the crate root does not gain a duplicate
/// `DEFAULT_COLOR_FORMAT` glob re-export. Matches the WebGPU default
/// framebuffer layout (`rgba8unorm`).
pub use crate::render_target::DEFAULT_COLOR_FORMAT;

/// The largest sample count the WebGPU specification permits (`16`).
pub const MAX_SAMPLE_COUNT: u32 = 16;

/// The sample counts the WebGPU specification permits, ascending.
pub const SUPPORTED_SAMPLE_COUNTS: [u32; 5] = [1, 2, 4, 8, 16];

/// Multi-sample anti-aliasing configuration.
///
/// A plain data descriptor: [`Msaa::new`] normalises the requested sample
/// count, [`Msaa::supported`] / [`Msaa::supported_for_format`] query the
/// hardware, and [`Msaa::multisample_state`] produces the
/// [`wgpu::MultisampleState`] a render pipeline consumes.
///
/// ```rust
/// use three_wgpu::msaa::Msaa;
/// let msaa = Msaa::new(0); // 0 means "no MSAA" in Three.js
/// assert_eq!(msaa.samples, 1);
/// assert!(!msaa.resolve);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Msaa {
    /// The number of samples per pixel (`1`, `2`, `4`, `8` or `16`).
    pub samples: u32,
    /// Whether a resolve pass is required (`samples > 1`).
    pub resolve: bool,
}

impl Default for Msaa {
    /// Returns [`Msaa::new`] with `1` sample (MSAA disabled).
    fn default() -> Self {
        Self::new(1)
    }
}

impl Msaa {
    /// Constructs an MSAA configuration from a requested sample count.
    ///
    /// `samples` is normalised to an accepted WebGPU count (`1, 2, 4, 8, 16`);
    /// any other value (including `0`) becomes `1`, matching
    /// [`crate::render_target::clamp_samples`]. [`Msaa::resolve`] is
    /// `samples > 1`.
    ///
    /// The device / adapter capability is *not* checked here; clamp the result
    /// with [`Msaa::clamp_to`], [`Msaa::for_device`] or [`Msaa::for_format`]
    /// once the hardware is known.
    #[must_use]
    pub fn new(samples: u32) -> Self {
        let samples = normalize_samples(samples);
        Self {
            samples,
            resolve: samples > 1,
        }
    }

    /// Returns the largest sample count guaranteed by the WebGPU specification
    /// for the default colour format on `device`.
    ///
    /// The WebGPU spec guarantees 4× MSAA + resolve for `rgba8unorm` on every
    /// compliant adapter, so this is the safe lower bound when only a
    /// [`wgpu::Device`] is available. Use [`Msaa::supported_for_format`] with
    /// the [`wgpu::Adapter`] for the exact per-format capability, and
    /// [`Msaa::for_device`] to clamp a requested count.
    ///
    /// Always returns a member of [`SUPPORTED_SAMPLE_COUNTS`] (at least `1`).
    #[must_use]
    pub fn supported(device: &Device) -> u32 {
        let features = device.features();
        let format_features = DEFAULT_COLOR_FORMAT.guaranteed_format_features(features);
        Self::max_supported_sample_count(format_features.flags)
    }

    /// Returns the largest sample count `adapter` supports for `format`.
    ///
    /// This is the exact per-format capability query (backed by
    /// `Adapter::get_texture_format_features`). Always returns a member of
    /// [`SUPPORTED_SAMPLE_COUNTS`] (at least `1`).
    #[must_use]
    pub fn supported_for_format(adapter: &Adapter, format: TextureFormat) -> u32 {
        let format_features = adapter.get_texture_format_features(format);
        Self::max_supported_sample_count(format_features.flags)
    }

    /// Returns the sample counts `adapter` supports for `format`, ascending.
    ///
    /// The result always contains `1` and is a subset of
    /// [`SUPPORTED_SAMPLE_COUNTS`].
    #[must_use]
    pub fn supported_counts_for_format(adapter: &Adapter, format: TextureFormat) -> Vec<u32> {
        adapter
            .get_texture_format_features(format)
            .flags
            .supported_sample_counts()
    }

    /// Returns whether `adapter` supports MSAA resolve for `format`.
    ///
    /// When `false`, a multisampled attachment cannot be resolved
    /// automatically; the renderer must fall back to `1` sample.
    #[must_use]
    pub fn resolve_supported_for_format(adapter: &Adapter, format: TextureFormat) -> bool {
        adapter
            .get_texture_format_features(format)
            .flags
            .contains(TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE)
    }

    /// Returns whether `flags` permits `count` samples.
    ///
    /// `1` is always supported; `2`, `4`, `8` and `16` require the matching
    /// `MULTISAMPLE_X*` flag.
    #[must_use]
    pub fn is_sample_count_supported(flags: TextureFormatFeatureFlags, count: u32) -> bool {
        flags.sample_count_supported(count)
    }

    /// Returns the largest sample count permitted by `flags`.
    ///
    /// Iterates [`SUPPORTED_SAMPLE_COUNTS`] in descending order and returns
    /// the first supported count (always at least `1`).
    #[must_use]
    pub fn max_supported_sample_count(flags: TextureFormatFeatureFlags) -> u32 {
        for &count in SUPPORTED_SAMPLE_COUNTS.iter().rev() {
            if flags.sample_count_supported(count) {
                return count;
            }
        }
        1
    }

    /// Returns whether `flags` permits the MSAA resolve operation.
    ///
    /// This is the flags-level counterpart of
    /// [`Msaa::resolve_supported_for_format`]: it answers "can a
    /// multisampled attachment of this format be resolved at all?" without
    /// needing an adapter. When `false`, a multisampled colour attachment
    /// cannot be resolved into a single-sampled texture and the renderer must
    /// fall back to `1` sample.
    ///
    /// `1`-sample configurations never need a resolve, so this is only
    /// meaningful when [`Msaa::is_enabled`] would be `true`.
    #[must_use]
    pub fn resolve_supported(flags: TextureFormatFeatureFlags) -> bool {
        flags.contains(TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE)
    }

    /// Returns the largest sample count `flags` can both render *and* resolve.
    ///
    /// Returns `1` when [`Msaa::resolve_supported`] is `false` (a
    /// multisampled attachment would have no resolve target), otherwise the
    /// same result as [`Msaa::max_supported_sample_count`]. Always returns a
    /// member of [`SUPPORTED_SAMPLE_COUNTS`] (at least `1`).
    #[must_use]
    pub fn max_resolve_sample_count(flags: TextureFormatFeatureFlags) -> u32 {
        if !Self::resolve_supported(flags) {
            return 1;
        }
        Self::max_supported_sample_count(flags)
    }

    /// Constructs an MSAA configuration clamped to what `device` guarantees.
    ///
    /// Equivalent to [`Msaa::new`] followed by
    /// [`Msaa::clamp_to`]`(Msaa::supported(device))`.
    #[must_use]
    pub fn for_device(device: &Device, samples: u32) -> Self {
        let mut msaa = Self::new(samples);
        msaa.clamp_to(Self::supported(device));
        msaa
    }

    /// Constructs an MSAA configuration clamped to what `adapter` supports
    /// for `format`.
    ///
    /// Equivalent to [`Msaa::new`] followed by
    /// [`Msaa::clamp_to`]`(Msaa::supported_for_format(adapter, format))`.
    #[must_use]
    pub fn for_format(adapter: &Adapter, format: TextureFormat, samples: u32) -> Self {
        let mut msaa = Self::new(samples);
        msaa.clamp_to(Self::supported_for_format(adapter, format));
        msaa
    }

    /// Reduces `self.samples` to the largest accepted count that does not
    /// exceed `max_samples`.
    ///
    /// `max_samples` is itself normalised first, so a request for `3` samples
    /// clamps to `1` (non-power-of-two counts are not accepted by WebGPU) and
    /// a request for `0` clamps to `1`. [`Msaa::resolve`] is recomputed from
    /// the clamped count.
    pub fn clamp_to(&mut self, max_samples: u32) {
        let max_samples = normalize_samples(max_samples);
        if self.samples > max_samples {
            self.samples = max_samples;
            self.resolve = self.samples > 1;
        }
    }

    /// Returns `true` when MSAA is enabled (`samples > 1`).
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.samples > 1
    }

    /// Returns the [`wgpu::MultisampleState`] for this configuration.
    ///
    /// The sample mask is all-ones and alpha-to-coverage is disabled (Three.js
    /// r188 does not expose alpha-to-coverage as a renderer option).
    #[must_use]
    pub fn multisample_state(&self) -> MultisampleState {
        MultisampleState {
            count: self.samples,
            mask: !0,
            alpha_to_coverage_enabled: false,
        }
    }
}

impl From<u32> for Msaa {
    /// Normalises `samples` exactly like [`Msaa::new`].
    ///
    /// ```rust
    /// use three_wgpu::msaa::Msaa;
    /// let msaa: Msaa = 4u32.into();
    /// assert_eq!(msaa.samples, 4);
    /// assert!(msaa.resolve);
    /// ```
    fn from(samples: u32) -> Self {
        Self::new(samples)
    }
}

impl From<Msaa> for u32 {
    /// Returns [`Msaa::samples`].
    ///
    /// ```rust
    /// use three_wgpu::msaa::Msaa;
    /// let samples: u32 = Msaa::new(8).into();
    /// assert_eq!(samples, 8);
    /// ```
    fn from(msaa: Msaa) -> Self {
        msaa.samples
    }
}

/// Normalises a sample count to an accepted WebGPU count.
///
/// `1, 2, 4, 8, 16` are returned unchanged; every other value (including `0`)
/// becomes `1`. Matches [`crate::render_target::clamp_samples`].
#[must_use]
pub const fn normalize_samples(samples: u32) -> u32 {
    match samples {
        1 | 2 | 4 | 8 | 16 => samples,
        _ => 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::{Backends, Instance, InstanceDescriptor, RequestAdapterOptions};

    /// Creates a headless device for the capability tests, or `None` when no
    /// adapter is available in the test environment.
    fn test_device() -> Option<(Device, wgpu::Queue)> {
        let instance = Instance::new(InstanceDescriptor::new_without_display_handle());
        let adapter =
            pollster::block_on(instance.request_adapter(&RequestAdapterOptions::default())).ok()?;
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()?;
        let _ = Backends::all();
        Some((device, queue))
    }

    #[test]
    fn msaa_new() {
        // Acceptance: msaa_new.
        let msaa = Msaa::new(4);
        assert_eq!(msaa.samples, 4);
        assert!(msaa.resolve);

        let msaa = Msaa::new(1);
        assert_eq!(msaa.samples, 1);
        assert!(!msaa.resolve);

        // 0 means "no MSAA" in Three.js.
        let msaa = Msaa::new(0);
        assert_eq!(msaa.samples, 1);
        assert!(!msaa.resolve);

        // Non-standard counts are normalised to 1 (wgpu only accepts 1/2/4/8/16).
        for &samples in &[3u32, 5, 6, 7, 9, 15, 17, 32, u32::MAX] {
            let msaa = Msaa::new(samples);
            assert_eq!(msaa.samples, 1, "samples = {samples}");
            assert!(!msaa.resolve, "samples = {samples}");
        }

        // Every accepted count round-trips.
        for &samples in &SUPPORTED_SAMPLE_COUNTS {
            let msaa = Msaa::new(samples);
            assert_eq!(msaa.samples, samples);
            assert_eq!(msaa.resolve, samples > 1);
        }
    }

    #[test]
    fn msaa_default() {
        assert_eq!(Msaa::default(), Msaa::new(1));
        assert_eq!(Msaa::default().samples, 1);
        assert!(!Msaa::default().resolve);
    }

    #[test]
    fn msaa_normalize_samples() {
        assert_eq!(normalize_samples(0), 1);
        assert_eq!(normalize_samples(1), 1);
        assert_eq!(normalize_samples(2), 2);
        assert_eq!(normalize_samples(4), 4);
        assert_eq!(normalize_samples(8), 8);
        assert_eq!(normalize_samples(16), 16);
        assert_eq!(normalize_samples(3), 1);
        assert_eq!(normalize_samples(17), 1);
        // Matches render_target::clamp_samples.
        assert_eq!(normalize_samples(0), crate::render_target::clamp_samples(0));
        assert_eq!(normalize_samples(3), crate::render_target::clamp_samples(3));
        assert_eq!(normalize_samples(4), crate::render_target::clamp_samples(4));
        assert_eq!(
            normalize_samples(16),
            crate::render_target::clamp_samples(16)
        );
    }

    #[test]
    fn msaa_max_supported_sample_count() {
        use wgpu::TextureFormatFeatureFlags as Flags;

        // Empty flags still support 1 sample.
        assert_eq!(Msaa::max_supported_sample_count(Flags::empty()), 1);

        let x2 = Flags::MULTISAMPLE_X2;
        let x4 = Flags::MULTISAMPLE_X4;
        let x8 = Flags::MULTISAMPLE_X8;
        let x16 = Flags::MULTISAMPLE_X16;

        assert_eq!(Msaa::max_supported_sample_count(x2), 2);
        assert_eq!(Msaa::max_supported_sample_count(x4), 4);
        assert_eq!(Msaa::max_supported_sample_count(x8), 8);
        assert_eq!(Msaa::max_supported_sample_count(x16), 16);
        assert_eq!(Msaa::max_supported_sample_count(x2 | x4), 4);
        assert_eq!(Msaa::max_supported_sample_count(x2 | x4 | x8), 8);
        assert_eq!(Msaa::max_supported_sample_count(x2 | x4 | x8 | x16), 16);
        // Unrelated flags do not change the result.
        assert_eq!(Msaa::max_supported_sample_count(x4 | Flags::FILTERABLE), 4);
    }

    #[test]
    fn msaa_is_sample_count_supported() {
        use wgpu::TextureFormatFeatureFlags as Flags;

        let flags = Flags::MULTISAMPLE_X2 | Flags::MULTISAMPLE_X4;
        assert!(Msaa::is_sample_count_supported(flags, 1));
        assert!(Msaa::is_sample_count_supported(flags, 2));
        assert!(Msaa::is_sample_count_supported(flags, 4));
        assert!(!Msaa::is_sample_count_supported(flags, 8));
        assert!(!Msaa::is_sample_count_supported(flags, 16));
        assert!(!Msaa::is_sample_count_supported(flags, 3));
        assert!(!Msaa::is_sample_count_supported(flags, 0));
    }

    #[test]
    fn msaa_clamp_to() {
        let mut msaa = Msaa::new(16);
        msaa.clamp_to(4);
        assert_eq!(msaa.samples, 4);
        assert!(msaa.resolve);

        msaa.clamp_to(1);
        assert_eq!(msaa.samples, 1);
        assert!(!msaa.resolve);

        // Clamping to a larger count is a no-op.
        let mut msaa = Msaa::new(4);
        msaa.clamp_to(16);
        assert_eq!(msaa.samples, 4);

        // Clamping to a non-standard count normalises first.
        let mut msaa = Msaa::new(8);
        msaa.clamp_to(3);
        assert_eq!(msaa.samples, 1);
        assert!(!msaa.resolve);

        // Clamping to 0 disables MSAA.
        let mut msaa = Msaa::new(4);
        msaa.clamp_to(0);
        assert_eq!(msaa.samples, 1);
        assert!(!msaa.resolve);
    }

    #[test]
    fn msaa_multisample_state() {
        let msaa = Msaa::new(4);
        let state = msaa.multisample_state();
        assert_eq!(state.count, 4);
        assert_eq!(state.mask, u64::MAX);
        assert!(!state.alpha_to_coverage_enabled);

        let msaa = Msaa::new(1);
        let state = msaa.multisample_state();
        assert_eq!(state.count, 1);
        assert_eq!(state.mask, u64::MAX);
    }

    #[test]
    fn msaa_is_enabled() {
        assert!(!Msaa::new(1).is_enabled());
        assert!(Msaa::new(2).is_enabled());
        assert!(Msaa::new(4).is_enabled());
        assert!(Msaa::new(8).is_enabled());
        assert!(Msaa::new(16).is_enabled());
        assert!(!Msaa::default().is_enabled());
    }

    #[test]
    fn msaa_resolve() {
        // Acceptance: msaa_resolve.
        // A resolve pass is required exactly when samples > 1.
        assert!(!Msaa::new(1).resolve);
        assert!(Msaa::new(2).resolve);
        assert!(Msaa::new(4).resolve);
        assert!(Msaa::new(8).resolve);
        assert!(Msaa::new(16).resolve);

        // clamped configurations keep the flag in sync.
        let mut msaa = Msaa::new(4);
        msaa.clamp_to(1);
        assert!(!msaa.resolve);
        msaa.clamp_to(4);
        assert!(!msaa.resolve); // samples stayed at 1

        // for_device / for_format keep the flag in sync.
        if let Some((device, _queue)) = test_device() {
            let msaa = Msaa::for_device(&device, 16);
            assert_eq!(msaa.samples, Msaa::supported(&device));
            assert_eq!(msaa.resolve, msaa.samples > 1);
        }

        // The resolve flag is exactly "samples > 1", even after conversion.
        for &samples in &SUPPORTED_SAMPLE_COUNTS {
            let msaa: Msaa = samples.into();
            assert_eq!(msaa.resolve, samples > 1);
            let back: u32 = msaa.into();
            assert_eq!(back, samples);
        }
    }

    #[test]
    fn msaa_resolve_capability() {
        use wgpu::TextureFormatFeatureFlags as Flags;

        // Without MULTISAMPLE_RESOLVE no count above 1 can be resolved.
        assert!(!Msaa::resolve_supported(Flags::empty()));
        assert_eq!(Msaa::max_resolve_sample_count(Flags::empty()), 1);
        assert!(!Msaa::resolve_supported(Flags::MULTISAMPLE_X4));
        assert_eq!(Msaa::max_resolve_sample_count(Flags::MULTISAMPLE_X4), 1);

        // With the flag the full supported count is resolvable.
        let resolvable = Flags::MULTISAMPLE_RESOLVE | Flags::MULTISAMPLE_X2 | Flags::MULTISAMPLE_X4;
        assert!(Msaa::resolve_supported(resolvable));
        assert_eq!(Msaa::max_resolve_sample_count(resolvable), 4);

        let everything = Flags::MULTISAMPLE_RESOLVE
            | Flags::MULTISAMPLE_X2
            | Flags::MULTISAMPLE_X4
            | Flags::MULTISAMPLE_X8
            | Flags::MULTISAMPLE_X16;
        assert_eq!(Msaa::max_resolve_sample_count(everything), 16);

        // Resolve without any sample-count flag still caps at 1.
        assert_eq!(
            Msaa::max_resolve_sample_count(Flags::MULTISAMPLE_RESOLVE),
            1
        );
    }

    #[test]
    fn msaa_from_conversions() {
        // u32 -> Msaa normalises like Msaa::new.
        let msaa: Msaa = 0u32.into();
        assert_eq!(msaa, Msaa::new(0));
        let msaa: Msaa = 3u32.into();
        assert_eq!(msaa.samples, 1);
        let msaa: Msaa = 16u32.into();
        assert_eq!(msaa.samples, 16);
        assert!(msaa.resolve);

        // Msaa -> u32 round-trips the normalised count.
        for &samples in &SUPPORTED_SAMPLE_COUNTS {
            let msaa = Msaa::new(samples);
            let back: u32 = msaa.into();
            assert_eq!(back, samples);
        }
    }

    #[test]
    fn msaa_supported_samples() {
        // Acceptance: msaa_supported_samples.
        let Some((device, _queue)) = test_device() else {
            eprintln!("msaa_supported_samples: no wgpu adapter, skipping");
            return;
        };
        let supported = Msaa::supported(&device);
        assert!(
            SUPPORTED_SAMPLE_COUNTS.contains(&supported),
            "supported = {supported}"
        );
        assert!(supported >= 1);
        // The WebGPU spec guarantees 4x MSAA for rgba8unorm.
        assert!(supported >= 4, "supported = {supported}");

        let msaa = Msaa::for_device(&device, 16);
        assert!(msaa.samples <= supported);
        assert!(SUPPORTED_SAMPLE_COUNTS.contains(&msaa.samples));
        assert_eq!(msaa.resolve, msaa.samples > 1);
    }

    #[test]
    fn msaa_supported_for_format() {
        let Some((_device, _queue)) = test_device() else {
            eprintln!("msaa_supported_for_format: no wgpu adapter, skipping");
            return;
        };
        // Re-create the adapter (the device helper discards it) to query the
        // per-format capability.
        let instance = Instance::new(InstanceDescriptor::new_without_display_handle());
        let Some(adapter) =
            pollster::block_on(instance.request_adapter(&RequestAdapterOptions::default())).ok()
        else {
            eprintln!("msaa_supported_for_format: no adapter, skipping");
            return;
        };

        let supported = Msaa::supported_for_format(&adapter, DEFAULT_COLOR_FORMAT);
        assert!(
            SUPPORTED_SAMPLE_COUNTS.contains(&supported),
            "supported = {supported}"
        );
        let counts = Msaa::supported_counts_for_format(&adapter, DEFAULT_COLOR_FORMAT);
        assert_ne!(counts.len(), 0);
        assert!(counts.contains(&1));
        assert!(counts.windows(2).all(|w| w[0] < w[1]));
        let _resolve = Msaa::resolve_supported_for_format(&adapter, DEFAULT_COLOR_FORMAT);

        let msaa = Msaa::for_format(&adapter, DEFAULT_COLOR_FORMAT, 16);
        assert!(msaa.samples <= supported);
        assert_eq!(msaa.resolve, msaa.samples > 1);
    }

    #[test]
    fn msaa_constants() {
        assert_eq!(MAX_SAMPLE_COUNT, 16);
        assert_eq!(SUPPORTED_SAMPLE_COUNTS, [1, 2, 4, 8, 16]);
        assert_eq!(DEFAULT_COLOR_FORMAT, TextureFormat::Rgba8Unorm);
    }
}
