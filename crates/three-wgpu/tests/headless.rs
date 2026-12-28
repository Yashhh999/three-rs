//! Headless (offscreen) GPU integration tests (CONTRACTS.md §14.4).
//!
//! Every test creates an offscreen device **without a display** and renders a
//! single triangle, then asserts on the read-back [`Frame`]:
//!
//! * `headless_device_creation` — adapter enumeration works headless.
//! * `headless_render_triangle` — a triangle renders into an RGBA8 target.
//! * `headless_non_blank` — task acceptance test (CONTRACTS.md §14.4):
//!   `assert!(!frame.is_blank())`.
//! * `headless_frame_non_blank` — the framebuffer left the clear color
//!   (comprehensive pixel-level assertions).
//! * `headless_frame_png` — PNG export round-trips through the `png` crate.
//! * `headless_deterministic` — two renders of the same scene produce
//!   identical bytes (and identical PNGs).
//! * `headless_frame_time` — `timestamp_ns` is a real Unix-epoch timestamp.
//! * `headless_msaa` — 1×/2×/4× MSAA and out-of-range clamping.
//! * `headless_luminance_bounds` — BT.709 mean luma of known scenes lands in
//!   the expected band and never leaves `[0, 1]`.
//! * `headless_contrast_bounds` — population luma stddev (contrast) stays in
//!   `(0, 0.5]` for non-uniform scenes and collapses to `0` for uniform ones.
//! * `prelude_reexports` lives in `tests/parity.rs`.
//!
//! The device is shared across tests (`OnceLock`): creation is expensive and
//! wgpu devices are `Send + Sync`.

use std::sync::{Arc, OnceLock};
use std::time::Instant;

// `Frame` / `HeadlessDevice` are imported from the crate root: they are
// re-exported there whether they live in `headless` (CONTRACTS.md §10.6
// canonical owner) or in `device` (agent 37's renderer bundle). The headless
// helpers (`render_triangle`, `TriangleSpec`, `HEADLESS_BACKENDS`) are unique
// to the `headless` module.
use three_wgpu::headless::{HEADLESS_BACKENDS, TriangleSpec, render_triangle};
use three_wgpu::{Frame, HeadlessDevice, RendererError};
use wgpu::{Backends, Color};

/// Shared headless device. Panics with a diagnostic if no adapter can be
/// created (the machine then has no usable GPU backend).
fn device() -> Arc<HeadlessDevice> {
    static DEVICE: OnceLock<Arc<HeadlessDevice>> = OnceLock::new();
    DEVICE
        .get_or_init(|| {
            let headless = HeadlessDevice::new_sync(HEADLESS_BACKENDS).unwrap_or_else(|error| {
                panic!(
                    "headless device creation failed (no Vulkan/D3D12/Metal/GL adapter?): {error:?}"
                )
            });
            Arc::new(headless)
        })
        .clone()
}

/// A magenta color that does not collide with the wgpu named constants.
fn magenta() -> Color {
    Color {
        r: 1.0,
        g: 0.0,
        b: 1.0,
        a: 1.0,
    }
}

// ---------------------------------------------------------------------------
// device creation
// ---------------------------------------------------------------------------

#[test]
fn headless_device_creation() {
    let headless = device();
    let info = headless.info();
    assert_ne!(info.name, "", "adapter name must not be empty");
    assert!(
        matches!(
            info.backend,
            wgpu::Backend::Vulkan | wgpu::Backend::Dx12 | wgpu::Backend::Metal | wgpu::Backend::Gl
        ),
        "unexpected backend {:?}",
        info.backend
    );
    // `info()` is consistent with the adapter.
    assert_eq!(info.name, headless.adapter.get_info().name);
    assert_eq!(info.backend, headless.adapter.get_info().backend);
    // The device is functional: sane limits for offscreen rendering.
    assert!(headless.device.limits().max_texture_dimension_2d >= 2048);
    assert!(headless.device.limits().max_buffer_size >= 1024 * 1024);
    // The queue is usable (submitting an empty command buffer is a no-op).
    let encoder = headless
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    headless.queue.submit(Some(encoder.finish()));
}

#[test]
fn headless_device_async_creation() {
    // The async constructor must agree with the pollster-driven sync one.
    let headless = pollster::block_on(HeadlessDevice::new(HEADLESS_BACKENDS))
        .expect("async headless device creation must succeed");
    assert_ne!(headless.info().name, "");
    assert_eq!(
        headless.info().backend,
        device().info().backend,
        "both constructors must pick from the same backend family"
    );
}

#[test]
fn headless_device_new_auto() {
    // new_auto tries Vulkan, D3D12, GL and Metal in order until one works.
    let headless = HeadlessDevice::new_auto().expect("new_auto must yield a device");
    assert_ne!(headless.info().name, "");
    let frame = headless.render_triangle(&TriangleSpec::new(8, 8)).unwrap();
    assert!(!frame.is_blank(0));
}

#[test]
fn headless_device_clone_shares_resources() {
    let headless = device();
    let clone = headless.clone();
    let frame = clone
        .render_triangle(&TriangleSpec::new(16, 16).with_color(Color::RED))
        .unwrap();
    assert!(!frame.is_blank(0));
}

// ---------------------------------------------------------------------------
// triangle rendering
// ---------------------------------------------------------------------------

#[test]
fn headless_render_triangle() {
    let headless = device();
    let frame = headless
        .render_triangle(&TriangleSpec::new(64, 64))
        .unwrap();
    assert_eq!(frame.width, 64);
    assert_eq!(frame.height, 64);
    assert_eq!(frame.rgba.len(), 64 * 64 * 4);
    assert!(
        !frame.is_blank(0),
        "rendered triangle frame must not be blank"
    );
    assert!(frame.timestamp_ns > 0);
}

#[test]
fn headless_frame_non_blank() {
    let headless = device();
    let spec = TriangleSpec::new(64, 64)
        .with_clear(Color::BLACK)
        .with_color(Color::RED);
    let frame = headless.render_triangle(&spec).unwrap();

    // The four corners are outside the triangle -> clear color (opaque black).
    assert_eq!(frame.pixel(0, 0), Some([0, 0, 0, 255]));
    assert_eq!(frame.pixel(63, 0), Some([0, 0, 0, 255]));
    assert_eq!(frame.pixel(0, 63), Some([0, 0, 0, 255]));
    assert_eq!(frame.pixel(63, 63), Some([0, 0, 0, 255]));

    // The centre is inside the triangle -> solid red.
    assert_eq!(frame.pixel(32, 32), Some([255, 0, 0, 255]));

    // CONTRACTS.md §14.4: "asserts !frame.is_blank()".
    assert!(!frame.is_blank(0));
    assert!(frame.unique_colors() >= 2);
    assert!(frame.luma_stddev() > 0.0);
}

/// Acceptance test for task `v2_agent_28` (CONTRACTS.md §14.4): the offscreen
/// framebuffer must leave the clear color — `assert!(!frame.is_blank())`.
///
/// This is the exact-name acceptance entry (`headless_non_blank`); the
/// comprehensive pixel-level assertions live in `headless_frame_non_blank`.
#[test]
fn headless_non_blank() {
    let headless = device();
    let spec = TriangleSpec::new(64, 64)
        .with_clear(Color::BLACK)
        .with_color(Color::RED);
    let frame = headless.render_triangle(&spec).unwrap();
    assert!(
        !frame.is_blank(0),
        "offscreen frame must not be blank (CONTRACTS.md §14.4)"
    );
    assert!(frame.unique_colors() >= 2);
    assert!(frame.luma_stddev() > 0.0);
}

#[test]
fn headless_render_triangle_free_function() {
    let headless = device();
    let spec = TriangleSpec::new(16, 16).with_color(Color::GREEN);
    let frame = render_triangle(&headless.device, &headless.queue, &headless.adapter, &spec)
        .expect("free-function render must succeed");
    assert!(!frame.is_blank(0));
    assert_eq!(frame.pixel(8, 8), Some([0, 255, 0, 255]));
}

#[test]
fn headless_render_triangle_edge_cases() {
    let headless = device();
    // Zero dimensions are rejected with a contract error, not a panic.
    assert!(matches!(
        headless.render_triangle(&TriangleSpec::new(0, 64)),
        Err(RendererError::NotSupported(_))
    ));
    assert!(matches!(
        headless.render_triangle(&TriangleSpec::new(64, 0)),
        Err(RendererError::NotSupported(_))
    ));
    // 1x1 works: the single pixel centre is inside the triangle. A 1x1 frame
    // is trivially "blank" (one pixel always equals itself), so assert the
    // pixel value rather than non-blankness.
    let frame = headless
        .render_triangle(&TriangleSpec::new(1, 1).with_color(Color::RED))
        .unwrap();
    assert_eq!(frame.rgba.len(), 4);
    assert_eq!(frame.pixel(0, 0), Some([255, 0, 0, 255]));
    assert!(frame.is_blank(0));
}

#[test]
fn headless_non_power_of_two_sizes() {
    let headless = device();
    // 100x60 exercises the 256-byte row padding of copy_texture_to_buffer
    // (row_bytes = 400 -> padded 512); 3x3 and 1x100 exercise tiny targets.
    for (width, height) in [(3_u32, 3_u32), (100, 60), (256, 256), (1, 100)] {
        let frame = headless
            .render_triangle(&TriangleSpec::new(width, height).with_color(Color::RED))
            .unwrap_or_else(|error| panic!("{width}x{height} render failed: {error:?}"));
        assert_eq!(frame.width, width);
        assert_eq!(frame.height, height);
        assert_eq!(frame.rgba.len(), (width * height * 4) as usize);
        assert!(
            !frame.is_blank(0),
            "{width}x{height} frame must not be blank"
        );
        assert_eq!(
            frame.pixel(0, 0),
            Some([0, 0, 0, 255]),
            "{width}x{height} corner must be the clear color"
        );
    }
}

#[test]
fn headless_frame_blank_when_clear_equals_triangle() {
    let headless = device();
    // When the triangle color equals the clear color every pixel is identical
    // -> the frame IS blank. This is how the parity harness detects empty
    // captures, so `is_blank` must agree on a real GPU frame.
    let spec = TriangleSpec::new(32, 32)
        .with_clear(Color::RED)
        .with_color(Color::RED);
    let frame = headless.render_triangle(&spec).unwrap();
    assert!(frame.is_blank(0));
    assert_eq!(frame.unique_colors(), 1);
    assert!(
        frame.luma_stddev() < 1e-6,
        "uniform frame stddev must be ~0"
    );
}

// ---------------------------------------------------------------------------
// PNG export
// ---------------------------------------------------------------------------

#[test]
fn headless_frame_png() {
    let headless = device();
    let frame = headless
        .render_triangle(&TriangleSpec::new(32, 32).with_color(Color::GREEN))
        .unwrap();
    let png = frame.to_png().unwrap();

    // PNG signature.
    assert_eq!(&png[..8], &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);

    // Decode with the png crate and verify dimensions + every pixel.
    // png 0.18 requires `BufRead + Seek`; a `Cursor` over the slice provides both.
    let mut decoder = png::Decoder::new(std::io::Cursor::new(&png[..]));
    {
        let info = decoder.read_header_info().unwrap();
        assert_eq!(info.width, 32);
        assert_eq!(info.height, 32);
        assert_eq!(info.color_type, png::ColorType::Rgba);
        assert_eq!(info.bit_depth, png::BitDepth::Eight);
    }
    let mut reader = decoder.read_info().unwrap();
    let mut decoded = vec![0u8; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut decoded).unwrap();
    decoded.truncate(info.buffer_size());
    assert_eq!(decoded, frame.rgba);

    // The centre pixel survives the round-trip.
    let decoded_frame = Frame::new(32, 32, decoded).unwrap();
    assert_eq!(decoded_frame.pixel(16, 16), Some([0, 255, 0, 255]));
}

#[test]
fn headless_frame_png_is_self_consistent() {
    let headless = device();
    let frame = headless
        .render_triangle(&TriangleSpec::new(16, 16).with_color(magenta()))
        .unwrap();
    let first = frame.to_png().unwrap();
    let second = frame.to_png().unwrap();
    assert_eq!(
        first, second,
        "encoding the same frame twice must be stable"
    );
    // A different color produces a different PNG.
    let other = headless
        .render_triangle(&TriangleSpec::new(16, 16).with_color(Color::BLUE))
        .unwrap();
    assert_ne!(first, other.to_png().unwrap());
}

// ---------------------------------------------------------------------------
// determinism
// ---------------------------------------------------------------------------

#[test]
fn headless_deterministic() {
    let headless = device();
    let spec = TriangleSpec::new(64, 64)
        .with_samples(4)
        .with_clear(Color::BLACK)
        .with_color(Color::BLUE);

    let first = headless.render_triangle(&spec).unwrap();
    let second = headless.render_triangle(&spec).unwrap();

    // CONTRACTS.md task note: "two renders of the same scene must produce
    // identical bytes".
    assert_eq!(
        first.rgba, second.rgba,
        "two renders of the same scene must produce identical bytes"
    );
    assert_eq!(
        first.to_png().unwrap(),
        second.to_png().unwrap(),
        "PNG exports of identical frames must be byte-identical"
    );
    // Timestamps are allowed to differ (they are wall-clock readback times).
    assert!(first.timestamp_ns > 0);
    assert!(second.timestamp_ns > 0);
}

#[test]
fn headless_deterministic_across_devices() {
    let first = device();
    let second = HeadlessDevice::new_sync(HEADLESS_BACKENDS)
        .expect("second headless device must be creatable");
    // Single-sample: two adapters may differ in MSAA support (the clamp is
    // per-adapter), so compare the non-MSAA path where every conformant
    // WebGPU implementation must produce identical bytes for a solid color.
    let spec = TriangleSpec::new(32, 32).with_color(magenta());
    let a = first.render_triangle(&spec).unwrap();
    let b = second.render_triangle(&spec).unwrap();
    assert_eq!(
        a.rgba, b.rgba,
        "a solid triangle is adapter-independent: two devices must agree"
    );
    // Deterministic PNG: identical pixels must encode to identical bytes on
    // both devices (the png crate embeds no timestamp or device metadata).
    assert_eq!(
        a.to_png().unwrap(),
        b.to_png().unwrap(),
        "PNG exports of adapter-independent frames must be byte-identical"
    );
}

// ---------------------------------------------------------------------------
// frame timing
// ---------------------------------------------------------------------------

#[test]
fn headless_frame_time() {
    let headless = device();
    let before = Frame::timestamp_now();
    let start = Instant::now();
    let frame = headless
        .render_triangle(&TriangleSpec::new(64, 64))
        .unwrap();
    let elapsed = start.elapsed();
    let after = Frame::timestamp_now();

    // timestamp_ns is a real Unix-epoch nanosecond timestamp captured at
    // readback time.
    assert!(
        frame.timestamp_ns >= before,
        "timestamp predates the render"
    );
    assert!(
        frame.timestamp_ns <= after,
        "timestamp postdates the readback"
    );
    assert!(
        frame.timestamp_ns > 1_700_000_000_000_000_000,
        "timestamp must be a modern Unix time"
    );

    // The render + readback completes in bounded time (CI sanity bound).
    assert!(elapsed.as_secs() < 30, "render + readback took {elapsed:?}");

    // A second frame has a non-decreasing timestamp.
    let second = headless
        .render_triangle(&TriangleSpec::new(64, 64))
        .unwrap();
    assert!(second.timestamp_ns >= frame.timestamp_ns);
}

// ---------------------------------------------------------------------------
// MSAA
// ---------------------------------------------------------------------------

#[test]
fn headless_msaa() {
    let headless = device();

    // 4x MSAA — the `antialias: true` default of examples/jsm/offscreen/scene.js.
    let spec = TriangleSpec::new(64, 64)
        .with_samples(4)
        .with_clear(Color::BLACK)
        .with_color(Color::RED);
    let frame = headless.render_triangle(&spec).unwrap();
    assert!(!frame.is_blank(0), "4x MSAA frame must not be blank");
    assert_eq!(frame.pixel(0, 0), Some([0, 0, 0, 255]));
    assert_eq!(frame.pixel(32, 32), Some([255, 0, 0, 255]));

    // WebGPU only guarantees sample counts 1 and 4; a request for 2 is
    // clamped to 1 (2x MSAA is adapter-specific and may require
    // TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES). The frame must still render.
    let clamped2 = headless
        .render_triangle(
            &TriangleSpec::new(64, 64)
                .with_samples(2)
                .with_color(Color::RED),
        )
        .unwrap();
    assert!(
        !clamped2.is_blank(0),
        "2x request clamped to 1 must still render"
    );
    assert_eq!(clamped2.pixel(32, 32), Some([255, 0, 0, 255]));

    // 1x (no MSAA) baseline.
    let frame = headless
        .render_triangle(
            &TriangleSpec::new(64, 64)
                .with_samples(1)
                .with_color(Color::RED),
        )
        .unwrap();
    assert!(!frame.is_blank(0));
    assert_eq!(frame.pixel(32, 32), Some([255, 0, 0, 255]));

    // Requesting more samples than WebGPU guarantees is clamped to 4, not an
    // error (agent-40 rule: "MSAA samples must be supported by the adapter;
    // fall back to 1").
    let clamped = headless
        .render_triangle(
            &TriangleSpec::new(64, 64)
                .with_samples(64)
                .with_color(Color::RED),
        )
        .unwrap();
    assert!(!clamped.is_blank(0));
    assert_eq!(clamped.pixel(32, 32), Some([255, 0, 0, 255]));
}

#[test]
fn headless_msaa_resolve_matches_non_msaa() {
    let headless = device();
    // For a solid triangle the MSAA-resolved frame and the plain frame agree
    // everywhere except on pixels straddling a geometric edge (1x samples the
    // pixel centre, 4x samples four standardized positions). Interior and
    // exterior pixels must be identical.
    let spec = |samples| {
        TriangleSpec::new(64, 64)
            .with_samples(samples)
            .with_clear(Color::BLACK)
            .with_color(magenta())
    };
    let plain = headless.render_triangle(&spec(1)).unwrap();
    let msaa = headless.render_triangle(&spec(4)).unwrap();
    // Centre (fully covered) and corners (fully uncovered) are exact.
    for (x, y) in [(32, 32), (0, 0), (63, 0), (0, 63), (63, 63)] {
        assert_eq!(plain.pixel(x, y), msaa.pixel(x, y), "pixel ({x}, {y})");
    }
    // At most a small fraction of pixels (the triangle perimeter) may differ.
    let differing = plain
        .rgba
        .chunks_exact(4)
        .zip(msaa.rgba.chunks_exact(4))
        .filter(|(a, b)| a != b)
        .count();
    let total = 64 * 64;
    assert!(
        differing * 100 < total * 10,
        "MSAA edge divergence too large: {differing}/{total} pixels"
    );
}

// ---------------------------------------------------------------------------
// explicit backends
// ---------------------------------------------------------------------------

#[test]
fn headless_primary_backends() {
    // CONTRACTS.md §14.4: VULKAN | DX12 | METAL, then GL fallback.
    let headless = HeadlessDevice::new_sync(Backends::VULKAN | Backends::DX12 | Backends::METAL)
        .expect("primary backends must yield an adapter (GL fallback included)");
    let frame = headless.render_triangle(&TriangleSpec::new(8, 8)).unwrap();
    assert!(!frame.is_blank(0));
}

// ---------------------------------------------------------------------------
// luminance / contrast bounds
// ---------------------------------------------------------------------------

/// BT.709 luma of magenta `(1, 0, 1)`: `0.2126 + 0.0722 = 0.2848`.
const MAGENTA_LUMA: f32 = 0.2126 + 0.0722;

/// Fraction of the framebuffer covered by the smoke-test triangle: the NDC
/// triangle `(-0.5,-0.5) (0.5,-0.5) (0,0.5)` has area `0.5` inside the
/// 4-square NDC viewport (`[-1,1]²`), i.e. 12.5%.
const TRIANGLE_COVERAGE: f32 = 0.125;

#[test]
fn headless_luminance_bounds() {
    let headless = device();

    // White triangle on opaque black: the mean BT.709 luma must land near
    // `TRIANGLE_COVERAGE` (rasterization fill rules move the edge by a few
    // pixels at most, so allow a generous band).
    let spec = TriangleSpec::new(64, 64)
        .with_clear(Color::BLACK)
        .with_color(Color::WHITE);
    let frame = headless.render_triangle(&spec).unwrap();

    // Normalized invariants: mean luma in [0, 1], contrast in [0, 0.5].
    let mean = frame.mean_luma();
    let stddev = frame.luma_stddev();
    assert!(
        (0.0..=1.0).contains(&mean),
        "mean luma must be normalized to [0, 1], got {mean}"
    );
    assert!(
        (0.0..=0.5).contains(&stddev),
        "luma stddev must be normalized to [0, 0.5], got {stddev}"
    );
    assert!(
        (mean - TRIANGLE_COVERAGE).abs() < 0.075,
        "mean luma {mean} outside the 12.5%-coverage band"
    );
    // Strong contrast: black background against a white triangle.
    assert!(
        (0.20..0.50).contains(&stddev),
        "contrast {stddev} outside the triangle band"
    );
    assert!(frame.unique_colors() >= 2);
    assert!(!frame.is_blank(0));

    // Saturated white: mean luma is exactly 1.0 and contrast collapses to 0.
    let white = headless
        .render_triangle(
            &TriangleSpec::new(32, 32)
                .with_clear(Color::WHITE)
                .with_color(Color::WHITE),
        )
        .unwrap();
    assert!((white.mean_luma() - 1.0).abs() < 1e-6);
    assert!(white.luma_stddev() < 1e-6);

    // Saturated black: mean luma is exactly 0.0.
    let black = headless
        .render_triangle(
            &TriangleSpec::new(32, 32)
                .with_clear(Color::BLACK)
                .with_color(Color::BLACK),
        )
        .unwrap();
    assert_eq!(black.mean_luma(), 0.0);
    assert!(black.luma_stddev() < 1e-6);
}

#[test]
fn headless_contrast_bounds() {
    let headless = device();

    // CPU-side reference: a 2x1 half-black/half-white frame has the maximum
    // possible binary-luma contrast (population stddev 0.5) and mean 0.5.
    let half = Frame::new(2, 1, vec![0, 0, 0, 255, 255, 255, 255, 255]).unwrap();
    assert!((half.mean_luma() - 0.5).abs() < 1e-6);
    assert!((half.luma_stddev() - 0.5).abs() < 1e-6);

    // GPU-rendered magenta triangle: mean luma is `MAGENTA_LUMA * coverage`
    // and contrast is `MAGENTA_LUMA * sqrt(p (1 - p))` for coverage p.
    let spec = TriangleSpec::new(64, 64)
        .with_clear(Color::BLACK)
        .with_color(magenta());
    let frame = headless.render_triangle(&spec).unwrap();
    let mean = frame.mean_luma();
    let stddev = frame.luma_stddev();
    let expected_mean = MAGENTA_LUMA * TRIANGLE_COVERAGE;
    let expected_stddev = MAGENTA_LUMA * (TRIANGLE_COVERAGE * (1.0 - TRIANGLE_COVERAGE)).sqrt();
    assert!(
        (mean - expected_mean).abs() < 0.02,
        "magenta mean luma {mean} deviates from {expected_mean}"
    );
    assert!(
        (stddev - expected_stddev).abs() < 0.02,
        "magenta contrast {stddev} deviates from {expected_stddev}"
    );

    // MSAA must not collapse contrast: the 4x resolve keeps interior and
    // exterior pixels exact, so the stddev stays in the same band.
    let msaa = headless
        .render_triangle(
            &TriangleSpec::new(64, 64)
                .with_samples(4)
                .with_clear(Color::BLACK)
                .with_color(magenta()),
        )
        .unwrap();
    assert!(
        msaa.luma_stddev() > 0.05,
        "MSAA resolve collapsed contrast: {}",
        msaa.luma_stddev()
    );
    assert!(
        (msaa.luma_stddev() - stddev).abs() < 0.02,
        "MSAA resolve shifted contrast from {stddev} to {}",
        msaa.luma_stddev()
    );

    // Uniform frames have zero contrast at any tolerance.
    let uniform = headless
        .render_triangle(
            &TriangleSpec::new(32, 32)
                .with_clear(Color::RED)
                .with_color(Color::RED),
        )
        .unwrap();
    assert!(uniform.luma_stddev() < 1e-6);
    assert_eq!(uniform.unique_colors(), 1);
}
