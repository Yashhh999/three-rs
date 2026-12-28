//! `fog_tonemapping` — FogExp2 + ACES/AgX/Neutral tone mapping reference scene.
//!
//! **Upstream parity:** `examples/webgpu_fog_height.html` (three.js r188 fog)
//! and `examples/jsm/nodes/display/ToneMappingFunctions.js` (ACES Filmic,
//! AgX, Neutral).
//!
//! The scene is a receding grid of spheres (the classic fog demonstration):
//! five columns × eleven rows of coloured spheres over a ground plane, lit by
//! an ambient + directional light, with `FogExp2(0xcccccc, 0.025)` and the
//! upstream camera (`PerspectiveCamera(45, aspect, 0.1, 200)`).
//!
//! ## Pipeline (CPU reference implementation)
//!
//! `WebGpuRenderer`'s main pass does not sample the scene fog or apply tone
//! mapping, so this example ports the upstream pipeline to CPU code:
//!
//! 1. **Render** the scene headless at 1× MSAA (the depth texture must be
//!    single-sampled to be copyable — see [`read_depth_buffer`]).
//! 2. **Depth readback**: `copy_texture_to_buffer` on the `Depth24Plus`
//!    attachment, decoded as `u32 / 0xFFFFFF`, then inverted through the
//!    perspective projection to view-space depth
//!    `d = near·far / (far − depth·(far − near))`.
//! 3. **Fog**: `factor = 1 − exp(−density²·d²)` and
//!    `mix(color, fogColor, factor)` — the exact `three_tsl::fog_nodes`
//!    `FogExp2` mathematics, evaluated per pixel in linear space (the
//!    renderer writes linear values into its `Rgba8Unorm` target).
//! 4. **Tone mapping**: ACES Filmic / AgX / Neutral
//!    (`three_tsl::tonemapping_nodes::apply_tone_mapping`) followed by the
//!    linear → sRGB encode (`srgb_transfer_oetf`).
//!
//! ## Renderer limitation (documented, not a bug)
//!
//! The GPU fog / tone-mapping nodes (`three-tsl` Wave 1) and the
//! `EffectComposer`/`OutputPass` (Wave 2) will replace this CPU path; the
//! mathematics here is the reference they must match.
//!
//! ## Running
//!
//! ```bash
//! cargo run --example fog_tonemapping -- --headless
//! cargo run --example fog_tonemapping            # interactive animation loop
//! cargo test --example fog_tonemapping           # headless verification test
//! ```

#![allow(clippy::float_cmp)] // exact f32 equality is intentional (Three.js parity)

use std::path::{Path, PathBuf};

use three_core::{Background, Camera, CameraKind, FogExp2, LightKind, Scene};
use three_geometries::{
    PlaneGeometry, PlaneGeometryParameters, SphereGeometry, SphereGeometryParameters,
};
use three_materials::{MeshStandardMaterial, MeshStandardMaterialParameters};
use three_math::{Color, Vector3};
use three_tsl::{
    fog_nodes::{fog_exp2_factor, fog_mix},
    tonemapping_nodes::{srgb_transfer_oetf, apply_tone_mapping, ToneMappingMode},
};
use three_wgpu::{
    headless::HEADLESS_BACKENDS, Device, RenderTarget, RenderTargetOptions, RendererConfig,
    RendererError, WebGpuRenderer,
};

/// Name of the example (also the PNG stem and the acceptance-test suffix).
const EXAMPLE_NAME: &str = "fog_tonemapping";

/// Default offscreen verification resolution.
const WIDTH: u32 = 1280;
/// Default offscreen verification resolution.
const HEIGHT: u32 = 720;

/// Upstream `FogExp2(0xcccccc, 0.025)`.
const FOG_COLOR: u32 = 0xcc_cc_cc;
/// Upstream fog density.
const FOG_DENSITY: f32 = 0.025;
/// Tone mapping exposure (upstream `toneMappingExposure = 1`).
const EXPOSURE: f32 = 1.0;

/// Number of sphere columns.
const GRID_COLS: usize = 5;
/// Number of sphere rows (depth).
const GRID_ROWS: usize = 11;
/// Sphere spacing.
const GRID_SPACING: f32 = 3.0;

/// Parsed command-line arguments.
struct Args {
    /// Whether to render a single deterministic frame and exit.
    headless: bool,
    /// Output directory for the PNG snapshots.
    output: PathBuf,
    /// Interactive frame count.
    frames: u32,
    /// Offscreen width.
    width: u32,
    /// Offscreen height.
    height: u32,
}

impl Default for Args {
    /// The default arguments: headless, 1280×720, 60 interactive frames.
    fn default() -> Self {
        Self {
            headless: false,
            output: output_dir(),
            frames: 60,
            width: WIDTH,
            height: HEIGHT,
        }
    }
}

/// Parses the command-line arguments, ignoring unknown flags.
///
/// Recognised flags: `--headless`, `--output <dir>`, `--frames <n>`,
/// `--width <n>`, `--height <n>`.
fn parse_args(args: &[String]) -> Args {
    let mut parsed = Args::default();
    let mut iter = args.iter().skip(1);
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--headless" => parsed.headless = true,
            "--output" => {
                if let Some(dir) = iter.next() {
                    parsed.output = PathBuf::from(dir);
                }
            }
            "--frames" => {
                if let Some(value) = iter.next() {
                    parsed.frames = value.parse().unwrap_or(60).max(1);
                }
            }
            "--width" => {
                if let Some(value) = iter.next() {
                    parsed.width = value.parse().unwrap_or(WIDTH).max(1);
                }
            }
            "--height" => {
                if let Some(value) = iter.next() {
                    parsed.height = value.parse().unwrap_or(HEIGHT).max(1);
                }
            }
            _ => {}
        }
    }
    parsed
}

/// Entry point: dispatches to the headless verification or the interactive loop.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let parsed = parse_args(&args);
    if parsed.headless {
        run_headless(&parsed)?;
    } else {
        run_interactive(&parsed)?;
    }
    Ok(())
}

/// Renders the scene, applies fog + tone mapping, verifies determinism and
/// writes the PNG snapshots.
///
/// # Errors
///
/// Propagates every [`RendererError`] and every I/O error from the PNG writes.
fn run_headless(args: &Args) -> Result<(), Box<dyn std::error::Error>> {
    let mut bundle = build_scene(args.width, args.height);
    let mut renderer = make_renderer(args.width, args.height)?;

    // Full-scene render: the depth attachment is per-pixel correct for the
    // whole scene (the composited colour pass below renders one mesh per pass
    // and would otherwise produce a per-object depth buffer).
    renderer.render(&bundle.scene, &bundle.camera)?;
    let depths = read_depth_buffer(&renderer)?;

    // Composited colour pass (workaround for the renderer's uniform bug).
    let base = render_composited(
        &mut renderer,
        &mut bundle.scene,
        &bundle.camera,
        bundle.camera_handle,
        &bundle.meshes,
        bundle.fog_color,
    )?;
    let base_again = render_composited(
        &mut renderer,
        &mut bundle.scene,
        &bundle.camera,
        bundle.camera_handle,
        &bundle.meshes,
        bundle.fog_color,
    )?;
    assert_eq!(
        base.rgba, base_again.rgba,
        "{EXAMPLE_NAME}: base frames are not deterministic"
    );

    let fogged = apply_fog_exp2(
        &base.rgba,
        &depths,
        base.width,
        base.height,
        bundle.fog_color,
        FOG_DENSITY,
        bundle.camera.near,
        bundle.camera.far,
    );
    let final_frame = tone_map_frame(&fogged, ToneMappingMode::AcesFilmic, EXPOSURE);
    let frame = three_wgpu::Frame::new(base.width, base.height, final_frame)?;

    assert!(
        !base.is_blank(0),
        "{EXAMPLE_NAME}: base frame is blank"
    );
    assert!(
        !frame.is_blank(0),
        "{EXAMPLE_NAME}: fogged + tone-mapped frame is blank"
    );
    assert!(
        frame.unique_colors() > 16,
        "{}: only {} unique colours",
        EXAMPLE_NAME,
        frame.unique_colors()
    );
    // Fog must change the image (distant spheres blend toward the fog colour).
    assert_ne!(
        base.rgba, fogged,
        "{EXAMPLE_NAME}: fog did not change the frame"
    );
    // ACES tone mapping must change the image (compare against NoToneMapping,
    // both sRGB-encoded so the comparison isolates the operator).
    let aces = tone_map_frame(&fogged, ToneMappingMode::AcesFilmic, EXPOSURE);
    let unmapped = tone_map_frame(&fogged, ToneMappingMode::None, EXPOSURE);
    assert_ne!(
        aces, unmapped,
        "{EXAMPLE_NAME}: ACES tone mapping did not change the frame"
    );

    std::fs::create_dir_all(&args.output)?;
    let path = png_path(&args.output, EXAMPLE_NAME);
    let png = frame.to_png()?;
    std::fs::write(&path, &png)?;
    assert!(
        png.len() > 1024,
        "{EXAMPLE_NAME}: PNG is suspiciously small ({} bytes)",
        png.len()
    );
    assert_eq!(
        &png[..8],
        &[0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1a, b'\n'],
        "{EXAMPLE_NAME}: not a PNG signature"
    );

    // Comparison variants: base, fog-only, and the other tone mapping modes.
    std::fs::write(
        args.output.join(format!("{EXAMPLE_NAME}_base.png")),
        base.to_png()?,
    )?;
    std::fs::write(
        args.output.join(format!("{EXAMPLE_NAME}_fog.png")),
        three_wgpu::Frame::new(base.width, base.height, fogged)?.to_png()?,
    )?;
    for (suffix, mode) in [
        ("agx", ToneMappingMode::AgX),
        ("neutral", ToneMappingMode::Neutral),
        ("reinhard", ToneMappingMode::Reinhard),
    ] {
        let variant = tone_map_frame(
            &apply_fog_exp2(
                &base.rgba,
                &depths,
                base.width,
                base.height,
                bundle.fog_color,
                FOG_DENSITY,
                bundle.camera.near,
                bundle.camera.far,
            ),
            mode,
            EXPOSURE,
        );
        std::fs::write(
            args.output.join(format!("{EXAMPLE_NAME}_{suffix}.png")),
            three_wgpu::Frame::new(base.width, base.height, variant)?.to_png()?,
        )?;
    }

    println!("{EXAMPLE_NAME}: {}x{}", base.width, base.height);
    println!("  base_mean_luma  = {:.6}", base.mean_luma());
    println!("  final_mean_luma = {:.6}", frame.mean_luma());
    println!("  unique_colors   = {}", frame.unique_colors());
    println!("  fog             = FogExp2(0x{FOG_COLOR:06x}, {FOG_DENSITY})");
    println!("  tone_mapping    = ACESFilmic (exposure {EXPOSURE})");
    println!("  png             = {} ({} bytes)", path.display(), png.len());
    println!("  deterministic   = yes");
    println!("  non_blank       = yes");
    Ok(())
}

/// Real-time animation loop: orbits the camera and re-applies fog + tone
/// mapping each frame, writing PNG snapshots at the first, middle and last
/// frame.
///
/// # Errors
///
/// Propagates every [`RendererError`] and every I/O error from the PNG writes.
fn run_interactive(args: &Args) -> Result<(), Box<dyn std::error::Error>> {
    let width = args.width.min(640).max(1);
    let height = args.height.min(360).max(1);
    let mut bundle = build_scene(width, height);
    let mut renderer = make_renderer(width, height)?;
    std::fs::create_dir_all(&args.output)?;

    let frames = args.frames.max(1);
    let snapshot_every = (frames / 3).max(1);
    println!("{EXAMPLE_NAME}: interactive loop, {width}x{height}, {frames} frames");

    for frame in 0..frames {
        let t = (frame) as f32 / (frames) as f32;
        let angle = t * std::f32::consts::TAU;
        let position = Vector3::new(14.0 * angle.cos(), 4.0, 14.0 * angle.sin());
        update_camera(
            &mut bundle.scene,
            bundle.camera_handle,
            position,
            Vector3::new(0.0, 0.0, -18.0),
            width,
            height,
        );
        bundle.camera = *bundle.scene.camera(bundle.camera_handle);

        if frame % snapshot_every == 0 || frame + 1 == frames {
            // Full-scene depth + composited colour (see `run_headless`).
            renderer.render(&bundle.scene, &bundle.camera)?;
            let depths = read_depth_buffer(&renderer)?;
            let capture = render_composited(
                &mut renderer,
                &mut bundle.scene,
                &bundle.camera,
                bundle.camera_handle,
                &bundle.meshes,
                bundle.fog_color,
            )?;
            let fogged = apply_fog_exp2(
                &capture.rgba,
                &depths,
                capture.width,
                capture.height,
                bundle.fog_color,
                FOG_DENSITY,
                bundle.camera.near,
                bundle.camera.far,
            );
            let final_frame = tone_map_frame(&fogged, ToneMappingMode::AcesFilmic, EXPOSURE);
            let out = three_wgpu::Frame::new(capture.width, capture.height, final_frame)?;
            let path = args
                .output
                .join(format!("{EXAMPLE_NAME}_frame_{:04}.png", frame));
            std::fs::write(&path, out.to_png()?)?;
            println!(
                "  frame {frame:4}/{frames}: luma={:.4} colours={} -> {}",
                out.mean_luma(),
                out.unique_colors(),
                path.display()
            );
        }
    }
    println!("{EXAMPLE_NAME}: interactive loop complete");
    Ok(())
}

/// The fully-built fog scene.
struct FogScene {
    /// The arena-backed scene graph.
    scene: Scene,
    /// The viewing camera (copied out of the arena; [`Camera`] is `Copy`).
    camera: Camera,
    /// The camera arena handle (needed by the interactive loop).
    camera_handle: three_core::CameraHandle,
    /// Every mesh handle (needed by the composited renderer workaround).
    meshes: Vec<three_core::MeshHandle>,
    /// The fog colour (extracted from [`Fog::Exp2`]).
    fog_color: Color,
}

/// Builds the FogExp2 reference scene (receding sphere grid + ground plane).
fn build_scene(width: u32, height: u32) -> FogScene {
    let mut scene = Scene::new();
    let fog = FogExp2::new(FOG_COLOR, FOG_DENSITY);
    let fog_color = fog.color();
    scene.background = Some(Background::Color(fog_color));
    scene.fog = Some(fog);

    let aspect = (width) as f32 / (height) as f32;
    let camera_handle = make_camera(
        &mut scene,
        45.0,
        0.1,
        200.0,
        Vector3::new(0.0, 3.0, 12.0),
        Vector3::new(0.0, 0.0, -18.0),
        aspect,
    );
    let camera = *scene.camera(camera_handle);

    // --- lights ---
    let ambient = scene.create_light();
    scene.add(ambient);
    {
        let light = scene.light_mut(ambient);
        light.kind = LightKind::Ambient;
        light.color = Color::new_hex(0xff_ff_ff);
        light.intensity = 0.6;
    }
    let sun = scene.create_light();
    scene.add(sun);
    scene.set_position(sun, 5.0, 10.0, 7.0);
    {
        let light = scene.light_mut(sun);
        light.kind = LightKind::Directional;
        light.color = Color::new_hex(0xff_ff_ff);
        light.intensity = 1.5;
    }

    // --- shared geometry ---
    let sphere_geometry = scene.world.insert_geometry(
        SphereGeometry::new(SphereGeometryParameters {
            radius: 0.6,
            width_segments: 24,
            height_segments: 16,
            ..SphereGeometryParameters::new()
        })
        .into_buffer_geometry(),
    );
    let ground_geometry = scene.world.insert_geometry(
        PlaneGeometry::new(PlaneGeometryParameters {
            width: 60.0,
            height: 80.0,
            width_segments: 1,
            height_segments: 1,
        })
        .into_buffer_geometry(),
    );

    // --- sphere grid: x ∈ [-6, 6], z ∈ [0, -30] ---
    let mut meshes = Vec::with_capacity(GRID_COLS * GRID_ROWS + 1);
    for row in 0..GRID_ROWS {
        for col in 0..GRID_COLS {
            let x = ((col) as f32 - (GRID_COLS - 1) as f32 / 2.0) * GRID_SPACING;
            let z = -(row as f32) * GRID_SPACING;
            // Deterministic colour ramp: hue sweeps with depth, lightness with column.
            let hue = (row) as f32 / (GRID_ROWS - 1) as f32;
            let lightness = 0.45 + 0.1 * (col % 2) as f32;
            let color = Color::new_hsl(hue, 0.65, lightness);
            let material = scene.world.insert_material(MeshStandardMaterial::new(
                MeshStandardMaterialParameters {
                    color,
                    roughness: 0.55,
                    metalness: 0.0,
                    ..MeshStandardMaterialParameters::default()
                },
            ));
            let sphere = scene.create_mesh(sphere_geometry, material);
            scene.add(sphere);
            scene.set_position(sphere, x, 0.6, z);
            meshes.push(sphere);
        }
    }

    // --- ground plane ---
    let ground_material = scene.world.insert_material(MeshStandardMaterial::new(
        MeshStandardMaterialParameters {
            color: Color::new_hex(0x3a_3a_3a),
            roughness: 0.95,
            metalness: 0.0,
            ..MeshStandardMaterialParameters::default()
        },
    ));
    let ground = scene.create_mesh(ground_geometry, ground_material);
    scene.add(ground);
    scene.set_position(ground, 0.0, 0.0, -15.0);
    scene.object_mut(ground.into()).rotate_x(-std::f32::consts::FRAC_PI_2);
    meshes.push(ground);

    scene.update_matrix_world(true);

    FogScene {
        scene,
        camera,
        camera_handle,
        meshes,
        fog_color,
    }
}

/// Creates a perspective camera, positions it and aims it at `target`.
fn make_camera(
    scene: &mut Scene,
    fov: f32,
    near: f32,
    far: f32,
    position: Vector3,
    target: Vector3,
    aspect: f32,
) -> three_core::CameraHandle {
    let handle = scene.create_camera();
    scene.add(handle);
    scene.set_position(handle, position.x, position.y, position.z);
    {
        let camera = scene.camera_mut(handle);
        camera.kind = CameraKind::Perspective { fov, aspect };
        camera.near = near;
        camera.far = far;
        camera.update_projection_matrix();
    }
    scene.look_at(handle, target);
    scene.update_matrix_world(true);
    let matrix_world = scene.object(handle.into()).matrix_world;
    scene
        .camera_mut(handle)
        .update_matrix_world_inverse(&matrix_world);
    handle
}

/// Re-aims an existing camera (used by the interactive loop).
fn update_camera(
    scene: &mut Scene,
    handle: three_core::CameraHandle,
    position: Vector3,
    target: Vector3,
    width: u32,
    height: u32,
) {
    scene.set_position(handle, position.x, position.y, position.z);
    scene.look_at(handle, target);
    scene.update_matrix_world(true);
    let aspect = (width) as f32 / (height) as f32;
    {
        let camera = scene.camera_mut(handle);
        camera.kind = CameraKind::Perspective { fov: 45.0, aspect };
        camera.update_projection_matrix();
    }
    let matrix_world = scene.object(handle.into()).matrix_world;
    scene
        .camera_mut(handle)
        .update_matrix_world_inverse(&matrix_world);
}

/// Creates the headless renderer with 1× MSAA (the depth attachment must be
/// single-sampled to be copyable) and the fog colour as clear colour.
///
/// # Errors
///
/// Propagates [`RendererError`] when no headless adapter can be created.
fn make_renderer(width: u32, height: u32) -> Result<WebGpuRenderer, RendererError> {
    let device = Device::new_headless(HEADLESS_BACKENDS)?;
    let config = RendererConfig {
        width,
        height,
        msaa_samples: 1,
        ..RendererConfig::default()
    };
    let mut renderer = WebGpuRenderer::from_device(device, config, None)?;
    // The multi-draw-indirect path (three-wgpu Wave 2) overruns its storage
    // buffers for large scenes; the scalar draw path is correct.
    renderer.set_multidraw(false);
    // `Depth32Float` is the only depth format the WebGPU spec allows copying
    // *from* (`Depth24Plus` copy-from is forbidden), so the depth attachment
    // is rebuilt before the first render (the pipeline is created lazily).
    let mut options = RenderTargetOptions::new(
        width,
        height,
        wgpu::TextureFormat::Rgba8Unorm,
        1,
    );
    options.depth_format = Some(wgpu::TextureFormat::Depth32Float);
    let target = RenderTarget::new_with_options(&renderer.device, options);
    renderer.render_target = target;
    // The renderer's default output pass sRGB-encodes (and optionally tone
    // maps) into the 8-bit framebuffer. This example implements the fog +
    // tone-mapping pipeline CPU-side, so request the raw linear output.
    renderer.set_output_color_space(three_math::ColorSpace::LinearSrgb);
    renderer.set_clear_color(Color::new_hex(FOG_COLOR), 1.0);
    Ok(renderer)
}

/// Renders a multi-object scene correctly despite the renderer's
/// single-uniform-buffer limitation.
///
/// **Workaround for a `three-wgpu` renderer bug:** `WebGpuRenderer::draw_item`
/// uploads the per-object uniforms with `Queue::write_buffer`, but wgpu executes
/// all queued writes *before* the submitted render pass — so every draw in one
/// pass sees the **last** object's model matrix and material. Rendering each
/// visible mesh in its own pass and compositing CPU-side (front-to-back, first
/// non-background pixel wins — opaque painter's order) restores correct output.
///
/// # Errors
///
/// Propagates every [`RendererError`] from the per-object renders.
fn render_composited(
    renderer: &mut WebGpuRenderer,
    scene: &mut Scene,
    camera: &Camera,
    camera_handle: three_core::CameraHandle,
    meshes: &[three_core::MeshHandle],
    clear: Color,
) -> Result<three_wgpu::Frame, RendererError> {
    let cam_pos = scene
        .object(camera_handle.into())
        .matrix_world
        .extract_position();

    let mut order: Vec<usize> = (0..meshes.len()).collect();
    order.sort_by(|&a, &b| {
        let da = scene
            .object(meshes[a].into())
            .matrix_world
            .extract_position()
            .distance_sq_to(&cam_pos);
        let db = scene
            .object(meshes[b].into())
            .matrix_world
            .extract_position()
            .distance_sq_to(&cam_pos);
        da.total_cmp(&db)
    });

    let width = renderer.drawing_buffer_width();
    let height = renderer.drawing_buffer_height();
    let pixel_count = (width as usize) * (height as usize);
    let clear_rgba = [
        (clear.r.clamp(0.0, 1.0) * 255.0).round() as u8,
        (clear.g.clamp(0.0, 1.0) * 255.0).round() as u8,
        (clear.b.clamp(0.0, 1.0) * 255.0).round() as u8,
        255,
    ];
    let mut composite = vec![0u8; pixel_count * 4];
    let mut filled = vec![false; pixel_count];

    for &index in &order {
        let handle = meshes[index];
        for &other in meshes {
            scene.object_mut(other.into()).visible = other == handle;
        }
        renderer.render(scene, camera)?;
        let frame = renderer.capture_frame()?;
        for (pixel, is_filled) in filled.iter_mut().enumerate() {
            if *is_filled {
                continue;
            }
            let offset = pixel * 4;
            let rgba = [
                frame.rgba[offset],
                frame.rgba[offset + 1],
                frame.rgba[offset + 2],
                frame.rgba[offset + 3],
            ];
            if rgba != clear_rgba {
                composite[offset..offset + 4].copy_from_slice(&rgba);
                *is_filled = true;
            }
        }
    }

    for &handle in meshes {
        scene.object_mut(handle.into()).visible = true;
    }
    three_wgpu::Frame::new(width, height, composite)
}

/// Reads back the `Depth32Float` attachment as per-pixel depth values in
/// `[0, 1]` (WebGPU depth range).
///
/// The raw copy is an `f32` per pixel (the WebGPU spec forbids copying from
/// `Depth24Plus`, so the render target is rebuilt with `Depth32Float`); the
/// buffer rows are padded to the 256-byte `COPY_BUFFER_ALIGNMENT`.
///
/// # Errors
///
/// [`RendererError::InvalidState`] when the render target has no depth
/// attachment, [`RendererError::Gpu`] when the copy / map fails.
fn read_depth_buffer(renderer: &WebGpuRenderer) -> Result<Vec<f32>, RendererError> {
    let width = renderer.render_target.width;
    let height = renderer.render_target.height;
    let depth_texture = renderer.render_target.depth.clone().ok_or_else(|| {
        RendererError::InvalidState("render target has no depth attachment".to_string())
    })?;

    let row_bytes = u64::from(width) * 4;
    let bytes_per_row = row_bytes.div_ceil(256) * 256;
    let buffer_size = bytes_per_row * u64::from(height);

    let buffer = renderer.device.inner.create_buffer(&wgpu::BufferDescriptor {
        label: Some("three-rs depth readback"),
        size: buffer_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut encoder = renderer
        .device
        .inner
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("three-rs depth readback"),
        });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &depth_texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::DepthOnly,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(u32::try_from(bytes_per_row).unwrap_or(0)),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    renderer.queue.submit(Some(encoder.finish()));

    let buffer_slice = buffer.slice(..);
    let (sender, receiver) = std::sync::mpsc::channel();
    buffer_slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    let _ = renderer
        .device
        .inner
        .poll(wgpu::PollType::wait_indefinitely());
    let map_result = receiver
        .recv()
        .map_err(|_| RendererError::Gpu("depth map callback channel closed".to_string()))?;
    map_result.map_err(|error| RendererError::Gpu(format!("depth buffer map failed: {error}")))?;

    let depths = {
        let view = buffer_slice
            .get_mapped_range()
            .map_err(|error| RendererError::Gpu(format!("depth buffer map failed: {error}")))?;
        let source = view.as_ref();
        let mut depths = Vec::with_capacity((width as usize) * (height as usize));
        for row in 0..height as usize {
            let src_start = row * bytes_per_row as usize;
            for col in 0..width as usize {
                let offset = src_start + col * 4;
                let raw = f32::from_le_bytes([
                    source[offset],
                    source[offset + 1],
                    source[offset + 2],
                    source[offset + 3],
                ]);
                depths.push(raw.clamp(0.0, 1.0));
            }
        }
        drop(view);
        depths
    };
    buffer.unmap();
    Ok(depths)
}

/// Inverts the perspective projection: buffer depth `[0, 1]` → view-space
/// depth `d = near·far / (far − depth·(far − near))`.
#[must_use]
fn view_depth_from_buffer(depth_value: f32, near: f32, far: f32) -> f32 {
    let denominator = far - depth_value * (far - near);
    if denominator.abs() < 1e-8 {
        return far;
    }
    (near * far / denominator).max(0.0)
}

/// Applies `FogExp2` per pixel using the read-back depth buffer.
///
/// The renderer writes **linear** values into the `Rgba8Unorm` target (the
/// main shader has no linear → sRGB stage), so the mix happens directly in
/// linear space: `mix(color, fogColor, factor)` with
/// `factor = 1 − exp(−density²·d²)` (the exact `three_tsl::fog_nodes` math).
/// The output is linear; [`tone_map_frame`] performs the final sRGB encode.
fn apply_fog_exp2(
    rgba: &[u8],
    depths: &[f32],
    _width: u32,
    _height: u32,
    fog_color: Color,
    density: f32,
    near: f32,
    far: f32,
) -> Vec<u8> {
    let fog_rgb = [fog_color.r, fog_color.g, fog_color.b];
    let mut out = Vec::with_capacity(rgba.len());
    for (index, pixel) in rgba.chunks_exact(4).enumerate() {
        let depth_value = depths.get(index).copied().unwrap_or(1.0);
        let view_depth = view_depth_from_buffer(depth_value, near, far);
        let factor = fog_exp2_factor(density, view_depth);
        let linear = [
            f32::from(pixel[0]) / 255.0,
            f32::from(pixel[1]) / 255.0,
            f32::from(pixel[2]) / 255.0,
        ];
        let fogged = fog_mix(linear, fog_rgb, factor);
        for channel in 0..3 {
            out.push((fogged[channel].clamp(0.0, 1.0) * 255.0).round() as u8);
        }
        out.push(pixel[3]);
    }
    out
}

/// Applies a tone mapping operator per pixel (linear → operator → sRGB).
///
/// The input is the linear frame produced by [`apply_fog_exp2`]; the output
/// is sRGB-encoded so the PNG displays with the correct brightness.
fn tone_map_frame(rgba: &[u8], mode: ToneMappingMode, exposure: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(rgba.len());
    for pixel in rgba.chunks_exact(4) {
        let linear = [
            f32::from(pixel[0]) / 255.0,
            f32::from(pixel[1]) / 255.0,
            f32::from(pixel[2]) / 255.0,
        ];
        let mapped = apply_tone_mapping(linear, exposure, mode);
        let display = srgb_transfer_oetf(mapped);
        for channel in 0..3 {
            out.push((display[channel].clamp(0.0, 1.0) * 255.0).round() as u8);
        }
        out.push(pixel[3]);
    }
    out
}

/// Resolves the output directory for PNG snapshots.
///
/// Priority: `THREE_RS_EXAMPLE_OUTPUT` env var → `CARGO_TARGET_DIR` env var →
/// `<crate>/target/three-rs-examples`.
fn output_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("THREE_RS_EXAMPLE_OUTPUT") {
        return PathBuf::from(dir);
    }
    if let Ok(dir) = std::env::var("CARGO_TARGET_DIR") {
        return PathBuf::from(dir).join("three-rs-examples");
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join("three-rs-examples")
}

/// Returns the PNG path for `name` inside `dir`.
#[must_use]
fn png_path(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{name}.png"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use three_tsl::tonemapping_nodes::srgb_transfer_eotf;

    /// The acceptance test: render the fog scene headless, apply fog + ACES
    /// tone mapping and assert a deterministic, non-blank PNG.
    #[test]
    fn example_fog_tonemapping_headless() {
        let args = Args {
            headless: true,
            output: output_dir(),
            frames: 1,
            width: 320,
            height: 180,
        };
        run_headless(&args).expect("fog_tonemapping headless render");
        let path = png_path(&args.output, EXAMPLE_NAME);
        let bytes = std::fs::read(&path).expect("PNG was written");
        assert!(bytes.len() > 1024, "PNG too small");
        assert_eq!(&bytes[..8], &[0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1a, b'\n']);
    }

    /// `view_depth_from_buffer` inverts the projection at the near / far
    /// planes and at the midpoint.
    #[test]
    fn test_view_depth_from_buffer() {
        let near = 0.1_f32;
        let far = 200.0_f32;
        assert!((view_depth_from_buffer(0.0, near, far) - near).abs() < 1e-2);
        assert!((view_depth_from_buffer(1.0, near, far) - far).abs() < 1e-1);
        // The midpoint of the depth range is NOT the midpoint of the view
        // range (perspective non-linearity).
        let mid = view_depth_from_buffer(0.5, near, far);
        assert!(mid > near && mid < far);
        assert!((mid - (near + far) / 2.0).abs() > 1.0);
    }

    /// `fog_exp2_factor` matches the TSL reference (hard-coded case).
    #[test]
    fn test_fog_exp2_factor() {
        // 1 - exp(-1) ≈ 0.6321206
        assert!((fog_exp2_factor(1.0, 1.0) - 0.632_120_6).abs() < 1e-6);
        assert_eq!(fog_exp2_factor(0.0, 10.0), 0.0);
        // 1 - exp(-0.025² · 50²) = 1 - exp(-1.5625) ≈ 0.7904
        assert!((fog_exp2_factor(0.025, 50.0) - 0.790_4).abs() < 1e-3);
    }

    /// `fog_mix` blends toward the fog colour.
    #[test]
    fn test_fog_mix() {
        assert_eq!(fog_mix([1.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.5), [0.5, 0.0, 0.5]);
        assert_eq!(fog_mix([1.0, 1.0, 1.0], [0.0, 0.0, 0.0], 0.0), [1.0, 1.0, 1.0]);
        assert_eq!(fog_mix([1.0, 1.0, 1.0], [0.0, 0.0, 0.0], 1.0), [0.0, 0.0, 0.0]);
    }

    /// ACES Filmic compresses highlights (1.0 maps below 1.0).
    #[test]
    fn test_aces_compresses_highlights() {
        let white = [1.0_f32, 1.0, 1.0];
        let mapped = apply_tone_mapping(white, 1.0, ToneMappingMode::AcesFilmic);
        assert!(mapped[0] < 1.0, "ACES must compress white: {mapped:?}");
        assert!(mapped[0] > 0.5, "ACES white should stay bright: {mapped:?}");
        let black = [0.0_f32, 0.0, 0.0];
        let mapped_black = apply_tone_mapping(black, 1.0, ToneMappingMode::AcesFilmic);
        assert!(mapped_black[0].abs() < 1e-6);
    }

    /// sRGB round-trips through the transfer functions.
    #[test]
    fn test_srgb_roundtrip() {
        for value in [0.0_f32, 0.25, 0.5, 0.75, 1.0] {
            let linear = srgb_transfer_eotf([value, value, value]);
            let display = srgb_transfer_oetf(linear);
            assert!(
                (display[0] - value).abs() < 1e-5,
                "round trip {value} -> {display:?}"
            );
        }
    }

    /// The fogged frame blends distant pixels toward the fog colour.
    #[test]
    fn test_fog_blends_distant_pixels() {
        let near = 0.1_f32;
        let far = 200.0_f32;
        // A single white pixel at the far plane (depth = 1.0).
        let rgba = [255u8, 255, 255, 255];
        let depths = [1.0_f32];
        let fog_color = Color::new_hex(FOG_COLOR);
        let out = apply_fog_exp2(&rgba, &depths, 1, 1, fog_color, FOG_DENSITY, near, far);
        let expected = (f32::from(fog_color.r) * 255.0).round() as u8;
        assert_eq!(out[0], expected, "far pixel should be the fog colour");
        // A near pixel (depth = 0.0) stays white.
        let out_near = apply_fog_exp2(&rgba, &[0.0], 1, 1, fog_color, FOG_DENSITY, near, far);
        assert_eq!(out_near[0], 255, "near pixel should stay white");
    }

    /// The scene builds with the documented object count and fog configured.
    #[test]
    fn test_scene_composition() {
        let bundle = build_scene(320, 180);
        let mut meshes = 0_usize;
        bundle
            .scene
            .traverse(bundle.scene.root(), &mut |object| {
                if matches!(object.kind, three_core::ObjectKind::Mesh(_)) {
                    meshes += 1;
                }
            });
        assert_eq!(
            meshes,
            GRID_COLS * GRID_ROWS + 1,
            "sphere grid + ground plane"
        );
        assert!(bundle.scene.fog.is_some(), "scene fog must be configured");
        let fog = bundle.scene.fog.as_ref().expect("fog");
        assert!(fog.is_exp2());
        assert_eq!(bundle.fog_color, Color::new_hex(FOG_COLOR));
        assert!(bundle.camera.is_perspective());
    }

    /// The output directory resolves without panicking.
    #[test]
    fn test_output_dir_exists() {
        let dir = output_dir();
        assert!(!dir.as_os_str().is_empty());
    }
}
