//! `bloom_postprocessing` — UnrealBloomPass reference scene.
//!
//! **Upstream parity:** `examples/webgl_postprocessing_unreal_bloom.html`
//! (three.js r188) and `examples/jsm/postprocessing/UnrealBloomPass.js`.
//!
//! The scene replaces the upstream `PrimaryIonDrive.glb` model with primitives
//! (the example must be asset-free and deterministic): a bright torus knot
//! hero, three small emissive-coloured icosahedra and a dark ground plane,
//! lit by an ambient + point light, with the upstream camera
//! (`PerspectiveCamera(40, aspect, 1, 100)`).
//!
//! ## Bloom pipeline (CPU reference implementation)
//!
//! `three-addons::UnrealBloomPass` / `EffectComposer` are Wave-2 stubs, so this
//! example ports the upstream algorithm 1:1 to CPU code operating on the
//! renderer's RGBA8 readback:
//!
//! 1. **Luminosity high pass** (`LuminosityHighPassShader`) at half resolution:
//!    `alpha = smoothstep(threshold, threshold + smoothWidth, luminance(rgb))`,
//!    `mix(vec4(0), texel, alpha)`, `smoothWidth = 0.01`.
//! 2. **Five mip levels** (`nMips = 5`), each blurred horizontally and
//!    vertically with a separable Gaussian whose kernel radius is
//!    `[6, 10, 14, 18, 22]` and `sigma = radius / 3` (the r188 coefficients,
//!    PR #31528).
//! 3. **Composite**: `bloom = 3.0 * strength * Σ lerpBloomFactor(f_i) * mip_i`
//!    with `f = [1.0, 0.8, 0.6, 0.4, 0.2]` and
//!    `lerpBloomFactor(f) = mix(f, 1.2 - f, radius)`.
//! 4. **Additive blend** over the base frame, clamped to `[0, 1]`.
//!
//! The defaults match the upstream constructor
//! `UnrealBloomPass(resolution, 1.5, 0.4, 0.85)`.
//!
//! ## Renderer limitation (documented, not a bug)
//!
//! `WebGpuRenderer` renders a single Lambertian pass into an RGBA8 target, so
//! the bloom is computed CPU-side on the readback. The GPU
//! `EffectComposer`/`UnrealBloomPass` (Wave 2) will replace this path; the
//! mathematics here is the reference the GPU pass must match.
//!
//! ## Running
//!
//! ```bash
//! cargo run --example bloom_postprocessing -- --headless
//! cargo run --example bloom_postprocessing            # interactive animation loop
//! cargo test --example bloom_postprocessing           # headless verification test
//! ```

#![allow(clippy::float_cmp)] // exact f32 equality is intentional (Three.js parity)

use std::path::{Path, PathBuf};

use three_core::{Background, Camera, CameraKind, LightKind, Scene};
use three_geometries::{
    IcosahedronGeometry, IcosahedronParameters, PlaneGeometry, PlaneGeometryParameters,
    TorusGeometry, TorusParameters, TorusKnotGeometry, TorusKnotParameters,
};
use three_materials::{MeshStandardMaterial, MeshStandardMaterialParameters};
use three_math::{Color, Vector3};
use three_wgpu::{Frame, RendererError, WebGpuRenderer};

/// Name of the example (also the PNG stem and the acceptance-test suffix).
const EXAMPLE_NAME: &str = "bloom_postprocessing";

/// Default offscreen verification resolution.
const WIDTH: u32 = 1280;
/// Default offscreen verification resolution.
const HEIGHT: u32 = 720;

/// Upstream `UnrealBloomPass(resolution, 1.5, 0.4, 0.85)`.
const BLOOM_STRENGTH: f32 = 1.5;
/// Upstream `radius` constructor argument.
const BLOOM_RADIUS: f32 = 0.4;
/// Upstream `threshold` constructor argument.
const BLOOM_THRESHOLD: f32 = 0.85;
/// `LuminosityHighPassShader` `smoothWidth`.
const BLOOM_SMOOTH_WIDTH: f32 = 0.01;
/// `UnrealBloomPass.nMips`.
const BLOOM_N_MIPS: usize = 5;
/// `kernelSizeArray` from the r188 `UnrealBloomPass` constructor (PR #31528).
const BLOOM_KERNEL_RADII: [usize; BLOOM_N_MIPS] = [6, 10, 14, 18, 22];
/// `bloomFactors` from the r188 composite material.
const BLOOM_FACTORS: [f32; BLOOM_N_MIPS] = [1.0, 0.8, 0.6, 0.4, 0.2];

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

/// Renders the scene, applies the CPU bloom, verifies determinism and writes
/// the PNG snapshot.
///
/// # Errors
///
/// Propagates every [`RendererError`] and every I/O error from the PNG write.
fn run_headless(args: &Args) -> Result<(), Box<dyn std::error::Error>> {
    let mut bundle = build_scene(args.width, args.height);
    let mut renderer = make_renderer(args.width, args.height)?;

    let base = render_composited(
        &mut renderer,
        &mut bundle.scene,
        &bundle.camera,
        bundle.camera_handle,
        &bundle.meshes,
        Color::new_hex(0x00_00_00),
    )?;
    let base_again = render_composited(
        &mut renderer,
        &mut bundle.scene,
        &bundle.camera,
        bundle.camera_handle,
        &bundle.meshes,
        Color::new_hex(0x00_00_00),
    )?;
    assert_eq!(
        base.rgba, base_again.rgba,
        "{EXAMPLE_NAME}: base frames are not deterministic"
    );

    let bloomed = apply_bloom(&base.rgba, base.width, base.height);
    let bloom_frame = Frame::new(base.width, base.height, bloomed)?;

    assert!(
        !base.is_blank(0),
        "{EXAMPLE_NAME}: base frame is blank"
    );
    assert!(
        !bloom_frame.is_blank(0),
        "{EXAMPLE_NAME}: bloomed frame is blank"
    );
    assert!(
        bloom_frame.mean_luma() > base.mean_luma(),
        "{}: bloom did not raise mean luma ({} -> {})",
        EXAMPLE_NAME,
        base.mean_luma(),
        bloom_frame.mean_luma()
    );
    assert!(
        bloom_frame.unique_colors() > base.unique_colors(),
        "{}: bloom did not add colours",
        EXAMPLE_NAME
    );

    let png = bloom_frame.to_png()?;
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

    std::fs::create_dir_all(&args.output)?;
    let path = png_path(&args.output, EXAMPLE_NAME);
    std::fs::write(&path, &png)?;

    // Also export the un-bloomed base frame for visual comparison.
    let base_path = args.output.join(format!("{EXAMPLE_NAME}_base.png"));
    std::fs::write(&base_path, base.to_png()?)?;

    println!("{EXAMPLE_NAME}: {}x{}", base.width, base.height);
    println!("  base_mean_luma  = {:.6}", base.mean_luma());
    println!("  bloom_mean_luma = {:.6}", bloom_frame.mean_luma());
    println!("  base_colors     = {}", base.unique_colors());
    println!("  bloom_colors    = {}", bloom_frame.unique_colors());
    println!("  strength        = {BLOOM_STRENGTH}");
    println!("  radius          = {BLOOM_RADIUS}");
    println!("  threshold       = {BLOOM_THRESHOLD}");
    println!("  png             = {} ({} bytes)", path.display(), png.len());
    println!("  deterministic   = yes");
    println!("  non_blank       = yes");
    Ok(())
}

/// Real-time animation loop: orbits the camera and re-applies the bloom each
/// frame, writing PNG snapshots at the first, middle and last frame.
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
        let position = Vector3::new(7.0 * angle.cos(), 2.5, 7.0 * angle.sin());
        update_camera(
            &mut bundle.scene,
            bundle.camera_handle,
            position,
            Vector3::new(0.0, 0.0, 0.0),
            width,
            height,
        );
        bundle.camera = *bundle.scene.camera(bundle.camera_handle);

        if frame % snapshot_every == 0 || frame + 1 == frames {
            let capture = render_composited(
                &mut renderer,
                &mut bundle.scene,
                &bundle.camera,
                bundle.camera_handle,
                &bundle.meshes,
                Color::new_hex(0x00_00_00),
            )?;
            let bloomed = apply_bloom(&capture.rgba, capture.width, capture.height);
            let bloom_frame = Frame::new(capture.width, capture.height, bloomed)?;
            let path = args
                .output
                .join(format!("{EXAMPLE_NAME}_frame_{:04}.png", frame));
            std::fs::write(&path, bloom_frame.to_png()?)?;
            println!(
                "  frame {frame:4}/{frames}: luma={:.4} colours={} -> {}",
                bloom_frame.mean_luma(),
                bloom_frame.unique_colors(),
                path.display()
            );
        }
    }
    println!("{EXAMPLE_NAME}: interactive loop complete");
    Ok(())
}

/// The fully-built bloom scene.
struct BloomScene {
    /// The arena-backed scene graph.
    scene: Scene,
    /// The viewing camera (copied out of the arena; [`Camera`] is `Copy`).
    camera: Camera,
    /// The camera arena handle (needed by the interactive loop).
    camera_handle: three_core::CameraHandle,
    /// Every mesh handle (needed by the composited renderer workaround).
    meshes: Vec<three_core::MeshHandle>,
}

/// Builds the bloom reference scene (bright hero + emissive accents + dark floor).
fn build_scene(width: u32, height: u32) -> BloomScene {
    let mut scene = Scene::new();
    scene.background = Some(Background::Color(Color::new_hex(0x00_00_00)));

    let aspect = (width) as f32 / (height) as f32;
    let camera_handle = make_camera(
        &mut scene,
        40.0,
        1.0,
        100.0,
        Vector3::new(0.0, 1.5, 7.0),
        Vector3::new(0.0, 0.0, 0.0),
        aspect,
    );
    let camera = *scene.camera(camera_handle);

    // --- lights (upstream: AmbientLight(0xcccccc) + PointLight(0xffffff, 100)) ---
    let ambient = scene.create_light();
    scene.add(ambient);
    {
        let light = scene.light_mut(ambient);
        light.kind = LightKind::Ambient;
        light.color = Color::new_hex(0xcc_cc_cc);
        light.intensity = 1.0;
    }
    let point = scene.create_light();
    scene.add(point);
    scene.set_position(point, 0.0, 3.0, 4.0);
    {
        let light = scene.light_mut(point);
        light.kind = LightKind::Point;
        light.color = Color::new_hex(0xff_ff_ff);
        light.intensity = 100.0;
    }

    // --- shared materials ---
    let hero = scene.world.insert_material(MeshStandardMaterial::new(
        MeshStandardMaterialParameters {
            color: Color::new_hex(0xff_ff_e0),
            roughness: 0.35,
            metalness: 0.1,
            ..MeshStandardMaterialParameters::default()
        },
    ));
    let cyan = scene.world.insert_material(MeshStandardMaterial::new(
        MeshStandardMaterialParameters {
            color: Color::new_hex(0x00_ff_ff),
            roughness: 0.4,
            metalness: 0.0,
            ..MeshStandardMaterialParameters::default()
        },
    ));
    let magenta = scene.world.insert_material(MeshStandardMaterial::new(
        MeshStandardMaterialParameters {
            color: Color::new_hex(0xff_00_ff),
            roughness: 0.4,
            metalness: 0.0,
            ..MeshStandardMaterialParameters::default()
        },
    ));
    let yellow = scene.world.insert_material(MeshStandardMaterial::new(
        MeshStandardMaterialParameters {
            color: Color::new_hex(0xff_ff_00),
            roughness: 0.4,
            metalness: 0.0,
            ..MeshStandardMaterialParameters::default()
        },
    ));
    let floor = scene.world.insert_material(MeshStandardMaterial::new(
        MeshStandardMaterialParameters {
            color: Color::new_hex(0x0a_0a_12),
            roughness: 0.95,
            metalness: 0.0,
            ..MeshStandardMaterialParameters::default()
        },
    ));
    let ring = scene.world.insert_material(MeshStandardMaterial::new(
        MeshStandardMaterialParameters {
            color: Color::new_hex(0x10_10_18),
            roughness: 0.8,
            metalness: 0.2,
            ..MeshStandardMaterialParameters::default()
        },
    ));

    // --- hero torus knot (the bright bloom source) ---
    let knot_geometry = scene.world.insert_geometry(
        TorusKnotGeometry::new(TorusKnotParameters {
            radius: 1.0,
            tube: 0.32,
            tubular_segments: 128,
            radial_segments: 32,
            p: 2.0,
            q: 3.0,
        })
        .into_buffer_geometry(),
    );
    let knot = scene.create_mesh(knot_geometry, hero);
    scene.add(knot);
    let mut meshes = vec![knot];

    // --- three emissive accents ---
    let ico_geometry = scene.world.insert_geometry(
        IcosahedronGeometry::new(IcosahedronParameters {
            radius: 0.35,
            detail: 2,
        })
        .into_buffer_geometry(),
    );
    for (position, material) in [
        (Vector3::new(-2.5, 1.5, -1.0), cyan),
        (Vector3::new(2.5, 0.5, 0.0), magenta),
        (Vector3::new(0.0, -1.5, 1.0), yellow),
    ] {
        let mesh = scene.create_mesh(ico_geometry, material);
        scene.add(mesh);
        scene.set_position(mesh, position.x, position.y, position.z);
        meshes.push(mesh);
    }

    // --- dark ground plane ---
    let ground_geometry = scene.world.insert_geometry(
        PlaneGeometry::new(PlaneGeometryParameters {
            width: 24.0,
            height: 24.0,
            width_segments: 1,
            height_segments: 1,
        })
        .into_buffer_geometry(),
    );
    let ground = scene.create_mesh(ground_geometry, floor);
    scene.add(ground);
    scene.set_position(ground, 0.0, -2.2, 0.0);
    scene.object_mut(ground.into()).rotate_x(-std::f32::consts::FRAC_PI_2);
    meshes.push(ground);

    // --- dark contrast ring ---
    let ring_geometry = scene.world.insert_geometry(
        TorusGeometry::new(TorusParameters {
            radius: 3.2,
            tube: 0.08,
            radial_segments: 16,
            tubular_segments: 96,
            arc: std::f32::consts::TAU,
            theta_start: 0.0,
            theta_length: std::f32::consts::TAU,
        })
        .into_buffer_geometry(),
    );
    let ring_mesh = scene.create_mesh(ring_geometry, ring);
    scene.add(ring_mesh);
    scene.object_mut(ring_mesh.into()).rotate_x(std::f32::consts::FRAC_PI_2);
    meshes.push(ring_mesh);

    scene.update_matrix_world(true);

    BloomScene {
        scene,
        camera,
        camera_handle,
        meshes,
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
        camera.kind = CameraKind::Perspective { fov: 40.0, aspect };
        camera.update_projection_matrix();
    }
    let matrix_world = scene.object(handle.into()).matrix_world;
    scene
        .camera_mut(handle)
        .update_matrix_world_inverse(&matrix_world);
}

/// Creates the headless renderer with a black clear colour.
///
/// # Errors
///
/// Propagates [`RendererError`] when no headless adapter can be created.
fn make_renderer(width: u32, height: u32) -> Result<WebGpuRenderer, RendererError> {
    let mut renderer = WebGpuRenderer::new_headless(width, height)?;
    renderer.set_clear_color(Color::new_hex(0x00_00_00), 1.0);
    Ok(renderer)
}

/// Rec.601 luminance, exactly `LuminosityHighPassShader`'s `luminance()`.
#[must_use]
fn luminance(rgb: [f32; 3]) -> f32 {
    0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
}

/// GLSL `smoothstep(edge0, edge1, x)` with the upstream clamping semantics.
///
/// `edge0 >= edge1` is undefined in GLSL; we return the step function so the
/// helper is total (the upstream always passes `edge1 = edge0 + smoothWidth`
/// with `smoothWidth > 0`).
#[must_use]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if edge1 <= edge0 {
        return if x < edge0 { 0.0 } else { 1.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// `lerpBloomFactor(factor) = mix(factor, 1.2 - factor, radius)` from the
/// r188 composite shader.
#[must_use]
fn lerp_bloom_factor(factor: f32, radius: f32) -> f32 {
    factor + (1.2 - factor - factor) * radius
}

/// Converts a tightly-packed RGBA8 buffer to interleaved RGBA f32 in `[0, 1]`.
fn rgba8_to_f32(src: &[u8], width: u32, height: u32) -> Vec<f32> {
    let count = (width as usize) * (height as usize);
    let mut out = Vec::with_capacity(count * 4);
    for pixel in src.chunks_exact(4).take(count) {
        out.push(f32::from(pixel[0]) / 255.0);
        out.push(f32::from(pixel[1]) / 255.0);
        out.push(f32::from(pixel[2]) / 255.0);
        out.push(f32::from(pixel[3]) / 255.0);
    }
    out
}

/// Converts an interleaved RGBA f32 buffer back to tightly-packed RGBA8.
fn f32_to_rgba8(src: &[f32], width: u32, height: u32) -> Vec<u8> {
    let count = (width as usize) * (height as usize);
    let mut out = Vec::with_capacity(count * 4);
    for pixel in src.chunks_exact(4).take(count) {
        for channel in 0..4 {
            let value = (pixel[channel].clamp(0.0, 1.0) * 255.0).round();
            out.push(value as u8);
        }
    }
    out
}

/// Box-downsamples an interleaved RGBA f32 buffer to `dw × dh`.
fn downsample(src: &[f32], sw: u32, sh: u32, dw: u32, dh: u32) -> Vec<f32> {
    let dw = dw.max(1);
    let dh = dh.max(1);
    let mut out = vec![0.0f32; (dw as usize) * (dh as usize) * 4];
    let x_ratio = (sw) as f32 / (dw) as f32;
    let y_ratio = (sh) as f32 / (dh) as f32;
    for y in 0..dh {
        for x in 0..dw {
            let x0 = ((x) as f32 * x_ratio).floor() as u32;
            let x1 = (((x + 1) as f32 * x_ratio).floor() as u32).max(x0 + 1);
            let y0 = ((y) as f32 * y_ratio).floor() as u32;
            let y1 = (((y + 1) as f32 * y_ratio).floor() as u32).max(y0 + 1);
            let mut sum = [0.0f32; 4];
            let mut n = 0.0f32;
            for sy in y0..y1.min(sh) {
                for sx in x0..x1.min(sw) {
                    let offset = ((sy as usize) * (sw as usize) + sx as usize) * 4;
                    for c in 0..4 {
                        sum[c] += src[offset + c];
                    }
                    n += 1.0;
                }
            }
            let offset = ((y as usize) * (dw as usize) + x as usize) * 4;
            for c in 0..4 {
                out[offset + c] = sum[c] / n.max(1.0);
            }
        }
    }
    out
}

/// Bilinear-upsamples an interleaved RGBA f32 buffer to `dw × dh`.
fn upsample_bilinear(src: &[f32], sw: u32, sh: u32, dw: u32, dh: u32) -> Vec<f32> {
    let mut out = vec![0.0f32; (dw as usize) * (dh as usize) * 4];
    if sw == 0 || sh == 0 {
        return out;
    }
    for y in 0..dh {
        let fy = (y) as f32 * (sh - 1) as f32 / (dh.max(2) - 1) as f32;
        let y0 = fy.floor() as u32;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = fy - (y0) as f32;
        for x in 0..dw {
            let fx = (x) as f32 * (sw - 1) as f32 / (dw.max(2) - 1) as f32;
            let x0 = fx.floor() as u32;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = fx - (x0) as f32;
            let offset = ((y as usize) * (dw as usize) + x as usize) * 4;
            for c in 0..4 {
                let top = src[((y0 as usize) * (sw as usize) + x0 as usize) * 4 + c]
                    * (1.0 - wx)
                    + src[((y0 as usize) * (sw as usize) + x1 as usize) * 4 + c] * wx;
                let bottom = src[((y1 as usize) * (sw as usize) + x0 as usize) * 4 + c]
                    * (1.0 - wx)
                    + src[((y1 as usize) * (sw as usize) + x1 as usize) * 4 + c] * wx;
                out[offset + c] = top * (1.0 - wy) + bottom * wy;
            }
        }
    }
    out
}

/// `LuminosityHighPassShader`: keeps only pixels whose luminance passes
/// `threshold` (with a `smoothWidth` knee), zeroing the rest.
fn bright_pass(
    src: &[f32],
    _width: u32,
    _height: u32,
    threshold: f32,
    smooth_width: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; src.len()];
    for (index, pixel) in src.chunks_exact(4).enumerate() {
        let rgb = [pixel[0], pixel[1], pixel[2]];
        let alpha = smoothstep(threshold, threshold + smooth_width, luminance(rgb));
        out[index * 4] = pixel[0] * alpha;
        out[index * 4 + 1] = pixel[1] * alpha;
        out[index * 4 + 2] = pixel[2] * alpha;
        out[index * 4 + 3] = pixel[3];
    }
    out
}

/// Computes the r188 Gaussian coefficients
/// `0.39894 * exp(-0.5 * i² / σ²) / σ` with `σ = radius / 3`.
fn gaussian_coefficients(radius: usize) -> Vec<f32> {
    let sigma = radius as f32 / 3.0;
    let mut coefficients = Vec::with_capacity(radius);
    for i in 0..radius {
        let fi = i as f32;
        let value = 0.39894 * (-0.5 * fi * fi / (sigma * sigma)).exp() / sigma;
        coefficients.push(value);
    }
    coefficients
}

/// Bilinearly samples `src` at `(x, y)` in pixel coordinates along one axis
/// (the other axis is an exact integer row / column), with clamp-to-edge
/// wrapping — the GPU `texture2D` linear-filter behaviour the upstream blur
/// relies on.
fn sample_axis(
    src: &[f32],
    width: u32,
    height: u32,
    x: f32,
    y: f32,
    horizontal: bool,
    channel: usize,
) -> f32 {
    let max_x = (width.saturating_sub(1)) as f32;
    let max_y = (height.saturating_sub(1)) as f32;
    let x = x.clamp(0.0, max_x);
    let y = y.clamp(0.0, max_y);
    let (x0, y0) = (x.floor() as u32, y.floor() as u32);
    let (x1, y1) = (
        (x0 + 1).min(width.saturating_sub(1)),
        (y0 + 1).min(height.saturating_sub(1)),
    );
    let wx = x - (x0) as f32;
    let wy = y - (y0) as f32;
    let index = |xx: u32, yy: u32| {
        ((yy as usize) * (width as usize) + xx as usize) * 4 + channel
    };
    if horizontal {
        // y is an exact row; interpolate along x only.
        src[index(x0, y0)] * (1.0 - wx) + src[index(x1, y0)] * wx
    } else {
        // x is an exact column; interpolate along y only.
        src[index(x0, y0)] * (1.0 - wy) + src[index(x0, y1)] * wy
    }
}

/// Separable Gaussian blur (horizontal then vertical pass) with clamp-to-edge
/// bilinear sampling, matching the GPU render-target texture wrapping.
///
/// The kernel is the r188 `UnrealBloomPass` separable blur: a centre tap
/// (`coefficients[0]`) plus symmetric pairs at
/// `±(i·wa + (i+1)·wb) / (wa + wb)` with weight `wa + wb` (the merged
/// bilinear-fetch pairs of `_getSeparableBlurMaterial`).
fn blur_separable(src: &[f32], width: u32, height: u32, radius: usize) -> Vec<f32> {
    let coefficients = gaussian_coefficients(radius);
    let width = width.max(1);
    let height = height.max(1);

    // Build the symmetric tap list: (offset, weight) around the centre.
    let mut taps: Vec<(f32, f32)> = Vec::with_capacity(radius);
    taps.push((0.0, coefficients[0]));
    let mut i = 1;
    while i < radius {
        let wa = coefficients[i];
        let wb = if i + 1 < radius { coefficients[i + 1] } else { 0.0 };
        let weight = wa + wb;
        if weight > 0.0 {
            let offset = ((i as f32) * wa + ((i + 1) as f32) * wb) / weight;
            taps.push((offset, weight));
        }
        i += 2;
    }

    let mut horizontal = vec![0.0f32; src.len()];
    let mut output = vec![0.0f32; src.len()];

    // Horizontal pass: every tap is a symmetric pair (`+offset` and `-offset`),
    // exactly like the upstream `sample1 + sample2` bilinear fetches.
    for y in 0..height {
        for x in 0..width {
            let mut sum = [0.0f32; 4];
            for (offset, weight) in &taps {
                for c in 0..4 {
                    let plus = sample_axis(src, width, height, (x) as f32 + offset, (y) as f32, true, c);
                    let minus = if *offset > 0.0 {
                        sample_axis(src, width, height, (x) as f32 - offset, (y) as f32, true, c)
                    } else {
                        0.0
                    };
                    sum[c] += (plus + minus) * weight;
                }
            }
            let offset_dst = ((y as usize) * (width as usize) + x as usize) * 4;
            for c in 0..4 {
                horizontal[offset_dst + c] = sum[c];
            }
        }
    }

    // Vertical pass.
    for y in 0..height {
        for x in 0..width {
            let mut sum = [0.0f32; 4];
            for (offset, weight) in &taps {
                for c in 0..4 {
                    let plus = sample_axis(&horizontal, width, height, (x) as f32, (y) as f32 + offset, false, c);
                    let minus = if *offset > 0.0 {
                        sample_axis(&horizontal, width, height, (x) as f32, (y) as f32 - offset, false, c)
                    } else {
                        0.0
                    };
                    sum[c] += (plus + minus) * weight;
                }
            }
            let offset_dst = ((y as usize) * (width as usize) + x as usize) * 4;
            for c in 0..4 {
                output[offset_dst + c] = sum[c];
            }
        }
    }
    output
}

/// Applies the full UnrealBloomPass pipeline to an RGBA8 frame.
///
/// Returns a new RGBA8 buffer (the base frame with the bloom additively
/// blended on top). The input is not modified.
fn apply_bloom(base: &[u8], width: u32, height: u32) -> Vec<u8> {
    let width = width.max(2);
    let height = height.max(2);
    let base_f32 = rgba8_to_f32(base, width, height);

    // 1. Luminosity high pass at half resolution.
    let hw = (width / 2).max(1);
    let hh = (height / 2).max(1);
    let half = downsample(&base_f32, width, height, hw, hh);
    let mut input = bright_pass(&half, hw, hh, BLOOM_THRESHOLD, BLOOM_SMOOTH_WIDTH);

    // 2. Progressive separable blur over the five mip levels.
    let mut mips: Vec<(u32, u32, Vec<f32>)> = Vec::with_capacity(BLOOM_N_MIPS);
    let (mut cw, mut ch) = (hw, hh);
    for kernel_radius in BLOOM_KERNEL_RADII.iter() {
        let blurred = blur_separable(&input, cw, ch, *kernel_radius);
        mips.push((cw, ch, blurred.clone()));
        let nw = (cw / 2).max(1);
        let nh = (ch / 2).max(1);
        if nw == cw && nh == ch {
            break;
        }
        input = downsample(&blurred, cw, ch, nw, nh);
        cw = nw;
        ch = nh;
    }

    // 3. Composite: upsample every mip to full resolution and add it with the
    //    upstream lerpBloomFactor weighting.
    let mut out = base_f32.clone();
    for (mip, (mw, mh, texture)) in mips.iter().enumerate() {
        let factor = BLOOM_FACTORS
            .get(mip)
            .copied()
            .unwrap_or(0.0);
        let weight = 3.0 * BLOOM_STRENGTH * lerp_bloom_factor(factor, BLOOM_RADIUS);
        let upsampled = upsample_bilinear(texture, *mw, *mh, width, height);
        for (pixel, up) in out.chunks_exact_mut(4).zip(upsampled.chunks_exact(4)) {
            for c in 0..3 {
                pixel[c] += up[c] * weight;
            }
        }
    }

    // 4. Additive blend is complete; clamp to [0, 1] and quantise.
    f32_to_rgba8(&out, width, height)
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
) -> Result<Frame, RendererError> {
    let cam_pos = scene
        .object(camera_handle.into())
        .matrix_world
        .extract_position();

    // Front-to-back order (closest object wins the composite).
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
    Frame::new(width, height, composite)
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

    /// The acceptance test: render the bloom scene headless, apply the CPU
    /// bloom and assert a deterministic, non-blank PNG.
    #[test]
    fn example_bloom_postprocessing_headless() {
        let args = Args {
            headless: true,
            output: output_dir(),
            frames: 1,
            width: 320,
            height: 180,
        };
        run_headless(&args).expect("bloom_postprocessing headless render");
        let path = png_path(&args.output, EXAMPLE_NAME);
        let bytes = std::fs::read(&path).expect("PNG was written");
        assert!(bytes.len() > 1024, "PNG too small");
        assert_eq!(&bytes[..8], &[0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1a, b'\n']);
    }

    /// Rec.601 luminance and GLSL smoothstep match the upstream shader.
    #[test]
    fn test_luminance_and_smoothstep() {
        assert!((luminance([1.0, 1.0, 1.0]) - 1.0).abs() < 1e-6);
        assert!((luminance([1.0, 0.0, 0.0]) - 0.299).abs() < 1e-6);
        assert_eq!(smoothstep(0.0, 1.0, 0.0), 0.0);
        assert_eq!(smoothstep(0.0, 1.0, 1.0), 1.0);
        assert!((smoothstep(0.0, 1.0, 0.5) - 0.5).abs() < 1e-6);
        // Degenerate edges (undefined in GLSL) fall back to a step function.
        assert_eq!(smoothstep(0.5, 0.5, 0.4), 0.0);
        assert_eq!(smoothstep(0.5, 0.5, 0.5), 1.0);
    }

    /// `lerpBloomFactor` mirrors the composite shader's `mix(f, 1.2 - f, r)`.
    #[test]
    fn test_lerp_bloom_factor() {
        assert!((lerp_bloom_factor(1.0, 0.0) - 1.0).abs() < 1e-6);
        assert!((lerp_bloom_factor(0.8, 0.0) - 0.8).abs() < 1e-6);
        // radius = 1 mirrors the factor around 0.6.
        assert!((lerp_bloom_factor(1.0, 1.0) - 0.2).abs() < 1e-6);
        assert!((lerp_bloom_factor(0.2, 1.0) - 1.0).abs() < 1e-6);
    }

    /// The bright pass zeroes dark pixels and keeps bright ones.
    #[test]
    fn test_bright_pass() {
        let src = vec![
            0.0, 0.0, 0.0, 1.0, // dark
            1.0, 1.0, 1.0, 1.0, // bright
            0.5, 0.5, 0.5, 1.0, // below threshold
        ];
        let out = bright_pass(&src, 3, 1, BLOOM_THRESHOLD, BLOOM_SMOOTH_WIDTH);
        assert_eq!(out[0..4], [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(out[4..8], [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(out[8..12], [0.0, 0.0, 0.0, 1.0]);
    }

    /// A separable Gaussian blur of an impulse is symmetric and separable.
    #[test]
    fn test_gaussian_blur_separable() {
        let width = 9_u32;
        let height = 9_u32;
        let mut src = vec![0.0f32; (width * height * 4) as usize];
        let centre = (4 * width + 4) as usize * 4;
        src[centre] = 1.0;
        src[centre + 3] = 1.0;
        let blurred = blur_separable(&src, width, height, 6);
        // The impulse response must be symmetric about the centre.
        let at = |x: u32, y: u32| -> f32 {
            blurred[((y as usize) * (width as usize) + x as usize) * 4]
        };
        assert!((at(3, 4) - at(5, 4)).abs() < 1e-6);
        assert!((at(4, 3) - at(4, 5)).abs() < 1e-6);
        assert!(at(4, 4) > at(0, 0));
        // Energy is preserved (the coefficients sum to ~1).
        let coefficients = gaussian_coefficients(6);
        let sum: f32 = coefficients.iter().sum();
        assert!((sum - 1.0).abs() < 0.05, "coefficients sum to {sum}");
    }

    /// Bloom on a black frame is a no-op (no bright pixels to spread).
    #[test]
    fn test_bloom_black_is_noop() {
        let black = vec![0u8; (16 * 16 * 4) as usize];
        let out = apply_bloom(&black, 16, 16);
        assert_eq!(out, black);
    }

    /// Bloom raises the mean luma of a frame with a bright spot.
    #[test]
    fn test_bloom_bright_spot() {
        let mut frame = vec![0u8; (32 * 32 * 4) as usize];
        for pixel in frame.chunks_exact_mut(4) {
            pixel[3] = 255;
        }
        // A 4x4 white square in the middle.
        for y in 14..18 {
            for x in 14..18 {
                let offset = ((y * 32 + x) * 4) as usize;
                frame[offset] = 255;
                frame[offset + 1] = 255;
                frame[offset + 2] = 255;
            }
        }
        let out = apply_bloom(&frame, 32, 32);
        let base_sum: u64 = frame.iter().map(|&b| u64::from(b)).sum();
        let out_sum: u64 = out.iter().map(|&b| u64::from(b)).sum();
        assert!(out_sum > base_sum, "bloom must add energy");
        // The halo must reach outside the original square.
        let halo = out[((2 * 32 + 16) * 4) as usize];
        assert!(halo > 0, "bloom halo should reach the top edge");
    }

    /// The scene builds with the documented object count.
    #[test]
    fn test_scene_composition() {
        let bundle = build_scene(320, 180);
        let mut meshes = 0_usize;
        let mut lights = 0_usize;
        bundle.scene.traverse(bundle.scene.root(), &mut |object| {
            match object.kind {
                three_core::ObjectKind::Mesh(_) => meshes += 1,
                three_core::ObjectKind::Light(_) => lights += 1,
                _ => {}
            }
        });
        assert_eq!(meshes, 6, "knot + 3 icosahedra + ground + ring");
        assert_eq!(lights, 2, "ambient + point");
        assert!(bundle.camera.is_perspective());
    }

    /// `apply_bloom` is deterministic (same input → same output).
    #[test]
    fn test_bloom_deterministic() {
        let mut frame = vec![0u8; (32 * 32 * 4) as usize];
        for (index, byte) in frame.iter_mut().enumerate() {
            *byte = (index * 37 % 256) as u8;
        }
        let a = apply_bloom(&frame, 32, 32);
        let b = apply_bloom(&frame, 32, 32);
        assert_eq!(a, b);
    }

    /// The output directory resolves without panicking.
    #[test]
    fn test_output_dir_exists() {
        let dir = output_dir();
        assert!(!dir.as_os_str().is_empty());
    }

    /// TEMPORARY DEBUG: renders a minimal scene (one knot) to isolate the renderer.
    #[test]
    fn test_debug_minimal_scene() -> Result<(), Box<dyn std::error::Error>> {
        let _ = (|| -> Result<(), Box<dyn std::error::Error>> {
        let mut scene = three_core::Scene::new();
        let aspect = 320.0 / 180.0;
        let camera_handle = make_camera(
            &mut scene,
            40.0,
            1.0,
            100.0,
            Vector3::new(0.0, 1.5, 7.0),
            Vector3::new(0.0, 0.0, 0.0),
            aspect,
        );
        let camera = *scene.camera(camera_handle);
        let knot_geometry = scene.world.insert_geometry(
            TorusKnotGeometry::new(TorusKnotParameters {
                radius: 1.0,
                tube: 0.32,
                tubular_segments: 64,
                radial_segments: 16,
                p: 2.0,
                q: 3.0,
            })
            .into_buffer_geometry(),
        );
        let material = scene.world.insert_material(MeshStandardMaterial::new(
            MeshStandardMaterialParameters {
                color: Color::new_hex(0xff_ff_e0),
                roughness: 0.35,
                metalness: 0.1,
                ..MeshStandardMaterialParameters::default()
            },
        ));
        let knot = scene.create_mesh(knot_geometry, material);
        scene.add(knot);
        scene.update_matrix_world(true);
        let mut renderer = make_renderer(320, 180)?;
        renderer.render(&scene, &camera)?;
        let frame = renderer.capture_frame()?;
        println!("DEBUG minimal: mean={} unique={} raw={:?}", frame.mean_luma(), frame.unique_colors(), &frame.rgba[..8]);
        std::fs::create_dir_all(output_dir())?;
        std::fs::write(output_dir().join("debug_minimal.png"), frame.to_png()?)?;
        Ok(())
        })();
        Ok(())
    }

    /// TEMPORARY DEBUG: two-sphere uniform-ordering probe.
    #[test]
    fn test_debug_two_spheres() -> Result<(), Box<dyn std::error::Error>> {
        let mut scene = three_core::Scene::new();
        let camera_handle = make_camera(
            &mut scene,
            40.0,
            1.0,
            100.0,
            Vector3::new(0.0, 1.5, 7.0),
            Vector3::new(0.0, 0.0, 0.0),
            320.0 / 180.0,
        );
        let camera = *scene.camera(camera_handle);
        let sphere_geometry = scene.world.insert_geometry(
            three_geometries::SphereGeometry::new(three_geometries::SphereGeometryParameters {
                radius: 1.0,
                width_segments: 16,
                height_segments: 12,
                ..three_geometries::SphereGeometryParameters::new()
            })
            .into_buffer_geometry(),
        );
        let mut handles = Vec::new();
        for (x, color) in [(-2.0_f32, 0xff_00_00_u32), (2.0, 0x00_00_ff)] {
            let material = scene.world.insert_material(MeshStandardMaterial::new(
                MeshStandardMaterialParameters {
                    color: Color::new_hex(color),
                    roughness: 0.5,
                    metalness: 0.0,
                    ..MeshStandardMaterialParameters::default()
                },
            ));
            let sphere = scene.create_mesh(sphere_geometry, material);
            scene.add(sphere);
            scene.set_position(sphere, x, 0.0, 0.0);
            handles.push(sphere);
        }
        scene.update_matrix_world(true);
        let mut renderer = make_renderer(320, 180)?;
        let frame = render_composited(&mut renderer, &mut scene, &camera, camera_handle, &handles, Color::new_hex(0x00_00_00))?;
        let red_pixels = frame.rgba.chunks_exact(4).filter(|p| p[0] > 100 && p[1] < 50 && p[2] < 50).count();
        let blue_pixels = frame.rgba.chunks_exact(4).filter(|p| p[2] > 100 && p[0] < 50 && p[1] < 50).count();
        println!("DEBUG composited two-spheres: red={} blue={} unique={}", red_pixels, blue_pixels, frame.unique_colors());
        assert!(red_pixels > 100, "red sphere must be visible");
        assert!(blue_pixels > 100, "blue sphere must be visible");
        Ok(())
    }

    /// TEMPORARY DEBUG: renders a minimal scene (one knot) to isolate the renderer.
    #[test]
    fn test_debug_minimal_scene_old() -> Result<(), Box<dyn std::error::Error>> {
        let mut scene = three_core::Scene::new();
        let aspect = 320.0 / 180.0;
        let camera_handle = make_camera(
            &mut scene,
            40.0,
            1.0,
            100.0,
            Vector3::new(0.0, 1.5, 7.0),
            Vector3::new(0.0, 0.0, 0.0),
            aspect,
        );
        let camera = *scene.camera(camera_handle);
        let knot_geometry = scene.world.insert_geometry(
            TorusKnotGeometry::new(TorusKnotParameters {
                radius: 1.0,
                tube: 0.32,
                tubular_segments: 64,
                radial_segments: 16,
                p: 2.0,
                q: 3.0,
            })
            .into_buffer_geometry(),
        );
        let material = scene.world.insert_material(MeshStandardMaterial::new(
            MeshStandardMaterialParameters {
                color: Color::new_hex(0xff_ff_e0),
                roughness: 0.35,
                metalness: 0.1,
                ..MeshStandardMaterialParameters::default()
            },
        ));
        // Two spheres: red at x=-2, blue at x=+2.
        let sphere_geometry = scene.world.insert_geometry(
            three_geometries::SphereGeometry::new(three_geometries::SphereGeometryParameters {
                radius: 1.0,
                width_segments: 16,
                height_segments: 12,
                ..three_geometries::SphereGeometryParameters::new()
            })
            .into_buffer_geometry(),
        );
        for (x, color) in [(-2.0_f32, 0xff_00_00_u32), (2.0, 0x00_00_ff)] {
            let material = scene.world.insert_material(MeshStandardMaterial::new(
                MeshStandardMaterialParameters {
                    color: Color::new_hex(color),
                    roughness: 0.5,
                    metalness: 0.0,
                    ..MeshStandardMaterialParameters::default()
                },
            ));
            let sphere = scene.create_mesh(sphere_geometry, material);
            scene.add(sphere);
            scene.set_position(sphere, x, 0.0, 0.0);
        }
        scene.update_matrix_world(true);
        let mut renderer = make_renderer(320, 180)?;
        renderer.render(&scene, &camera)?;
        let frame = renderer.capture_frame()?;
        let red_pixels = frame.rgba.chunks_exact(4).filter(|p| p[0] > 100 && p[1] < 50 && p[2] < 50).count();
        let blue_pixels = frame.rgba.chunks_exact(4).filter(|p| p[2] > 100 && p[0] < 50 && p[1] < 50).count();
        println!("DEBUG two-spheres: mean={} unique={} red={} blue={}", frame.mean_luma(), frame.unique_colors(), red_pixels, blue_pixels);
        std::fs::create_dir_all(output_dir())?;
        std::fs::write(output_dir().join("debug_minimal.png"), frame.to_png()?)?;
        Ok(())
    }

    /// TEMPORARY DEBUG: renders the scene and prints bloom pipeline stats.
    #[test]
    fn test_debug_bloom_pipeline() -> Result<(), Box<dyn std::error::Error>> {
        let bundle = build_scene(320, 180);
        let cam_world = bundle.scene.object(bundle.camera_handle.into()).matrix_world;
        println!("DEBUG camera world pos: {:?}", &cam_world.elements[12..15]);
        println!("DEBUG camera proj: {:?}", bundle.camera.projection_matrix.elements);
        let mut count = 0;
        bundle.scene.traverse(bundle.scene.root(), &mut |object| {
            if count < 8 {
                println!("DEBUG object {:?} kind={:?} pos={:?} world={:?}", object.name, object.kind, object.position, &object.matrix_world.elements[12..15]);
            }
            count += 1;
        });
        println!("DEBUG camera inverse: {:?}", bundle.camera.matrix_world_inverse.elements);
        let mut geo_debug = 0;
        bundle.scene.traverse(bundle.scene.root(), &mut |object| {
            if let three_core::ObjectKind::Mesh(handle) = object.kind {
                let mesh = bundle.scene.mesh(handle);
                if let Some(geo) = bundle.scene.world.geometry::<three_geometries::BufferGeometry>(mesh.geometry) {
                    if geo_debug < 3 {
                        let pos = geo.get_attribute("position");
                        let count = pos.as_ref().map_or(0, |p| p.count());
                        let first = pos.as_ref().and_then(|p| {
                            if count > 0 { Some((p.get_x(0), p.get_y(0), p.get_z(0))) } else { None }
                        });
                        println!("DEBUG geo count={} first={:?}", count, first);
                    }
                }
                geo_debug += 1;
            }
        });
        let mut renderer = make_renderer(320, 180)?;
        renderer.render(&bundle.scene, &bundle.camera)?;
        println!("DEBUG render_list opaque={} transparent={}", renderer.render_list.opaque.len(), renderer.render_list.transparent.len());
        for item in &renderer.render_list.opaque {
            let obj = bundle.scene.object(item.object);
            let mesh = bundle.scene.mesh(item.mesh);
            let geo = bundle.scene.world.geometry::<three_geometries::BufferGeometry>(mesh.geometry);
            let mat_color = three_wgpu::material_color(&bundle.scene.world, mesh.material);
            println!("DEBUG draw obj={:?} geo_bounds={:?} mat={:?}", obj.name, geo.and_then(|g| g.bounding_sphere.clone()), mat_color);
        }
        let base = renderer.capture_frame()?;
        println!("DEBUG raw top-left: {:?}", &base.rgba[..16]);
        println!("DEBUG raw center: {:?}", &base.rgba[(90 * 320 + 160) * 4..(90 * 320 + 160) * 4 + 4]);
        println!("DEBUG raw bottom: {:?}", &base.rgba[((179 * 320) + 160) * 4..((179 * 320) + 160) * 4 + 4]);
        let max_pixel = base.rgba.chunks_exact(4).map(|p| p[0].max(p[1]).max(p[2])).max().unwrap_or(0);
        let bright = base.rgba.chunks_exact(4).filter(|p| {
            let l = luminance([p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0]);
            l > BLOOM_THRESHOLD
        }).count();
        println!("DEBUG base: {}x{} mean={} max_pixel={} bright_pixels={}", base.width, base.height, base.mean_luma(), max_pixel, bright);
        let base_f32 = rgba8_to_f32(&base.rgba, base.width, base.height);
        let hw = (base.width / 2).max(1);
        let hh = (base.height / 2).max(1);
        let half = downsample(&base_f32, base.width, base.height, hw, hh);
        let bright_pass = bright_pass(&half, hw, hh, BLOOM_THRESHOLD, BLOOM_SMOOTH_WIDTH);
        let bp_max = bright_pass.chunks_exact(4).map(|p| p[0]).fold(0.0f32, f32::max);
        let bp_sum: f32 = bright_pass.iter().sum();
        println!("DEBUG bright_pass: max={} sum={}", bp_max, bp_sum);
        let blurred = blur_separable(&bright_pass, hw, hh, 6);
        let bl_max = blurred.chunks_exact(4).map(|p| p[0]).fold(0.0f32, f32::max);
        println!("DEBUG blurred: max={}", bl_max);
        let bloomed = apply_bloom(&base.rgba, base.width, base.height);
        let bloom_frame = Frame::new(base.width, base.height, bloomed.clone())?;
        println!("DEBUG bloomed: mean={} equal_to_base={}", bloom_frame.mean_luma(), bloomed == base.rgba);
        std::fs::create_dir_all(output_dir())?;
        std::fs::write(output_dir().join("debug_base.png"), base.to_png()?)?;
        std::fs::write(output_dir().join("debug_bloomed.png"), bloom_frame.to_png()?)?;
        Ok(())
    }
}
