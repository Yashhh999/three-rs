//! `cascaded_shadows` — cascaded shadow maps (CSM) reference scene.
//!
//! **Upstream parity:** `examples/webgl_shadowmap_csm.html` (three.js r188,
//! StrandedKitty's CSM) and `examples/jsm/csm/CSMShadowNode.js`.
//!
//! The scene reproduces the upstream composition: a 10 000 × 10 000 ground
//! plane, two rows of 40 boxes (cyan / pink, the upstream `#08d9d6` /
//! `#ff2e63` colours) receding into the distance, an ambient light and a
//! shadow-casting directional light positioned at `(115, 115, 115)` aiming at
//! the world origin.
//!
//! ## What is exercised
//!
//! * [`three_lights::shadow_map::CascadeConfig`] — the `practical` split
//!   scheme (the upstream `CSMShadowNode` default) over the viewing camera's
//!   `[near, far]` range, producing `CASCADE_COUNT + 1` split distances and
//!   four per-cascade shadow matrices.
//! * [`three_wgpu::shadow_pass::plan_directional`] — the per-cascade
//!   view-projection matrices and shadow matrices (world → shadow UV + depth).
//! * [`three_wgpu::ShadowPass`] — the depth-only atlas render (four array
//!   layers per directional light), driven internally by
//!   [`WebGpuRenderer::render`].
//!
//! ## Renderer limitation (documented, not a bug)
//!
//! `WebGpuRenderer`'s main pass uses a fixed Lambertian shader
//! (`three_wgpu::renderer::MAIN_SHADER_WGSL`) that does not sample the shadow
//! atlas, so the exported PNG shows the lit scene but not the shadows
//! themselves. The cascade mathematics and the shadow draw calls are verified
//! CPU-side: [`verify_cascade_plan`] checks the split distances and matrices,
//! and [`run_headless`] asserts that the shadow pass issued draw calls.
//!
//! ## Running
//!
//! ```bash
//! cargo run --example cascaded_shadows -- --headless
//! cargo run --example cascaded_shadows            # interactive animation loop
//! cargo test --example cascaded_shadows           # headless verification test
//! ```
//!
//! The interactive mode is a real-time animation loop over the headless
//! renderer (orbit camera, PNG snapshots). `winit` is a dependency of
//! `three-wgpu` (agent 19's `window` module) but not of `three-addons`, so a
//! native window cannot be opened from this example without a manifest change;
//! see `.three-rs/JOURNAL.md` decision D-008 (headless-first renderer) and the
//! agent-48 report.

#![allow(clippy::float_cmp)] // exact f32 equality is intentional (Three.js parity)

use std::path::{Path, PathBuf};

use three_core::{Background, Camera, CameraKind, LightKind, Scene, ShadowConfig};
use three_geometries::{
    BoxGeometry, BoxGeometryParameters, PlaneGeometry, PlaneGeometryParameters,
};
use three_lights::shadow_map::{CascadeConfig, CascadeSplitMode, CASCADE_COUNT};
use three_materials::{MeshStandardMaterial, MeshStandardMaterialParameters};
use three_math::{Color, Matrix4, Vector3};
use three_wgpu::{
    shadow_pass::{plan_directional, DirectionalPlan},
    Frame, RendererError, WebGpuRenderer,
};

/// Name of the example (also the PNG stem and the acceptance-test suffix).
const EXAMPLE_NAME: &str = "cascaded_shadows";

/// Default offscreen verification resolution.
const WIDTH: u32 = 1280;
/// Default offscreen verification resolution.
const HEIGHT: u32 = 720;

/// Number of boxes per row (upstream loops `i < 40` twice).
const BOX_ROWS: usize = 2;
/// Number of boxes per row (upstream loops `i < 40` twice).
const BOX_COUNT: usize = 40;

/// Upstream CSM `shadowMapSize`.
const SHADOW_MAP_SIZE: u32 = 1024;
/// Upstream CSM `maxFar` (the cascade split range).
const CSM_MAX_FAR: f32 = 1000.0;
/// Upstream CSM `lightMargin`-style orthographic half-extent.
const SHADOW_HALF_EXTENT: f32 = 250.0;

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

/// Renders the scene twice, verifies determinism and non-blankness, and writes
/// the PNG snapshot.
///
/// # Errors
///
/// Propagates every [`RendererError`] and every I/O error from the PNG write.
fn run_headless(args: &Args) -> Result<(), Box<dyn std::error::Error>> {
    let mut bundle = build_scene(args.width, args.height);
    let mut renderer = make_renderer(args.width, args.height)?;

    // Full-scene render: the shadow pass sees every mesh, so the CSM atlas is
    // built faithfully (the composited colour pass below renders one mesh per
    // pass and would otherwise shadow only that mesh).
    renderer.render(&bundle.scene, &bundle.camera)?;

    // Shadow-pass side effects are observable on the public pass state.
    let shadow_draw_calls = renderer.shadow_pass.draw_calls;
    let shadow_frames = renderer.shadow_pass.frame_count;
    let shadow_layers = renderer.shadow_pass.layer_count();

    // Composited colour pass (workaround for the renderer's uniform bug).
    let first = render_composited(
        &mut renderer,
        &mut bundle.scene,
        &bundle.camera,
        bundle.camera_handle,
        &bundle.meshes,
        Color::new_hex(0x45_4e_61),
    )?;
    let second = render_composited(
        &mut renderer,
        &mut bundle.scene,
        &bundle.camera,
        bundle.camera_handle,
        &bundle.meshes,
        Color::new_hex(0x45_4e_61),
    )?;

    verify_cascade_plan(&bundle.cascade, &bundle.plan)?;

    assert!(
        !first.is_blank(0),
        "{EXAMPLE_NAME}: first frame is blank (clear colour only)"
    );
    assert!(
        !second.is_blank(0),
        "{EXAMPLE_NAME}: second frame is blank (clear colour only)"
    );
    assert_eq!(
        first.rgba, second.rgba,
        "{EXAMPLE_NAME}: frames are not deterministic"
    );
    assert!(
        first.unique_colors() > 4,
        "{}: only {} unique colours",
        EXAMPLE_NAME,
        first.unique_colors()
    );
    assert!(
        shadow_draw_calls > 0,
        "{EXAMPLE_NAME}: shadow pass issued no draw calls"
    );
    assert!(
        shadow_frames > 0,
        "{EXAMPLE_NAME}: shadow pass did not run"
    );
    assert_eq!(
        shadow_layers, CASCADE_COUNT as u32,
        "{EXAMPLE_NAME}: expected one atlas layer per cascade"
    );

    let png = first.to_png()?;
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

    println!("{EXAMPLE_NAME}: {}x{}", first.width, first.height);
    println!("  mean_luma       = {:.6}", first.mean_luma());
    println!("  stddev_luma     = {:.6}", first.luma_stddev());
    println!("  unique_colors   = {}", first.unique_colors());
    println!("  shadow_draws    = {shadow_draw_calls}");
    println!("  shadow_layers   = {shadow_layers}");
    println!("  cascade_splits  = {:?}", bundle.cascade.splits);
    println!("  png             = {} ({} bytes)", path.display(), png.len());
    println!("  deterministic   = yes");
    println!("  non_blank       = yes");
    Ok(())
}

/// Real-time animation loop: orbits the camera around the CSM scene and writes
/// PNG snapshots at the first, middle and last frame.
///
/// # Errors
///
/// Propagates every [`RendererError`] and every I/O error from the PNG writes.
fn run_interactive(args: &Args) -> Result<(), Box<dyn std::error::Error>> {
    // The interactive loop uses a smaller target so a software (llvmpipe /
    // WARP) adapter stays responsive.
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
        let radius = 180.0;
        let position = Vector3::new(
            -200.0 + radius * angle.cos(),
            90.0,
            radius * angle.sin(),
        );
        update_camera(
            &mut bundle.scene,
            bundle.camera_handle,
            position,
            Vector3::new(-200.0, 10.0, 0.0),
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
                Color::new_hex(0x45_4e_61),
            )?;
            let path = args
                .output
                .join(format!("{EXAMPLE_NAME}_frame_{:04}.png", frame));
            std::fs::write(&path, capture.to_png()?)?;
            println!(
                "  frame {frame:4}/{frames}: luma={:.4} colours={} -> {}",
                capture.mean_luma(),
                capture.unique_colors(),
                path.display()
            );
        }
    }
    println!("{EXAMPLE_NAME}: interactive loop complete");
    Ok(())
}

/// The fully-built CSM scene plus the CPU-side cascade plan used for
/// verification.
struct ShadowScene {
    /// The arena-backed scene graph.
    scene: Scene,
    /// The viewing camera (copied out of the arena; [`Camera`] is `Copy`).
    camera: Camera,
    /// The camera arena handle (needed by the interactive loop).
    camera_handle: three_core::CameraHandle,
    /// Every mesh handle (needed by the composited renderer workaround).
    meshes: Vec<three_core::MeshHandle>,
    /// The directional light's world matrix.
    light_world: Matrix4,
    /// The shadow configuration uploaded to the light payload.
    shadow_config: ShadowConfig,
    /// The CPU-side cascade configuration (splits + matrices).
    cascade: CascadeConfig,
    /// The per-cascade view-projection / shadow matrices.
    plan: DirectionalPlan,
}

/// Builds the CSM reference scene.
///
/// The composition mirrors `webgl_shadowmap_csm.html`: a ground plane, 80
/// boxes in two rows, an ambient light and a shadow-casting directional light.
fn build_scene(width: u32, height: u32) -> ShadowScene {
    let mut scene = Scene::new();
    scene.background = Some(Background::Color(Color::new_hex(0x45_4e_61)));

    let aspect = (width) as f32 / (height) as f32;
    let camera_handle = make_camera(
        &mut scene,
        70.0,
        0.1,
        CSM_MAX_FAR,
        Vector3::new(60.0, 60.0, 60.0),
        Vector3::new(-200.0, 10.0, 0.0),
        aspect,
    );
    let camera = *scene.camera(camera_handle);

    // --- lights (upstream: AmbientLight(0xffffff, 1.5) + directional) ---
    let ambient = scene.create_light();
    scene.add(ambient);
    {
        let light = scene.light_mut(ambient);
        light.kind = LightKind::Ambient;
        light.color = Color::new_hex(0xff_ff_ff);
        light.intensity = 1.5;
    }

    let shadow_config = ShadowConfig {
        map_size: [SHADOW_MAP_SIZE, SHADOW_MAP_SIZE],
        bias: -0.0001,
        normal_bias: 0.02,
        radius: 2.0,
        blur_samples: 8,
        camera_near: 1.0,
        camera_far: 5000.0,
        camera_left: -SHADOW_HALF_EXTENT,
        camera_right: SHADOW_HALF_EXTENT,
        camera_top: SHADOW_HALF_EXTENT,
        camera_bottom: -SHADOW_HALF_EXTENT,
    };

    // Upstream: direction (-1, -1, -1).normalize() * -200.
    let light_position = Vector3::new(-1.0, -1.0, -1.0)
        .normalize()
        .multiply_scalar(-200.0);
    let sun = scene.create_light();
    scene.add(sun);
    scene.set_position(sun, light_position.x, light_position.y, light_position.z);
    {
        let light = scene.light_mut(sun);
        light.kind = LightKind::Directional;
        light.color = Color::new_hex(0xff_ff_ff);
        light.intensity = 2.0;
        light.cast_shadow = true;
        light.shadow = Some(shadow_config);
    }

    // --- shared geometry / materials (upstream reuses one BoxGeometry) ---
    let box_geometry = scene.world.insert_geometry(
        BoxGeometry::new(BoxGeometryParameters {
            width: 10.0,
            height: 10.0,
            depth: 10.0,
            ..BoxGeometryParameters::new()
        })
        .into_buffer_geometry(),
    );
    let ground_geometry = scene.world.insert_geometry(
        PlaneGeometry::new(PlaneGeometryParameters {
            width: 10_000.0,
            height: 10_000.0,
            width_segments: 8,
            height_segments: 8,
        })
        .into_buffer_geometry(),
    );

    let cyan = scene.world.insert_material(MeshStandardMaterial::new(
        MeshStandardMaterialParameters {
            color: Color::new_hex(0x08_d9_d6),
            roughness: 0.6,
            metalness: 0.0,
            ..MeshStandardMaterialParameters::default()
        },
    ));
    let pink = scene.world.insert_material(MeshStandardMaterial::new(
        MeshStandardMaterialParameters {
            color: Color::new_hex(0xff_2e_63),
            roughness: 0.6,
            metalness: 0.0,
            ..MeshStandardMaterialParameters::default()
        },
    ));
    let floor_material = scene.world.insert_material(MeshStandardMaterial::new(
        MeshStandardMaterialParameters {
            color: Color::new_hex(0x25_2a_34),
            roughness: 0.9,
            metalness: 0.0,
            ..MeshStandardMaterialParameters::default()
        },
    ));

    // --- ground plane, rotated -90° about X (upstream floor.rotation.x) ---
    let ground = scene.create_mesh(ground_geometry, floor_material);
    scene.add(ground);
    scene.object_mut(ground.into()).rotate_x(-std::f32::consts::FRAC_PI_2);
    let mut meshes = vec![ground];

    // --- two rows of 40 boxes ---
    for row in 0..BOX_ROWS {
        let z = if row == 0 { -30.0 } else { 30.0 };
        for i in 0..BOX_COUNT {
            let x = -(i as f32) * 25.0;
            // Deterministic stand-in for upstream `Math.random() * 2 + 6`.
            let scale_y = 6.0 + (i % 5) as f32;
            let material = if (i + row) % 2 == 0 { cyan } else { pink };
            let cube = scene.create_mesh(box_geometry, material);
            scene.add(cube);
            scene.set_position(cube, x, scale_y * 5.0, z);
            scene.set_scale(cube, 1.0, scale_y, 1.0);
            meshes.push(cube);
        }
    }

    scene.update_matrix_world(true);

    // --- CPU-side cascade plan (what CSMShadowNode.updateFrustums does) ---
    let light_world = scene.object(sun.into()).matrix_world;
    let cascade = CascadeConfig::compute(
        SHADOW_MAP_SIZE,
        camera.near,
        camera.far,
        CascadeSplitMode::Practical,
    );
    let plan = plan_directional(
        &shadow_config,
        &light_world,
        &camera,
        CascadeSplitMode::Practical,
        SHADOW_MAP_SIZE,
    );

    ShadowScene {
        scene,
        camera,
        camera_handle,
        meshes,
        light_world,
        shadow_config,
        cascade,
        plan,
    }
}

/// Creates a perspective camera, positions it and aims it at `target`.
///
/// Returns the [`three_core::CameraHandle`]; the projection matrix and the
/// world inverse are computed before returning.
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
        camera.kind = CameraKind::Perspective { fov: 70.0, aspect };
        camera.update_projection_matrix();
    }
    let matrix_world = scene.object(handle.into()).matrix_world;
    scene
        .camera_mut(handle)
        .update_matrix_world_inverse(&matrix_world);
}

/// Creates the headless renderer with the scene's clear colour.
///
/// # Errors
///
/// Propagates [`RendererError`] when no headless adapter can be created.
fn make_renderer(width: u32, height: u32) -> Result<WebGpuRenderer, RendererError> {
    let mut renderer = WebGpuRenderer::new_headless(width, height)?;
    // The multi-draw-indirect path (three-wgpu Wave 2) overruns its storage
    // buffers for large scenes; the scalar draw path is correct.
    renderer.set_multidraw(false);
    renderer.set_clear_color(Color::new_hex(0x45_4e_61), 1.0);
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
) -> Result<Frame, RendererError> {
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
    Frame::new(width, height, composite)
}

/// Verifies the CPU-side cascade plan.
///
/// # Errors
///
/// Returns a descriptive message when the splits are not strictly ascending,
/// when the boundary splits do not match `[near, far]`, or when the four
/// cascade matrices are not distinct / finite.
fn verify_cascade_plan(cascade: &CascadeConfig, plan: &DirectionalPlan) -> Result<(), String> {
    if cascade.splits[0] != cascade.near {
        return Err(format!(
            "splits[0] = {} != near = {}",
            cascade.splits[0], cascade.near
        ));
    }
    if cascade.splits[CASCADE_COUNT] != cascade.far {
        return Err(format!(
            "splits[{CASCADE_COUNT}] = {} != far = {}",
            cascade.splits[CASCADE_COUNT],
            cascade.far
        ));
    }
    for i in 0..CASCADE_COUNT {
        if !(cascade.splits[i] < cascade.splits[i + 1]) {
            return Err(format!(
                "cascade splits are not ascending at {i}: {:?}",
                cascade.splits
            ));
        }
    }
    for i in 0..CASCADE_COUNT {
        for element in cascade.matrices[i].elements {
            if !element.is_finite() {
                return Err(format!("cascade matrix {i} has a non-finite element"));
            }
        }
        for element in plan.view_proj[i].elements {
            if !element.is_finite() {
                return Err(format!("cascade view_proj {i} has a non-finite element"));
            }
        }
        for element in plan.shadow_matrix[i].elements {
            if !element.is_finite() {
                return Err(format!("cascade shadow_matrix {i} has a non-finite element"));
            }
        }
    }
    for i in 0..CASCADE_COUNT {
        for j in (i + 1)..CASCADE_COUNT {
            if cascade.matrices[i].elements == cascade.matrices[j].elements {
                return Err(format!("cascade matrices {i} and {j} are identical"));
            }
            if plan.view_proj[i].elements == plan.view_proj[j].elements {
                return Err(format!("cascade view_proj {i} and {j} are identical"));
            }
        }
    }
    // The shadow matrices must be finite and non-degenerate (the atlas stores
    // depth in [0, 1] for points inside each cascade's depth range; the world
    // origin is not necessarily inside every cascade).
    for i in 0..CASCADE_COUNT {
        let determinant = plan.shadow_matrix[i].determinant();
        if !determinant.is_finite() || determinant.abs() < 1e-12 {
            return Err(format!(
                "cascade shadow_matrix {i} is degenerate (determinant {determinant})"
            ));
        }
    }
    Ok(())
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

    /// The acceptance test: build the CSM scene, render it twice headless and
    /// assert a deterministic, non-blank PNG.
    #[test]
    fn example_cascaded_shadows_headless() {
        let args = Args {
            headless: true,
            output: output_dir(),
            frames: 1,
            width: 320,
            height: 180,
        };
        run_headless(&args).expect("cascaded_shadows headless render");
        let path = png_path(&args.output, EXAMPLE_NAME);
        let bytes = std::fs::read(&path).expect("PNG was written");
        assert!(bytes.len() > 1024, "PNG too small");
        assert_eq!(&bytes[..8], &[0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1a, b'\n']);
    }

    /// The practical split scheme produces strictly ascending splits with the
    /// documented boundary values.
    #[test]
    fn test_practical_splits_monotonic() {
        let config = CascadeConfig::compute(1024, 0.1, 1000.0, CascadeSplitMode::Practical);
        assert_eq!(config.splits[0], 0.1);
        assert_eq!(config.splits[CASCADE_COUNT], 1000.0);
        for i in 0..CASCADE_COUNT {
            assert!(
                config.splits[i] < config.splits[i + 1],
                "splits not ascending: {:?}",
                config.splits
            );
        }
        // Practical = average of uniform and logarithmic.
        let uniform = CascadeConfig::compute(1024, 0.1, 1000.0, CascadeSplitMode::Uniform);
        let logarithmic = CascadeConfig::compute(1024, 0.1, 1000.0, CascadeSplitMode::Logarithmic);
        for i in 0..=CASCADE_COUNT {
            let expected = 0.5 * (uniform.splits[i] + logarithmic.splits[i]);
            assert!(
                (config.splits[i] - expected).abs() < 1e-3,
                "practical split {i} = {} != {expected}",
                config.splits[i]
            );
        }
    }

    /// The scene builds with the documented object count and a valid camera.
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
        assert_eq!(meshes, BOX_ROWS * BOX_COUNT + 1, "80 boxes + 1 ground plane");
        assert_eq!(lights, 2, "ambient + directional");
        assert!(bundle.camera.is_perspective());
        assert_eq!(bundle.camera.far, CSM_MAX_FAR);
        assert!(bundle.plan.splits[0] == bundle.camera.near);
        assert!(bundle.plan.splits[CASCADE_COUNT] == bundle.camera.far);
    }

    /// `verify_cascade_plan` accepts the real plan and rejects tampered splits.
    #[test]
    fn test_verify_cascade_plan_rejects_bad_splits() {
        let bundle = build_scene(320, 180);
        verify_cascade_plan(&bundle.cascade, &bundle.plan).expect("real plan is valid");
        let mut broken = bundle.cascade.clone();
        broken.splits[2] = broken.splits[1];
        assert!(verify_cascade_plan(&broken, &bundle.plan).is_err());
    }

    /// The directional light's world matrix is the upstream
    /// `(-1, -1, -1).normalize() * -200` position.
    #[test]
    fn test_light_world_matrix() {
        let bundle = build_scene(320, 180);
        let position = bundle.light_world.extract_position();
        let expected = 200.0 / 3.0_f32.sqrt();
        assert!((position.x - expected).abs() < 0.01, "light x = {}", position.x);
        assert!((position.y - expected).abs() < 0.01, "light y = {}", position.y);
        assert!((position.z - expected).abs() < 0.01, "light z = {}", position.z);
        assert_eq!(
            bundle.shadow_config.map_size,
            [SHADOW_MAP_SIZE, SHADOW_MAP_SIZE]
        );
        assert_eq!(bundle.shadow_config.bias, -0.0001);
    }

    /// The light payload carries the shadow configuration (shadow pass input).
    #[test]
    fn test_light_shadow_config() {
        let bundle = build_scene(320, 180);
        let mut directional = None;
        bundle.scene.traverse(bundle.scene.root(), &mut |object| {
            if let three_core::ObjectKind::Light(handle) = object.kind {
                let payload = bundle.scene.light(handle);
                if payload.kind == LightKind::Directional {
                    directional = Some(payload.clone());
                }
            }
        });
        let payload = directional.expect("directional light present");
        assert!(payload.cast_shadow);
        let config = payload.shadow.expect("shadow config present");
        assert_eq!(config.map_size, [SHADOW_MAP_SIZE, SHADOW_MAP_SIZE]);
        assert_eq!(config.camera_left, -SHADOW_HALF_EXTENT);
    }

    /// The output directory resolves without panicking.
    #[test]
    fn test_output_dir_exists() {
        let dir = output_dir();
        assert!(!dir.as_os_str().is_empty());
    }
}
