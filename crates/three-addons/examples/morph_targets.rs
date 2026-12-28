//! `morph_targets` — morph target blending reference scene.
//!
//! **Upstream parity:** `examples/webgl_morphtargets_sphere.html` (three.js
//! r188). The upstream loads `AnimatedMorphSphere.gltf` and animates
//! `morphTargetInfluences[1]` with a bouncing ping-pong; this example builds
//! the same setup procedurally (asset-free and deterministic) with two morph
//! targets on a `SphereGeometry`:
//!
//! * `"pulse"` — radial expansion (`base × 1.35`).
//! * `"twist"` — a Y-axis twist whose angle grows with vertex height.
//!
//! ## Morph blend (CPU reference implementation)
//!
//! `WebGpuRenderer`'s main pass uploads only the `position` / `normal`
//! attributes and ignores `morph_attributes`, so the example bakes the blend
//! into the position attribute with the exact Three.js absolute-target
//! formula (`morphtarget_pars_vertex`):
//!
//! ```text
//! morphTargetBaseInfluence = 1 − Σ morphTargetInfluences[i]
//! transformed = base × morphTargetBaseInfluence
//!             + Σ morphTargetInfluences[i] × morphTarget_i
//! ```
//!
//! The `Mesh::morph_target_influences` / `Mesh::morph_target_dictionary`
//! fields are populated exactly like the upstream glTF loader would, and the
//! interactive loop animates the influences with the upstream ping-pong.
//!
//! ## Renderer limitation (documented, not a bug)
//!
//! The GPU morph path (`three-tsl` `MorphNode` / `morph()` + the
//! `morph_targets` storage buffer) will render the blend on the GPU; this CPU
//! bake is the reference implementation. Because the renderer caches geometry
//! by handle without a version check, the interactive loop uploads a fresh
//! `GeometryHandle` per frame (documented in [`run_interactive`]).
//!
//! ## Running
//!
//! ```bash
//! cargo run --example morph_targets -- --headless
//! cargo run --example morph_targets            # interactive animation loop
//! cargo test --example morph_targets           # headless verification test
//! ```

#![allow(clippy::float_cmp)] // exact f32 equality is intentional (Three.js parity)

use std::path::{Path, PathBuf};

use three_core::{Background, Camera, CameraKind, LightKind, Scene};
use three_geometries::{
    Attribute, BufferAttribute, BufferGeometry, PlaneGeometry, PlaneGeometryParameters,
    SphereGeometry, SphereGeometryParameters,
};
use three_materials::{MeshStandardMaterial, MeshStandardMaterialParameters};
use three_math::{Color, Vector3};
use three_wgpu::{RendererError, WebGpuRenderer};

/// Name of the example (also the PNG stem and the acceptance-test suffix).
const EXAMPLE_NAME: &str = "morph_targets";

/// Default offscreen verification resolution.
const WIDTH: u32 = 1280;
/// Default offscreen verification resolution.
const HEIGHT: u32 = 720;

/// Upstream `PerspectiveCamera(45, aspect, 0.2, 100)`.
const CAMERA_FOV: f32 = 45.0;
/// Upstream camera near plane.
const CAMERA_NEAR: f32 = 0.2;
/// Upstream camera far plane.
const CAMERA_FAR: f32 = 100.0;

/// Sphere radius (upstream glTF sphere is ~1 unit).
const SPHERE_RADIUS: f32 = 1.0;
/// Sphere width segments.
const SPHERE_WIDTH_SEGMENTS: u32 = 64;
/// Sphere height segments.
const SPHERE_HEIGHT_SEGMENTS: u32 = 32;

/// `"pulse"` morph target: radial expansion factor.
const PULSE_FACTOR: f32 = 1.35;
/// `"twist"` morph target: radians of twist per unit height.
const TWIST_FACTOR: f32 = 1.5;

/// Headless verification influences (`pulse`, `twist`).
const HEADLESS_INFLUENCES: [f32; 2] = [0.65, 0.25];
/// Upstream ping-pong speed (`speed = 0.5`).
const MORPH_SPEED: f32 = 0.5;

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

/// Renders the morphed sphere headless, verifies determinism and writes the
/// PNG snapshot plus base / full-morph comparison frames.
///
/// # Errors
///
/// Propagates every [`RendererError`] and every I/O error from the PNG writes.
fn run_headless(args: &Args) -> Result<(), Box<dyn std::error::Error>> {
    let mut bundle = build_scene(args.width, args.height, HEADLESS_INFLUENCES);
    let mut renderer = make_renderer(args.width, args.height)?;

    let first = render_composited(
        &mut renderer,
        &mut bundle.scene,
        &bundle.camera,
        bundle.camera_handle,
        &bundle.meshes,
        Color::new_hex(0x1a_1a_2e),
    )?;
    let second = render_composited(
        &mut renderer,
        &mut bundle.scene,
        &bundle.camera,
        bundle.camera_handle,
        &bundle.meshes,
        Color::new_hex(0x1a_1a_2e),
    )?;
    assert_eq!(
        first.rgba, second.rgba,
        "{EXAMPLE_NAME}: frames are not deterministic"
    );

    assert!(
        !first.is_blank(0),
        "{EXAMPLE_NAME}: frame is blank (clear colour only)"
    );
    assert!(
        first.unique_colors() > 16,
        "{}: only {} unique colours",
        EXAMPLE_NAME,
        first.unique_colors()
    );

    // CPU-side morph verification: the baked geometry must differ from the
    // base sphere, and the blend formula must reproduce the morph targets at
    // the unit influences.
    let base = bundle.base_geometry.clone();
    let baked = bundle.baked_geometry.clone();
    let base_positions = positions_of(&base);
    let baked_positions = positions_of(&baked);
    assert_eq!(
        base_positions.len(),
        baked_positions.len(),
        "morph must preserve the vertex count"
    );
    let mut changed = 0_usize;
    for (a, b) in base_positions.iter().zip(baked_positions.iter()) {
        if (a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs() > 1e-4 {
            changed += 1;
        }
    }
    assert!(
        changed > base_positions.len() / 2,
        "{EXAMPLE_NAME}: morph only moved {changed} of {} vertices",
        base_positions.len()
    );

    std::fs::create_dir_all(&args.output)?;
    let path = png_path(&args.output, EXAMPLE_NAME);
    let png = first.to_png()?;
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

    // Comparison frames: base sphere (no morph) and full morph.
    let mut base_bundle = build_scene(args.width, args.height, [0.0, 0.0]);
    let mut base_renderer = make_renderer(args.width, args.height)?;
    let base_frame = render_composited(
        &mut base_renderer,
        &mut base_bundle.scene,
        &base_bundle.camera,
        base_bundle.camera_handle,
        &base_bundle.meshes,
        Color::new_hex(0x1a_1a_2e),
    )?;
    std::fs::write(
        args.output.join(format!("{EXAMPLE_NAME}_base.png")),
        base_frame.to_png()?,
    )?;
    let mut full_bundle = build_scene(args.width, args.height, [1.0, 1.0]);
    let mut full_renderer = make_renderer(args.width, args.height)?;
    let full_frame = render_composited(
        &mut full_renderer,
        &mut full_bundle.scene,
        &full_bundle.camera,
        full_bundle.camera_handle,
        &full_bundle.meshes,
        Color::new_hex(0x1a_1a_2e),
    )?;
    std::fs::write(
        args.output.join(format!("{EXAMPLE_NAME}_full.png")),
        full_frame.to_png()?,
    )?;
    assert_ne!(
        first.rgba, base_frame.rgba,
        "{EXAMPLE_NAME}: morph did not change the frame"
    );
    assert_ne!(
        first.rgba, full_frame.rgba,
        "{EXAMPLE_NAME}: full morph did not change the frame"
    );

    println!("{EXAMPLE_NAME}: {}x{}", first.width, first.height);
    println!("  mean_luma       = {:.6}", first.mean_luma());
    println!("  stddev_luma     = {:.6}", first.luma_stddev());
    println!("  unique_colors   = {}", first.unique_colors());
    println!("  vertices        = {}", base_positions.len());
    println!("  moved_vertices  = {changed}");
    println!("  influences      = {:?}", HEADLESS_INFLUENCES);
    println!("  png             = {} ({} bytes)", path.display(), png.len());
    println!("  deterministic   = yes");
    println!("  non_blank       = yes");
    Ok(())
}

/// Real-time animation loop: animates the morph influences with the upstream
/// ping-pong and writes PNG snapshots at the first, middle and last frame.
///
/// **Renderer limitation:** the main pass caches geometry by handle without a
/// version check, so each frame uploads a fresh [`GeometryHandle`] (the arena
/// and the renderer cache grow linearly with the frame count; acceptable for
/// a short demo).
///
/// # Errors
///
/// Propagates every [`RendererError`] and every I/O error from the PNG writes.
fn run_interactive(args: &Args) -> Result<(), Box<dyn std::error::Error>> {
    let width = args.width.clamp(1, 640);
    let height = args.height.clamp(1, 360);
    let mut bundle = build_scene(width, height, [0.0, 0.0]);
    let mut renderer = make_renderer(width, height)?;
    std::fs::create_dir_all(&args.output)?;

    let frames = args.frames.max(1);
    let snapshot_every = (frames / 3).max(1);
    println!("{EXAMPLE_NAME}: interactive loop, {width}x{height}, {frames} frames");

    let mut influences = [0.0_f32, 0.0];
    let mut sign = 1.0_f32;
    for frame in 0..frames {
        // Upstream ping-pong: influence[1] += step * sign, flip at the ends.
        let step = MORPH_SPEED / (frames.max(1)) as f32;
        influences[1] += step * sign;
        let clamped = influences[1].clamp(0.0, 1.0);
        if clamped != influences[1] {
            sign *= -1.0;
        }
        influences[1] = clamped;
        influences[0] = 0.5 + 0.5 * ((frame) as f32 / (frames.max(1)) as f32).sin();

        // Re-bake the morph into a fresh geometry handle.
        let baked = bake_morph(&bundle.base_geometry, &influences);
        let handle = bundle.scene.world.insert_geometry(baked);
        bundle
            .scene
            .mesh_mut(bundle.mesh_handle)
            .geometry = handle;

        // Slow Y rotation, like the upstream `mesh.rotation.y += step`.
        bundle
            .scene
            .object_mut(bundle.mesh_handle.into())
            .rotate_y(step * 2.0);
        bundle.scene.update_matrix_world(true);
        bundle.camera = *bundle.scene.camera(bundle.camera_handle);

        if frame % snapshot_every == 0 || frame + 1 == frames {
            let capture = render_composited(
                &mut renderer,
                &mut bundle.scene,
                &bundle.camera,
                bundle.camera_handle,
                &bundle.meshes,
                Color::new_hex(0x1a_1a_2e),
            )?;
            let path = args
                .output
                .join(format!("{EXAMPLE_NAME}_frame_{:04}.png", frame));
            std::fs::write(&path, capture.to_png()?)?;
            println!(
                "  frame {frame:4}/{frames}: luma={:.4} colours={} influences={:?} -> {}",
                capture.mean_luma(),
                capture.unique_colors(),
                influences,
                path.display()
            );
        }
    }
    println!("{EXAMPLE_NAME}: interactive loop complete");
    Ok(())
}

/// The fully-built morph scene.
struct MorphScene {
    /// The arena-backed scene graph.
    scene: Scene,
    /// The viewing camera (copied out of the arena; [`Camera`] is `Copy`).
    camera: Camera,
    /// The camera arena handle (needed by the interactive loop).
    camera_handle: three_core::CameraHandle,
    /// The morphed mesh handle (needed by the interactive loop).
    mesh_handle: three_core::MeshHandle,
    /// Every mesh handle (needed by the composited renderer workaround).
    meshes: Vec<three_core::MeshHandle>,
    /// The base (unmorphed) sphere geometry.
    base_geometry: BufferGeometry,
    /// The baked (morphed) sphere geometry.
    baked_geometry: BufferGeometry,
}

/// Builds the morph reference scene at the given influences.
fn build_scene(width: u32, height: u32, influences: [f32; 2]) -> MorphScene {
    let mut scene = Scene::new();
    scene.background = Some(Background::Color(Color::new_hex(0x1a_1a_2e)));

    let aspect = (width) as f32 / (height) as f32;
    let camera_handle = make_camera(
        &mut scene,
        CAMERA_FOV,
        CAMERA_NEAR,
        CAMERA_FAR,
        Vector3::new(0.0, 2.5, 5.0),
        Vector3::new(0.0, 0.0, 0.0),
        aspect,
    );
    let camera = *scene.camera(camera_handle);

    // --- lights (upstream: two point lights + ambient) ---
    for (color, intensity, position) in [
        (Color::new_hex(0xff_22_00), 50000.0, Vector3::new(100.0, 100.0, 100.0)),
        (Color::new_hex(0x22_ff_00), 10000.0, Vector3::new(-100.0, -100.0, -100.0)),
    ] {
        let light = scene.create_light();
        scene.add(light);
        scene.set_position(light, position.x, position.y, position.z);
        {
            let payload = scene.light_mut(light);
            payload.kind = LightKind::Point;
            payload.color = color;
            payload.intensity = intensity;
        }
    }
    let ambient = scene.create_light();
    scene.add(ambient);
    {
        let payload = scene.light_mut(ambient);
        payload.kind = LightKind::Ambient;
        payload.color = Color::new_hex(0x11_11_11);
        payload.intensity = 1.0;
    }

    // --- base sphere + morph targets ---
    let base_geometry = build_morph_geometry();
    let baked_geometry = bake_morph(&base_geometry, &influences);
    let geometry_handle = scene.world.insert_geometry(baked_geometry.clone());

    let material = scene.world.insert_material(MeshStandardMaterial::new(
        MeshStandardMaterialParameters {
            color: Color::new_hex(0x4e_c9_b0),
            roughness: 0.45,
            metalness: 0.1,
            ..MeshStandardMaterialParameters::default()
        },
    ));
    let mesh_handle = scene.create_mesh(geometry_handle, material);
    scene.add(mesh_handle);
    let mut meshes = vec![mesh_handle];
    {
        let mesh = scene.mesh_mut(mesh_handle);
        mesh.morph_target_influences = influences.to_vec();
        mesh.morph_target_dictionary
            .insert("pulse".to_string(), 0);
        mesh.morph_target_dictionary
            .insert("twist".to_string(), 1);
    }
    // Upstream: mesh.rotation.z = Math.PI / 2.
    scene
        .object_mut(mesh_handle.into())
        .rotate_z(std::f32::consts::FRAC_PI_2);

    // --- ground plane + context ring ---
    let ground_geometry = scene.world.insert_geometry(
        PlaneGeometry::new(PlaneGeometryParameters {
            width: 12.0,
            height: 12.0,
            width_segments: 1,
            height_segments: 1,
        })
        .into_buffer_geometry(),
    );
    let ground_material = scene.world.insert_material(MeshStandardMaterial::new(
        MeshStandardMaterialParameters {
            color: Color::new_hex(0x0f_0f_1a),
            roughness: 0.95,
            metalness: 0.0,
            ..MeshStandardMaterialParameters::default()
        },
    ));
    let ground = scene.create_mesh(ground_geometry, ground_material);
    scene.add(ground);
    scene.set_position(ground, 0.0, -1.6, 0.0);
    scene.object_mut(ground.into()).rotate_x(-std::f32::consts::FRAC_PI_2);
    meshes.push(ground);

    scene.update_matrix_world(true);

    MorphScene {
        scene,
        camera,
        camera_handle,
        mesh_handle,
        meshes,
        base_geometry,
        baked_geometry,
    }
}

/// Builds the base sphere geometry and attaches the two morph targets.
///
/// The morph attributes are stored as **absolute** positions
/// (`morph_targets_relative == false`, the Three.js default), matching the
/// glTF loader output the upstream example consumes.
fn build_morph_geometry() -> BufferGeometry {
    let mut geometry = SphereGeometry::new(SphereGeometryParameters {
        radius: SPHERE_RADIUS,
        width_segments: SPHERE_WIDTH_SEGMENTS,
        height_segments: SPHERE_HEIGHT_SEGMENTS,
        ..SphereGeometryParameters::new()
    })
    .into_buffer_geometry();

    let base = positions_of(&geometry);
    let pulse = pulse_morph(&base, PULSE_FACTOR);
    let twist = twist_morph(&base, TWIST_FACTOR);
    geometry.morph_attributes.insert(
        "position".to_string(),
        vec![
            Attribute::V3(BufferAttribute::new(pulse, 3)),
            Attribute::V3(BufferAttribute::new(twist, 3)),
        ],
    );
    geometry.compute_bounding_sphere();
    geometry
}

/// Extracts the `position` attribute as `xyz` triples.
fn positions_of(geometry: &BufferGeometry) -> Vec<[f32; 3]> {
    match geometry.get_attribute("position") {
        Some(Attribute::V3(attribute)) => attribute.as_slice().to_vec(),
        Some(Attribute::F32(attribute)) if attribute.item_size() == 3 => attribute
            .as_slice()
            .chunks_exact(3)
            .map(|chunk| [chunk[0], chunk[1], chunk[2]])
            .collect(),
        _ => Vec::new(),
    }
}

/// Extracts a `V3` attribute as `xyz` triples (empty for any other layout).
fn attribute_positions(attribute: &Attribute) -> Vec<[f32; 3]> {
    if let Attribute::V3(attribute) = attribute {
        attribute.as_slice().to_vec()
    } else {
        Vec::new()
    }
}

/// Extracts the `"position"` morph attributes as `xyz` triples.
fn morph_positions(geometry: &BufferGeometry) -> Vec<Vec<[f32; 3]>> {
    geometry
        .morph_attributes
        .get("position")
        .map(|attributes| attributes.iter().map(attribute_positions).collect())
        .unwrap_or_default()
}

/// `"pulse"` morph target: radial expansion (`base × factor`).
fn pulse_morph(base: &[[f32; 3]], factor: f32) -> Vec<[f32; 3]> {
    base.iter()
        .map(|vertex| {
            [
                vertex[0] * factor,
                vertex[1] * factor,
                vertex[2] * factor,
            ]
        })
        .collect()
}

/// `"twist"` morph target: a Y-axis twist whose angle grows with height.
fn twist_morph(base: &[[f32; 3]], factor: f32) -> Vec<[f32; 3]> {
    base.iter()
        .map(|vertex| {
            let angle = factor * vertex[1];
            let (sine, cosine) = angle.sin_cos();
            [
                vertex[0] * cosine + vertex[2] * sine,
                vertex[1],
                -vertex[0] * sine + vertex[2] * cosine,
            ]
        })
        .collect()
}

/// Blends the morph targets with the Three.js absolute-target formula
/// (`base × (1 − Σinfluences) + Σ influence_i × morph_i`).
fn blend_morph(
    base: &[[f32; 3]],
    morphs: &[Vec<[f32; 3]>],
    influences: &[f32],
) -> Vec<[f32; 3]> {
    let sum: f32 = influences.iter().sum();
    let base_influence = 1.0 - sum;
    base.iter()
        .enumerate()
        .map(|(index, vertex)| {
            let mut blended = [
                vertex[0] * base_influence,
                vertex[1] * base_influence,
                vertex[2] * base_influence,
            ];
            for (morph, influence) in morphs.iter().zip(influences.iter()) {
                if let Some(target) = morph.get(index) {
                    for channel in 0..3 {
                        blended[channel] += target[channel] * influence;
                    }
                }
            }
            blended
        })
        .collect()
}

/// Bakes the morph blend into a fresh [`BufferGeometry`] (positions + normals).
///
/// The morph attributes are preserved on the result so the
/// `morph_target_influences` / `morph_target_dictionary` contract stays
/// meaningful; the renderer ignores them and draws the baked positions.
fn bake_morph(base: &BufferGeometry, influences: &[f32]) -> BufferGeometry {
    let mut geometry = base.clone();
    let base_positions = positions_of(base);
    let morphs = morph_positions(base);
    let blended = blend_morph(&base_positions, &morphs, influences);
    geometry.set_attribute("position", Attribute::V3(BufferAttribute::new(blended, 3)));
    geometry.compute_vertex_normals();
    geometry.compute_bounding_sphere();
    geometry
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
    renderer.set_clear_color(Color::new_hex(0x1a_1a_2e), 1.0);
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

    /// The acceptance test: build the morph scene, render it twice headless
    /// and assert a deterministic, non-blank PNG.
    #[test]
    fn example_morph_targets_headless() {
        let args = Args {
            headless: true,
            output: output_dir(),
            frames: 1,
            width: 320,
            height: 180,
        };
        run_headless(&args).expect("morph_targets headless render");
        let path = png_path(&args.output, EXAMPLE_NAME);
        let bytes = std::fs::read(&path).expect("PNG was written");
        assert!(bytes.len() > 1024, "PNG too small");
        assert_eq!(&bytes[..8], &[0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1a, b'\n']);
    }

    /// The morph geometry carries two absolute position morph targets.
    #[test]
    fn test_morph_geometry() {
        let geometry = build_morph_geometry();
        let morphs = geometry
            .morph_attributes
            .get("position")
            .expect("position morph attributes");
        assert_eq!(morphs.len(), 2, "pulse + twist");
        assert!(!geometry.morph_targets_relative);
        let base = positions_of(&geometry);
        assert_eq!(
            base.len(),
            ((SPHERE_WIDTH_SEGMENTS + 1) * (SPHERE_HEIGHT_SEGMENTS + 1)) as usize
        );
        for morph in morphs {
            match morph {
                Attribute::V3(attribute) => {
                    assert_eq!(attribute.count(), base.len() as u32);
                }
                other => panic!("expected V3 morph attribute, got {other:?}"),
            }
        }
    }

    /// Zero influences reproduce the base sphere exactly.
    #[test]
    fn test_blend_zero_influences() {
        let geometry = build_morph_geometry();
        let base = positions_of(&geometry);
        let morphs = morph_positions(&geometry);
        let blended = blend_morph(&base, &morphs, &[0.0, 0.0]);
        assert_eq!(blended, base);
    }

    /// Unit influences reproduce the morph targets exactly.
    #[test]
    fn test_blend_unit_influences() {
        let geometry = build_morph_geometry();
        let base = positions_of(&geometry);
        let morphs = morph_positions(&geometry);
        let pulse = blend_morph(&base, &morphs, &[1.0, 0.0]);
        assert_eq!(pulse, morphs[0], "pulse influence must select the pulse target");
        let twist = blend_morph(&base, &morphs, &[0.0, 1.0]);
        assert_eq!(twist, morphs[1], "twist influence must select the twist target");
    }

    /// The pulse target is a uniform radial expansion.
    #[test]
    fn test_pulse_morph() {
        let base = vec![[1.0_f32, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]];
        let pulse = pulse_morph(&base, PULSE_FACTOR);
        assert_eq!(
            pulse,
            vec![
                [1.0 * PULSE_FACTOR, 0.0, 0.0],
                [0.0, 2.0 * PULSE_FACTOR, 0.0],
                [0.0, 0.0, 3.0 * PULSE_FACTOR]
            ]
        );
    }

    /// The twist target rotates around Y by `factor * height`.
    #[test]
    fn test_twist_morph() {
        let base = vec![[1.0_f32, 0.0, 0.0], [1.0, 1.0, 0.0]];
        let twist = twist_morph(&base, TWIST_FACTOR);
        // Height 0 → no rotation.
        assert_eq!(twist[0], base[0]);
        // Height 1 → rotation by TWIST_FACTOR.
        let (sine, cosine) = TWIST_FACTOR.sin_cos();
        assert!((twist[1][0] - cosine).abs() < 1e-6);
        assert!((twist[1][2] + sine).abs() < 1e-6);
    }

    /// `bake_morph` preserves the vertex count and the morph attributes.
    #[test]
    fn test_bake_morph() {
        let geometry = build_morph_geometry();
        let baked = bake_morph(&geometry, &HEADLESS_INFLUENCES);
        assert_eq!(positions_of(&baked).len(), positions_of(&geometry).len());
        assert!(
            baked.morph_attributes.contains_key("position"),
            "morph attributes must be preserved"
        );
        assert!(
            baked.bounding_sphere.is_some(),
            "baked geometry must have a bounding sphere"
        );
    }

    /// The mesh payload carries the influences and dictionary.
    #[test]
    fn test_mesh_morph_state() {
        let bundle = build_scene(320, 180, HEADLESS_INFLUENCES);
        let mesh: &three_core::Mesh = bundle.scene.mesh(bundle.mesh_handle);
        assert_eq!(mesh.morph_target_influences, HEADLESS_INFLUENCES);
        assert_eq!(
            mesh.morph_target_dictionary.get("pulse"),
            Some(&0),
            "pulse dictionary entry"
        );
        assert_eq!(
            mesh.morph_target_dictionary.get("twist"),
            Some(&1),
            "twist dictionary entry"
        );
    }

    /// The scene builds with the documented object count.
    #[test]
    fn test_scene_composition() {
        let bundle = build_scene(320, 180, HEADLESS_INFLUENCES);
        let mut meshes = 0_usize;
        let mut lights = 0_usize;
        bundle.scene.traverse(bundle.scene.root(), &mut |object| {
            match object.kind {
                three_core::ObjectKind::Mesh(_) => meshes += 1,
                three_core::ObjectKind::Light(_) => lights += 1,
                _ => {}
            }
        });
        assert_eq!(meshes, 2, "morphed sphere + ground plane");
        assert_eq!(lights, 3, "two point lights + ambient");
        assert!(bundle.camera.is_perspective());
    }

    /// The output directory resolves without panicking.
    #[test]
    fn test_output_dir_exists() {
        let dir = output_dir();
        assert!(!dir.as_os_str().is_empty());
    }
}
