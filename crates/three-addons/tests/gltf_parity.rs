//! `gltf_parity` — Khronos glTF-Sample-Assets torture & visual-parity suite.
//!
//! This integration test loads a curated set of official
//! [Khronos glTF-Sample-Assets](https://github.com/KhronosGroup/glTF-Sample-Assets)
//! models through [`three_loaders`]'s [`GltfLoader`], builds a
//! [`three_core::Scene`] from each loaded document, renders it headlessly with
//! [`three_wgpu::WebGpuRenderer::new_headless`], and asserts that the captured
//! framebuffer is non-blank (pixel variance). It is the v0.7.0 Objective-1
//! torture suite: every model exercises a different corner of the loader and
//! the renderer, and a failure pinpoints the exact model + error so a follow-up
//! agent can fix the underlying bug.
//!
//! # Coverage
//!
//! | Category | Models |
//! | --- | --- |
//! | PBR metallic-roughness + normal/occlusion/emissive maps | `DamagedHelmet`, `BoomBox`, `Lantern`, `Avocado`, `WaterBottle`, `ChronographWatch`, `MetalRoughSpheres` |
//! | Skeletal skinning & animations | `Fox`, `CesiumMan`, `RiggedSimple`, `BrainStem`, `CesiumMilkTruck` |
//! | Morph targets | `AnimatedMorphCube`, `MorphPrimitivesTest`, `MorphStressTest` |
//! | Alpha blending / transmission / material variants | `AlphaBlendModeTest`, `TransmissionTest`, `MaterialsVariantsShoe` |
//! | Negative scale / sparse accessors / vertex colors / normals | `NegativeScaleTest`, `SimpleSparseAccessor`, `VertexColorTest`, `NormalTangentMirrorTest` |
//! | Interleaved buffers / instancing / sanity | `BoxInterleaved`, `SimpleInstancing`, `BoxTextured`, `Duck` |
//!
//! # Asset location
//!
//! The models are downloaded (see the task's STEP 1) into a directory that is
//! resolved in this order:
//!
//! 1. The `THREE_RS_GLTF_SAMPLES` environment variable, when set.
//! 2. `$TEMP/gltf-samples` (Windows `std::env::temp_dir()`).
//!
//! For every model the harness looks for `<Name>.glb` first and then
//! `<Name>.gltf` (the single `SimpleSparseAccessor` asset only ships as a
//! self-contained `glTF-Embedded` `.gltf`, so it is the one non-`.glb` entry).
//! `.glb` files are additionally checked for the `glTF` magic bytes before
//! parsing.
//!
//! # Per-model procedure
//!
//! 1. `GltfLoader::load(path)` parses the asset (GLB or JSON).
//! 2. The default scene is taken out of the [`GltfDocument`] and a flat
//!    background colour is installed.
//! 3. Scene statistics are gathered: mesh / vertex / triangle / material /
//!    skinned / morphed counts and the animation-clip count.
//! 4. A perspective camera is auto-framed on the world-space AABB of every
//!    mesh's `position` attribute, and an ambient + key + fill light rig is
//!    added (the headless renderer has no IBL, so analytic lights are required
//!    for PBR metals to leave the clear colour).
//! 5. A fresh `WebGpuRenderer::new_headless(WIDTH, HEIGHT)` is created (one per
//!    model, so a device loss or pipeline corruption cannot cascade).
//! 6. A discarded warm-up frame compiles the pipelines, then a verified frame
//!    is rendered and read back with `capture_frame`.
//! 7. The frame must be non-blank (`!is_blank(0)`), have more than one unique
//!    colour and a non-zero luma standard deviation; the PNG is written to
//!    `$TEMP/three-rs-gltf-parity/<Name>.png`.
//!
//! # Running
//!
//! ```bash
//! cargo test -p three-addons --test gltf_parity -- --nocapture --test-threads=1
//! ```
//!
//! Each model is an independent `#[test]`, so a failure in one model does not
//! stop the others and `cargo test` reports a per-model pass/fail line. Every
//! test prints a machine-readable `PARITY\t<name>\t...` record followed by a
//! human-readable block.

#![allow(
    clippy::print_stdout,
    reason = "integration-test diagnostics are the whole point of --nocapture"
)]
#![allow(
    clippy::too_many_lines,
    reason = "the per-model test table is long by nature"
)]

use std::collections::HashSet;
use std::path::PathBuf;
use std::time::Instant;

use three_core::{
    Background, CameraHandle, CameraKind, LightKind, MaterialHandle, ObjectKind, Scene,
};
use three_geometries::BufferGeometry;
use three_loaders::gltf_loader::{GltfDocument, GltfLoader};
use three_math::{Box3, Color, Vector3};
use three_wgpu::{Frame, RendererError, WebGpuRenderer};

/// Headless framebuffer width.
const WIDTH: u32 = 480;
/// Headless framebuffer height.
const HEIGHT: u32 = 360;
/// Clear / background colour (dark blue-grey; non-black so unlit or fully
/// metallic materials still contrast against the clear colour).
const BACKGROUND: u32 = 0x1a_1a_24;
/// Vertical field of view (degrees) used by the auto-framing camera.
const FOV: f32 = 45.0;
/// Camera distance multiplier: fits the scene bounding box with this margin.
const FRAME_MARGIN: f32 = 1.35;

/// The Khronos glTF-Sample-Assets models exercised by this suite.
///
/// 25 official `.glb` assets plus `SimpleSparseAccessor` (which only ships as
/// a self-contained `glTF-Embedded` `.gltf` — see the module docs).
const MODELS: &[&str] = &[
    // PBR metallic-roughness with normal / occlusion / emissive maps.
    "DamagedHelmet",
    "BoomBox",
    "Lantern",
    "Avocado",
    "WaterBottle",
    "ChronographWatch",
    "MetalRoughSpheres",
    // Skeletal skinning & animations.
    "Fox",
    "CesiumMan",
    "RiggedSimple",
    "BrainStem",
    "CesiumMilkTruck",
    // Morph targets.
    "AnimatedMorphCube",
    "MorphPrimitivesTest",
    "MorphStressTest",
    // Alpha blending / transmission / material variants.
    "AlphaBlendModeTest",
    "TransmissionTest",
    "MaterialsVariantsShoe",
    // Negative scale / sparse accessors / vertex colors / normals.
    "NegativeScaleTest",
    "SimpleSparseAccessor",
    "VertexColorTest",
    "NormalTangentMirrorTest",
    // Interleaved buffers / instancing / sanity.
    "BoxInterleaved",
    "SimpleInstancing",
    "BoxTextured",
    "Duck",
];

/// Aggregate statistics gathered from a loaded glTF scene.
#[derive(Debug, Default)]
struct SceneStats {
    /// Number of mesh objects in the scene graph.
    meshes: usize,
    /// Total vertex count across every mesh geometry.
    vertices: u64,
    /// Total triangle count across every mesh geometry.
    triangles: u64,
    /// Distinct material handles referenced by the meshes.
    materials: HashSet<MaterialHandle>,
    /// Number of skinned meshes (a skeleton is attached).
    skinned: usize,
    /// Number of meshes with morph-target influences.
    morphed: usize,
}

impl SceneStats {
    /// Number of distinct materials.
    fn material_count(&self) -> usize {
        self.materials.len()
    }
}

/// The outcome of loading + rendering one model.
#[derive(Debug)]
struct ModelReport {
    /// The model name (the `MODELS` entry).
    name: String,
    /// The asset file name (`.glb` or `.gltf`).
    asset: String,
    /// Mesh count.
    meshes: usize,
    /// Triangle count.
    triangles: u64,
    /// Vertex count.
    vertices: u64,
    /// Distinct material count.
    materials: usize,
    /// Skinned mesh count.
    skinned: usize,
    /// Morphed mesh count.
    morphed: usize,
    /// Animation clip count.
    animations: usize,
    /// Distinct RGBA colours in the captured frame.
    unique_colors: usize,
    /// Mean BT.709 luma of the captured frame.
    mean_luma: f32,
    /// Population luma standard deviation of the captured frame.
    luma_stddev: f32,
    /// Verified-frame render time in milliseconds.
    frame_time_ms: f32,
    /// PNG path written to disk.
    png_path: PathBuf,
    /// Encoded PNG size in bytes.
    png_bytes: usize,
}

impl ModelReport {
    /// A single machine-readable line (tab separated) for easy parsing.
    fn summary_line(&self) -> String {
        format!(
            "PARITY\t{}\tasset={}\tmeshes={}\ttris={}\tverts={}\tmats={}\tskinned={}\tmorphed={}\tanims={}\tunique={}\tluma={:.4}\tstddev={:.6}\tms={:.2}\tOK",
            self.name,
            self.asset,
            self.meshes,
            self.triangles,
            self.vertices,
            self.materials,
            self.skinned,
            self.morphed,
            self.animations,
            self.unique_colors,
            self.mean_luma,
            self.luma_stddev,
            self.frame_time_ms,
        )
    }
}

impl std::fmt::Display for ModelReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "[gltf_parity] {} — OK", self.name)?;
        writeln!(f, "  asset:         {}", self.asset)?;
        writeln!(f, "  meshes:        {}", self.meshes)?;
        writeln!(f, "  triangles:     {}", self.triangles)?;
        writeln!(f, "  vertices:      {}", self.vertices)?;
        writeln!(f, "  materials:     {}", self.materials)?;
        writeln!(f, "  skinned:       {}", self.skinned)?;
        writeln!(f, "  morphed:       {}", self.morphed)?;
        writeln!(f, "  animations:    {}", self.animations)?;
        writeln!(f, "  unique_colors: {}", self.unique_colors)?;
        writeln!(f, "  mean_luma:     {:.4}", self.mean_luma)?;
        writeln!(f, "  luma_stddev:   {:.6}", self.luma_stddev)?;
        writeln!(f, "  frame_time_ms: {:.2}", self.frame_time_ms)?;
        writeln!(
            f,
            "  png:           {} ({} bytes)",
            self.png_path.display(),
            self.png_bytes
        )
    }
}

/// Resolves the directory holding the downloaded sample assets.
///
/// `THREE_RS_GLTF_SAMPLES` wins when set; otherwise `$TEMP/gltf-samples`.
fn samples_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("THREE_RS_GLTF_SAMPLES")
        && !dir.is_empty()
    {
        return PathBuf::from(dir);
    }
    std::env::temp_dir().join("gltf-samples")
}

/// True when the sample assets have been downloaded (local development).
///
/// CI runners do not have the models, so the suite skips rather than fails.
fn assets_available() -> bool {
    let dir = samples_dir();
    dir.is_dir()
        && std::fs::read_dir(&dir)
            .map(|mut entries| entries.next().is_some())
            .unwrap_or(false)
}

/// Resolves the directory PNG screenshots are written to.
fn output_dir() -> PathBuf {
    std::env::temp_dir().join("three-rs-gltf-parity")
}

/// Finds the asset file for `name` (`<Name>.glb` first, then `<Name>.gltf`).
fn resolve_asset(name: &str) -> Option<PathBuf> {
    let dir = samples_dir();
    let glb = dir.join(format!("{name}.glb"));
    if glb.is_file() {
        return Some(glb);
    }
    let gltf = dir.join(format!("{name}.gltf"));
    if gltf.is_file() {
        return Some(gltf);
    }
    None
}

/// Gathers mesh / vertex / triangle / material / skinned / morphed statistics.
fn scene_stats(scene: &Scene) -> SceneStats {
    let root = scene.root();
    let mut stats = SceneStats::default();
    scene.traverse(root, &mut |object| {
        if let ObjectKind::Mesh(handle) = object.kind
            && let Some(mesh) = scene.world.mesh(handle)
            && let Some(geometry) = scene.world.geometry::<BufferGeometry>(mesh.geometry)
        {
            stats.meshes += 1;
            stats.vertices += u64::from(geometry.vertex_count());
            let index_count = geometry.index_count();
            stats.triangles += u64::from(if index_count > 0 {
                index_count / 3
            } else {
                geometry.vertex_count() / 3
            });
            stats.materials.insert(mesh.material);
            if mesh.skeleton.is_some() {
                stats.skinned += 1;
            }
            if !mesh.morph_target_influences.is_empty() {
                stats.morphed += 1;
            }
        }
    });
    stats
}

/// Computes the world-space AABB enclosing every mesh's `position` attribute.
///
/// The bounding volume is rebuilt from the raw vertices (transformed by each
/// node's `matrix_world`) rather than read from a cached field, so it is
/// correct even when the loader did not precompute geometry bounds.
fn scene_bounds(scene: &Scene) -> Box3 {
    let mut bounds = Box3::default();
    let root = scene.root();
    scene.traverse(root, &mut |object| {
        if let ObjectKind::Mesh(handle) = object.kind
            && let Some(mesh) = scene.world.mesh(handle)
            && let Some(geometry) = scene.world.geometry::<BufferGeometry>(mesh.geometry)
            && let Some(position) = geometry.get_attribute("position")
        {
            let matrix_world = object.matrix_world;
            for index in 0..position.count() {
                let point = Vector3::new(
                    position.get_x(index),
                    position.get_y(index),
                    position.get_z(index),
                )
                .apply_matrix4(&matrix_world);
                bounds.expand_by_point(&point);
            }
        }
    });
    bounds
}

/// Creates a perspective camera auto-framed on `bounds` (a 3/4 view).
///
/// Returns the camera handle; the caller is responsible for calling
/// `Scene::update_matrix_world` before rendering.
fn frame_camera(scene: &mut Scene, bounds: &Box3) -> CameraHandle {
    let mut center = Vector3::ZERO;
    let mut size = Vector3::ZERO;
    if bounds.is_empty() {
        size = Vector3::new(1.0, 1.0, 1.0);
    } else {
        bounds.get_center(&mut center);
        bounds.get_size(&mut size);
    }
    let max_extent = size.x.max(size.y).max(size.z).max(1e-6);
    let half_fov = (FOV * 0.5).to_radians();
    let fit_distance = (max_extent * 0.5) / half_fov.tan();
    let distance = fit_distance * FRAME_MARGIN;

    let camera = scene.create_camera();
    scene.add(camera);
    {
        let cam = scene.camera_mut(camera);
        cam.kind = CameraKind::Perspective {
            fov: FOV,
            aspect: WIDTH as f32 / HEIGHT as f32,
        };
        cam.near = (distance * 0.01).max(1e-4);
        cam.far = distance * 20.0 + max_extent * 10.0;
        cam.update_projection_matrix();
    }
    let dir = Vector3::new(0.9, 0.55, 1.0).normalize();
    let position = Vector3::new(
        center.x + dir.x * distance,
        center.y + dir.y * distance,
        center.z + dir.z * distance,
    );
    scene.set_position(camera, position.x, position.y, position.z);
    scene.look_at(camera, center);
    camera
}

/// Adds an ambient + key + fill light rig scaled to the scene extent.
fn add_lights(scene: &mut Scene, center: Vector3, extent: f32) {
    let ambient = scene.create_light();
    {
        let light = scene.light_mut(ambient);
        light.kind = LightKind::Ambient;
        light.color = Color::new_hex(0xff_ff_ff);
        light.intensity = 0.55;
    }
    scene.add(ambient);

    let key = scene.create_light();
    {
        let light = scene.light_mut(key);
        light.kind = LightKind::Directional;
        light.color = Color::new_hex(0xff_f2_e0);
        light.intensity = 1.25;
    }
    scene.set_position(
        key,
        center.x + extent * 2.0,
        center.y + extent * 3.0,
        center.z + extent * 2.0,
    );
    scene.look_at(key, center);
    scene.add(key);

    let fill = scene.create_light();
    {
        let light = scene.light_mut(fill);
        light.kind = LightKind::Directional;
        light.color = Color::new_hex(0x88_aaff);
        light.intensity = 0.45;
    }
    scene.set_position(
        fill,
        center.x - extent * 2.0,
        center.y + extent * 1.0,
        center.z - extent * 2.0,
    );
    scene.look_at(fill, center);
    scene.add(fill);
}

/// Renders one frame and reads it back.
fn render_once(
    renderer: &mut WebGpuRenderer,
    scene: &Scene,
    camera: CameraHandle,
) -> Result<Frame, RendererError> {
    let camera_payload = scene.camera(camera);
    renderer.render(scene, camera_payload)?;
    renderer.capture_frame()
}

/// Loads, builds, renders and verifies a single model.
///
/// Every failure is returned as a descriptive `Err` string (never a panic) so
/// the per-model test can report the exact error and the suite can continue.
fn run_model(name: &str) -> Result<ModelReport, String> {
    let path = resolve_asset(name).ok_or_else(|| {
        format!(
            "asset not found for {name} (looked for <Name>.glb / <Name>.gltf in {})",
            samples_dir().display()
        )
    })?;

    // Container sanity check: .glb must start with the glTF magic bytes.
    let bytes = std::fs::read(&path)
        .map_err(|error| format!("read {}: {error}", path.display()))?;
    if path.extension().and_then(|ext| ext.to_str()) == Some("glb") {
        let head = &bytes[..bytes.len().min(4)];
        if head != b"glTF" {
            return Err(format!(
                "{}: bad glTF magic (first 4 bytes = {:?})",
                path.display(),
                head
            ));
        }
    }

    let url = path
        .to_str()
        .ok_or_else(|| format!("{}: path is not UTF-8", path.display()))?
        .to_string();
    let loader = GltfLoader::new();
    let mut document: GltfDocument = loader
        .load(&url)
        .map_err(|error| format!("load failed: {error:?}"))?;
    if document.scenes.is_empty() {
        return Err("glTF document contains no scenes".to_string());
    }
    let scene_index = document.scene.min(document.scenes.len() - 1);
    let animations = document.animations.len();
    let mut scene = std::mem::take(&mut document.scenes[scene_index]);
    scene.background = Some(Background::Color(Color::new_hex(BACKGROUND)));
    // The loader already calls `update_matrix_world`, but recompute defensively
    // so the bounds / camera code below never reads a stale world matrix.
    scene.update_matrix_world(true);

    let stats = scene_stats(&scene);
    if stats.meshes == 0 {
        return Err(format!(
            "glTF scene contains no meshes (animations={animations})"
        ));
    }

    let bounds = scene_bounds(&scene);
    let mut center = Vector3::ZERO;
    let mut size = Vector3::ZERO;
    if !bounds.is_empty() {
        bounds.get_center(&mut center);
        bounds.get_size(&mut size);
    }
    let extent = size.x.max(size.y).max(size.z).max(1e-6);
    let camera = frame_camera(&mut scene, &bounds);
    add_lights(&mut scene, center, extent);

    // Ensure the world matrices and the camera inverse are current.
    scene.update_matrix_world(true);
    {
        let matrix_world = scene.object(camera.into()).matrix_world;
        scene
            .camera_mut(camera)
            .update_matrix_world_inverse(&matrix_world);
    }

    let mut renderer = WebGpuRenderer::new_headless(WIDTH, HEIGHT)
        .map_err(|error| format!("new_headless: {error:?}"))?;
    renderer.set_clear_color(Color::new_hex(BACKGROUND), 1.0);

    // Discarded warm-up frame: the renderer lazily compiles its pipelines on
    // the first render, so the first frame is not representative.
    render_once(&mut renderer, &scene, camera)
        .map_err(|error| format!("warm-up render: {error:?}"))?;

    let start = Instant::now();
    let frame =
        render_once(&mut renderer, &scene, camera).map_err(|error| format!("render: {error:?}"))?;
    let frame_time_ms = start.elapsed().as_secs_f32() * 1000.0;

    // Non-blank / pixel-variance assertions.
    if frame.is_blank(0) {
        return Err(format!(
            "rendered frame is blank (unique_colors={}, luma_stddev={:.6})",
            frame.unique_colors(),
            frame.luma_stddev()
        ));
    }
    if frame.unique_colors() <= 1 {
        return Err(format!(
            "too few unique colours: {}",
            frame.unique_colors()
        ));
    }
    if frame.luma_stddev() <= 0.0 {
        return Err("zero luma stddev (no pixel variance)".to_string());
    }

    // PNG export for visual inspection.
    let out_dir = output_dir();
    std::fs::create_dir_all(&out_dir)
        .map_err(|error| format!("create_dir_all {}: {error}", out_dir.display()))?;
    let png_path = out_dir.join(format!("{name}.png"));
    let png = frame.to_png().map_err(|error| format!("to_png: {error:?}"))?;
    std::fs::write(&png_path, &png)
        .map_err(|error| format!("write {}: {error}", png_path.display()))?;

    Ok(ModelReport {
        name: name.to_string(),
        asset: path
            .file_name()
            .map_or_else(|| name.to_string(), |file| file.to_string_lossy().into_owned()),
        meshes: stats.meshes,
        triangles: stats.triangles,
        vertices: stats.vertices,
        materials: stats.material_count(),
        skinned: stats.skinned,
        morphed: stats.morphed,
        animations,
        unique_colors: frame.unique_colors(),
        mean_luma: frame.mean_luma(),
        luma_stddev: frame.luma_stddev(),
        frame_time_ms,
        png_path,
        png_bytes: png.len(),
    })
}

/// Runs one model, prints its report and fails the test on any error.
fn run_model_test(name: &str) {
    if !assets_available() {
        eprintln!(
            "SKIP {name}: sample assets not downloaded (set THREE_RS_GLTF_SAMPLES or download into {})",
            samples_dir().display()
        );
        return;
    }
    match run_model(name) {
        Ok(report) => {
            println!("{}", report.summary_line());
            println!("{report}");
        }
        Err(error) => {
            println!("PARITY\t{name}\tERR\t{error}");
            panic!("{name}: {error}");
        }
    }
}

/// Generates one `#[test]` per model.
macro_rules! model_test {
    ($test_name:ident, $model:literal) => {
        #[test]
        fn $test_name() {
            run_model_test($model);
        }
    };
}

// PBR metallic-roughness with normal / occlusion / emissive maps.
model_test!(gltf_damaged_helmet, "DamagedHelmet");
model_test!(gltf_boombox, "BoomBox");
model_test!(gltf_lantern, "Lantern");
model_test!(gltf_avocado, "Avocado");
model_test!(gltf_water_bottle, "WaterBottle");
model_test!(gltf_chronograph_watch, "ChronographWatch");
model_test!(gltf_metal_rough_spheres, "MetalRoughSpheres");
// Skeletal skinning & animations.
model_test!(gltf_fox, "Fox");
model_test!(gltf_cesium_man, "CesiumMan");
model_test!(gltf_rigged_simple, "RiggedSimple");
model_test!(gltf_brain_stem, "BrainStem");
model_test!(gltf_cesium_milk_truck, "CesiumMilkTruck");
// Morph targets.
model_test!(gltf_animated_morph_cube, "AnimatedMorphCube");
model_test!(gltf_morph_primitives_test, "MorphPrimitivesTest");
model_test!(gltf_morph_stress_test, "MorphStressTest");
// Alpha blending / transmission / material variants.
model_test!(gltf_alpha_blend_mode_test, "AlphaBlendModeTest");
model_test!(gltf_transmission_test, "TransmissionTest");
model_test!(gltf_materials_variants_shoe, "MaterialsVariantsShoe");
// Negative scale / sparse accessors / vertex colors / normals.
model_test!(gltf_negative_scale_test, "NegativeScaleTest");
model_test!(gltf_simple_sparse_accessor, "SimpleSparseAccessor");
model_test!(gltf_vertex_color_test, "VertexColorTest");
model_test!(gltf_normal_tangent_mirror_test, "NormalTangentMirrorTest");
// Interleaved buffers / instancing / sanity.
model_test!(gltf_box_interleaved, "BoxInterleaved");
model_test!(gltf_simple_instancing, "SimpleInstancing");
model_test!(gltf_box_textured, "BoxTextured");
model_test!(gltf_duck, "Duck");

/// Sanity check: the `MODELS` table and the generated tests must stay in sync.
#[test]
fn gltf_parity_model_table_is_non_empty() {
    assert!(
        !MODELS.is_empty(),
        "the MODELS table must list at least one model"
    );
    for model in MODELS {
        assert!(
            !model.is_empty() && !model.contains('/') && !model.contains('\\'),
            "invalid model name: {model:?}"
        );
    }
}

/// Resolves the asset path without touching the GPU (fast precondition check).
#[test]
fn gltf_parity_all_assets_present() {
    if !assets_available() {
        eprintln!(
            "SKIP: sample assets not downloaded (set THREE_RS_GLTF_SAMPLES or download into {})",
            samples_dir().display()
        );
        return;
    }
    let dir = samples_dir();
    let mut missing = Vec::new();
    for model in MODELS {
        if resolve_asset(model).is_none() {
            missing.push(format!("{model} (in {})", dir.display()));
        }
    }
    assert!(
        missing.is_empty(),
        "missing sample assets (set THREE_RS_GLTF_SAMPLES or download them): {}",
        missing.join(", ")
    );
}

/// Controlled experiment: renders RiggedSimple's geometry twice — once as the
/// original skinned mesh and once as a fresh non-skinned mesh sharing the same
/// geometry handle — to isolate whether the flat (unlit) skinned render is
/// skinning-specific or geometry-specific.
#[test]
fn gltf_diagnostic_skinned_vs_unskinned() {
    if !assets_available() {
        eprintln!("SKIP: sample assets not downloaded");
        return;
    }
    let Some(path) = resolve_asset("RiggedSimple") else {
        panic!("RiggedSimple asset missing");
    };
    let Some(url) = path.to_str() else {
        panic!("path not UTF-8");
    };
    let mut document = GltfLoader::new().load(url).expect("load RiggedSimple");
    let scene_index = document.scene.min(document.scenes.len() - 1);
    let mut scene = std::mem::take(&mut document.scenes[scene_index]);
    scene.background = Some(Background::Color(Color::new_hex(BACKGROUND)));
    scene.update_matrix_world(true);

    // Find the first skinned mesh's geometry + material handles.
    let root = scene.root();
    let mut skinned_geometry = None;
    let mut skinned_material = None;
    let mut skinned_transform = None;
    let mut skinned_mesh_info = None;
    scene.traverse(root, &mut |object| {
        if let ObjectKind::Mesh(handle) = object.kind
            && let Some(mesh) = scene.world.mesh(handle)
            && mesh.skeleton.is_some()
            && skinned_geometry.is_none()
        {
            skinned_geometry = Some(mesh.geometry);
            skinned_material = Some(mesh.material);
            skinned_transform = Some((
                object.position,
                object.quaternion,
                object.scale,
                object.matrix_world,
            ));
            skinned_mesh_info = Some((
                mesh.instance_count,
                mesh.draw_range,
                mesh.bind_matrix,
                mesh.bind_matrix_inverse,
            ));
        }
    });
    let (Some(geometry_handle), Some(material_handle)) = (skinned_geometry, skinned_material) else {
        panic!("RiggedSimple has no skinned mesh");
    };
    if let (Some((pos, quat, scale, world)), Some((ic, dr, bind, bind_inv))) =
        (skinned_transform, skinned_mesh_info)
    {
        println!("original skinned mesh:");
        println!("  position={pos:?} quaternion={quat:?} scale={scale:?}");
        println!("  matrix_world={world:?}");
        println!("  instance_count={ic} draw_range={dr:?}");
        println!("  bind_matrix={bind:?}");
        println!("  bind_matrix_inverse={bind_inv:?}");
    }

    // Fresh non-skinned mesh sharing the SAME geometry AND the SAME material,
    // offset to the right. If this is shaded while the original is flat, the
    // flatness is skinning-specific; if it is also flat, it is the material.
    let fresh_mesh = scene.create_mesh(geometry_handle, material_handle);
    scene.add(fresh_mesh);
    scene.set_position(fresh_mesh, 3.0, 0.0, 0.0);
    // Copy the original's rotation: if the fresh non-skinned mesh ALSO goes
    // flat with this rotation, the flatness is a normal-matrix / rotation bug,
    // not a skinning bug.
    if let Some((_, quat, _, _)) = skinned_transform
        && let Some(obj) = scene.world.object_mut(fresh_mesh.into())
    {
        obj.quaternion = quat;
    }

    let bounds = scene_bounds(&scene);
    let mut center = Vector3::ZERO;
    let mut size = Vector3::ZERO;
    bounds.get_center(&mut center);
    bounds.get_size(&mut size);
    let extent = size.x.max(size.y).max(size.z).max(1e-6);
    let camera = frame_camera(&mut scene, &bounds);
    add_lights(&mut scene, center, extent);
    scene.update_matrix_world(true);
    {
        let matrix_world = scene.object(camera.into()).matrix_world;
        scene
            .camera_mut(camera)
            .update_matrix_world_inverse(&matrix_world);
    }

    let mut renderer = WebGpuRenderer::new_headless(WIDTH, HEIGHT).expect("new_headless");
    renderer.set_clear_color(Color::new_hex(BACKGROUND), 1.0);
    let _warmup = render_once(&mut renderer, &scene, camera).expect("warmup");
    let frame = render_once(&mut renderer, &scene, camera).expect("render");
    let out_dir = output_dir();
    std::fs::create_dir_all(&out_dir).expect("create_dir_all");
    let png_path = out_dir.join("RiggedSimple_skinned_vs_unskinned.png");
    std::fs::write(&png_path, frame.to_png().expect("to_png")).expect("write png");
    println!(
        "wrote {} (left = original skinned, right = fresh non-skinned, same geometry)",
        png_path.display()
    );
}

/// Diagnostic: dumps every geometry attribute of every mesh in a handful of
/// representative models (skinned and non-skinned).
///
/// This does **not** touch the GPU. It exists to root-cause loader / renderer
/// issues — e.g. whether a skinned mesh carries a `normal` attribute at all
/// (loader) versus whether the renderer ignores it (renderer). Run with:
///
/// ```bash
/// cargo test -p three-addons --test gltf_parity gltf_diagnostic -- --nocapture
/// ```
#[test]
fn gltf_diagnostic_geometry_attributes() {
    for name in [
        "Fox",
        "RiggedSimple",
        "CesiumMan",
        "BrainStem",
        "DamagedHelmet",
        "CesiumMilkTruck",
    ] {
        let Some(path) = resolve_asset(name) else {
            println!("=== {name}: asset missing ===");
            continue;
        };
        let Some(url) = path.to_str() else {
            println!("=== {name}: path not UTF-8 ===");
            continue;
        };
        let mut document = match GltfLoader::new().load(url) {
            Ok(document) => document,
            Err(error) => {
                println!("=== {name}: load failed: {error:?} ===");
                continue;
            }
        };
        let scene_index = document.scene.min(document.scenes.len() - 1);
        let scene = std::mem::take(&mut document.scenes[scene_index]);
        println!("=== {name} ===");
        let root = scene.root();
        scene.traverse(root, &mut |object| {
            if let ObjectKind::Mesh(handle) = object.kind
                && let Some(mesh) = scene.world.mesh(handle)
                && let Some(geometry) = scene.world.geometry::<BufferGeometry>(mesh.geometry)
            {
                println!(
                    "  mesh {:?} skinned={} verts={} tris={}",
                    object.name,
                    mesh.skeleton.is_some(),
                    geometry.vertex_count(),
                    geometry.index_count() / 3
                );
                let mut names: Vec<&String> = geometry.attributes.keys().collect();
                names.sort();
                for attr_name in names {
                    let attribute = &geometry.attributes[attr_name];
                    let count = attribute.count();
                    let sample = if count > 0 {
                        format!(
                            " first=({:.3},{:.3},{:.3})",
                            attribute.get_x(0),
                            attribute.get_y(0),
                            attribute.get_z(0)
                        )
                    } else {
                        String::new()
                    };
                    println!(
                        "    {:<12} item_size={} count={}{sample}",
                        attr_name,
                        attribute.item_size(),
                        count
                    );
                }
                // Normal statistics: detect degenerate (all-equal) normals.
                if let Some(normals) = geometry.get_attribute("normal") {
                    let count = normals.count();
                    let mut unique = HashSet::new();
                    let mut sum = [0.0_f32; 3];
                    for index in 0..count {
                        let x = normals.get_x(index);
                        let y = normals.get_y(index);
                        let z = normals.get_z(index);
                        unique.insert([x.to_bits(), y.to_bits(), z.to_bits()]);
                        sum[0] += x;
                        sum[1] += y;
                        sum[2] += z;
                    }
                    let n = count.max(1) as f32;
                    println!(
                        "    normal_stats: unique={} avg=({:.3},{:.3},{:.3})",
                        unique.len(),
                        sum[0] / n,
                        sum[1] / n,
                        sum[2] / n
                    );
                }
            }
        });
    }
}
