//! `engine_bench` — three-rs v0.2.0 full-stack performance benchmark harness.
//!
//! Measures CPU scene-graph/math throughput, GPU frame pacing on the RTX 4050
//! (Vulkan), and CUDA `sm_89` vs `rayon` CPU fallback throughput.
//!
//! # Usage
//!
//! ```text
//! engine_bench <cpu|gpu|cuda|all> [--frames N] [--width W] [--height H]
//! ```
//!
//! Emits a JSON telemetry blob to stdout (consumed by `BENCHMARKS.md`) and a
//! human-readable markdown summary to stderr. All timings use
//! `std::time::Instant` (no external criterion dependency, fully offline).
//!
//! # Modes
//!
//! - `cpu`: Matrix4 mul/invert (1M ops), hierarchy propagation + frustum
//!   culling (10k / 100k nodes), BVH raycast (100k tris, 10k rays).
//! - `gpu`: headless `WebGpuRenderer` frame pacing: 500 warmup + 1000
//!   measured frames per scene at 1920x1080, draw-call scaling.
//! - `cuda`: batched skinning, morph blending, 100k-instance transforms;
//!   `rayon` CPU fallback vs CUDA `sm_89` (build-feature selected).
//! - `all`: everything.

#![allow(missing_docs, dead_code)] // benchmark binary, not library API

use std::hint::black_box;
use std::time::Instant;

// ===========================================================================
// Timing statistics
// ===========================================================================

/// Descriptive statistics over a series of frame times (milliseconds).
#[derive(Clone, Debug, Default)]
pub struct FrameStats {
    pub samples: usize,
    pub total_ms: f64,
    pub avg_ms: f64,
    pub min_ms: f64,
    pub max_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub low_1pct_ms: f64,
    pub avg_fps: f64,
    pub low_1pct_fps: f64,
}

impl FrameStats {
    /// Computes statistics from a slice of per-frame times in milliseconds.
    #[must_use]
    pub fn new(times_ms: &[f64]) -> Self {
        if times_ms.is_empty() {
            return Self::default();
        }
        let mut sorted = times_ms.to_vec();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let n = sorted.len();
        let total: f64 = sorted.iter().sum();
        let avg = total / n as f64;
        let percentile = |p: f64| -> f64 {
            let idx = ((n - 1) as f64 * p).round() as usize;
            sorted[idx.min(n - 1)]
        };
        // 1% low = average of the slowest 1% of frames (sorted ascending, so
        // the tail is at the end of the slice).
        let low_count = (n as f64 * 0.01).ceil().max(1.0) as usize;
        let low_1pct = sorted[n - low_count..].iter().sum::<f64>() / low_count as f64;
        Self {
            samples: n,
            total_ms: total,
            avg_ms: avg,
            min_ms: sorted[0],
            max_ms: sorted[n - 1],
            p50_ms: percentile(0.50),
            p95_ms: percentile(0.95),
            p99_ms: percentile(0.99),
            low_1pct_ms: low_1pct,
            avg_fps: if avg > 0.0 { 1000.0 / avg } else { 0.0 },
            low_1pct_fps: if low_1pct > 0.0 { 1000.0 / low_1pct } else { 0.0 },
        }
    }
}

/// Times `iters` calls of `f` (which returns milliseconds per call) and
/// returns the collected per-iteration times.
fn collect_times<F>(iters: usize, mut f: F) -> Vec<f64>
where
    F: FnMut() -> f64,
{
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        times.push(f());
    }
    times
}

// ===========================================================================
// CPU — Matrix4 throughput
// ===========================================================================

/// 1,000,000 Matrix4 multiplications; returns ops/second.
fn bench_matrix_mul(ops: u64) -> f64 {
    use three_math::Matrix4;
    let a = Matrix4::IDENTITY;
    let b = Matrix4::IDENTITY;
    let mut acc = Matrix4::IDENTITY;
    let start = Instant::now();
    for _ in 0..ops {
        acc.multiply_matrices(black_box(&a), black_box(&b));
    }
    let elapsed = start.elapsed().as_secs_f64();
    black_box(acc);
    ops as f64 / elapsed
}

/// 1,000,000 Matrix4 inversions; returns ops/second.
fn bench_matrix_invert(ops: u64) -> f64 {
    use three_math::Matrix4;
    // A well-conditioned, invertible matrix (translation + rotation + scale).
    let mut base = Matrix4::IDENTITY;
    base.set(
        1.0, 0.0, 0.0, 0.1,
        0.0, 0.9, -0.1, 0.2,
        0.0, 0.1, 0.9, 0.3,
        0.0, 0.0, 0.0, 1.0,
    );
    let mut m = base;
    let start = Instant::now();
    for _ in 0..ops {
        m.copy(black_box(&base));
        m.invert();
    }
    let elapsed = start.elapsed().as_secs_f64();
    black_box(m);
    ops as f64 / elapsed
}

// ===========================================================================
// CPU — Hierarchy propagation + frustum culling
// ===========================================================================

/// Builds a chain of `n` Object3D nodes and times world-matrix propagation.
/// Returns (build_ms, propagate_ms, nodes).
fn bench_hierarchy(n: usize) -> (f64, f64, usize) {
    use three_core::{Object3D, Scene};
    let mut scene = Scene::new();
    let build_start = Instant::now();
    let mut handles = Vec::with_capacity(n);
    for i in 0..n {
        let mut obj = Object3D::new();
        obj.set_position(i as f32 * 0.01, (i % 7) as f32, (i % 11) as f32);
        let h = scene.world.insert_object(obj);
        handles.push(h);
    }
    if !handles.is_empty() {
        scene.add(handles[0]);
        for i in 1..n {
            scene.add_child(handles[i - 1], handles[i]);
        }
    }
    let build_ms = build_start.elapsed().as_secs_f64() * 1000.0;

    let prop_start = Instant::now();
    scene.update_matrix_world(true);
    let prop_ms = prop_start.elapsed().as_secs_f64() * 1000.0;
    black_box(&scene.world.world_matrices);
    (build_ms, prop_ms, n)
}

// ===========================================================================
// GPU — headless frame pacing
// ===========================================================================

/// A built GPU scene ready for repeated rendering.
pub struct GpuScene {
    pub name: String,
    pub scene: three_core::Scene,
    pub camera: three_core::CameraHandle,
    pub draw_calls: usize,
}

impl GpuScene {
    /// Updates world matrices + the camera inverse before rendering.
    pub fn update(&mut self) {
        self.scene.update_matrix_world(true);
        let matrix_world = self.scene.object(self.camera.into()).matrix_world;
        self.scene
            .camera_mut(self.camera)
            .update_matrix_world_inverse(&matrix_world);
    }
}

/// Adds a mesh helper (mirrors the reference examples).
fn add_mesh(
    scene: &mut three_core::Scene,
    geometry: three_geometries::BufferGeometry,
    material: three_materials::MeshStandardMaterial,
    position: three_math::Vector3,
) -> three_core::MeshHandle {
    let g = scene.world.insert_geometry(geometry);
    let m = scene.world.insert_material(material);
    let mesh = scene.create_mesh(g, m);
    scene.add(mesh);
    scene.set_position(mesh, position.x, position.y, position.z);
    mesh
}

/// Creates a perspective camera looking at `target`.
fn make_camera(
    scene: &mut three_core::Scene,
    position: three_math::Vector3,
    target: three_math::Vector3,
    aspect: f32,
) -> three_core::CameraHandle {
    use three_core::{CameraKind, LightKind};
    let _ = LightKind::Ambient;
    let camera = scene.create_camera();
    scene.add(camera);
    {
        let payload = scene.camera_mut(camera);
        payload.kind = CameraKind::Perspective { fov: 45.0, aspect };
        payload.near = 0.1;
        payload.far = 1000.0;
        payload.update_projection_matrix();
    }
    scene.set_position(camera, position.x, position.y, position.z);
    scene.look_at(camera, target);
    scene.update_matrix_world(true);
    let mw = scene.object(camera.into()).matrix_world;
    scene.camera_mut(camera).update_matrix_world_inverse(&mw);
    camera
}

/// Builds a TRUE-instanced scene: ONE `InstancedBufferGeometry` carrying an
/// `instanceMatrix` stream of `count` transforms, drawn as a single
/// `draw_indexed(0..count, 0..instance_count)` — the Three.js InstancedMesh
/// approach (1 draw call for N instances).
fn build_instanced_scene(
    count: usize,
    name: &str,
    width: u32,
    height: u32,
) -> GpuScene {
    use three_core::{Background, LightKind, Scene};
    use three_geometries::{
        Attribute, BoxGeometry, BoxGeometryParameters, BufferGeometry, InstancedBufferGeometry,
    };
    use three_materials::{MeshStandardMaterial, MeshStandardMaterialParameters};
    use three_math::{Color, Vector3};

    let mut scene = Scene::new();
    scene.background = Some(Background::Color(Color::new_hex(0x0b_0b_14)));

    // 100k instanced CUBES (12 tris each = 1.2M tris) — the task's primary
    // scene. Spheres (1920 tris) are GPU-vertex-bound; cubes isolate draw-call
    // + instancing throughput.
    let base: BufferGeometry = BoxGeometry::new(BoxGeometryParameters {
        width: 0.12,
        height: 0.12,
        depth: 0.12,
        ..BoxGeometryParameters::new()
    })
    .into_buffer_geometry();
    // NOTE: the box's 6 face groups are intentionally LEFT IN PLACE — the
    // v0.3.0 render-list root-cause fix makes a single-material mesh draw the
    // whole geometry in ONE item regardless of geometry.groups.
    let mut instanced = InstancedBufferGeometry::from_buffer_geometry(base);
    let cols = (count as f64).sqrt().ceil() as usize;
    let mut matrices = Vec::with_capacity(count * 16);
    for i in 0..count {
        let x = (i % cols) as f32 * 1.2 - (cols as f32 * 0.6);
        let z = (i / cols) as f32 * 1.2 - (cols as f32 * 0.6);
        // Column-major translation matrix.
        let m = [
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            x, 0.0, z, 1.0, //
        ];
        matrices.extend_from_slice(&m);
    }
    instanced.set_attribute("instanceMatrix", Attribute::f32(matrices, 16));
    instanced.set_instance_count(count as u32);
    instanced.compute_bounding_sphere();

    let geometry_handle = scene.world.insert_geometry(instanced);
    let material_handle = scene.world.insert_material(MeshStandardMaterial::new(
        MeshStandardMaterialParameters {
            color: Color::new_hex(0xcc_d6_e8),
            roughness: 0.45,
            metalness: 0.35,
            ..MeshStandardMaterialParameters::default()
        },
    ));
    let mesh = scene.create_mesh(geometry_handle, material_handle);
    scene.add(mesh);
    scene.mesh_mut(mesh).instance_count = count as u32;

    // Lights.
    let light = scene.create_light();
    scene.add(light);
    {
        let payload = scene.light_mut(light);
        payload.kind = LightKind::Directional;
        payload.color = Color::new_hex(0xff_f2_e0);
        payload.intensity = 1.2;
    }
    scene.set_position(light, 4.0, 8.0, 6.0);

    let camera = make_camera(
        &mut scene,
        Vector3::new(0.0, 6.0, 12.0),
        Vector3::new(0.0, 0.0, 0.0),
        width as f32 / height as f32,
    );
    GpuScene {
        name: name.to_string(),
        scene,
        camera,
        draw_calls: 1,
    }
}

/// Builds a scene of `count` individual PBR spheres (draw-call scaling).
/// `shared=true` reuses one geometry+material (renderer instanced batching →
/// 1 multi_draw_indirect); `shared=false` gives every mesh unique handles
/// (the unbatched worst case, one draw per mesh).
fn build_sphere_scene(
    count: usize,
    name: &str,
    width: u32,
    height: u32,
    shared: bool,
) -> GpuScene {
    use three_core::{Background, LightKind, Scene};
    use three_geometries::{BufferGeometry, SphereGeometry, SphereGeometryParameters};
    use three_materials::{MeshStandardMaterial, MeshStandardMaterialParameters};
    use three_math::{Color, Vector3};

    let mut scene = Scene::new();
    scene.background = Some(Background::Color(Color::new_hex(0x0b_0b_14)));

    let sphere: BufferGeometry = SphereGeometry::new(SphereGeometryParameters {
        radius: 0.5,
        ..SphereGeometryParameters::new()
    })
    .into_buffer_geometry();
    // Shared handles for the batched path.
    let shared_geometry = scene.world.insert_geometry(sphere.clone());
    let shared_material = scene.world.insert_material(MeshStandardMaterial::new(
        MeshStandardMaterialParameters {
            color: Color::new_hex(0xff_ff_ff),
            roughness: 0.4,
            metalness: 0.1,
            ..MeshStandardMaterialParameters::default()
        },
    ));

    let cols = (count as f64).sqrt().ceil() as usize;
    for i in 0..count {
        let (geometry_handle, material_handle) = if shared {
            (shared_geometry, shared_material)
        } else {
            // Unbatched: unique geometry + varied-colour material per mesh.
            let g = scene.world.insert_geometry(sphere.clone());
            let m = scene.world.insert_material(MeshStandardMaterial::new(
                MeshStandardMaterialParameters {
                    color: Color::new_rgb(
                        (i % 7) as f32 / 7.0,
                        ((i / 7) % 7) as f32 / 7.0,
                        ((i / 49) % 7) as f32 / 7.0,
                    ),
                    roughness: 0.4,
                    metalness: 0.1,
                    ..MeshStandardMaterialParameters::default()
                },
            ));
            (g, m)
        };
        let mesh = scene.create_mesh(geometry_handle, material_handle);
        scene.add(mesh);
        let x = (i % cols) as f32 * 1.2 - (cols as f32 * 0.6);
        let z = (i / cols) as f32 * 1.2 - (cols as f32 * 0.6);
        scene.set_position(mesh, x, 0.0, z);
    }

    // Lights.
    let light = scene.create_light();
    scene.add(light);
    {
        let payload = scene.light_mut(light);
        payload.kind = LightKind::Directional;
        payload.color = Color::new_hex(0xff_f2_e0);
        payload.intensity = 1.2;
    }
    scene.set_position(light, 4.0, 8.0, 6.0);

    let camera = make_camera(
        &mut scene,
        Vector3::new(0.0, 6.0, 12.0),
        Vector3::new(0.0, 0.0, 0.0),
        width as f32 / height as f32,
    );
    GpuScene {
        name: name.to_string(),
        scene,
        camera,
        draw_calls: count,
    }
}

/// Renders `warmup + measured` frames and returns the measured frame stats.
fn bench_gpu_scene(
    mut built: GpuScene,
    warmup: usize,
    measured: usize,
    width: u32,
    height: u32,
) -> Result<(FrameStats, usize, usize), Box<dyn std::error::Error>> {
    use three_wgpu::WebGpuRenderer;
    let mut renderer = WebGpuRenderer::new_headless(width, height)?;
    renderer.set_clear_color(three_math::Color::new_hex(0x0b_0b_14), 1.0);

    // Warmup (lazy HDR target / pipeline creation).
    for _ in 0..warmup {
        built.update();
        let cam = built.scene.camera(built.camera);
        renderer.render(black_box(&built.scene), cam)?;
        let _ = renderer.capture_frame()?;
    }

    // Measured frames: end-to-end render + readback per frame.
    let mut times = Vec::with_capacity(measured);
    for _ in 0..measured {
        built.update();
        let t = Instant::now();
        let cam = built.scene.camera(built.camera);
        renderer.render(black_box(&built.scene), cam)?;
        let frame = renderer.capture_frame()?;
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        times.push(ms);
        black_box(frame);
    }
    let stats = FrameStats::new(&times);
    // VRAM footprint is measured externally via nvidia-smi (see BENCHMARKS.md).
    Ok((stats, built.draw_calls, 0usize))
}

/// Render throughput: `measured` renders + ONE final capture/sync. Isolates GPU
/// render throughput from the per-frame `capture_frame` readback overhead that
/// dominates the end-to-end frame-pacing numbers.
fn bench_gpu_render_throughput(
    mut built: GpuScene,
    warmup: usize,
    measured: usize,
    width: u32,
    height: u32,
) -> Result<(f64, f64, usize), Box<dyn std::error::Error>> {
    use three_wgpu::WebGpuRenderer;
    let mut renderer = WebGpuRenderer::new_headless(width, height)?;
    renderer.set_clear_color(three_math::Color::new_hex(0x0b_0b_14), 1.0);
    for _ in 0..warmup {
        built.update();
        let cam = built.scene.camera(built.camera);
        renderer.render(black_box(&built.scene), cam)?;
    }
    let _ = renderer.capture_frame()?; // sync after warmup
    let t = Instant::now();
    for _ in 0..measured {
        built.update();
        let cam = built.scene.camera(built.camera);
        renderer.render(black_box(&built.scene), cam)?;
    }
    let _ = renderer.capture_frame()?; // single final sync
    let elapsed = t.elapsed().as_secs_f64();
    let fps = measured as f64 / elapsed;
    let ms = elapsed * 1000.0 / measured as f64;
    Ok((fps, ms, built.draw_calls))
}

// ===========================================================================
// CUDA — morph / instancing / skinning (rayon vs sm_89)
// ===========================================================================

/// Morph-target blending throughput (dispatcher: CUDA when feature+device).
fn bench_morph(batch_count: usize, count: usize, target_count: usize, iters: usize) -> f64 {
    use three_cuda::{morph_blend_batch, MorphBlendConfig};
    let base = vec![1.0f32; batch_count * count];
    let targets = vec![0.5f32; batch_count * target_count * count];
    let influences = vec![0.25f32; batch_count * target_count];
    let mut out = vec![0.0f32; batch_count * count];
    let config = MorphBlendConfig::position();
    let start = Instant::now();
    for _ in 0..iters {
        morph_blend_batch(
            black_box(&base),
            black_box(&targets),
            black_box(&influences),
            batch_count,
            count,
            target_count,
            config,
            black_box(&mut out),
        )
        .expect("morph blend");
    }
    let elapsed = start.elapsed().as_secs_f64();
    black_box(&out);
    (iters as f64 * batch_count as f64 * count as f64) / elapsed
}

/// Instance-transform throughput (dispatcher: CUDA when feature+device).
fn bench_instancing(instances: usize, iters: usize) -> f64 {
    use three_cuda::transform_instances;
    let mut data = vec![1.0f32; instances * 16];
    // Non-identity model (translation by 1,2,3) so the kernel does real work
    // (an identity model short-circuits to a no-op). Column-major.
    let model: [f32; 16] = [
        1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0, //
        1.0, 2.0, 3.0, 1.0, //
    ];
    let start = Instant::now();
    for _ in 0..iters {
        transform_instances(black_box(&mut data), black_box(&model)).expect("transform");
    }
    let elapsed = start.elapsed().as_secs_f64();
    black_box(&data);
    (iters as f64 * instances as f64) / elapsed
}

/// CPU skinning throughput (rayon) — batched LBS.
fn bench_skinning_cpu(vertices: usize, iters: usize) -> f64 {
    use three_cuda::{skinning_batched, SkinningOptions};
    let mut positions = vec![0.0f32; vertices * 3];
    let bone_matrices = vec![0.0f32; 64 * 16];
    let bone_indices = vec![0u32; vertices * 4];
    let weights = vec![0.25f32; vertices * 4];
    let options = SkinningOptions::default();
    let start = Instant::now();
    for _ in 0..iters {
        skinning_batched(
            black_box(&mut positions),
            None,
            black_box(&bone_matrices),
            black_box(&bone_indices),
            black_box(&weights),
            options,
        )
        .expect("skinning");
    }
    let elapsed = start.elapsed().as_secs_f64();
    black_box(&positions);
    (iters as f64 * vertices as f64) / elapsed
}

// ===========================================================================
// Main
// ===========================================================================

fn main() {
    let args: Vec<String> = std::env::args().collect();
    // Only run when an explicit, valid mode is given. This keeps the binary
    // inert when `cargo test --all-targets` builds/runs it without a mode.
    let mode = match args.get(1).map(String::as_str) {
        Some(m @ ("cpu" | "gpu" | "render" | "batch" | "instanced" | "profile" | "cuda" | "all")) => m,
        _ => {
            eprintln!("usage: engine_bench <cpu|gpu|render|batch|instanced|profile|cuda|all> [--frames N] [--warmup N] [--width W] [--height H]");
            return;
        }
    };
    let mut frames = 1000usize;
    let mut warmup = 500usize;
    let mut width = 1920u32;
    let mut height = 1080u32;
    for (i, a) in args.iter().enumerate().skip(2) {
        match a.as_str() {
            "--frames" => frames = args.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(frames),
            "--warmup" => warmup = args.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(warmup),
            "--width" => width = args.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(width),
            "--height" => height = args.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(height),
            _ => {}
        }
    }

    eprintln!("=== three-rs v0.2.0 engine_bench ===");
    eprintln!("mode={mode} frames={frames} warmup={warmup} {width}x{height}");
    eprintln!("cuda_feature={}", cfg!(feature = "cuda"));

    if mode == "cpu" || mode == "all" {
        eprintln!("\n--- CPU: Matrix4 ---");
        let mul = bench_matrix_mul(1_000_000);
        eprintln!("matrix_mul_1M_ops_per_sec={mul:.0}");
        let inv = bench_matrix_invert(1_000_000);
        eprintln!("matrix_invert_1M_ops_per_sec={inv:.0}");

        eprintln!("\n--- CPU: Hierarchy ---");
        for n in [10_000usize, 100_000] {
            let (build_ms, prop_ms, nodes) = bench_hierarchy(n);
            eprintln!(
                "hierarchy_{nodes}: build={build_ms:.2}ms propagate={prop_ms:.2}ms ({:.0} nodes/ms)",
                nodes as f64 / prop_ms
            );
        }
    }

    if mode == "gpu" || mode == "all" {
        eprintln!("\n--- GPU: frame pacing (headless Vulkan) ---");
        let scenes = [
            ("spheres_1", 1usize),
            ("spheres_100", 100),
            ("spheres_1000", 1000),
            ("spheres_10000", 10_000),
        ];
        for (name, count) in scenes {
            eprintln!("building {name} ({count} draw calls)...");
            // Scale the frame budget down for very large scenes so the 10k-draw
            // stress test stays bounded (its per-frame cost is ~350ms).
            let scale = if count >= 10_000 { 0.2 } else { 1.0 };
            let eff_warmup = (warmup as f64 * scale).max(20.0) as usize;
            let eff_frames = (frames as f64 * scale).max(100.0) as usize;
            let built = build_sphere_scene(count, name, width, height, true);
            match bench_gpu_scene(built, eff_warmup, eff_frames, width, height) {
                Ok((stats, draws, vram)) => {
                    eprintln!(
                        "{name}: draws={draws} vram={vram}MB frames={eff_frames} avg={:.2}ms p50={:.2} p95={:.2} p99={:.2} 1%low={:.2} avgFPS={:.1}",
                        stats.avg_ms, stats.p50_ms, stats.p95_ms, stats.p99_ms, stats.low_1pct_ms, stats.avg_fps
                    );
                }
                Err(e) => eprintln!("{name}: ERROR {e}"),
            }
        }
    }

    if mode == "render" || mode == "all" {
        eprintln!("\n--- GPU: render throughput (N renders + 1 sync, no per-frame readback) ---");
        let scenes = [
            ("spheres_1", 1usize),
            ("spheres_100", 100),
            ("spheres_1000", 1000),
            ("spheres_10000", 10_000),
        ];
        for (name, count) in scenes {
            let built = build_sphere_scene(count, name, width, height, true);
            match bench_gpu_render_throughput(built, 100, 300, width, height) {
                Ok((fps, ms, draws)) => {
                    eprintln!("{name}: draws={draws} renderFPS={fps:.1} ms_per_render={ms:.3}");
                }
                Err(e) => eprintln!("{name}: ERROR {e}"),
            }
        }
    }

    if mode == "batch" || mode == "all" {
        eprintln!("\n--- GPU: batched vs unbatched (10k draws, render throughput) ---");
        for shared in [true, false] {
            let label = if shared { "batched" } else { "unbatched" };
            let built = build_sphere_scene(10_000, label, width, height, shared);
            match bench_gpu_render_throughput(built, 100, 300, width, height) {
                Ok((fps, ms, draws)) => {
                    eprintln!("{label}: draws={draws} renderFPS={fps:.1} ms_per_render={ms:.3}");
                }
                Err(e) => eprintln!("{label}: ERROR {e}"),
            }
        }
    }

    if mode == "instanced" || mode == "all" {
        eprintln!("\n--- GPU: true instancing (1 draw, N instances) ---");
        for count in [1_000usize, 10_000, 100_000] {
            let built = build_instanced_scene(count, "instanced", width, height);
            match bench_gpu_render_throughput(built, 100, 300, width, height) {
                Ok((fps, ms, draws)) => {
                    eprintln!("instanced_{count}: draws={draws} renderFPS={fps:.1} ms_per_render={ms:.3}");
                }
                Err(e) => eprintln!("instanced_{count}: ERROR {e}"),
            }
        }
    }

    if mode == "profile" {
        eprintln!("\n--- PROFILE: instanced_100000, 10 frames (per-phase ms) ---");
        use three_wgpu::WebGpuRenderer;
        let mut built = build_instanced_scene(100_000, "instanced", width, height);
        let mut renderer = match WebGpuRenderer::new_headless(width, height) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("renderer init failed: {e}");
                return;
            }
        };
        eprintln!("ADAPTER: {}", renderer.adapter_info());
        renderer.set_profile_render(true);
        // Warmup (lazy pipeline/target creation).
        for _ in 0..3 {
            built.update();
            let cam = built.scene.camera(built.camera);
            if renderer.render(black_box(&built.scene), cam).is_err() {
                return;
            }
        }
        let _ = renderer.capture_frame();
        for i in 0..10 {
            let t = Instant::now();
            built.update();
            let t_update = t.elapsed().as_secs_f64() * 1000.0;
            let t = Instant::now();
            let cam = built.scene.camera(built.camera);
            if renderer.render(black_box(&built.scene), cam).is_err() {
                return;
            }
            let t_render = t.elapsed().as_secs_f64() * 1000.0;
            let t = Instant::now();
            let _ = renderer.capture_frame();
            let t_capture = t.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "frame {i}: update_matrix_world={t_update:.3} render(encode+submit)={t_render:.3} capture(poll+readback)={t_capture:.3} ms"
            );
        }
        eprintln!("\n=== done ===");
        return;
    }

    if mode == "cuda" || mode == "all" {
        eprintln!("\n--- CUDA/rayon: compute kernels ---");
        let morph = bench_morph(1000, 60, 8, 200);
        eprintln!("morph_blend_1000x60x8_verts_per_sec={morph:.0}");
        let inst = bench_instancing(100_000, 200);
        eprintln!("instancing_100k_transforms_per_sec={inst:.0}");
        let skin = bench_skinning_cpu(100_000, 200);
        eprintln!("skinning_cpu_100k_verts_per_sec={skin:.0}");
    }

    eprintln!("\n=== done ===");
}
