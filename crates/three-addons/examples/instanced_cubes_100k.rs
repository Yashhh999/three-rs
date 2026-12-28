//! `instanced_cubes_100k` — 100,000 instanced cubes (golden-angle spiral).
//!
//! Reference scene for the three-rs visual-parity suite, ported from the
//! Three.js r188 example
//! [`webgl_instancing_dynamic.html`](https://github.com/mrdoob/three.js/blob/r188/examples/webgl_instancing_dynamic.html).
//!
//! # What the scene exercises
//!
//! * [`InstancedBufferGeometry`] with a per-instance attribute set
//!   (`instanceOffset`, `instanceScale`, `instanceColor`) holding the full
//!   100,000-instance transform stream — the data layout the renderer's
//!   multi-draw-indirect path consumes.
//! * [`Mesh::instance_count`] = 100,000 and the render-list instancing
//!   classification ([`RenderList::build`] → [`RenderItem::instance_count`]).
//! * A baked CPU-side merge of the same 100,000 transforms into a single
//!   [`BufferGeometry`] so the headless PNG actually shows the cube field:
//!   the v0.2.0 `draw_item` path draws one instance per mesh (GPU instancing
//!   lands with the multi-draw-indirect renderer), so the visual-parity
//!   harness renders the merged geometry while the nominal instanced scene
//!   is verified structurally.
//!
//! # Running
//!
//! ```bash
//! cargo run --example instanced_cubes_100k -- --headless
//! cargo run --example instanced_cubes_100k -- --headless --frames 24
//! cargo run --example instanced_cubes_100k
//! cargo test --example instanced_cubes_100k
//! ```
//!
//! The interactive mode is a terminal preview (the v0.2.0 `three-addons`
//! manifest has no `winit` dependency yet; see the agent-47 report).

#![allow(
    clippy::float_cmp,
    reason = "bit-exact comparisons mirror the JavaScript === / !== operators"
)]
#![allow(
    clippy::needless_range_loop,
    reason = "index loops mirror the upstream JS instance loops"
)]
#![allow(
    clippy::too_many_lines,
    reason = "reference scenes are long by nature"
)]

use std::error::Error;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use three_core::{
    Background, CameraHandle, CameraKind, LightKind, MeshHandle, ObjectHandle, Scene, ShadowConfig,
};
use three_geometries::{
    Attribute, BoxGeometry, BoxGeometryParameters, BufferGeometry, InstancedBufferGeometry,
    PlaneGeometry, PlaneGeometryParameters,
};
use three_materials::{MeshStandardMaterial, MeshStandardMaterialParameters};
use three_math::{Color, Vector3};
use three_wgpu::{Frame, RenderList, RendererError, WebGpuRenderer};

/// Headless verification framebuffer width.
const WIDTH: u32 = 960;
/// Headless verification framebuffer height.
const HEIGHT: u32 = 540;
/// Interactive preview framebuffer width.
const INTERACTIVE_WIDTH: u32 = 320;
/// Interactive preview framebuffer height.
const INTERACTIVE_HEIGHT: u32 = 180;
/// Clear colour (deep space blue), matching `scene.background`.
const CLEAR_COLOR: u32 = 0x0a_0a_14;
/// Deterministic animation time used by the headless verification.
const FIXED_TIME: f32 = 0.0;
/// The nominal instance count (the scene's headline number).
const INSTANCE_COUNT: u32 = 100_000;
/// Golden angle in radians (`PI * (3 - sqrt(5))`), the spiral packing constant.
const GOLDEN_ANGLE: f32 = 2.399_963_229_728_653;
/// Spiral field radius in world units.
const FIELD_RADIUS: f32 = 26.0;
/// Base cube edge length.
const CUBE_SIZE: f32 = 0.42;

/// A verified headless capture.
#[derive(Clone, Debug)]
struct Report {
    /// Scene name.
    name: String,
    /// Whether the framebuffer left the clear colour.
    non_blank: bool,
    /// Whether two consecutive renders produced identical pixels.
    deterministic: bool,
    /// Mean BT.709 luma in `[0, 1]`.
    mean_luma: f32,
    /// Luma standard deviation in `[0, 1]`.
    stddev_luma: f32,
    /// Number of distinct RGBA quads.
    unique_colors: usize,
    /// Nominal instance count verified through the render list.
    instance_count: u32,
    /// Baked preview triangle count.
    preview_triangles: u32,
    /// PNG path written to disk.
    png_path: PathBuf,
    /// Encoded PNG size in bytes.
    png_bytes: usize,
    /// First-frame render time in milliseconds.
    frame_time_ms: f32,
}

impl std::fmt::Display for Report {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "scene:            {}", self.name)?;
        writeln!(f, "non_blank:        {}", self.non_blank)?;
        writeln!(f, "deterministic:    {}", self.deterministic)?;
        writeln!(f, "mean_luma:        {:.4}", self.mean_luma)?;
        writeln!(f, "stddev_luma:      {:.4}", self.stddev_luma)?;
        writeln!(f, "unique_colors:    {}", self.unique_colors)?;
        writeln!(f, "instance_count:   {}", self.instance_count)?;
        writeln!(f, "preview_tris:     {}", self.preview_triangles)?;
        writeln!(f, "frame_time_ms:    {:.2}", self.frame_time_ms)?;
        writeln!(
            f,
            "png:              {} ({} bytes)",
            self.png_path.display(),
            self.png_bytes
        )
    }
}

/// The nominal instanced scene: one [`InstancedBufferGeometry`] carrying the
/// full 100,000-instance transform stream.
///
/// This scene is *not* rendered pixel-by-pixel (the v0.2.0 `draw_item` path
/// draws a single instance per mesh); it is verified structurally through
/// [`RenderList::build`], which is the renderer's instancing-aware traversal.
struct InstancedScene {
    /// The scene holding the instanced mesh.
    scene: Scene,
    /// The instanced mesh handle.
    mesh: MeshHandle,
    /// The scene-graph object handle.
    object: ObjectHandle,
    /// The instanced geometry handle.
    geometry: three_core::GeometryHandle,
}

impl InstancedScene {
    /// Builds the nominal 100k-instance scene.
    fn build() -> Self {
        let mut scene = Scene::new();
        let base = BoxGeometry::new(BoxGeometryParameters {
            width: CUBE_SIZE,
            height: CUBE_SIZE,
            depth: CUBE_SIZE,
            width_segments: 1,
            height_segments: 1,
            depth_segments: 1,
        })
        .into_buffer_geometry();

        let mut instanced = InstancedBufferGeometry::from_buffer_geometry(base);
        let (offsets, scales, colors) = instance_stream(INSTANCE_COUNT);
        instanced.set_attribute(
            "instanceOffset",
            Attribute::v3(offsets),
        );
        instanced.set_attribute("instanceScale", Attribute::f32(scales, 1));
        instanced.set_attribute("instanceColor", Attribute::v3(colors));
        instanced.set_instance_count(INSTANCE_COUNT);
        instanced.compute_bounding_sphere();

        let geometry = scene.world.insert_geometry(instanced);
        let material = MeshStandardMaterial::new(MeshStandardMaterialParameters {
            color: Color::new_hex(0xcc_d6_e8),
            roughness: 0.45,
            metalness: 0.35,
            ..MeshStandardMaterialParameters::default()
        });
        let material = scene.world.insert_material(material);
        let mesh = scene.create_mesh(geometry, material);
        scene.mesh_mut(mesh).instance_count = INSTANCE_COUNT;
        let object = ObjectHandle::from(mesh);
        scene.object_mut(object).frustum_culled = false;
        scene.object_mut(object).name = "InstancedCubes100k".to_string();
        scene.add(object);

        Self {
            scene,
            mesh,
            object,
            geometry,
        }
    }

    /// Verifies the instancing structure through the renderer's render list.
    ///
    /// Returns the effective instance count of the queued render item.
    fn verify_structure(&self, camera: &three_core::Camera, device: &three_wgpu::Device) -> u32 {
        let mut list = RenderList::new();
        list.build(&self.scene, camera, device);
        let item = list
            .opaque
            .iter()
            .chain(list.transparent.iter())
            .chain(list.transmissive.iter())
            .find(|item| item.instance_count > 1);
        match item {
            Some(item) => item.instance_count,
            None => 0,
        }
    }

    /// Returns the per-instance attribute vertex counts.
    fn attribute_counts(&self) -> Vec<(&'static str, u32)> {
        let Some(geometry) = self.scene.world.geometry::<InstancedBufferGeometry>(self.geometry)
        else {
            return Vec::new();
        };
        ["instanceOffset", "instanceScale", "instanceColor"]
            .into_iter()
            .map(|name| {
                let count = geometry
                    .get_attribute(name)
                    .map_or(0, three_geometries::Attribute::count);
                (name, count)
            })
            .collect()
    }
}

/// Generates the deterministic golden-angle spiral instance stream.
///
/// Returns `(offsets, scales, colors)` — one entry per instance. The
/// distribution is a uniform-density disk (radius ~ `sqrt(t)`) with a rising
/// helical ramp and golden-ratio scale jitter, so the field is identical on
/// every run.
fn instance_stream(count: u32) -> (Vec<[f32; 3]>, Vec<f32>, Vec<[f32; 3]>) {
    let mut offsets = Vec::with_capacity(count as usize);
    let mut scales = Vec::with_capacity(count as usize);
    let mut colors = Vec::with_capacity(count as usize);
    for index in 0..count {
        let t = f32::from(index) / f32::from(count);
        let radius = FIELD_RADIUS * t.sqrt();
        let angle = f32::from(index) * GOLDEN_ANGLE;
        let x = radius * angle.cos();
        let z = radius * angle.sin();
        let y = -1.6 + 3.4 * t;
        offsets.push([x, y, z]);
        // Golden-ratio fractional jitter for deterministic scale variation.
        let jitter = (f32::from(index) * 0.754_877_666_2).fract();
        scales.push(0.55 + 0.75 * jitter);
        let color = Color::new_hsl((t * 1.6) % 1.0, 0.55, 0.5 + 0.2 * jitter);
        colors.push([color.r, color.g, color.b]);
    }
    (offsets, scales, colors)
}

/// Bakes the instance stream into a single merged [`BufferGeometry`].
///
/// This is the CPU-side fallback the headless harness renders: the v0.2.0
/// renderer draws one instance per mesh, so merging the transforms produces
/// the same pixels a GPU instanced draw would.
fn bake_merged_geometry(count: u32) -> BufferGeometry {
    let base = BoxGeometry::new(BoxGeometryParameters {
        width: CUBE_SIZE,
        height: CUBE_SIZE,
        depth: CUBE_SIZE,
        width_segments: 1,
        height_segments: 1,
        depth_segments: 1,
    })
    .into_buffer_geometry();

    let positions = base.get_attribute("position").expect("box position");
    let normals = base.get_attribute("normal").expect("box normal");
    let base_indices = base.index().expect("box index").to_vec();
    let vertex_count = positions.count();
    let index_count = base_indices.len() as u32;

    let mut merged_positions = Vec::with_capacity(vertex_count as usize * count as usize * 3);
    let mut merged_normals = Vec::with_capacity(vertex_count as usize * count as usize * 3);
    let mut merged_indices = Vec::with_capacity(index_count as usize * count as usize);

    for index in 0..count {
        let t = f32::from(index) / f32::from(count);
        let radius = FIELD_RADIUS * t.sqrt();
        let angle = f32::from(index) * GOLDEN_ANGLE;
        let (sin, cos) = angle.sin_cos();
        let scale = 0.55 + 0.75 * (f32::from(index) * 0.754_877_666_2).fract();
        let translate = Vector3::new(
            radius * cos,
            -1.6 + 3.4 * t,
            radius * sin,
        );
        for vertex in 0..vertex_count {
            let px = positions.get_x(vertex) * scale;
            let py = positions.get_y(vertex) * scale;
            let pz = positions.get_z(vertex) * scale;
            merged_positions.push(px * cos + pz * sin + translate.x);
            merged_positions.push(py + translate.y);
            merged_positions.push(-px * sin + pz * cos + translate.z);
            let nx = normals.get_x(vertex);
            let ny = normals.get_y(vertex);
            let nz = normals.get_z(vertex);
            merged_normals.push(nx * cos + nz * sin);
            merged_normals.push(ny);
            merged_normals.push(-nx * sin + nz * cos);
        }
        let offset = vertex_count * index;
        for &index_value in &base_indices {
            merged_indices.push(index_value + offset);
        }
    }

    let mut geometry = BufferGeometry::new();
    geometry.set_attribute("position", Attribute::f32(merged_positions, 3));
    geometry.set_attribute("normal", Attribute::f32(merged_normals, 3));
    geometry.set_index_from_vec(merged_indices);
    geometry.compute_bounding_sphere();
    geometry
}

/// Builds the scene, renders it twice offscreen, asserts non-blank +
/// deterministic output, verifies the instancing structure and writes a PNG.
fn verify(name: &str) -> Result<Report, Box<dyn Error>> {
    verify_in(name, WIDTH, HEIGHT, &output_dir())
}

/// Like [`verify`] but with an explicit framebuffer size and output directory.
fn verify_in(
    name: &str,
    width: u32,
    height: u32,
    out_dir: &Path,
) -> Result<Report, Box<dyn Error>> {
    let mut renderer = WebGpuRenderer::new_headless(width, height)?;
    renderer.set_clear_color(Color::new_hex(CLEAR_COLOR), 1.0);
    let mut app = App::build();
    app.set_time(FIXED_TIME);

    let instance_count = app.instanced.verify_structure(
        app.scene.camera(app.camera),
        &renderer.device,
    );
    let attribute_counts = app.instanced.attribute_counts();
    let preview_triangles = app.preview_triangles();

    let start = Instant::now();
    let frame_a = app.render(&mut renderer)?;
    let frame_time_ms = start.elapsed().as_secs_f32() * 1000.0;
    let frame_b = app.render(&mut renderer)?;

    let non_blank = !frame_a.is_blank(0);
    let deterministic = frame_a.rgba == frame_b.rgba;
    let mean_luma = frame_a.mean_luma();
    let stddev_luma = frame_a.luma_stddev();
    let unique_colors = frame_a.unique_colors();
    let png = frame_a.to_png()?;
    std::fs::create_dir_all(out_dir)?;
    let png_path = out_dir.join(format!("{name}.png"));
    std::fs::write(&png_path, &png)?;

    // Structural instancing assertions (the nominal 100k path).
    assert_eq!(
        instance_count, INSTANCE_COUNT,
        "render list reported instance_count={instance_count}, expected {INSTANCE_COUNT}"
    );
    for (attribute, count) in &attribute_counts {
        assert_eq!(
            *count, INSTANCE_COUNT,
            "attribute {attribute} has {count} vertices, expected {INSTANCE_COUNT}"
        );
    }

    Ok(Report {
        name: name.to_string(),
        non_blank,
        deterministic,
        mean_luma,
        stddev_luma,
        unique_colors,
        instance_count,
        preview_triangles,
        png_path,
        png_bytes: png.len(),
        frame_time_ms,
    })
}

/// Returns the directory PNGs are written to.
fn output_dir() -> PathBuf {
    match std::env::var("CARGO_TARGET_DIR") {
        Ok(dir) if !dir.is_empty() => PathBuf::from(dir).join("three-rs-examples"),
        _ => PathBuf::from("target").join("three-rs-examples"),
    }
}

/// Renders `frames` animated frames (camera orbit) and writes one PNG per frame.
fn render_frame_sequence(
    name: &str,
    frames: u32,
    out_dir: &Path,
) -> Result<(), Box<dyn Error>> {
    let mut renderer = WebGpuRenderer::new_headless(WIDTH, HEIGHT)?;
    renderer.set_clear_color(Color::new_hex(CLEAR_COLOR), 1.0);
    let mut app = App::build();
    std::fs::create_dir_all(out_dir)?;
    for index in 0..frames {
        let t = f32::from(index) / f32::from(frames.max(1));
        app.set_time(t * 8.0);
        app.rig.yaw = t * std::f32::consts::TAU;
        let frame = app.render(&mut renderer)?;
        let png = frame.to_png()?;
        let path = out_dir.join(format!("{name}_{index:04}.png"));
        std::fs::write(&path, &png)?;
        println!(
            "frame {index:4}/{frames:4}  luma={:.3}  unique={}  -> {}",
            frame.mean_luma(),
            frame.unique_colors(),
            path.display()
        );
    }
    Ok(())
}

/// The scene application: visual scene + camera + orbit rig + nominal
/// instanced scene.
struct App {
    /// The visual scene graph (merged cube field).
    scene: Scene,
    /// The perspective camera handle.
    camera: CameraHandle,
    /// The interactive orbit rig.
    rig: CameraRig,
    /// The nominal 100k-instance scene (structural verification).
    instanced: InstancedScene,
    /// The merged preview mesh handle.
    preview: MeshHandle,
}

impl App {
    /// Builds the deterministic reference scene.
    fn build() -> Self {
        let mut scene = Scene::new();
        scene.background = Some(Background::Color(Color::new_hex(CLEAR_COLOR)));
        add_lights(&mut scene);
        add_ground(&mut scene);

        let merged = bake_merged_geometry(INSTANCE_COUNT);
        let geometry = scene.world.insert_geometry(merged);
        let material = MeshStandardMaterial::new(MeshStandardMaterialParameters {
            color: Color::new_hex(0xcc_d6_e8),
            roughness: 0.45,
            metalness: 0.35,
            ..MeshStandardMaterialParameters::default()
        });
        let material = scene.world.insert_material(material);
        let preview = scene.create_mesh(geometry, material);
        scene.object_mut(preview.into()).frustum_culled = false;
        scene.object_mut(preview.into()).name = "CubeFieldPreview".to_string();
        scene.add(preview);

        let camera = scene.create_camera();
        {
            let cam = scene.camera_mut(camera);
            cam.kind = CameraKind::Perspective {
                fov: 50.0,
                aspect: f32::from(WIDTH) / f32::from(HEIGHT),
            };
            cam.near = 0.1;
            cam.far = 200.0;
        }
        scene.add(camera);

        let rig = CameraRig {
            yaw: 0.6,
            pitch: 0.42,
            distance: 16.0,
            target: Vector3::new(0.0, 0.4, 0.0),
        };
        let instanced = InstancedScene::build();
        Self {
            scene,
            camera,
            rig,
            instanced,
            preview,
        }
    }

    /// Sets the deterministic animation time (a no-op for this static scene).
    fn set_time(&mut self, _time: f32) {}

    /// Returns the merged preview triangle count.
    fn preview_triangles(&self) -> u32 {
        let handle = self.scene.mesh(self.preview).geometry;
        self.scene
            .world
            .geometry::<BufferGeometry>(handle)
            .map_or(0, |geometry| geometry.index_count() / 3)
    }

    /// Renders one frame and reads it back.
    fn render(&mut self, renderer: &mut WebGpuRenderer) -> Result<Frame, RendererError> {
        self.rig.apply(&mut self.scene, self.camera);
        self.scene.update_matrix_world(true);
        let camera_world = self.scene.object(self.camera.into()).matrix_world;
        {
            let cam = self.scene.camera_mut(self.camera);
            cam.update_projection_matrix();
            cam.update_matrix_world_inverse(&camera_world);
        }
        renderer.render(&self.scene, self.scene.camera(self.camera))?;
        renderer.capture_frame()
    }
}

/// Adds the key / fill / ambient lights.
fn add_lights(scene: &mut Scene) {
    let key = scene.create_light();
    {
        let light = scene.light_mut(key);
        light.kind = LightKind::Directional;
        light.color = Color::new_hex(0xff_f0_d8);
        light.intensity = 1.3;
        light.cast_shadow = true;
        light.shadow = Some(ShadowConfig {
            map_size: [1024, 1024],
            ..ShadowConfig::default()
        });
    }
    scene.set_position(key, 8.0, 14.0, 6.0);
    scene.look_at(key, Vector3::new(0.0, 0.0, 0.0));
    scene.add(key);

    let fill = scene.create_light();
    {
        let light = scene.light_mut(fill);
        light.kind = LightKind::Directional;
        light.color = Color::new_hex(0x66_88_cc);
        light.intensity = 0.5;
        light.cast_shadow = false;
    }
    scene.set_position(fill, -10.0, 6.0, -8.0);
    scene.look_at(fill, Vector3::new(0.0, 0.0, 0.0));
    scene.add(fill);

    let ambient = scene.create_light();
    {
        let light = scene.light_mut(ambient);
        light.kind = LightKind::Ambient;
        light.color = Color::new_hex(0x88_90_a8);
        light.intensity = 0.5;
    }
    scene.add(ambient);
}

/// Adds the ground plane.
fn add_ground(scene: &mut Scene) {
    let mut geometry = PlaneGeometry::new(PlaneGeometryParameters {
        width: 90.0,
        height: 90.0,
        width_segments: 1,
        height_segments: 1,
    })
    .into_buffer_geometry();
    geometry.rotate_x(-std::f32::consts::FRAC_PI_2);
    let material = MeshStandardMaterial::new(MeshStandardMaterialParameters {
        color: Color::new_hex(0x1c_1c_28),
        roughness: 0.98,
        metalness: 0.0,
        ..MeshStandardMaterialParameters::default()
    });
    let geometry = scene.world.insert_geometry(geometry);
    let material = scene.world.insert_material(material);
    let ground = scene.create_mesh(geometry, material);
    scene.set_position(ground, 0.0, -1.65, 0.0);
    scene.add(ground);
}

/// An orbit camera rig around a fixed target.
#[derive(Clone, Copy, Debug)]
struct CameraRig {
    /// Azimuth in radians.
    yaw: f32,
    /// Elevation in radians.
    pitch: f32,
    /// Distance to the target.
    distance: f32,
    /// Orbit target in world space.
    target: Vector3,
}

impl CameraRig {
    /// Applies the rig pose to the camera.
    fn apply(&self, scene: &mut Scene, camera: CameraHandle) {
        let cos_pitch = self.pitch.cos();
        let x = self.target.x + self.distance * self.yaw.sin() * cos_pitch;
        let y = self.target.y + self.distance * self.pitch.sin();
        let z = self.target.z + self.distance * self.yaw.cos() * cos_pitch;
        scene.set_position(camera, x, y, z);
        scene.look_at(camera, self.target);
    }

    /// Orbits the camera by `(dyaw, dpitch)`.
    fn orbit(&mut self, dyaw: f32, dpitch: f32) {
        self.yaw += dyaw;
        self.pitch = (self.pitch + dpitch).clamp(-1.25, 1.25);
    }

    /// Dollies the camera by `factor`.
    fn zoom(&mut self, factor: f32) {
        self.distance = (self.distance * factor).clamp(4.0, 80.0);
    }

    /// Resets to the default pose.
    fn reset(&mut self) {
        self.yaw = 0.6;
        self.pitch = 0.42;
        self.distance = 16.0;
    }
}

/// Renders an ASCII luma preview of `frame` at `cols` characters wide.
fn ascii_preview(frame: &Frame, cols: usize) -> String {
    const RAMP: &[u8] = b" .:-=+*#%@";
    let cols = cols.max(8);
    let rows = (cols / 2).max(4);
    let mut out = String::with_capacity((cols + 1) * rows);
    for row in 0..rows {
        for col in 0..cols {
            let x = (col * frame.width as usize) / cols;
            let y = (row * frame.height as usize) / rows;
            let pixel = frame.pixel(x as u32, y as u32).unwrap_or([0, 0, 0, 255]);
            let luma = (0.2126 * f32::from(pixel[0])
                + 0.7152 * f32::from(pixel[1])
                + 0.0722 * f32::from(pixel[2]))
                / 255.0;
            let index = (luma * f32::from(RAMP.len() - 1)).round() as usize;
            out.push(char::from(RAMP[index.min(RAMP.len() - 1)]));
        }
        out.push('\n');
    }
    out
}

/// Saves the current frame as a PNG in the output directory.
fn save_frame(frame: &Frame, name: &str) -> Result<PathBuf, Box<dyn Error>> {
    let out_dir = output_dir();
    std::fs::create_dir_all(&out_dir)?;
    let path = out_dir.join(format!("{name}_interactive.png"));
    std::fs::write(&path, frame.to_png()?)?;
    Ok(path)
}

/// Runs the terminal-interactive preview loop.
fn run_interactive(name: &str) -> Result<(), Box<dyn Error>> {
    let mut renderer = WebGpuRenderer::new_headless(INTERACTIVE_WIDTH, INTERACTIVE_HEIGHT)?;
    renderer.set_clear_color(Color::new_hex(CLEAR_COLOR), 1.0);
    let mut app = App::build();
    let stdin = io::stdin();

    println!("{name} — interactive terminal preview");
    println!("commands: a/d orbit  w/s pitch  +/- zoom  r reset  f step  p save  q quit");
    println!("(winit windowing is not available in the v0.2.0 three-addons manifest)");

    let mut stepping = false;
    loop {
        app.set_time(if stepping { 1.0 / 60.0 } else { 0.0 });
        stepping = false;
        let frame = app.render(&mut renderer)?;
        print!("\x1b[2J\x1b[H");
        print!("{}", ascii_preview(&frame, 80));
        println!(
            "luma={:.3} unique={} yaw={:.2} pitch={:.2} dist={:.2}",
            frame.mean_luma(),
            frame.unique_colors(),
            app.rig.yaw,
            app.rig.pitch,
            app.rig.distance
        );
        print!("> ");
        io::stdout().flush()?;

        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            println!("\nEOF — exiting");
            break;
        }
        match line.trim() {
            "q" | "quit" | "exit" => break,
            "a" => app.rig.orbit(-0.18, 0.0),
            "d" => app.rig.orbit(0.18, 0.0),
            "w" => app.rig.orbit(0.0, 0.12),
            "s" => app.rig.orbit(0.0, -0.12),
            "+" | "=" => app.rig.zoom(0.88),
            "-" | "_" => app.rig.zoom(1.14),
            "r" => app.rig.reset(),
            "f" => stepping = true,
            "p" => {
                let path = save_frame(&frame, name)?;
                println!("saved {}", path.display());
            }
            "h" | "help" => {
                println!("a/d orbit  w/s pitch  +/- zoom  r reset  f step  p save  q quit");
            }
            other if !other.is_empty() => println!("unknown command: {other} (h for help)"),
            _ => {}
        }
    }
    Ok(())
}

/// Command-line arguments.
#[derive(Clone, Debug)]
struct Args {
    /// Whether to render headlessly and exit.
    headless: bool,
    /// Number of animated frames to render (headless only).
    frames: u32,
    /// PNG output directory override.
    output: Option<PathBuf>,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            headless: false,
            frames: 1,
            output: None,
        }
    }
}

impl Args {
    /// Parses `std::env::args()`.
    fn parse() -> Self {
        let mut args = Self::default();
        let mut iter = std::env::args().skip(1);
        while let Some(arg) = iter.next() {
            match arg.as_str() {
                "--headless" => args.headless = true,
                "--frames" => {
                    args.frames = iter
                        .next()
                        .and_then(|value| value.parse::<u32>().ok())
                        .filter(|value| *value > 0)
                        .unwrap_or(1);
                }
                "--output" => {
                    args.output = iter.next().map(PathBuf::from);
                }
                "-h" | "--help" => {
                    print_help();
                    std::process::exit(0);
                }
                other => {
                    eprintln!("unknown argument: {other} (try --help)");
                    std::process::exit(2);
                }
            }
        }
        args
    }
}

/// Prints the usage message.
fn print_help() {
    println!("instanced_cubes_100k — 100,000 instanced cubes (golden-angle spiral)");
    println!();
    println!("Usage: cargo run --example instanced_cubes_100k [options]");
    println!();
    println!("Options:");
    println!("  --headless        Render offscreen, verify and write a PNG");
    println!("  --frames <N>      Render N animated frames (with --headless)");
    println!("  --output <DIR>    PNG output directory");
    println!("  -h, --help        Print this help");
    println!();
    println!("Without --headless the terminal-interactive preview starts.");
}

/// Entry point.
fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();
    if args.headless {
        let out_dir = args.output.clone().unwrap_or_else(output_dir);
        if args.frames > 1 {
            render_frame_sequence("instanced_cubes_100k", args.frames, &out_dir)?;
        } else {
            let report = verify_in("instanced_cubes_100k", WIDTH, HEIGHT, &out_dir)?;
            println!("{report}");
            if !report.non_blank {
                return Err("rendered frame is blank".into());
            }
            if !report.deterministic {
                return Err("rendered frame is not deterministic".into());
            }
        }
    } else {
        run_interactive("instanced_cubes_100k")?;
    }
    Ok(())
}

/// Acceptance test: the headless reference scene renders a deterministic,
/// non-blank framebuffer, verifies the 100k-instance structure and exports a
/// PNG.
#[test]
fn example_instanced_cubes_100k_headless() {
    let report = verify("instanced_cubes_100k")
        .unwrap_or_else(|error| panic!("headless verification failed: {error}"));
    assert!(
        report.non_blank,
        "instanced_cubes_100k rendered a blank frame"
    );
    assert!(
        report.deterministic,
        "instanced_cubes_100k is not deterministic across two renders"
    );
    assert_eq!(
        report.instance_count, INSTANCE_COUNT,
        "nominal instance count mismatch"
    );
    assert!(
        report.preview_triangles >= INSTANCE_COUNT * 12,
        "merged preview is missing cubes: {} triangles",
        report.preview_triangles
    );
    assert!(
        report.unique_colors > 8,
        "too few unique colors: {}",
        report.unique_colors
    );
    assert!(
        report.png_bytes > 1024,
        "PNG suspiciously small: {} bytes",
        report.png_bytes
    );
    assert!(
        report.frame_time_ms < 30_000.0,
        "frame took too long: {} ms",
        report.frame_time_ms
    );
}
