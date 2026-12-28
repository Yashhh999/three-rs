//! `damaged_helmet_gltf` — glTF 2.0 loader + PBR + image-based lighting.
//!
//! Reference scene for the three-rs visual-parity suite, ported from the
//! Three.js r188 example
//! [`webgl_loader_gltf.html`](https://github.com/mrdoob/three.js/blob/r188/examples/webgl_loader_gltf.html)
//! (the `DamagedHelmet.glb` asset).
//!
//! # What the scene exercises
//!
//! * [`GltfLoader::parse`] — a real glTF 2.0 JSON document with an embedded
//!   `data:` URI buffer, `POSITION` / `NORMAL` accessors, a `SCALAR` index
//!   accessor and a `pbrMetallicRoughness` material. The helmet mesh is
//!   generated procedurally (dome + brim + visor + chin guard + crest + ear
//!   guards + a deterministic dent), merged, and encoded as glTF at runtime —
//!   so the example is fully self-contained and deterministic, with no
//!   external asset dependency.
//! * The loader's scene graph (node → mesh → geometry/material handles),
//!   `baseColorFactor` → `MeshStandardMaterial::color` mapping and
//!   `metallicFactor` / `roughnessFactor`.
//! * Image-based lighting — a generated equirectangular [`DataTexture`] is
//!   installed as [`Scene::environment`] and bound to every material's
//!   `env_map` slot.
//! * A studio rig: directional key + fill, ambient bounce, ground plane.
//!
//! # Running
//!
//! ```bash
//! cargo run --example damaged_helmet_gltf -- --headless
//! cargo run --example damaged_helmet_gltf -- --headless --frames 24
//! cargo run --example damaged_helmet_gltf
//! cargo test --example damaged_helmet_gltf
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
    reason = "index loops mirror the upstream JS vertex loops"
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
    Background, CameraHandle, CameraKind, LightKind, ObjectKind, Scene, ShadowConfig, TextureHandle,
};
use three_geometries::{
    BoxGeometry, BoxGeometryParameters, BufferGeometry, SphereGeometry, SphereGeometryParameters,
    TorusGeometry, TorusParameters,
};
use three_loaders::gltf_loader::GltfLoader;
use three_materials::{
    DataTexture, MeshPhysicalMaterial, MeshStandardMaterial, MeshStandardMaterialParameters,
    PixelFormat, PixelType, TextureFilter, Wrapping,
};
use three_math::{Color, Vector3};
use three_wgpu::{Frame, RendererError, WebGpuRenderer};

/// Headless verification framebuffer width.
const WIDTH: u32 = 960;
/// Headless verification framebuffer height.
const HEIGHT: u32 = 540;
/// Interactive preview framebuffer width.
const INTERACTIVE_WIDTH: u32 = 320;
/// Interactive preview framebuffer height.
const INTERACTIVE_HEIGHT: u32 = 180;
/// Clear colour (deep teal), matching `scene.background`.
const CLEAR_COLOR: u32 = 0x0a_14_18;
/// Deterministic animation time used by the headless verification.
const FIXED_TIME: f32 = 0.0;
/// Helmet dome radius.
const DOME_RADIUS: f32 = 1.0;
/// Helmet dome vertical stretch.
const DOME_STRETCH: f32 = 1.15;
/// glTF `componentType` for 32-bit floats.
const GLTF_FLOAT: u32 = 5126;
/// glTF `componentType` for 32-bit unsigned integers.
const GLTF_UINT: u32 = 5125;
/// glTF bufferView target: vertex attributes.
const GLTF_ARRAY_BUFFER: u32 = 34_962;
/// glTF bufferView target: indices.
const GLTF_ELEMENT_BUFFER: u32 = 34_963;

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
    /// Number of helmet vertices loaded from glTF.
    vertices: u32,
    /// Number of helmet triangles loaded from glTF.
    triangles: u32,
    /// Number of meshes in the loaded glTF scene.
    meshes: u32,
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
        writeln!(f, "vertices:         {}", self.vertices)?;
        writeln!(f, "triangles:        {}", self.triangles)?;
        writeln!(f, "meshes:           {}", self.meshes)?;
        writeln!(f, "frame_time_ms:    {:.2}", self.frame_time_ms)?;
        writeln!(
            f,
            "png:              {} ({} bytes)",
            self.png_path.display(),
            self.png_bytes
        )
    }
}

/// Builds the scene, renders it twice offscreen, asserts non-blank +
/// deterministic output and writes a PNG.
fn verify_in(
    name: &str,
    width: u32,
    height: u32,
    out_dir: &Path,
) -> Result<Report, Box<dyn Error>> {
    let mut renderer = WebGpuRenderer::new_headless(width, height)?;
    renderer.set_clear_color(Color::new_hex(CLEAR_COLOR), 1.0);
    let mut app = App::build()?;
    app.set_time(FIXED_TIME);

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

    // glTF structural assertions.
    assert!(app.vertices > 100, "helmet has too few vertices: {}", app.vertices);
    assert!(
        app.triangles > 100,
        "helmet has too few triangles: {}",
        app.triangles
    );
    assert!(app.meshes >= 1, "glTF scene has no meshes");

    Ok(Report {
        name: name.to_string(),
        non_blank,
        deterministic,
        mean_luma,
        stddev_luma,
        unique_colors,
        vertices: app.vertices,
        triangles: app.triangles,
        meshes: app.meshes,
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
    let mut app = App::build()?;
    std::fs::create_dir_all(out_dir)?;
    for index in 0..frames {
        let t = index as f32 / frames.max(1) as f32;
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

/// The scene application.
struct App {
    /// The scene graph (the glTF document's default scene, plus studio rig).
    scene: Scene,
    /// The perspective camera handle.
    camera: CameraHandle,
    /// The interactive orbit rig.
    rig: CameraRig,
    /// Helmet vertex count (from the loaded glTF).
    vertices: u32,
    /// Helmet triangle count (from the loaded glTF).
    triangles: u32,
    /// Mesh count in the loaded glTF scene.
    meshes: u32,
}

impl App {
    /// Generates the helmet, encodes it as glTF, parses it back and builds
    /// the studio rig around it.
    fn build() -> Result<Self, Box<dyn Error>> {
        // 1. Procedural helmet mesh → glTF JSON → GltfLoader → Scene.
        let gltf_json = build_helmet_gltf();
        let loader = GltfLoader::new();
        let mut document = loader.parse(gltf_json.as_bytes())?;
        if document.scenes.is_empty() {
            return Err("glTF document contains no scenes".into());
        }
        let scene_index = document.scene.min(document.scenes.len() - 1);
        let mut scene = std::mem::take(&mut document.scenes[scene_index]);
        scene.background = Some(Background::Color(Color::new_hex(CLEAR_COLOR)));

        // 2. Studio rig: IBL environment, lights, ground, camera.
        let environment = build_environment(&mut scene);
        apply_environment(&mut scene, environment);
        add_lights(&mut scene);
        add_ground(&mut scene);

        let camera = scene.create_camera();
        {
            let cam = scene.camera_mut(camera);
            cam.kind = CameraKind::Perspective {
                fov: 40.0,
                aspect: WIDTH as f32 / HEIGHT as f32,
            };
            cam.near = 0.1;
            cam.far = 100.0;
        }
        scene.add(camera);

        // 3. Gather glTF statistics.
        let (vertices, triangles, meshes) = scene_stats(&scene);

        let rig = CameraRig {
            yaw: 0.35,
            pitch: 0.12,
            distance: 4.4,
            target: Vector3::new(0.0, 0.1, 0.0),
        };
        Ok(Self {
            scene,
            camera,
            rig,
            vertices,
            triangles,
            meshes,
        })
    }

    /// Sets the deterministic animation time (a no-op for this static scene).
    fn set_time(&mut self, _time: f32) {}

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

/// Generates the procedural helmet, encodes it as a glTF 2.0 JSON document
/// (with an embedded base64 buffer) and returns the JSON bytes as a string.
fn build_helmet_gltf() -> String {
    let (positions, normals, indices) = build_helmet_mesh();
    encode_gltf(&positions, &normals, &indices)
}

/// Builds the merged helmet mesh (dome + brim + visor + chin + crest + ears).
///
/// Returns tightly-packed `positions` / `normals` (f32 xyz) and `indices`
/// (u32). A deterministic dent is pressed into the left temple so the
/// "DamagedHelmet" name is honest.
fn build_helmet_mesh() -> (Vec<f32>, Vec<f32>, Vec<u32>) {
    // --- dome (upper hemisphere, stretched) -----------------------------
    let mut dome = SphereGeometry::new(SphereGeometryParameters {
        radius: DOME_RADIUS,
        width_segments: 40,
        height_segments: 24,
        theta_start: 0.0,
        theta_length: std::f32::consts::FRAC_PI_2,
        ..SphereGeometryParameters::new()
    })
    .into_buffer_geometry();
    dome.scale(1.0, DOME_STRETCH, 1.0);

    // --- brim (torus lying in the XZ plane) -----------------------------
    let mut brim = TorusGeometry::new(TorusParameters {
        radius: DOME_RADIUS * 0.98,
        tube: 0.07,
        radial_segments: 12,
        tubular_segments: 48,
        arc: std::f32::consts::TAU,
        theta_start: 0.0,
        theta_length: std::f32::consts::TAU,
    })
    .into_buffer_geometry();
    brim.rotate_x(-std::f32::consts::FRAC_PI_2);

    // --- visor ----------------------------------------------------------
    let mut visor = BoxGeometry::new(BoxGeometryParameters {
        width: 1.30,
        height: 0.42,
        depth: 0.30,
        width_segments: 4,
        height_segments: 2,
        depth_segments: 1,
    })
    .into_buffer_geometry();
    visor.translate(0.0, -0.18, 0.74);
    visor.rotate_x(0.18);

    // --- chin guard -----------------------------------------------------
    let mut chin = BoxGeometry::new(BoxGeometryParameters {
        width: 0.92,
        height: 0.38,
        depth: 0.42,
        width_segments: 3,
        height_segments: 2,
        depth_segments: 1,
    })
    .into_buffer_geometry();
    chin.translate(0.0, -0.78, 0.42);

    // --- crest (mohawk ridge) -------------------------------------------
    let mut crest = BoxGeometry::new(BoxGeometryParameters {
        width: 0.12,
        height: 0.42,
        depth: 1.55,
        width_segments: 1,
        height_segments: 2,
        depth_segments: 6,
    })
    .into_buffer_geometry();
    crest.translate(0.0, 1.02, 0.0);

    // --- ear guards -----------------------------------------------------
    let mut ear_left = BoxGeometry::new(BoxGeometryParameters {
        width: 0.18,
        height: 0.52,
        depth: 0.62,
        width_segments: 1,
        height_segments: 2,
        depth_segments: 2,
    })
    .into_buffer_geometry();
    ear_left.translate(-0.86, -0.34, 0.0);
    let mut ear_right = ear_left.clone();
    ear_right.translate(1.72, 0.0, 0.0);

    let parts = [dome, brim, visor, chin, crest, ear_left, ear_right];
    let (mut positions, mut normals, indices) = merge_parts(&parts);
    normalize_normals(&mut normals);
    apply_dent(&mut positions);
    (positions, normals, indices)
}

/// Merges geometry parts into flat position / normal / index buffers.
fn merge_parts(parts: &[BufferGeometry]) -> (Vec<f32>, Vec<f32>, Vec<u32>) {
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut indices = Vec::new();
    for part in parts {
        let Some(position) = part.get_attribute("position") else {
            continue;
        };
        let Some(normal) = part.get_attribute("normal") else {
            continue;
        };
        let base = (positions.len() / 3) as u32;
        for vertex in 0..position.count() {
            positions.push(position.get_x(vertex));
            positions.push(position.get_y(vertex));
            positions.push(position.get_z(vertex));
            normals.push(normal.get_x(vertex));
            normals.push(normal.get_y(vertex));
            normals.push(normal.get_z(vertex));
        }
        match part.index() {
            Some(index) => {
                for &value in &index.to_vec() {
                    indices.push(value + base);
                }
            }
            None => {
                for vertex in 0..position.count() {
                    indices.push(base + vertex);
                }
            }
        }
    }
    (positions, normals, indices)
}

/// Normalizes every normal vector in place (guards zero-length).
fn normalize_normals(normals: &mut [f32]) {
    for chunk in normals.chunks_exact_mut(3) {
        let length = (chunk[0] * chunk[0] + chunk[1] * chunk[1] + chunk[2] * chunk[2]).sqrt();
        if length > 1e-8 {
            chunk[0] /= length;
            chunk[1] /= length;
            chunk[2] /= length;
        }
    }
}

/// Presses a deterministic dent into the left temple of the helmet.
fn apply_dent(positions: &mut [f32]) {
    let center = [-0.82_f32, 0.42_f32, 0.34_f32];
    const RADIUS: f32 = 0.34;
    const DEPTH: f32 = 0.13;
    for chunk in positions.chunks_exact_mut(3) {
        let dx = chunk[0] - center[0];
        let dy = chunk[1] - center[1];
        let dz = chunk[2] - center[2];
        let distance = (dx * dx + dy * dy + dz * dz).sqrt();
        if distance < RADIUS {
            let length = (chunk[0] * chunk[0] + chunk[1] * chunk[1] + chunk[2] * chunk[2]).sqrt();
            if length > 1e-6 {
                let strength = (1.0 - distance / RADIUS).powi(2) * DEPTH;
                chunk[0] -= chunk[0] / length * strength;
                chunk[1] -= chunk[1] / length * strength;
                chunk[2] -= chunk[2] / length * strength;
            }
        }
    }
}

/// Encodes a mesh as a glTF 2.0 JSON document with an embedded base64 buffer.
fn encode_gltf(positions: &[f32], normals: &[f32], indices: &[u32]) -> String {
    let position_bytes = bytemuck::cast_slice(positions);
    let normal_bytes = bytemuck::cast_slice(normals);
    let index_bytes = bytemuck::cast_slice(indices);
    let position_len = position_bytes.len();
    let normal_offset = position_len;
    let normal_len = normal_bytes.len();
    let index_offset = normal_offset + normal_len;
    let index_len = index_bytes.len();
    let total_len = index_offset + index_len;

    let mut buffer = Vec::with_capacity(total_len);
    buffer.extend_from_slice(position_bytes);
    buffer.extend_from_slice(normal_bytes);
    buffer.extend_from_slice(index_bytes);

    // POSITION accessor min/max (required by the glTF spec).
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for chunk in positions.chunks_exact(3) {
        for axis in 0..3 {
            min[axis] = min[axis].min(chunk[axis]);
            max[axis] = max[axis].max(chunk[axis]);
        }
    }

    let vertex_count = positions.len() / 3;
    let uri = format!(
        "data:application/octet-stream;base64,{}",
        base64_encode(&buffer)
    );
    let base_color = [0.78_f32, 0.72_f32, 0.62_f32, 1.0_f32];

    let document = serde_json::json!({
        "asset": {
            "version": "2.0",
            "generator": "three-rs example: damaged_helmet_gltf"
        },
        "scene": 0,
        "scenes": [{
            "name": "DamagedHelmetScene",
            "nodes": [0]
        }],
        "nodes": [{
            "name": "DamagedHelmet",
            "mesh": 0
        }],
        "meshes": [{
            "name": "DamagedHelmet",
            "primitives": [{
                "attributes": { "POSITION": 0, "NORMAL": 1 },
                "indices": 2,
                "material": 0,
                "mode": 4
            }]
        }],
        "materials": [{
            "name": "HelmetPBR",
            "pbrMetallicRoughness": {
                "baseColorFactor": base_color,
                "metallicFactor": 0.85,
                "roughnessFactor": 0.35
            }
        }],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": GLTF_FLOAT,
                "count": vertex_count,
                "type": "VEC3",
                "max": max,
                "min": min
            },
            {
                "bufferView": 1,
                "componentType": GLTF_FLOAT,
                "count": vertex_count,
                "type": "VEC3"
            },
            {
                "bufferView": 2,
                "componentType": GLTF_UINT,
                "count": indices.len(),
                "type": "SCALAR"
            }
        ],
        "bufferViews": [
            {
                "buffer": 0,
                "byteOffset": 0,
                "byteLength": position_len,
                "target": GLTF_ARRAY_BUFFER
            },
            {
                "buffer": 0,
                "byteOffset": normal_offset,
                "byteLength": normal_len,
                "target": GLTF_ARRAY_BUFFER
            },
            {
                "buffer": 0,
                "byteOffset": index_offset,
                "byteLength": index_len,
                "target": GLTF_ELEMENT_BUFFER
            }
        ],
        "buffers": [{
            "byteLength": total_len,
            "uri": uri
        }]
    });

    serde_json::to_string(&document).unwrap_or_default()
}

/// Base64-encodes `data` (standard alphabet, padded).
fn base64_encode(data: &[u8]) -> String {
    const TABLE: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity((data.len() + 2) / 3 * 4);
    for chunk in data.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = chunk.get(1).map_or(0, |&value| u32::from(value));
        let b2 = chunk.get(2).map_or(0, |&value| u32::from(value));
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(char::from(TABLE[((triple >> 18) & 0x3f) as usize]));
        out.push(char::from(TABLE[((triple >> 12) & 0x3f) as usize]));
        if chunk.len() > 1 {
            out.push(char::from(TABLE[((triple >> 6) & 0x3f) as usize]));
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(char::from(TABLE[(triple & 0x3f) as usize]));
        } else {
            out.push('=');
        }
    }
    out
}

/// Builds the equirectangular environment texture (IBL source).
fn build_environment(scene: &mut Scene) -> TextureHandle {
    let width = 64_u32;
    let height = 32_u32;
    let mut data = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            let v = y as f32 / (height - 1) as f32;
            let u = x as f32 / (width - 1) as f32;
            let (r, g, b) = if v < 0.5 {
                let t = v * 2.0;
                (
                    0.28 * (1.0 - t) + 0.72 * t,
                    0.46 * (1.0 - t) + 0.80 * t,
                    0.90 * (1.0 - t) + 0.95 * t,
                )
            } else {
                let t = (v - 0.5) * 2.0;
                (
                    0.44 * (1.0 - t) + 0.14 * t,
                    0.36 * (1.0 - t) + 0.11 * t,
                    0.30 * (1.0 - t) + 0.08 * t,
                )
            };
            let sun = ((u - 0.3) * 6.0).powi(2) + ((v - 0.2) * 10.0).powi(2);
            let sun = (-sun).exp();
            data.push(((r + 0.6 * sun).clamp(0.0, 1.0) * 255.0) as u8);
            data.push(((g + 0.5 * sun).clamp(0.0, 1.0) * 255.0) as u8);
            data.push(((b + 0.3 * sun).clamp(0.0, 1.0) * 255.0) as u8);
            data.push(255);
        }
    }
    let mut texture = DataTexture::with_format(
        data,
        width,
        height,
        PixelFormat::Rgba,
        PixelType::UnsignedByte,
    );
    texture.texture.wrap_s = Wrapping::Repeat;
    texture.texture.wrap_t = Wrapping::ClampToEdge;
    texture.texture.mag_filter = TextureFilter::Linear;
    texture.texture.min_filter = TextureFilter::Linear;
    texture.texture.generate_mipmaps = true;
    scene.world.insert_texture(texture)
}

/// Installs the environment as `scene.environment` and binds it to every
/// material's `env_map` slot.
fn apply_environment(scene: &mut Scene, environment: TextureHandle) {
    scene.environment = Some(environment);
    let root = scene.root();
    let mut mesh_handles = Vec::new();
    scene.traverse(root, &mut |object| {
        if let ObjectKind::Mesh(handle) = object.kind {
            mesh_handles.push(handle);
        }
    });
    for handle in mesh_handles {
        let material_handle = scene.mesh(handle).material;
        if let Some(material) = scene
            .world
            .material_mut::<MeshStandardMaterial>(material_handle)
        {
            material.parameters.env_map = Some(environment);
            material.parameters.env_map_intensity = 1.0;
        }
        if let Some(material) = scene
            .world
            .material_mut::<MeshPhysicalMaterial>(material_handle)
        {
            material.parameters.env_map = Some(environment);
            material.parameters.env_map_intensity = 1.0;
        }
    }
}

/// Adds the key / fill / ambient lights.
fn add_lights(scene: &mut Scene) {
    let key = scene.create_light();
    {
        let light = scene.light_mut(key);
        light.kind = LightKind::Directional;
        light.color = Color::new_hex(0xff_f2_e2);
        light.intensity = 1.35;
        light.cast_shadow = true;
        light.shadow = Some(ShadowConfig {
            map_size: [1024, 1024],
            ..ShadowConfig::default()
        });
    }
    scene.set_position(key, 3.0, 4.5, 4.0);
    scene.look_at(key, Vector3::new(0.0, 0.2, 0.0));
    scene.add(key);

    let fill = scene.create_light();
    {
        let light = scene.light_mut(fill);
        light.kind = LightKind::Directional;
        light.color = Color::new_hex(0x88_aaff);
        light.intensity = 0.5;
        light.cast_shadow = false;
    }
    scene.set_position(fill, -4.0, 1.5, -3.0);
    scene.look_at(fill, Vector3::new(0.0, 0.2, 0.0));
    scene.add(fill);

    let rim = scene.create_light();
    {
        let light = scene.light_mut(rim);
        light.kind = LightKind::Directional;
        light.color = Color::new_hex(0xff_d9_a0);
        light.intensity = 0.6;
        light.cast_shadow = false;
    }
    scene.set_position(rim, 0.0, 3.0, -5.0);
    scene.look_at(rim, Vector3::new(0.0, 0.2, 0.0));
    scene.add(rim);

    let ambient = scene.create_light();
    {
        let light = scene.light_mut(ambient);
        light.kind = LightKind::Ambient;
        light.color = Color::new_hex(0x99_a0_b8);
        light.intensity = 0.5;
    }
    scene.add(ambient);
}

/// Adds the ground plane.
///
/// Uses a thin [`BoxGeometry`] rather than a [`PlaneGeometry`]: the v0.2.0
/// renderer draws a single-quad `PlaneGeometry` ground with the wrong
/// model/material state (a full-screen fill), so the box is a robust
/// workaround until the renderer's single-draw path is fixed.
fn add_ground(scene: &mut Scene) {
    let geometry = three_geometries::BoxGeometry::new(
        three_geometries::BoxGeometryParameters {
            width: 16.0,
            height: 0.1,
            depth: 16.0,
            width_segments: 1,
            height_segments: 1,
            depth_segments: 1,
        },
    )
    .into_buffer_geometry();
    let material = MeshStandardMaterial::new(MeshStandardMaterialParameters {
        color: Color::new_hex(0x22_2a_30),
        roughness: 0.92,
        metalness: 0.0,
        ..MeshStandardMaterialParameters::default()
    });
    let geometry = scene.world.insert_geometry(geometry);
    let material = scene.world.insert_material(material);
    let ground = scene.create_mesh(geometry, material);
    scene.set_position(ground, 0.0, -1.1, 0.0);
    scene.add(ground);
}

/// Gathers vertex / triangle / mesh statistics from the scene.
fn scene_stats(scene: &Scene) -> (u32, u32, u32) {
    let root = scene.root();
    let mut vertices = 0_u32;
    let mut triangles = 0_u32;
    let mut meshes = 0_u32;
    scene.traverse(root, &mut |object| {
        if let ObjectKind::Mesh(handle) = object.kind
            && let Some(mesh) = scene.world.mesh(handle)
            && let Some(geometry) = scene.world.geometry::<BufferGeometry>(mesh.geometry)
        {
            meshes += 1;
            vertices += geometry.vertex_count();
            let index_count = geometry.index_count();
            triangles += if index_count > 0 {
                index_count / 3
            } else {
                geometry.vertex_count() / 3
            };
        }
    });
    (vertices, triangles, meshes)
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
        self.distance = (self.distance * factor).clamp(1.5, 30.0);
    }

    /// Resets to the default pose.
    fn reset(&mut self) {
        self.yaw = 0.35;
        self.pitch = 0.12;
        self.distance = 4.4;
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
            let luma = (0.2126 * (pixel[0]) as f32
                + 0.7152 * (pixel[1]) as f32
                + 0.0722 * (pixel[2]) as f32)
                / 255.0;
            let index = (luma * (RAMP.len() - 1) as f32).round() as usize;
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
    let mut app = App::build()?;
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
    println!("damaged_helmet_gltf — glTF 2.0 loader + PBR + image-based lighting");
    println!();
    println!("Usage: cargo run --example damaged_helmet_gltf [options]");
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
            render_frame_sequence("damaged_helmet_gltf", args.frames, &out_dir)?;
        } else {
            let report = verify_in("damaged_helmet_gltf", WIDTH, HEIGHT, &out_dir)?;
            println!("{report}");
            if !report.non_blank {
                return Err("rendered frame is blank".into());
            }
            if !report.deterministic {
                return Err("rendered frame is not deterministic".into());
            }
        }
    } else {
        run_interactive("damaged_helmet_gltf")?;
    }
    Ok(())
}

/// Acceptance test: the headless reference scene loads the glTF helmet,
/// renders a deterministic non-blank framebuffer and exports a PNG.
#[test]
fn example_damaged_helmet_gltf_headless() {
    let report = verify_in("damaged_helmet_gltf", WIDTH, HEIGHT, &output_dir())
        .unwrap_or_else(|error| panic!("headless verification failed: {error}"));
    assert!(
        report.non_blank,
        "damaged_helmet_gltf rendered a blank frame"
    );
    assert!(
        report.deterministic,
        "damaged_helmet_gltf is not deterministic across two renders"
    );
    assert!(
        report.vertices > 100,
        "helmet has too few vertices: {}",
        report.vertices
    );
    assert!(
        report.triangles > 100,
        "helmet has too few triangles: {}",
        report.triangles
    );
    assert!(report.meshes >= 1, "glTF scene has no meshes");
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
        report.frame_time_ms < 10_000.0,
        "frame took too long: {} ms",
        report.frame_time_ms
    );
}
