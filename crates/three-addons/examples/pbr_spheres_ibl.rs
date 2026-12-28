//! `pbr_spheres_ibl` — PBR material grid with image-based lighting.
//!
//! Reference scene for the three-rs visual-parity suite, ported from the
//! Three.js r188 example [`webgl_materials_physical_clearcoat.html`](https://github.com/mrdoob/three.js/blob/r188/examples/webgl_materials_physical_clearcoat.html)
//! combined with the IBL setup of `webgl_materials_envmaps_exr.html`.
//!
//! # What the scene exercises
//!
//! * [`MeshPhysicalMaterial`] — the full physical-material parameter surface:
//!   clearcoat, iridescence, transmission, sheen, anisotropy and specular
//!   intensity, swept across a 5×4 sphere grid.
//! * Image-based lighting — a procedurally generated equirectangular
//!   [`DataTexture`] is installed as [`Scene::environment`] (the PMREM
//!   prefilter is nominal in v0.2.0; the texture is uploaded and referenced
//!   by every material's `env_map` slot).
//! * [`MeshStandardMaterial`] ground plane, directional key + fill lights and
//!   an ambient bounce.
//! * The headless renderer's material classification: rows with
//!   `transmission > 0` land in the *transmissive* render bucket, the rest in
//!   the *opaque* bucket.
//!
//! # Running
//!
//! ```bash
//! # Headless PNG verification (writes target/three-rs-examples/pbr_spheres_ibl.png)
//! cargo run --example pbr_spheres_ibl -- --headless
//!
//! # Animated frame sequence (camera orbit)
//! cargo run --example pbr_spheres_ibl -- --headless --frames 24
//!
//! # Interactive terminal preview (orbit / zoom / save)
//! cargo run --example pbr_spheres_ibl
//!
//! # Acceptance test
//! cargo test --example pbr_spheres_ibl
//! ```
//!
//! The interactive mode is terminal-based: the v0.2.0 `three-addons` manifest
//! does not carry a `winit` dependency yet (windowing lives in `three-wgpu`),
//! so the example renders the scene offscreen and prints an ASCII luma
//! preview while accepting camera commands from stdin. See the
//! `CONTRACT-AMENDMENT` note in the agent-47 report for the winit gap.

#![allow(
    clippy::float_cmp,
    reason = "bit-exact comparisons mirror the JavaScript === / !== operators"
)]
#![allow(
    clippy::needless_range_loop,
    reason = "index loops mirror the upstream JS grid loops"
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
    Background, CameraHandle, CameraKind, LightKind, Scene, ShadowConfig, TextureHandle,
};
use three_geometries::{
    BoxGeometry, BoxGeometryParameters, SphereGeometry, SphereGeometryParameters,
};
use three_materials::{
    DataTexture, MeshPhysicalMaterial, MeshPhysicalMaterialParameters, MeshStandardMaterial,
    MeshStandardMaterialParameters, PixelFormat, PixelType, TextureFilter, Wrapping,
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
/// Clear colour (deep blue-black), matching `scene.background`.
const CLEAR_COLOR: u32 = 0x10_10_18;
/// Deterministic animation time used by the headless verification.
const FIXED_TIME: f32 = 0.0;
/// Sphere grid columns.
const COLS: usize = 5;
/// Sphere grid rows.
const ROWS: usize = 4;
/// Centre-to-centre sphere spacing.
const SPACING: f32 = 1.75;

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
        writeln!(f, "frame_time_ms:    {:.2}", self.frame_time_ms)?;
        writeln!(f, "png:              {} ({} bytes)", self.png_path.display(), self.png_bytes)
    }
}

/// Builds the scene, renders it twice offscreen, asserts non-blank +
/// deterministic output and writes a PNG.
///
/// This is the single verification entry point shared by `main --headless`
/// and the `example_pbr_spheres_ibl_headless` acceptance test.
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

    Ok(Report {
        name: name.to_string(),
        non_blank,
        deterministic,
        mean_luma,
        stddev_luma,
        unique_colors,
        png_path,
        png_bytes: png.len(),
        frame_time_ms,
    })
}

/// Returns the directory PNGs are written to.
///
/// Honours `CARGO_TARGET_DIR` (set by cargo) and falls back to `./target`.
fn output_dir() -> PathBuf {
    match std::env::var("CARGO_TARGET_DIR") {
        Ok(dir) if !dir.is_empty() => PathBuf::from(dir).join("three-rs-examples"),
        _ => PathBuf::from("target").join("three-rs-examples"),
    }
}

/// Renders `frames` animated frames (camera orbit) and writes one PNG per
/// frame. Used by `--headless --frames N`.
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

/// The scene application: scene graph + camera + orbit rig.
struct App {
    /// The scene graph.
    scene: Scene,
    /// The perspective camera handle.
    camera: CameraHandle,
    /// The interactive orbit rig.
    rig: CameraRig,
    /// The environment texture handle (kept alive for the scene lifetime).
    #[allow(dead_code)]
    environment: TextureHandle,
}

impl App {
    /// Builds the deterministic reference scene.
    fn build() -> Self {
        let mut scene = Scene::new();
        scene.background = Some(Background::Color(Color::new_hex(CLEAR_COLOR)));

        let environment = build_environment(&mut scene);
        scene.environment = Some(environment);
        add_lights(&mut scene);
        add_ground(&mut scene);
        add_sphere_grid(&mut scene);

        let camera = scene.create_camera();
        {
            let cam = scene.camera_mut(camera);
            cam.kind = CameraKind::Perspective {
                fov: 45.0,
                aspect: WIDTH as f32 / HEIGHT as f32,
            };
            cam.near = 0.1;
            cam.far = 100.0;
        }
        scene.add(camera);

        let rig = CameraRig {
            yaw: 0.0,
            pitch: 0.22,
            distance: 9.5,
            target: Vector3::new(0.0, 0.1, 0.0),
        };
        Self {
            scene,
            camera,
            rig,
            environment,
        }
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

/// Builds the equirectangular environment texture (sky gradient + ground)
/// and inserts it into the scene world.
fn build_environment(scene: &mut Scene) -> TextureHandle {
    let width = 64_u32;
    let height = 32_u32;
    let mut data = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            let v = y as f32 / (height - 1) as f32;
            let u = x as f32 / (width - 1) as f32;
            // Sky: zenith blue -> horizon pale. Ground: warm brown -> dark.
            let (r, g, b) = if v < 0.5 {
                let t = v * 2.0;
                (
                    0.30 * (1.0 - t) + 0.78 * t,
                    0.48 * (1.0 - t) + 0.82 * t,
                    0.92 * (1.0 - t) + 0.96 * t,
                )
            } else {
                let t = (v - 0.5) * 2.0;
                (
                    0.46 * (1.0 - t) + 0.16 * t,
                    0.38 * (1.0 - t) + 0.12 * t,
                    0.30 * (1.0 - t) + 0.09 * t,
                )
            };
            // A soft "sun" highlight so the IBL has a directional source.
            let sun = ((u - 0.25) * 6.0).powi(2) + ((v - 0.22) * 10.0).powi(2);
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

/// Adds the key / fill / ambient lights.
fn add_lights(scene: &mut Scene) {
    let key = scene.create_light();
    {
        let light = scene.light_mut(key);
        light.kind = LightKind::Directional;
        light.color = Color::new_hex(0xff_f2_e0);
        light.intensity = 1.25;
        light.cast_shadow = true;
        light.shadow = Some(ShadowConfig {
            map_size: [1024, 1024],
            ..ShadowConfig::default()
        });
    }
    scene.set_position(key, 4.0, 6.0, 5.0);
    scene.look_at(key, Vector3::new(0.0, 0.0, 0.0));
    scene.add(key);

    let fill = scene.create_light();
    {
        let light = scene.light_mut(fill);
        light.kind = LightKind::Directional;
        light.color = Color::new_hex(0x88_aaff);
        light.intensity = 0.45;
        light.cast_shadow = false;
    }
    scene.set_position(fill, -5.0, 2.5, -4.0);
    scene.look_at(fill, Vector3::new(0.0, 0.0, 0.0));
    scene.add(fill);

    let ambient = scene.create_light();
    {
        let light = scene.light_mut(ambient);
        light.kind = LightKind::Ambient;
        light.color = Color::new_hex(0x99_a0_b8);
        light.intensity = 0.55;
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
    let geometry = BoxGeometry::new(BoxGeometryParameters {
        width: 26.0,
        height: 0.1,
        depth: 26.0,
        width_segments: 1,
        height_segments: 1,
        depth_segments: 1,
    })
    .into_buffer_geometry();
    let material = MeshStandardMaterial::new(MeshStandardMaterialParameters {
        color: Color::new_hex(0x2a_2a_36),
        roughness: 0.95,
        metalness: 0.0,
        ..MeshStandardMaterialParameters::default()
    });
    let geometry = scene.world.insert_geometry(geometry);
    let material = scene.world.insert_material(material);
    let ground = scene.create_mesh(geometry, material);
    scene.set_position(ground, 0.0, -1.4, 0.0);
    scene.add(ground);
}

/// Adds the 5×4 physical-material sphere grid.
fn add_sphere_grid(scene: &mut Scene) {
    let mut geometry = SphereGeometry::new(SphereGeometryParameters {
        radius: 0.62,
        width_segments: 40,
        height_segments: 24,
        ..SphereGeometryParameters::new()
    })
    .into_buffer_geometry();
    geometry.compute_bounding_sphere();
    let geometry = scene.world.insert_geometry(geometry);

    let origin_x = -((COLS - 1) as f32) * SPACING / 2.0;
    let origin_z = -((ROWS - 1) as f32) * SPACING / 2.0;

    for row in 0..ROWS {
        for col in 0..COLS {
            let hue = col as f32 / (COLS - 1) as f32;
            let mut parameters = MeshPhysicalMaterialParameters {
                color: Color::new_hsl(hue, 0.62, 0.55),
                roughness: 0.12 + 0.08 * row as f32,
                metalness: 0.15 * col as f32,
                env_map_intensity: 1.0,
                ..MeshPhysicalMaterialParameters::default()
            };
            let t = col as f32 / (COLS - 1) as f32;
            match row {
                0 => {
                    parameters.clearcoat = t;
                    parameters.clearcoat_roughness = 0.08 + 0.1 * (1.0 - t);
                }
                1 => {
                    parameters.iridescence = t;
                    parameters.iridescence_ior = 1.3 + 0.8 * t;
                    parameters.iridescence_thickness_minimum = 100.0 + 300.0 * t;
                    parameters.iridescence_thickness_maximum = 400.0 + 400.0 * t;
                }
                2 => {
                    parameters.transmission = t;
                    parameters.ior = 1.5;
                    parameters.thickness = 0.6;
                    parameters.attenuation_color = Color::new_hsl(hue, 0.7, 0.6);
                    parameters.attenuation_distance = 2.5;
                }
                _ => {
                    parameters.sheen = t;
                    parameters.sheen_color = Color::new_hsl((hue + 0.5) % 1.0, 0.8, 0.7);
                    parameters.sheen_roughness = 0.3 + 0.4 * (1.0 - t);
                    parameters.anisotropy = 0.5 * t;
                    parameters.specular_intensity = 0.5 + 0.5 * t;
                }
            }
            let material = scene.world.insert_material(MeshPhysicalMaterial::new(parameters));
            let sphere = scene.create_mesh(geometry, material);
            scene.set_position(
                sphere,
                origin_x + col as f32 * SPACING,
                0.0,
                origin_z + row as f32 * SPACING,
            );
            scene.add(sphere);
        }
    }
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
        self.distance = (self.distance * factor).clamp(2.0, 40.0);
    }

    /// Resets to the default pose.
    fn reset(&mut self) {
        self.yaw = 0.0;
        self.pitch = 0.22;
        self.distance = 9.5;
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
    println!("pbr_spheres_ibl — PBR material grid with image-based lighting");
    println!();
    println!("Usage: cargo run --example pbr_spheres_ibl [options]");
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
        let out_dir = args
            .output
            .clone()
            .unwrap_or_else(output_dir);
        if args.frames > 1 {
            render_frame_sequence("pbr_spheres_ibl", args.frames, &out_dir)?;
        } else {
            let report = verify_in("pbr_spheres_ibl", WIDTH, HEIGHT, &out_dir)?;
            println!("{report}");
            if !report.non_blank {
                return Err("rendered frame is blank".into());
            }
            if !report.deterministic {
                return Err("rendered frame is not deterministic".into());
            }
        }
    } else {
        run_interactive("pbr_spheres_ibl")?;
    }
    Ok(())
}

/// Acceptance test: the headless reference scene renders a deterministic,
/// non-blank framebuffer and exports a PNG.
#[test]
fn example_pbr_spheres_ibl_headless() {
    let report = verify_in("pbr_spheres_ibl", WIDTH, HEIGHT, &output_dir())
        .unwrap_or_else(|error| panic!("headless verification failed: {error}"));
    assert!(report.non_blank, "pbr_spheres_ibl rendered a blank frame");
    assert!(
        report.deterministic,
        "pbr_spheres_ibl is not deterministic across two renders"
    );
    assert!(
        report.unique_colors > 8,
        "too few unique colors: {}",
        report.unique_colors
    );
    assert!(
        report.mean_luma > 0.01,
        "frame is too dark: mean_luma={}",
        report.mean_luma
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
