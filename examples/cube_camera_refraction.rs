//! `cube_camera_refraction` — cube-map refraction with a `CubeCamera`.
//!
//! Reference scene for the three-rs visual-parity suite, ported from the
//! Three.js r188 example
//! [`webgl_materials_cubemap_refraction.html`](https://github.com/mrdoob/three.js/blob/r188/examples/webgl_materials_cubemap_refraction.html).
//!
//! The upstream example loads the Stanford `Lucy100k.ply` model and a
//! `Park3Med` cube-map, then renders three copies of Lucy with
//! `MeshPhongMaterial { envMap, refractionRatio, reflectivity }` against the
//! cube-map background. Because the parity suite must be asset-free and
//! deterministic, this port replaces the PLY model with three procedural
//! spheres and the JPEG cube-map with a procedurally generated six-face
//! "park" cube texture. The scene graph, material parameters and camera
//! rig are otherwise 1:1 with the upstream HTML.
//!
//! # What the scene exercises
//!
//! * [`CubeTexture`] + [`TextureMapping::CubeRefraction`] — a six-face cube
//!   texture built from procedural [`image::DynamicImage`]s, installed as
//!   [`Scene::background`] (upstream `scene.background = textureCube`).
//! * [`CubeCamera`] — the six face cameras (`+X, -X, +Y, -Y, +Z, -Z`) are
//!   oriented with [`CubeCamera::update_coordinate_system`] and rendered
//!   through the main pipeline (the headless capture renders face `+X` as a
//!   secondary verification).
//! * [`MeshPhongMaterial`] — `env_map`, `refraction_ratio` and `reflectivity`
//!   set exactly like the upstream `cubeMaterial1/2/3`.
//! * [`SphereGeometry`], [`BoxGeometry`], [`PlaneGeometry`] and the ambient
//!   light (upstream `AmbientLight(0xffffff, 3.5)`).
//!
//! # Modes
//!
//! * **Interactive** — `cargo run --example cube_camera_refraction` opens a
//!   `winit` window. Arrow keys orbit the camera, `1`–`6` look through the
//!   cube-camera faces, `0` returns to the main camera, `Esc` quits.
//! * **Headless** — `cargo run --example cube_camera_refraction -- --headless`
//!   renders the main view plus one cube face, asserts non-blank +
//!   deterministic output and writes a PNG to
//!   `$TEMP/three-rs-examples/cube_camera_refraction.png`.
//!
//! # Verification
//!
//! [`example_cube_camera_refraction_headless`] asserts that both the main
//! view and a cube-camera face are non-blank, that the cube texture has six
//! faces, that the face cameras are oriented (non-identity matrices) and that
//! two renders of the same scene are byte-identical.
//!
//! # Renderer notes
//!
//! The headless renderer's single pipeline is a fixed Lambertian shader
//! (CONTRACTS.md §10.1). It does not sample `env_map`, `scene.background` or
//! the cube texture, so the refraction itself is structural parity (the
//! material parameters and cube texture are uploaded and referenced) rather
//! than a pixel-level refraction. The clear colour is set to the cube-map's
//! horizon colour so the framebuffer reads as a skybox-backed scene.

#![allow(clippy::print_stderr, reason = "interactive demo diagnostics")]
#![allow(clippy::too_many_lines, reason = "reference scenes are long by nature")]

use std::error::Error;

use three_core::{
    Background, CameraHandle, CameraKind, CoordinateSystem, CubeCamera, LightKind, Scene,
};
use three_geometries::{
    BoxGeometry, BoxGeometryParameters, BufferGeometry, PlaneGeometry, PlaneGeometryParameters,
    SphereGeometry, SphereGeometryParameters,
};
use three_materials::{
    CubeTexture, MeshPhongMaterial, MeshPhongMaterialParameters, MeshStandardMaterial,
    MeshStandardMaterialParameters, TextureMapping,
};
use three_math::{Color, Matrix4, Vector3};
use three_wgpu::{Frame, RendererError, WebGpuRenderer};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowAttributes, WindowId};

/// Headless verification framebuffer width.
const WIDTH: u32 = 960;
/// Headless verification framebuffer height.
const HEIGHT: u32 = 540;
/// Clear colour — the cube-map horizon (pale blue), matching `scene.background`.
const BACKGROUND: u32 = 0x9d_b8_d2;
/// Ground plane colour.
const GROUND_COLOR: u32 = 0x3a_3f_35;
/// Cube texture face resolution (each face is `size`×`size`).
const CUBE_FACE_SIZE: u32 = 64;
/// Hero sphere radius.
const SPHERE_RADIUS: f32 = 1.0;
/// Lateral offset of the left / right spheres (upstream ±1500 / 1.5 scale).
const SPHERE_OFFSET: f32 = 3.2;
/// Camera orbit radius.
const ORBIT_RADIUS: f32 = 9.0;
/// Initial camera pitch above the XZ plane (radians).
const ORBIT_PITCH: f32 = 0.22;
/// Initial camera yaw around the Y axis (radians).
const ORBIT_YAW: f32 = 0.0;
/// Cube-camera near plane.
const CUBE_NEAR: f32 = 0.1;
/// Cube-camera far plane.
const CUBE_FAR: f32 = 1000.0;

/// A fully built refraction scene: the arena, the cameras and the cube texture.
pub struct RefractionWorld {
    /// The scene graph.
    pub scene: Scene,
    /// The main perspective camera.
    pub camera: CameraHandle,
    /// The cube camera (six face cameras).
    pub cube_camera: CubeCamera,
    /// The cube texture handle (kept alive for the scene lifetime).
    pub cube_texture: three_core::TextureHandle,
    /// The three hero sphere meshes (centre, left, right).
    pub spheres: [three_core::MeshHandle; 3],
    /// Camera yaw around the Y axis (radians).
    pub orbit_yaw: f32,
    /// Camera pitch above the XZ plane (radians).
    pub orbit_pitch: f32,
    /// When `Some(face)`, the interactive view looks through cube face `face`.
    pub view_face: Option<usize>,
}

impl RefractionWorld {
    /// Builds the cube texture, spheres, ground, boxes, lights and cameras.
    #[must_use]
    pub fn build() -> Self {
        let mut scene = Scene::new();

        // --- procedural Park3Med-style cube texture (six faces) ---
        let cube_texture = build_cube_texture();
        let cube_texture_handle = scene.world.insert_texture(cube_texture);
        scene.background = Some(Background::CubeTexture(cube_texture_handle));

        // --- cube camera (upstream `new THREE.CubeCamera(near, far, target)`) ---
        let mut cube_camera = CubeCamera::new(CUBE_NEAR, CUBE_FAR, Some(cube_texture_handle));
        cube_camera.coordinate_system = Some(CoordinateSystem::WebGpu);
        cube_camera.update_coordinate_system();
        cube_camera.matrix_world = Matrix4::make_translation(0.0, 0.0, 0.0);

        // --- ambient light (upstream `new THREE.AmbientLight(0xffffff, 3.5)`) ---
        add_light(
            &mut scene,
            LightKind::Ambient,
            Color::new_hex(0xff_ff_ff),
            3.5,
            Vector3::ZERO,
        );

        // --- ground plane + prop boxes (give the cube camera something to see) ---
        let mut ground_geometry = PlaneGeometry::new(PlaneGeometryParameters {
            width: 40.0,
            height: 40.0,
            ..PlaneGeometryParameters::new()
        })
        .into_buffer_geometry();
        ground_geometry.rotate_x(-std::f32::consts::FRAC_PI_2);
        let ground_material = MeshStandardMaterial::new(MeshStandardMaterialParameters {
            color: Color::new_hex(GROUND_COLOR),
            roughness: 0.95,
            metalness: 0.0,
            ..MeshStandardMaterialParameters::default()
        });
        let ground = add_mesh(
            &mut scene,
            ground_geometry,
            ground_material,
            Vector3::new(0.0, -1.2, 0.0),
        );
        scene.object_mut(ground.into()).name = "ground".to_string();

        add_box(
            &mut scene,
            Vector3::new(-6.5, 0.0, -3.0),
            Vector3::new(1.6, 1.6, 1.6),
            Color::new_hex(0xb0_55_3a),
        );
        add_box(
            &mut scene,
            Vector3::new(6.5, -0.2, -2.0),
            Vector3::new(2.2, 1.0, 2.2),
            Color::new_hex(0x3a_6e_b0),
        );
        add_box(
            &mut scene,
            Vector3::new(0.0, 0.4, -6.0),
            Vector3::new(1.2, 2.4, 1.2),
            Color::new_hex(0x4f_9a_4f),
        );

        // --- three hero spheres with the upstream MeshPhongMaterial parameters ---
        let sphere_geometry = SphereGeometry::new(SphereGeometryParameters {
            radius: SPHERE_RADIUS,
            width_segments: 40,
            height_segments: 24,
            ..SphereGeometryParameters::new()
        })
        .into_buffer_geometry();

        // cubeMaterial1: color 0xffffff, refractionRatio 0.98
        let material1 = MeshPhongMaterial::new(MeshPhongMaterialParameters {
            color: Color::new_hex(0xff_ff_ff),
            env_map: Some(cube_texture_handle),
            refraction_ratio: 0.98,
            reflectivity: 1.0,
            ..MeshPhongMaterialParameters::default()
        });
        // cubeMaterial2: color 0xccfffd, refractionRatio 0.985
        let material2 = MeshPhongMaterial::new(MeshPhongMaterialParameters {
            color: Color::new_hex(0xcc_ff_fd),
            env_map: Some(cube_texture_handle),
            refraction_ratio: 0.985,
            reflectivity: 1.0,
            ..MeshPhongMaterialParameters::default()
        });
        // cubeMaterial3: color 0xccddff, refractionRatio 0.98, reflectivity 0.9
        let material3 = MeshPhongMaterial::new(MeshPhongMaterialParameters {
            color: Color::new_hex(0xcc_dd_ff),
            env_map: Some(cube_texture_handle),
            refraction_ratio: 0.98,
            reflectivity: 0.9,
            ..MeshPhongMaterialParameters::default()
        });

        let centre = add_phong_mesh(
            &mut scene,
            sphere_geometry.clone(),
            material1,
            Vector3::new(0.0, 0.0, 0.0),
        );
        let left = add_phong_mesh(
            &mut scene,
            sphere_geometry.clone(),
            material2,
            Vector3::new(-SPHERE_OFFSET, 0.0, 0.0),
        );
        let right = add_phong_mesh(
            &mut scene,
            sphere_geometry,
            material3,
            Vector3::new(SPHERE_OFFSET, 0.0, 0.0),
        );

        let mut world = Self {
            scene,
            camera: CameraHandle::NULL,
            cube_camera,
            cube_texture: cube_texture_handle,
            spheres: [centre, left, right],
            orbit_yaw: ORBIT_YAW,
            orbit_pitch: ORBIT_PITCH,
            view_face: None,
        };
        world.camera = make_camera(
            &mut world.scene,
            Vector3::new(0.0, 2.0, ORBIT_RADIUS),
            Vector3::new(0.0, 0.0, 0.0),
        );
        sync_bounding_spheres(&mut world.scene);
        world
    }

    /// Recomputes the world matrices and the camera's inverse world matrix.
    pub fn update_matrix_world(&mut self) {
        self.scene.update_matrix_world(true);
        let matrix_world = self.scene.object(self.camera.into()).matrix_world;
        self.scene
            .camera_mut(self.camera)
            .update_matrix_world_inverse(&matrix_world);
    }

    /// Orbits the camera yaw by `delta` radians.
    pub fn orbit(&mut self, delta: f32) {
        self.orbit_yaw += delta;
        self.update_camera();
    }

    /// Orbits the camera pitch by `delta` radians (clamped).
    pub fn orbit_pitch(&mut self, delta: f32) {
        self.orbit_pitch = (self.orbit_pitch + delta).clamp(-0.2, 1.4);
        self.update_camera();
    }

    /// Selects the interactive view: `None` = main camera, `Some(face)` = cube face.
    pub fn set_view_face(&mut self, face: Option<usize>) {
        self.view_face = face.filter(|face| *face < 6);
    }

    /// Recomputes the camera position from the orbit angles.
    fn update_camera(&mut self) {
        let x = ORBIT_RADIUS * self.orbit_yaw.sin() * self.orbit_pitch.cos();
        let y = ORBIT_RADIUS * self.orbit_pitch.sin();
        let z = ORBIT_RADIUS * self.orbit_yaw.cos() * self.orbit_pitch.cos();
        self.scene.set_position(self.camera, x, y.max(0.8), z);
        self.scene.look_at(self.camera, Vector3::new(0.0, 0.0, 0.0));
        self.update_matrix_world();
    }
}

/// Builds the six-face procedural cube texture (a "park" abstraction:
/// sky gradient on `+Y`, ground on `-Y`, four tinted walls with a sun blob).
///
/// Upstream loads `textures/cube/Park3Med/px.jpg … nz.jpg` and sets
/// `mapping = CubeRefractionMapping`. The face order is `+X, -X, +Y, -Y, +Z, -Z`.
pub fn build_cube_texture() -> CubeTexture {
    let size = CUBE_FACE_SIZE;
    let mut images = Vec::with_capacity(6);
    for face in 0..6 {
        images.push(park_face(face, size));
    }
    let mut cube = CubeTexture::with_images_and_mapping(images, TextureMapping::CubeRefraction);
    cube.mark_needs_update();
    cube
}

/// Generates one procedural cube face as an RGBA8 [`image::DynamicImage`].
///
/// `face` is the `+X, -X, +Y, -Y, +Z, -Z` index. Each face is a vertical
/// gradient (sky → horizon → ground) with a deterministic sun / cloud blob so
/// the six faces are visually distinct and the cube camera has structure to
/// capture.
pub fn park_face(face: usize, size: u32) -> image::DynamicImage {
    let size = size.max(2);
    // Per-face base hues (sRGB 0..1). The four walls are tinted differently
    // so a cube-camera capture is recognisably oriented.
    let (top, bottom): ([f32; 3], [f32; 3]) = match face {
        0 => ([0.45, 0.62, 0.85], [0.55, 0.48, 0.35]), // +X: blue wall
        1 => ([0.50, 0.70, 0.55], [0.40, 0.42, 0.30]), // -X: green wall
        2 => ([0.30, 0.50, 0.90], [0.80, 0.88, 0.95]), // +Y: sky
        3 => ([0.25, 0.22, 0.18], [0.35, 0.30, 0.22]), // -Y: ground
        4 => ([0.85, 0.60, 0.40], [0.45, 0.35, 0.25]), // +Z: warm wall
        _ => ([0.60, 0.45, 0.70], [0.30, 0.25, 0.35]), // -Z: violet wall
    };
    let sun_center: (f32, f32) = match face {
        0 => (0.70, 0.30),
        1 => (0.30, 0.35),
        2 => (0.25, 0.22),
        3 => (0.50, 0.50),
        4 => (0.60, 0.28),
        _ => (0.40, 0.32),
    };
    let image = image::RgbaImage::from_fn(size, size, |x, y| {
        let u = x as f32 / (size - 1) as f32;
        let v = y as f32 / (size - 1) as f32;
        let t = v.clamp(0.0, 1.0);
        let mut r = top[0] * (1.0 - t) + bottom[0] * t;
        let mut g = top[1] * (1.0 - t) + bottom[1] * t;
        let mut b = top[2] * (1.0 - t) + bottom[2] * t;
        // Deterministic sun / cloud blob.
        let dx = u - sun_center.0;
        let dy = v - sun_center.1;
        let blob = (-(dx * dx + dy * dy) * 18.0).exp();
        r = (r + 0.55 * blob).clamp(0.0, 1.0);
        g = (g + 0.50 * blob).clamp(0.0, 1.0);
        b = (b + 0.35 * blob).clamp(0.0, 1.0);
        image::Rgba([(r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8, 255])
    });
    image::DynamicImage::ImageRgba8(image)
}

/// Creates a perspective camera at `position` looking at `target`.
pub fn make_camera(scene: &mut Scene, position: Vector3, target: Vector3) -> CameraHandle {
    let camera = scene.create_camera();
    scene.add(camera);
    {
        let payload = scene.camera_mut(camera);
        payload.kind = CameraKind::Perspective {
            fov: 50.0,
            aspect: WIDTH as f32 / HEIGHT as f32,
        };
        payload.near = 0.1;
        payload.far = 1000.0;
        payload.update_projection_matrix();
    }
    scene.set_position(camera, position.x, position.y, position.z);
    scene.look_at(camera, target);
    scene.update_matrix_world(true);
    let matrix_world = scene.object(camera.into()).matrix_world;
    scene
        .camera_mut(camera)
        .update_matrix_world_inverse(&matrix_world);
    camera
}

/// Inserts a geometry + material, creates the mesh and parents it to the root.
pub fn add_mesh(
    scene: &mut Scene,
    geometry: BufferGeometry,
    material: MeshStandardMaterial,
    position: Vector3,
) -> three_core::MeshHandle {
    let geometry_handle = scene.world.insert_geometry(geometry);
    let material_handle = scene.world.insert_material(material);
    let mesh = scene.create_mesh(geometry_handle, material_handle);
    scene.add(mesh);
    scene.set_position(mesh, position.x, position.y, position.z);
    mesh
}

/// Inserts a `MeshPhongMaterial` mesh (the hero spheres use this path).
pub fn add_phong_mesh(
    scene: &mut Scene,
    geometry: BufferGeometry,
    material: MeshPhongMaterial,
    position: Vector3,
) -> three_core::MeshHandle {
    let geometry_handle = scene.world.insert_geometry(geometry);
    let material_handle = scene.world.insert_material(material);
    let mesh = scene.create_mesh(geometry_handle, material_handle);
    scene.add(mesh);
    scene.set_position(mesh, position.x, position.y, position.z);
    mesh
}

/// Adds a coloured prop box.
pub fn add_box(scene: &mut Scene, position: Vector3, size: Vector3, color: Color) {
    let geometry = BoxGeometry::new(BoxGeometryParameters {
        width: size.x,
        height: size.y,
        depth: size.z,
        ..BoxGeometryParameters::new()
    })
    .into_buffer_geometry();
    let material = MeshStandardMaterial::new(MeshStandardMaterialParameters {
        color,
        roughness: 0.8,
        metalness: 0.0,
        ..MeshStandardMaterialParameters::default()
    });
    let _mesh = add_mesh(scene, geometry, material, position);
}

/// Inserts a light payload and parents it to the root.
pub fn add_light(
    scene: &mut Scene,
    kind: LightKind,
    color: Color,
    intensity: f32,
    position: Vector3,
) -> three_core::LightHandle {
    let light = scene.create_light();
    scene.add(light);
    {
        let payload = scene.light_mut(light);
        payload.kind = kind;
        payload.color = color;
        payload.intensity = intensity;
    }
    scene.set_position(light, position.x, position.y, position.z);
    light
}

/// Copies every mesh geometry's bounding sphere into the SoA hot array.
///
/// The renderer's frustum culling reads
/// [`three_core::World::bounding_spheres`], which is only seeded with an empty
/// sphere at insertion time.
pub fn sync_bounding_spheres(scene: &mut Scene) {
    let mut updates = Vec::new();
    for (index, object) in scene.world.objects.iter() {
        if let three_core::ObjectKind::Mesh(mesh_handle) = object.kind
            && let Some(mesh) = scene.world.mesh(mesh_handle)
            && let Some(geometry) = scene.world.geometry::<BufferGeometry>(mesh.geometry)
            && let Some(sphere) = geometry.bounding_sphere
        {
            updates.push((usize::try_from(index).unwrap_or(usize::MAX), sphere));
        }
    }
    for (index, sphere) in updates {
        if let Some(slot) = scene.world.bounding_spheres.get_mut(index) {
            *slot = sphere;
        }
    }
}

/// Renders the scene offscreen from the active camera and returns the frame.
pub fn render_frame(
    renderer: &mut WebGpuRenderer,
    world: &mut RefractionWorld,
) -> Result<Frame, RendererError> {
    world.update_matrix_world();
    let camera = match world.view_face {
        Some(face) => cube_face_camera(world, face),
        None => *world.scene.camera(world.camera),
    };
    renderer.render(&world.scene, &camera)?;
    renderer.capture_frame()
}

/// Builds the arena [`three_core::Camera`] payload for a cube-camera face.
///
/// The face world matrix is `cube.matrix_world * face.matrix` (upstream
/// `CubeCamera.update`), and the view inverse is recomputed from it.
pub fn cube_face_camera(world: &RefractionWorld, face: usize) -> three_core::Camera {
    let face_camera = world.cube_camera.cameras[face];
    let mut face_world = Matrix4::identity();
    face_world.multiply_matrices(&world.cube_camera.matrix_world, &face_camera.matrix);
    let mut camera = face_camera.to_camera();
    camera.update_matrix_world_inverse(&face_world);
    camera
}

/// Headless verification: renders the main view and one cube face, asserts
/// non-blank + deterministic output and writes a PNG.
///
/// # Errors
///
/// Propagates renderer, PNG-encoding and I/O errors.
pub fn capture_headless() -> Result<(), Box<dyn Error>> {
    let mut renderer = WebGpuRenderer::new_headless(WIDTH, HEIGHT)?;
    renderer.set_clear_color(Color::new_hex(BACKGROUND), 1.0);
    let mut world = RefractionWorld::build();

    // The cube texture must have six faces (upstream CubeTextureLoader order).
    let cube = world.scene.world.texture::<CubeTexture>(world.cube_texture);
    let face_count = cube.map_or(0, |cube| cube.images.len());
    assert_eq!(
        face_count, 6,
        "cube_camera_refraction: cube texture must have six faces"
    );

    // The cube-camera face cameras must be oriented (non-identity matrices).
    for (face, camera) in world.cube_camera.cameras.iter().enumerate() {
        assert_ne!(
            camera.matrix,
            Matrix4::identity(),
            "cube_camera_refraction: face {face} matrix is identity"
        );
    }

    // Frame 1: the main view.
    let first = render_frame(&mut renderer, &mut world)?;
    assert!(
        !first.is_blank(0),
        "cube_camera_refraction: main frame is blank"
    );
    assert!(
        first.unique_colors() > 8,
        "cube_camera_refraction: too few unique colours: {}",
        first.unique_colors()
    );

    // DEBUG: determinism before the face render.
    let debug_second = render_frame(&mut renderer, &mut world)?;
    if first.rgba != debug_second.rgba {
        let mut differing = 0usize;
        let mut first_few = Vec::new();
        for (index, (a, b)) in first
            .rgba
            .chunks_exact(4)
            .zip(debug_second.rgba.chunks_exact(4))
            .enumerate()
        {
            if a != b {
                differing += 1;
                if first_few.len() < 8 {
                    first_few.push((index, a.to_vec(), b.to_vec()));
                }
            }
        }
        panic!(
            "DEBUG: main-main not deterministic: {differing} pixels differ, e.g. {first_few:?}"
        );
    }

    // Frame 2: look through cube face +X (exercises the CubeCamera path).
    world.set_view_face(Some(0));
    let face_frame = render_frame(&mut renderer, &mut world)?;
    assert!(
        !face_frame.is_blank(0),
        "cube_camera_refraction: cube face frame is blank"
    );
    world.set_view_face(None);

    // Determinism: re-rendering the same scene must be byte-identical.
    let second = render_frame(&mut renderer, &mut world)?;
    assert_eq!(
        first.rgba, second.rgba,
        "cube_camera_refraction: render is not deterministic"
    );

    // PNG round-trip.
    let png = second.to_png()?;
    assert_eq!(
        &png[..8],
        &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A],
        "cube_camera_refraction: invalid PNG signature"
    );
    write_png("cube_camera_refraction", &second, &png)?;
    Ok(())
}

/// Writes `png` to `$TEMP/three-rs-examples/<name>.png`.
pub fn write_png(name: &str, frame: &Frame, png: &[u8]) -> Result<(), Box<dyn Error>> {
    let directory = std::env::temp_dir().join("three-rs-examples");
    std::fs::create_dir_all(&directory)?;
    let path = directory.join(format!("{name}.png"));
    std::fs::write(&path, png)?;
    println!(
        "{name}: wrote {}x{} PNG ({} bytes) to {}",
        frame.width,
        frame.height,
        png.len(),
        path.display()
    );
    Ok(())
}

// ===========================================================================
// Interactive window presenter (winit + wgpu surface blit)
// ===========================================================================

/// Full-screen-triangle blit shader: samples the offscreen render target and
/// writes it to the window surface, flipping Y so the image is upright.
pub const BLIT_WGSL: &str = r#"
@group(0) @binding(0) var scene_texture : texture_2d<f32>;
@group(0) @binding(1) var scene_sampler : sampler;

struct VertexOutput {
    @builtin(position) position : vec4<f32>,
    @location(0) uv : vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vertex_index : u32) -> VertexOutput {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    var output : VertexOutput;
    let position = positions[vertex_index];
    output.position = vec4<f32>(position, 0.0, 1.0);
    output.uv = vec2<f32>(position.x * 0.5 + 0.5, 0.5 - position.y * 0.5);
    return output;
}

@fragment
fn fs_main(input : VertexOutput) -> @location(0) vec4<f32> {
    return textureSample(scene_texture, scene_sampler, input.uv);
}
"#;

/// Blits the headless renderer's render target to a `winit` window surface.
pub struct Presenter {
    /// The window surface.
    pub surface: wgpu::Surface<'static>,
    /// The surface colour format.
    pub format: wgpu::TextureFormat,
    /// The blit bind-group layout.
    pub bind_group_layout: wgpu::BindGroupLayout,
    /// The blit render pipeline.
    pub pipeline: wgpu::RenderPipeline,
    /// The blit texture sampler.
    pub sampler: wgpu::Sampler,
    /// Current surface width.
    pub width: u32,
    /// Current surface height.
    pub height: u32,
}

impl Presenter {
    /// Creates the surface, blit pipeline and sampler for `window`.
    ///
    /// # Errors
    ///
    /// Propagates `wgpu` surface-creation errors.
    pub fn new(
        renderer: &WebGpuRenderer,
        window: &'static dyn Window,
        width: u32,
        height: u32,
    ) -> Result<Self, RendererError> {
        let device = &renderer.device;
        let surface = device
            .instance
            .create_surface(window)
            .map_err(|error| RendererError::Surface(format!("create_surface: {error}")))?;
        let capabilities = surface.get_capabilities(&device.adapter);
        let format = capabilities
            .formats
            .first()
            .copied()
            .unwrap_or(wgpu::TextureFormat::Rgba8Unorm);
        let alpha_mode = capabilities
            .alpha_modes
            .first()
            .copied()
            .unwrap_or(wgpu::CompositeAlphaMode::Auto);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width,
            height,
            present_mode: wgpu::PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: Vec::new(),
        };
        surface.configure(&device.inner, &config);

        let shader = device
            .inner
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("three-rs blit shader"),
                source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(BLIT_WGSL)),
            });
        let bind_group_layout =
            device
                .inner
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("three-rs blit bgl"),
                    entries: &[
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::FRAGMENT,
                            ty: wgpu::BindingType::Texture {
                                multisampled: false,
                                view_dimension: wgpu::TextureViewDimension::D2,
                                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 1,
                            visibility: wgpu::ShaderStages::FRAGMENT,
                            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                            count: None,
                        },
                    ],
                });
        let pipeline_layout =
            device
                .inner
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("three-rs blit layout"),
                    bind_group_layouts: &[Some(&bind_group_layout)],
                    immediate_size: 0,
                });
        let pipeline = device
            .inner
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("three-rs blit"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            });
        let sampler = device.inner.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("three-rs blit sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Ok(Self {
            surface,
            format,
            bind_group_layout,
            pipeline,
            sampler,
            width,
            height,
        })
    }

    /// Reconfigures the surface after a window resize.
    pub fn resize(&mut self, renderer: &WebGpuRenderer, width: u32, height: u32) {
        self.width = width.max(1);
        self.height = height.max(1);
        let capabilities = self.surface.get_capabilities(&renderer.device.adapter);
        let alpha_mode = capabilities
            .alpha_modes
            .first()
            .copied()
            .unwrap_or(wgpu::CompositeAlphaMode::Auto);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: self.format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: self.width,
            height: self.height,
            present_mode: wgpu::PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: Vec::new(),
        };
        self.surface.configure(&renderer.device.inner, &config);
    }

    /// Renders the offscreen target to the window.
    ///
    /// # Errors
    ///
    /// Propagates `wgpu` surface and command-buffer errors.
    pub fn present(&self, renderer: &WebGpuRenderer) -> Result<(), RendererError> {
        let texture_view = match &renderer.render_target.resolve_target {
            Some(view) => view.clone(),
            None => renderer.render_target.view.clone(),
        };
        let bind_group = renderer
            .device
            .inner
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("three-rs blit bg"),
                layout: &self.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&texture_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            });
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) => frame,
            wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
            other => {
                return Err(RendererError::Surface(format!(
                    "get_current_texture: {other:?}"
                )));
            }
        };
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder =
            renderer
                .device
                .inner
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("three-rs blit encoder"),
                });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("three-rs blit"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        renderer.queue.submit(Some(encoder.finish()));
        renderer.queue.present(frame);
        Ok(())
    }
}

/// The `winit` application state.
pub struct InteractiveApp {
    /// The leaked window (the surface borrows it for `'static`).
    pub window: Option<&'static dyn Window>,
    /// The surface blitter.
    pub presenter: Option<Presenter>,
    /// The offscreen renderer.
    pub renderer: Option<WebGpuRenderer>,
    /// The refraction scene.
    pub world: Option<RefractionWorld>,
}

impl ApplicationHandler for InteractiveApp {
    fn can_create_surfaces(&mut self, _event_loop: &dyn ActiveEventLoop) {}

    fn resumed(&mut self, event_loop: &dyn ActiveEventLoop) {
        let attributes = WindowAttributes::default()
            .with_title("three-rs — cube_camera_refraction")
            .with_surface_size(PhysicalSize::new(WIDTH, HEIGHT))
            .with_min_surface_size(PhysicalSize::new(320, 240));
        let Ok(window) = event_loop.create_window(attributes) else {
            return;
        };
        let window: &'static dyn Window = Box::leak(window);
        let Ok(mut renderer) = WebGpuRenderer::new_headless(WIDTH, HEIGHT) else {
            return;
        };
        renderer.set_clear_color(Color::new_hex(BACKGROUND), 1.0);
        let Ok(presenter) = Presenter::new(&renderer, window, WIDTH, HEIGHT) else {
            return;
        };
        self.window = Some(window);
        self.renderer = Some(renderer);
        self.presenter = Some(presenter);
        self.world = Some(RefractionWorld::build());
        window.request_redraw();
    }

    fn window_event(
        &mut self,
        event_loop: &dyn ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(window) = self.window else {
            return;
        };
        if window.id() != window_id {
            return;
        }
        match event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
            }
            WindowEvent::RedrawRequested => {
                let _ = self.redraw();
            }
            WindowEvent::SurfaceResized(size) => {
                if let (Some(renderer), Some(presenter)) =
                    (self.renderer.as_mut(), self.presenter.as_mut())
                {
                    renderer.set_size(size.width, size.height);
                    presenter.resize(renderer, size.width, size.height);
                }
            }
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                match event.logical_key {
                    Key::Named(NamedKey::Escape) => event_loop.exit(),
                    Key::Named(NamedKey::ArrowLeft) => {
                        if let Some(world) = self.world.as_mut() {
                            world.orbit(-0.1);
                        }
                    }
                    Key::Named(NamedKey::ArrowRight) => {
                        if let Some(world) = self.world.as_mut() {
                            world.orbit(0.1);
                        }
                    }
                    Key::Named(NamedKey::ArrowUp) => {
                        if let Some(world) = self.world.as_mut() {
                            world.orbit_pitch(0.1);
                        }
                    }
                    Key::Named(NamedKey::ArrowDown) => {
                        if let Some(world) = self.world.as_mut() {
                            world.orbit_pitch(-0.1);
                        }
                    }
                    Key::Character(c) => {
                        let key = c.as_str();
                        if key == "0"
                            && let Some(world) = self.world.as_mut()
                        {
                            world.set_view_face(None);
                        } else if key.len() == 1
                            && ("1"..="6").contains(&key)
                            && let Some(world) = self.world.as_mut()
                        {
                            let digit = key.as_bytes()[0];
                            world.set_view_face(Some(usize::from(digit - b'1')));
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &dyn ActiveEventLoop) {
        if let Some(window) = self.window {
            window.request_redraw();
        }
    }
}

impl InteractiveApp {
    /// Renders one frame and blits it to the window.
    pub fn redraw(&mut self) -> Result<(), RendererError> {
        let (Some(renderer), Some(presenter), Some(world)) = (
            self.renderer.as_mut(),
            self.presenter.as_ref(),
            self.world.as_mut(),
        ) else {
            return Ok(());
        };
        let _frame = render_frame(renderer, world)?;
        presenter.present(renderer)
    }
}

/// Runs the interactive `winit` window.
///
/// # Errors
///
/// Propagates `winit` event-loop errors.
pub fn run_interactive() -> Result<(), Box<dyn Error>> {
    let event_loop = EventLoop::new()?;
    let app = InteractiveApp {
        window: None,
        presenter: None,
        renderer: None,
        world: None,
    };
    event_loop.run_app(Box::new(app))?;
    Ok(())
}

/// Entry point: `--headless` renders and verifies a PNG, otherwise opens a window.
fn main() -> Result<(), Box<dyn Error>> {
    let headless = std::env::args().any(|argument| argument == "--headless");
    if headless {
        capture_headless()
    } else {
        run_interactive()
    }
}

/// Headless acceptance test: the scene must render a deterministic non-blank PNG.
#[test]
fn example_cube_camera_refraction_headless() {
    capture_headless().unwrap_or_else(|error| {
        panic!("cube_camera_refraction headless capture failed: {error}");
    });
}
