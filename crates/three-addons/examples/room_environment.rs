//! `room_environment` — `RoomEnvironment` image-based-lighting reference scene.
//!
//! Reference scene for the three-rs visual-parity suite, ported from the
//! Three.js r188 example
//! [`webgl_materials_envmaps_exr.html`](https://github.com/mrdoob/three.js/blob/r188/examples/webgl_materials_envmaps_exr.html)
//! together with its environment generator
//! [`examples/jsm/environments/RoomEnvironment.js`](https://github.com/mrdoob/three.js/blob/r188/examples/jsm/environments/RoomEnvironment.js).
//!
//! The upstream example loads a PIZ-compressed EXR equirectangular map,
//! prefilters it with `PMREMGenerator.fromEquirectangular`, and renders a
//! metal `TorusKnotGeometry` plus a ground plane against it. The environment
//! generator used by the three.js test suite is `RoomEnvironment`: a box room
//! with six prop boxes, six emissive area-light panels and a point light.
//!
//! Because the parity suite must be asset-free and deterministic, this port
//! builds the `RoomEnvironment` procedurally (1:1 upstream transforms) and
//! installs a small procedural equirectangular [`DataTexture`] as
//! [`Scene::environment`]. The EXR/PMREM prefilter is nominal in v0.2.0 (the
//! fixed Lambertian shader does not sample the environment); the scene graph,
//! material parameters and light rig are otherwise 1:1.
//!
//! # What the scene exercises
//!
//! * **`RoomEnvironment`** — the upstream room box (rendered as six
//!   inward-facing planes because the headless pipeline culls back faces),
//!   six prop boxes with the exact upstream position / rotation / scale, six
//!   emissive light panels and the upstream `PointLight(0xffffff, 900, 28, 2)`.
//! * [`TorusKnotGeometry`] + [`MeshStandardMaterial`] — the metal hero object
//!   from the EXR example (`metalness` / `roughness` / `env_map_intensity`).
//! * [`DataTexture`] + [`Scene::environment`] — a procedural equirectangular
//!   IBL source (structural parity with `PMREMGenerator.fromEquirectangular`).
//! * [`PlaneGeometry`], [`BoxGeometry`], [`PointLight`] and the ambient /
//!   directional fill lights.
//!
//! # Modes
//!
//! * **Interactive** — `cargo run --example room_environment` opens a `winit`
//!   window. Arrow keys orbit the camera, `r` resets the view, the torus knot
//!   rotates slowly, `Esc` quits.
//! * **Headless** — `cargo run --example room_environment -- --headless`
//!   renders the scene at a fixed animation time, asserts non-blank +
//!   deterministic output and writes a PNG to
//!   `$TEMP/three-rs-examples/room_environment.png`.
//!
//! # Verification
//!
//! [`example_room_environment_headless`] asserts that the framebuffer is
//! non-blank, that the room group carries the upstream name and Y offset,
//! that the six prop boxes and six light panels exist, that the torus knot
//! geometry is indexed, and that two renders of the same scene are
//! byte-identical.
//!
//! # Renderer notes
//!
//! The headless renderer's single pipeline is a fixed Lambertian shader
//! (CONTRACTS.md §10.1) with back-face culling. The upstream room uses
//! `MeshStandardMaterial({ side: BackSide })`; because the pipeline culls
//! back faces unconditionally, the room is built from six inward-facing
//! planes (the same interior surface, front-face winding) so the interior is
//! visible. Emissive panel intensity is baked into the panel colour because
//! the fixed shader does not read `emissive`.

#![allow(clippy::print_stderr, reason = "interactive demo diagnostics")]
#![allow(clippy::too_many_lines, reason = "reference scenes are long by nature")]

use std::error::Error;
use std::time::{Duration, Instant};

use three_core::{Background, CameraHandle, CameraKind, LightKind, ObjectHandle, Scene};
use three_geometries::{
    BoxGeometry, BoxGeometryParameters, BufferGeometry, PlaneGeometry, PlaneGeometryParameters,
    TorusKnotGeometry, TorusKnotParameters,
};
use three_materials::{
    DataTexture, MeshBasicMaterial, MeshBasicMaterialParameters, MeshStandardMaterial,
    MeshStandardMaterialParameters, PixelFormat, PixelType, TextureFilter, Wrapping,
};
use three_math::{Color, Euler, EulerOrder, Vector3};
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
/// Background / clear colour (deep charcoal).
const BACKGROUND: u32 = 0x14_14_1c;
/// Room wall colour (light warm gray).
const WALL_COLOR: u32 = 0x8a_8a_92;
/// Room floor colour (dark gray).
const FLOOR_COLOR: u32 = 0x3c_3c_44;
/// Prop box colours (upstream uses a single white box material; the parity
/// scene tints them so the six boxes are distinguishable).
const BOX_COLORS: [u32; 6] = [
    0xb0_55_3a, 0x3a_6e_b0, 0x4f_9a_4f, 0xb0_9a_3a, 0x7a_4f_b0, 0x4f_b0_a8,
];
/// Light panel colour (emissive white, intensity baked in).
const PANEL_COLOR: u32 = 0xff_ff_ff;
/// Torus knot hero colour (brushed metal).
const TORUS_COLOR: u32 = 0xc0_c0_d0;
/// Upstream `RoomEnvironment` scene position.y offset.
const ROOM_GROUP_Y: f32 = -3.5;
/// Upstream room box centre (group-local).
const ROOM_CENTER: [f32; 3] = [-0.757, 13.219, 0.717];
/// Upstream room box scale (group-local).
const ROOM_SCALE: [f32; 3] = [31.713, 28.305, 28.591];
/// Upstream `PointLight` position (group-local).
const MAIN_LIGHT_POS: [f32; 3] = [0.418, 16.199, 0.300];
/// Upstream `PointLight` intensity. The upstream `distance = 28` / `decay = 2`
/// are nominal: the arena [`three_core::Light`] payload carries no distance /
/// decay fields and the fixed shader does not evaluate point-light falloff.
const MAIN_LIGHT_INTENSITY: f32 = 900.0;
/// Camera orbit radius.
const ORBIT_RADIUS: f32 = 13.0;
/// Initial camera pitch above the XZ plane (radians).
const ORBIT_PITCH: f32 = 0.18;
/// Initial camera yaw around the Y axis (radians).
const ORBIT_YAW: f32 = 0.0;
/// Orbit target (the torus knot).
const ORBIT_TARGET: [f32; 3] = [0.0, 2.5, 0.0];
/// Deterministic animation time used by the headless verification.
const FIXED_TIME: f32 = 0.0;

/// The six upstream prop boxes: `(position, rotation_y, scale)` (group-local).
const BOXES: [([f32; 3], f32, [f32; 3]); 6] = [
    ([-10.906, 2.009, 1.846], -0.195, [2.328, 7.905, 4.651]),
    ([-5.607, -0.754, -0.758], 0.994, [1.970, 1.534, 3.955]),
    ([6.167, 0.857, 7.803], 0.561, [3.927, 6.285, 3.687]),
    ([-2.017, 0.018, 6.124], 0.333, [2.002, 4.566, 2.064]),
    ([2.291, -0.756, -2.621], -0.286, [1.546, 1.552, 1.496]),
    ([-2.193, -0.369, -5.547], 0.516, [3.875, 3.487, 2.986]),
];

/// The six upstream emissive light panels: `(position, scale, intensity)`
/// (group-local).
const PANELS: [([f32; 3], [f32; 3], f32); 6] = [
    ([-16.116, 14.370, 8.208], [0.1, 2.428, 2.739], 50.0),
    ([-16.109, 18.021, -8.207], [0.1, 2.425, 2.751], 50.0),
    ([14.904, 12.198, -1.832], [0.15, 4.265, 6.331], 17.0),
    ([-0.462, 8.890, 14.520], [4.38, 5.441, 0.088], 43.0),
    ([3.235, 11.486, -12.541], [2.5, 2.0, 0.1], 20.0),
    ([0.0, 20.0, 0.0], [1.0, 0.1, 1.0], 100.0),
];

/// A fully built room-environment scene: the arena, the cameras and handles.
pub struct RoomWorld {
    /// The scene graph.
    pub scene: Scene,
    /// The perspective camera.
    pub camera: CameraHandle,
    /// The `RoomEnvironment` group (upstream `position.y = -3.5`).
    pub room: ObjectHandle,
    /// The torus-knot hero mesh.
    pub torus: three_core::MeshHandle,
    /// The six prop boxes (upstream `InstancedMesh` count 6).
    pub boxes: Vec<three_core::MeshHandle>,
    /// The six light panels.
    pub panels: Vec<three_core::MeshHandle>,
    /// Camera yaw around the Y axis (radians).
    pub orbit_yaw: f32,
    /// Camera pitch above the XZ plane (radians).
    pub orbit_pitch: f32,
    /// Animation time (interactive only; headless uses [`FIXED_TIME`]).
    pub time: f32,
}

impl RoomWorld {
    /// Builds the room environment, torus knot, lights and camera.
    #[must_use]
    pub fn build() -> Self {
        let mut scene = Scene::new();
        scene.background = Some(Background::Color(Color::new_hex(BACKGROUND)));

        // IBL source (structural parity with PMREMGenerator.fromEquirectangular).
        let environment = build_environment(&mut scene);
        scene.environment = Some(environment);

        // The RoomEnvironment group (upstream `this.position.y = -3.5`).
        let room = scene.create_group();
        scene.add(room);
        scene.set_position(room, 0.0, ROOM_GROUP_Y, 0.0);
        scene.object_mut(room).name = "RoomEnvironment".to_string();

        // Room interior: six inward-facing planes (the upstream BackSide box).
        build_room_walls(&mut scene, room);
        // Six prop boxes (upstream InstancedMesh).
        let boxes = build_prop_boxes(&mut scene, room);
        // Six emissive light panels.
        let panels = build_light_panels(&mut scene, room);
        // Upstream PointLight(0xffffff, 900, 28, 2).
        add_light_to(
            &mut scene,
            room,
            LightKind::Point,
            Color::new_hex(0xff_ff_ff),
            MAIN_LIGHT_INTENSITY,
            Vector3::new(MAIN_LIGHT_POS[0], MAIN_LIGHT_POS[1], MAIN_LIGHT_POS[2]),
        );

        // Torus-knot hero (the EXR example's metal torusMesh).
        let torus = build_torus_knot(&mut scene);

        // Fill lights (the fixed shader is directional + ambient).
        add_light(
            &mut scene,
            LightKind::Ambient,
            Color::new_hex(0xff_ff_ff),
            0.5,
            Vector3::ZERO,
        );
        add_light(
            &mut scene,
            LightKind::Directional,
            Color::new_hex(0xff_f2_e0),
            1.0,
            Vector3::new(5.0, 10.0, 7.0),
        );

        let mut world = Self {
            scene,
            camera: CameraHandle::NULL,
            room,
            torus,
            boxes,
            panels,
            orbit_yaw: ORBIT_YAW,
            orbit_pitch: ORBIT_PITCH,
            time: FIXED_TIME,
        };
        world.camera = make_camera(
            &mut world.scene,
            Vector3::new(0.0, 5.0, ORBIT_RADIUS),
            Vector3::new(ORBIT_TARGET[0], ORBIT_TARGET[1], ORBIT_TARGET[2]),
        );
        sync_bounding_spheres(&mut world.scene);
        world
    }

    /// Sets the deterministic animation time (rotates the torus knot).
    pub fn set_time(&mut self, time: f32) {
        self.time = time;
        let angle = time * 0.4;
        self.scene
            .object_mut(self.torus.into())
            .set_rotation_from_euler(&Euler::new(angle * 0.5, angle, 0.0, EulerOrder::XYZ));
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

    /// Resets the camera to the default pose.
    pub fn reset_view(&mut self) {
        self.orbit_yaw = ORBIT_YAW;
        self.orbit_pitch = ORBIT_PITCH;
        self.update_camera();
    }

    /// Recomputes the camera position from the orbit angles.
    fn update_camera(&mut self) {
        let x = ORBIT_RADIUS * self.orbit_yaw.sin() * self.orbit_pitch.cos();
        let y = ORBIT_RADIUS * self.orbit_pitch.sin();
        let z = ORBIT_RADIUS * self.orbit_yaw.cos() * self.orbit_pitch.cos();
        self.scene.set_position(self.camera, x, y + 5.0, z);
        self.scene.look_at(
            self.camera,
            Vector3::new(ORBIT_TARGET[0], ORBIT_TARGET[1], ORBIT_TARGET[2]),
        );
        self.update_matrix_world();
    }
}

/// Builds the procedural equirectangular environment texture (sky gradient +
/// sun) and inserts it into the scene world.
///
/// Structural parity with `PMREMGenerator.fromEquirectangular(texture)`: the
/// texture is uploaded and referenced by [`Scene::environment`]; the fixed
/// Lambertian shader does not sample it.
pub fn build_environment(scene: &mut Scene) -> three_core::TextureHandle {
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

/// Builds the six inward-facing room walls from the upstream box centre /
/// scale. The upstream uses a single `BoxGeometry` with
/// `MeshStandardMaterial({ side: BackSide })`; the headless pipeline culls
/// back faces, so each wall is a front-facing plane pointing into the room.
pub fn build_room_walls(scene: &mut Scene, room: ObjectHandle) {
    let half = [
        ROOM_SCALE[0] * 0.5,
        ROOM_SCALE[1] * 0.5,
        ROOM_SCALE[2] * 0.5,
    ];
    let center = Vector3::new(ROOM_CENTER[0], ROOM_CENTER[1], ROOM_CENTER[2]);
    let x_min = center.x - half[0];
    let x_max = center.x + half[0];
    let y_min = center.y - half[1];
    let y_max = center.y + half[1];
    let z_min = center.z - half[2];
    let z_max = center.z + half[2];

    let wall = |scene: &mut Scene,
                center: Vector3,
                width: f32,
                height: f32,
                rotation: [f32; 3],
                color: Color| {
        let mut geometry = PlaneGeometry::new(PlaneGeometryParameters {
            width,
            height,
            ..PlaneGeometryParameters::new()
        })
        .into_buffer_geometry();
        geometry.rotate_x(rotation[0]);
        geometry.rotate_y(rotation[1]);
        geometry.rotate_z(rotation[2]);
        let material = MeshStandardMaterial::new(MeshStandardMaterialParameters {
            color,
            roughness: 0.95,
            metalness: 0.0,
            ..MeshStandardMaterialParameters::default()
        });
        let geometry_handle = scene.world.insert_geometry(geometry);
        let material_handle = scene.world.insert_material(material);
        let mesh = scene.create_mesh(geometry_handle, material_handle);
        scene.add_child(room, mesh);
        scene.set_position(mesh, center.x, center.y, center.z);
        mesh
    };

    let pi = std::f32::consts::PI;
    // +X wall (faces -X).
    wall(
        scene,
        Vector3::new(x_max, center.y, center.z),
        ROOM_SCALE[2],
        ROOM_SCALE[1],
        [0.0, -pi / 2.0, 0.0],
        Color::new_hex(WALL_COLOR),
    );
    // -X wall (faces +X).
    wall(
        scene,
        Vector3::new(x_min, center.y, center.z),
        ROOM_SCALE[2],
        ROOM_SCALE[1],
        [0.0, pi / 2.0, 0.0],
        Color::new_hex(WALL_COLOR),
    );
    // +Y ceiling (faces -Y).
    wall(
        scene,
        Vector3::new(center.x, y_max, center.z),
        ROOM_SCALE[0],
        ROOM_SCALE[2],
        [pi / 2.0, 0.0, 0.0],
        Color::new_hex(WALL_COLOR),
    );
    // -Y floor (faces +Y).
    wall(
        scene,
        Vector3::new(center.x, y_min, center.z),
        ROOM_SCALE[0],
        ROOM_SCALE[2],
        [-pi / 2.0, 0.0, 0.0],
        Color::new_hex(FLOOR_COLOR),
    );
    // +Z wall (faces -Z).
    wall(
        scene,
        Vector3::new(center.x, center.y, z_max),
        ROOM_SCALE[0],
        ROOM_SCALE[1],
        [0.0, pi, 0.0],
        Color::new_hex(WALL_COLOR),
    );
    // -Z wall (faces +Z).
    wall(
        scene,
        Vector3::new(center.x, center.y, z_min),
        ROOM_SCALE[0],
        ROOM_SCALE[1],
        [0.0, 0.0, 0.0],
        Color::new_hex(WALL_COLOR),
    );
}

/// Builds the six upstream prop boxes (a unit `BoxGeometry` per box, scaled
/// and rotated exactly like the upstream `InstancedMesh` matrices).
pub fn build_prop_boxes(scene: &mut Scene, room: ObjectHandle) -> Vec<three_core::MeshHandle> {
    let geometry = BoxGeometry::new(BoxGeometryParameters::new()).into_buffer_geometry();
    let geometry_handle = scene.world.insert_geometry(geometry);
    BOXES
        .iter()
        .enumerate()
        .map(|(index, (position, rotation_y, scale))| {
            let material = MeshStandardMaterial::new(MeshStandardMaterialParameters {
                color: Color::new_hex(BOX_COLORS[index]),
                roughness: 0.7,
                metalness: 0.0,
                ..MeshStandardMaterialParameters::default()
            });
            let material_handle = scene.world.insert_material(material);
            let mesh = scene.create_mesh(geometry_handle, material_handle);
            scene.add_child(room, mesh);
            scene.set_position(mesh, position[0], position[1], position[2]);
            scene.set_scale(mesh, scale[0], scale[1], scale[2]);
            scene
                .object_mut(mesh.into())
                .set_rotation_from_euler(&Euler::new(0.0, *rotation_y, 0.0, EulerOrder::XYZ));
            mesh
        })
        .collect()
}

/// Builds the six upstream emissive light panels (thin boxes). The upstream
/// uses `MeshLambertMaterial({ color: 0x000000, emissive: 0xffffff,
/// emissiveIntensity })`; the fixed shader ignores `emissive`, so the
/// intensity is baked into a bright `MeshBasicMaterial` colour.
pub fn build_light_panels(scene: &mut Scene, room: ObjectHandle) -> Vec<three_core::MeshHandle> {
    let geometry = BoxGeometry::new(BoxGeometryParameters::new()).into_buffer_geometry();
    let geometry_handle = scene.world.insert_geometry(geometry);
    PANELS
        .iter()
        .map(|(position, scale, intensity)| {
            let brightness = (intensity / 100.0).clamp(0.25, 1.0);
            let base = Color::new_hex(PANEL_COLOR);
            let material = MeshBasicMaterial::new(MeshBasicMaterialParameters {
                color: Color::new_rgb(
                    base.r * brightness,
                    base.g * brightness,
                    base.b * brightness,
                ),
                ..MeshBasicMaterialParameters::default()
            });
            let material_handle = scene.world.insert_material(material);
            let mesh = scene.create_mesh(geometry_handle, material_handle);
            scene.add_child(room, mesh);
            scene.set_position(mesh, position[0], position[1], position[2]);
            scene.set_scale(mesh, scale[0], scale[1], scale[2]);
            mesh
        })
        .collect()
}

/// Builds the torus-knot hero (the EXR example's `TorusKnotGeometry(18, 8,
/// 150, 20)` + `MeshStandardMaterial({ metalness, roughness, envMapIntensity })`).
pub fn build_torus_knot(scene: &mut Scene) -> three_core::MeshHandle {
    // TorusKnotGeometry does not compute its bounds in the constructor (unlike
    // Box / Plane / Sphere), and the renderer's frustum culling reads them.
    let mut geometry = TorusKnotGeometry::new(TorusKnotParameters {
        radius: 2.0,
        tube: 0.6,
        tubular_segments: 128,
        radial_segments: 24,
        p: 2.0,
        q: 3.0,
    })
    .into_buffer_geometry();
    geometry.compute_bounding_sphere();
    let material = MeshStandardMaterial::new(MeshStandardMaterialParameters {
        color: Color::new_hex(TORUS_COLOR),
        metalness: 0.9,
        roughness: 0.2,
        env_map_intensity: 1.0,
        ..MeshStandardMaterialParameters::default()
    });
    let geometry_handle = scene.world.insert_geometry(geometry);
    let material_handle = scene.world.insert_material(material);
    let mesh = scene.create_mesh(geometry_handle, material_handle);
    scene.add(mesh);
    scene.set_position(mesh, ORBIT_TARGET[0], ORBIT_TARGET[1], ORBIT_TARGET[2]);
    mesh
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

/// Inserts a light payload parented to `parent`.
pub fn add_light_to(
    scene: &mut Scene,
    parent: ObjectHandle,
    kind: LightKind,
    color: Color,
    intensity: f32,
    position: Vector3,
) -> three_core::LightHandle {
    let light = scene.create_light();
    scene.add_child(parent, light);
    {
        let payload = scene.light_mut(light);
        payload.kind = kind;
        payload.color = color;
        payload.intensity = intensity;
    }
    scene.set_position(light, position.x, position.y, position.z);
    light
}

/// Inserts a light payload parented to the scene root.
pub fn add_light(
    scene: &mut Scene,
    kind: LightKind,
    color: Color,
    intensity: f32,
    position: Vector3,
) -> three_core::LightHandle {
    let root = scene.root();
    add_light_to(scene, root, kind, color, intensity, position)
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

/// Renders the scene offscreen and returns the frame.
pub fn render_frame(
    renderer: &mut WebGpuRenderer,
    world: &mut RoomWorld,
) -> Result<Frame, RendererError> {
    world.update_matrix_world();
    let camera = world.scene.camera(world.camera);
    renderer.render(&world.scene, camera)?;
    renderer.capture_frame()
}

/// Headless verification: renders twice at a fixed animation time, asserts
/// non-blank + deterministic output and writes a PNG.
///
/// A discarded warm-up frame precedes the verified captures: the live v0.2.0
/// renderer lazily creates its HDR post-processing target / pipelines on the
/// first `render` call, and the first frame is not byte-identical to the
/// steady state (see the agent-50 report).
///
/// # Errors
///
/// Propagates renderer, PNG-encoding and I/O errors.
pub fn capture_headless() -> Result<(), Box<dyn Error>> {
    let mut renderer = WebGpuRenderer::new_headless(WIDTH, HEIGHT)?;
    renderer.set_clear_color(Color::new_hex(BACKGROUND), 1.0);
    let mut world = RoomWorld::build();
    world.set_time(FIXED_TIME);

    // Structural parity checks (upstream RoomEnvironment).
    let room = world.scene.object(world.room);
    assert_eq!(
        room.name, "RoomEnvironment",
        "room_environment: group must be named RoomEnvironment"
    );
    assert!(
        (room.position.y - ROOM_GROUP_Y).abs() < 1e-4,
        "room_environment: group Y offset must be {ROOM_GROUP_Y}"
    );
    assert_eq!(world.boxes.len(), 6, "room_environment: six prop boxes");
    assert_eq!(world.panels.len(), 6, "room_environment: six light panels");

    // The torus knot must be an indexed geometry with a computed bounding sphere.
    let torus_mesh = world.scene.mesh(world.torus);
    let torus_geometry = world
        .scene
        .world
        .geometry::<BufferGeometry>(torus_mesh.geometry)
        .expect("room_environment: torus geometry must exist");
    assert!(
        torus_geometry.index().is_some(),
        "room_environment: torus knot must be indexed"
    );
    assert!(
        torus_geometry.bounding_sphere.is_some(),
        "room_environment: torus knot must have a bounding sphere"
    );

    // Warm-up frame (discarded — see the doc comment above).
    let _warmup = render_frame(&mut renderer, &mut world)?;

    // Frame 1.
    let first = render_frame(&mut renderer, &mut world)?;
    assert!(!first.is_blank(0), "room_environment: frame is blank");
    assert!(
        first.unique_colors() > 8,
        "room_environment: too few unique colours: {}",
        first.unique_colors()
    );

    // Determinism: re-rendering the same scene must be byte-identical.
    let second = render_frame(&mut renderer, &mut world)?;
    assert_eq!(
        first.rgba, second.rgba,
        "room_environment: render is not deterministic"
    );

    // PNG round-trip.
    let png = second.to_png()?;
    assert_eq!(
        &png[..8],
        &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A],
        "room_environment: invalid PNG signature"
    );
    write_png("room_environment", &second, &png)?;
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
    /// The room-environment scene.
    pub world: Option<RoomWorld>,
    /// Animation start time (interactive torus rotation).
    pub started: Option<Instant>,
}

impl ApplicationHandler for InteractiveApp {
    fn can_create_surfaces(&mut self, _event_loop: &dyn ActiveEventLoop) {}

    fn resumed(&mut self, event_loop: &dyn ActiveEventLoop) {
        let attributes = WindowAttributes::default()
            .with_title("three-rs — room_environment")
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
        self.world = Some(RoomWorld::build());
        self.started = Some(Instant::now());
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
                        if (key == "r" || key == "R")
                            && let Some(world) = self.world.as_mut()
                        {
                            world.reset_view();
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
    /// Renders one frame (advancing the torus animation) and blits it.
    pub fn redraw(&mut self) -> Result<(), RendererError> {
        let (Some(renderer), Some(presenter), Some(world)) = (
            self.renderer.as_mut(),
            self.presenter.as_ref(),
            self.world.as_mut(),
        ) else {
            return Ok(());
        };
        let elapsed = self
            .started
            .map_or(Duration::ZERO, |started| started.elapsed());
        world.set_time(elapsed.as_secs_f32());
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
        started: None,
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
fn example_room_environment_headless() {
    capture_headless().unwrap_or_else(|error| {
        panic!("room_environment headless capture failed: {error}");
    });
}
