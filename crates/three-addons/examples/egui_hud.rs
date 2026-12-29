//! `egui_hud` — an interactive [`egui`] debug panel over a three-rs 3D scene.
//!
//! A native, asset-free demo of the v0.5.0 usability story: a PBR scene
//! (torus-knot hero, spheres, boxes, ground, key/fill/ambient lights) rendered
//! by three-rs's [`WebGpuRenderer`], with a live `egui` panel on top that
//! toggles a wireframe overlay, drives the key-light intensity and reports the
//! measured FPS / frame time.
//!
//! # Running
//!
//! ```bash
//! cargo run -p three-addons --example egui_hud --features egui
//! ```
//!
//! The panel is draggable; `Esc` or the close button quits.
//!
//! # Architecture: two wgpu majors in one window
//!
//! three-rs renders with **wgpu 31** (`three-wgpu`), while `egui-wgpu 0.32`
//! renders with **wgpu 25**. The two wgpu majors are separate crates and
//! cannot share a `Device`, so the example runs two stacks side by side:
//!
//! * **3D stack (wgpu 31)** — a headless [`WebGpuRenderer`] renders the scene
//!   into its offscreen [`RenderTarget`](three_wgpu::RenderTarget) and reads
//!   the pixels back to CPU memory with
//!   [`WebGpuRenderer::capture_frame`].
//! * **HUD stack (wgpu 25)** — a device owned by this example (created from the
//!   same `winit` window via a raw-window-handle wrapper, see
//!   [`WindowHandleSource`]) uploads the CPU pixels into a texture, blits them
//!   into the swapchain with a full-screen triangle and then runs the egui
//!   layer ([`egui_wgpu::Renderer`] + `ScreenDescriptor`) into the *same*
//!   swapchain texture with `LoadOp::Load`, before presenting.
//!
//! The GPU→CPU→GPU round trip is the price of the version bridge; it is fine
//! for a debug HUD (the readback is a single staging-buffer copy).
//!
//! # Input
//!
//! `egui-winit 0.32` is built against winit 0.30 while three-rs uses winit
//! 0.31, so the example translates winit 0.31 events into [`egui::RawInput`]
//! manually ([`App::handle_key`], [`App::window_event`]): pointer motion /
//! buttons / wheel, key events (logical + text), modifiers, focus and DPI.
//!
//! # Wireframe
//!
//! The v0.2.0 renderer rasterises `TriangleList` only (the `wireframe`
//! material flag is plumbed through `Material` but not rasterised), so the
//! toggle switches to a CPU-built wireframe overlay: every triangle edge of
//! every mesh is expanded into a thin cross-shaped ribbon quad
//! ([`wireframe_geometry`]) and drawn as a child mesh with a bright
//! unlit material. The solid meshes are hidden while the overlay is visible.

#![allow(clippy::print_stderr, reason = "interactive demo diagnostics")]
#![allow(clippy::too_many_lines, reason = "the example wires two render stacks together")]

use std::error::Error;
use std::sync::Arc;
use std::time::{Duration, Instant};

use egui_wgpu::wgpu as wgpu25;
use three_core::{Background, CameraHandle, CameraKind, LightKind, ObjectHandle, Scene};
use three_geometries::{
    Attribute, BoxGeometry, BoxGeometryParameters, BufferGeometry, PlaneGeometry,
    PlaneGeometryParameters, SphereGeometry, SphereGeometryParameters, TorusKnotGeometry,
    TorusKnotParameters,
};
use three_materials::{
    MeshBasicMaterial, MeshBasicMaterialParameters, MeshStandardMaterial,
    MeshStandardMaterialParameters, Side,
};
use three_math::{Color, Euler, EulerOrder, Vector3};
use three_wgpu::{Frame, WebGpuRenderer};
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalSize, PhysicalPosition};
use winit::event::{
    ButtonSource, KeyEvent, MouseButton, MouseScrollDelta, TouchPhase, WindowEvent,
};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key, ModifiersState, NamedKey};
use winit::window::{Window, WindowAttributes, WindowId};

/// Window width in logical (CSS) pixels.
const WIDTH: u32 = 1280;
/// Window height in logical (CSS) pixels.
const HEIGHT: u32 = 720;
/// Background / clear colour (deep charcoal).
const BACKGROUND: u32 = 0x14_14_1c;
/// Camera orbit radius.
const ORBIT_RADIUS: f32 = 11.0;
/// Camera pitch above the XZ plane (radians).
const ORBIT_PITCH: f32 = 0.32;
/// Auto-rotate speed (radians per second).
const ORBIT_SPEED: f32 = 0.18;
/// Wireframe ribbon half-width in local mesh units.
const WIREFRAME_HALF_WIDTH: f32 = 0.012;
/// Wireframe overlay colour (bright cyan).
const WIREFRAME_COLOR: u32 = 0x55_ee_ff;
/// Key-light intensity reported by the egui slider.
const KEY_LIGHT_INTENSITY: f32 = 1.25;

/// Full-screen-triangle blit shader: samples the uploaded 3D frame and writes
/// it to the swapchain, flipping Y so the image is upright.
const BLIT_WGSL: &str = r#"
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

// ===========================================================================
// 3D scene (wgpu 31 / three-wgpu)
// ===========================================================================

/// The PBR scene graph plus the handles the HUD drives.
struct SceneWorld {
    /// The scene graph.
    scene: Scene,
    /// The perspective camera.
    camera: CameraHandle,
    /// The adjustable key light.
    key_light: three_core::LightHandle,
    /// The rotating hero mesh (torus knot).
    hero: three_core::MeshHandle,
    /// The solid meshes (hidden while the wireframe overlay is on).
    solid_meshes: Vec<three_core::MeshHandle>,
    /// The wireframe overlay meshes (children of the solid meshes).
    wire_meshes: Vec<three_core::MeshHandle>,
    /// Camera yaw around the Y axis (radians).
    orbit_yaw: f32,
    /// Camera distance to the orbit target.
    orbit_distance: f32,
}

impl SceneWorld {
    /// Builds the scene, lights, camera and wireframe overlays.
    #[must_use]
    pub fn build() -> Self {
        let mut scene = Scene::new();
        scene.background = Some(Background::Color(Color::new_hex(BACKGROUND)));

        // Ambient bounce.
        let ambient = scene.create_light();
        {
            let light = scene.light_mut(ambient);
            light.kind = LightKind::Ambient;
            light.color = Color::new_hex(0x99_a0_b8);
            light.intensity = 0.55;
        }
        scene.add(ambient);

        // Adjustable key light (the egui slider drives this one).
        let key_light = scene.create_light();
        {
            let light = scene.light_mut(key_light);
            light.kind = LightKind::Directional;
            light.color = Color::new_hex(0xff_f2_e0);
            light.intensity = KEY_LIGHT_INTENSITY;
        }
        scene.set_position(key_light, 4.0, 6.0, 5.0);
        scene.look_at(key_light, Vector3::ZERO);
        scene.add(key_light);

        // Cool fill light.
        let fill = scene.create_light();
        {
            let light = scene.light_mut(fill);
            light.kind = LightKind::Directional;
            light.color = Color::new_hex(0x88_aaff);
            light.intensity = 0.45;
        }
        scene.set_position(fill, -5.0, 2.5, -4.0);
        scene.look_at(fill, Vector3::ZERO);
        scene.add(fill);

        // Ground plane.
        let ground = add_mesh(
            &mut scene,
            ground_geometry(),
            standard_material(0x2a_2a_36, 0.95, 0.0),
            Vector3::new(0.0, -1.35, 0.0),
        );

        // Rotating torus-knot hero.
        let hero = add_mesh(
            &mut scene,
            torus_geometry(),
            standard_material(0xc0_c0_d0, 0.2, 0.9),
            Vector3::new(0.0, 1.2, 0.0),
        );

        // A few PBR spheres and boxes.
        let sphere_a = add_mesh(
            &mut scene,
            sphere_geometry(0.62),
            standard_material(0xb0_55_3a, 0.35, 0.1),
            Vector3::new(-3.5, -0.7, 2.5),
        );
        let sphere_b = add_mesh(
            &mut scene,
            sphere_geometry(0.62),
            standard_material(0x3a_6e_b0, 0.6, 0.4),
            Vector3::new(0.0, -0.7, 3.5),
        );
        let sphere_c = add_mesh(
            &mut scene,
            sphere_geometry(0.62),
            standard_material(0x4f_9a_4f, 0.15, 0.7),
            Vector3::new(3.5, -0.7, 2.5),
        );
        let box_a = add_mesh(
            &mut scene,
            box_geometry(),
            standard_material(0xb0_9a_3a, 0.5, 0.2),
            Vector3::new(-2.5, 0.5, -2.5),
        );
        let box_b = add_mesh(
            &mut scene,
            box_geometry(),
            standard_material(0x7a_4f_b0, 0.8, 0.0),
            Vector3::new(2.5, 0.5, -2.5),
        );
        scene.set_scale(box_a, 1.0, 1.4, 1.0);
        scene.set_scale(box_b, 1.4, 0.8, 1.0);

        let solid_meshes = vec![ground, hero, sphere_a, sphere_b, sphere_c, box_a, box_b];

        // Wireframe overlays: one ribbon-quad child mesh per solid mesh.
        let wire_meshes = solid_meshes
            .iter()
            .map(|mesh| add_wireframe(&mut scene, *mesh))
            .collect();

        let camera = scene.create_camera();
        scene.add(camera);
        {
            let cam = scene.camera_mut(camera);
            cam.kind = CameraKind::Perspective {
                fov: 50.0,
                aspect: WIDTH as f32 / HEIGHT as f32,
            };
            cam.near = 0.1;
            cam.far = 1000.0;
            cam.update_projection_matrix();
        }

        let mut world = Self {
            scene,
            camera,
            key_light,
            hero,
            solid_meshes,
            wire_meshes,
            orbit_yaw: 0.0,
            orbit_distance: ORBIT_RADIUS,
        };
        world.update_camera();
        world.update_matrix_world();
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

    /// Updates the camera aspect ratio after a resize.
    pub fn set_aspect(&mut self, aspect: f32) {
        let cam = self.scene.camera_mut(self.camera);
        cam.kind = CameraKind::Perspective {
            fov: 50.0,
            aspect,
        };
        cam.update_projection_matrix();
    }

    /// Sets the camera orbit distance.
    pub fn set_orbit_distance(&mut self, distance: f32) {
        self.orbit_distance = distance;
    }

    /// Sets the key-light intensity (the egui slider).
    pub fn set_light_intensity(&mut self, intensity: f32) {
        self.scene.light_mut(self.key_light).intensity = intensity;
    }

    /// Shows the wireframe overlay (and hides the solid meshes) when `enabled`.
    pub fn set_wireframe(&mut self, enabled: bool) {
        for (solid, wire) in self
            .solid_meshes
            .iter()
            .copied()
            .zip(self.wire_meshes.iter().copied())
        {
            let solid_object: ObjectHandle = solid.into();
            let wire_object: ObjectHandle = wire.into();
            self.scene.object_mut(solid_object).visible = !enabled;
            self.scene.object_mut(wire_object).visible = enabled;
        }
    }

    /// Advances the animation: rotates the hero and orbits the camera.
    pub fn set_time(&mut self, time: f32, dt: f32, auto_rotate: bool) {
        let angle = time * 0.4;
        self.scene
            .object_mut(self.hero.into())
            .set_rotation_from_euler(&Euler::new(angle * 0.5, angle, 0.0, EulerOrder::XYZ));
        if auto_rotate {
            self.orbit_yaw += dt * ORBIT_SPEED;
        }
        self.update_camera();
    }

    /// Resets the camera to the default pose.
    pub fn reset_view(&mut self) {
        self.orbit_yaw = 0.0;
        self.orbit_distance = ORBIT_RADIUS;
        self.update_camera();
    }

    /// Recomputes the camera position from the orbit angles.
    fn update_camera(&mut self) {
        let x = self.orbit_distance * self.orbit_yaw.sin() * ORBIT_PITCH.cos();
        let y = self.orbit_distance * ORBIT_PITCH.sin() + 1.0;
        let z = self.orbit_distance * self.orbit_yaw.cos() * ORBIT_PITCH.cos();
        self.scene.set_position(self.camera, x, y, z);
        self.scene.look_at(self.camera, Vector3::new(0.0, 0.6, 0.0));
    }
}

/// Inserts a mesh with a standard material at `position`.
fn add_mesh(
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

/// Adds a wireframe-overlay child mesh to `solid`.
fn add_wireframe(scene: &mut Scene, solid: three_core::MeshHandle) -> three_core::MeshHandle {
    let mesh = scene.mesh(solid);
    let geometry = scene
        .world
        .geometry::<BufferGeometry>(mesh.geometry)
        .expect("egui_hud: solid mesh geometry must exist");
    let wire = wireframe_geometry(geometry, WIREFRAME_HALF_WIDTH);
    let geometry_handle = scene.world.insert_geometry(wire);
    let material_handle = scene.world.insert_material(MeshBasicMaterial::new(
        MeshBasicMaterialParameters {
            color: Color::new_hex(WIREFRAME_COLOR),
            side: Side::Double,
            ..MeshBasicMaterialParameters::default()
        },
    ));
    let wire_mesh = scene.create_mesh(geometry_handle, material_handle);
    scene.add_child(solid, wire_mesh);
    wire_mesh
}

/// A standard material with the given colour / roughness / metalness.
fn standard_material(color: u32, roughness: f32, metalness: f32) -> MeshStandardMaterial {
    MeshStandardMaterial::new(MeshStandardMaterialParameters {
        color: Color::new_hex(color),
        roughness,
        metalness,
        ..MeshStandardMaterialParameters::default()
    })
}

/// Ground plane geometry (26×26, facing +Y).
fn ground_geometry() -> BufferGeometry {
    let mut geometry = PlaneGeometry::new(PlaneGeometryParameters {
        width: 26.0,
        height: 26.0,
        ..PlaneGeometryParameters::new()
    })
    .into_buffer_geometry();
    geometry.rotate_x(-std::f32::consts::FRAC_PI_2);
    geometry
}

/// Torus-knot hero geometry.
fn torus_geometry() -> BufferGeometry {
    // TorusKnotGeometry does not compute its bounds in the constructor (unlike
    // Box / Plane / Sphere), and the renderer's frustum culling reads them.
    let mut geometry = TorusKnotGeometry::new(TorusKnotParameters {
        radius: 1.6,
        tube: 0.5,
        tubular_segments: 128,
        radial_segments: 24,
        p: 2.0,
        q: 3.0,
    })
    .into_buffer_geometry();
    geometry.compute_bounding_sphere();
    geometry
}

/// Sphere geometry with a computed bounding sphere.
fn sphere_geometry(radius: f32) -> BufferGeometry {
    let mut geometry = SphereGeometry::new(SphereGeometryParameters {
        radius,
        width_segments: 40,
        height_segments: 24,
        ..SphereGeometryParameters::new()
    })
    .into_buffer_geometry();
    geometry.compute_bounding_sphere();
    geometry
}

/// Unit box geometry with a computed bounding sphere.
fn box_geometry() -> BufferGeometry {
    let mut geometry = BoxGeometry::new(BoxGeometryParameters::new()).into_buffer_geometry();
    geometry.compute_bounding_sphere();
    geometry
}

/// Builds a CPU wireframe overlay: every triangle edge of `source` becomes a
/// thin cross-shaped ribbon quad (two perpendicular quads per edge, so the
/// wireframe is visible from any angle). The renderer rasterises
/// `TriangleList` only, hence the CPU expansion.
fn wireframe_geometry(source: &BufferGeometry, half_width: f32) -> BufferGeometry {
    let wireframe = source.to_wireframe();
    let Some(Attribute::F32(positions)) = wireframe.get_attribute("position") else {
        return BufferGeometry::new();
    };
    let flat = positions.as_slice();
    let mut vertices: Vec<[f32; 3]> = Vec::with_capacity(flat.len() * 2);
    for edge in flat.chunks_exact(6) {
        let a = [edge[0], edge[1], edge[2]];
        let b = [edge[3], edge[4], edge[5]];
        let direction = normalize(sub(b, a));
        if direction == [0.0, 0.0, 0.0] {
            continue;
        }
        let reference = if direction[1].abs() < 0.9 {
            [0.0, 1.0, 0.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        let normal = normalize(cross(direction, reference));
        let binormal = cross(direction, normal);
        push_ribbon_quad(&mut vertices, a, b, scale(normal, half_width));
        push_ribbon_quad(&mut vertices, a, b, scale(binormal, half_width));
    }
    let mut geometry = BufferGeometry::new();
    geometry.set_attribute("position", Attribute::v3(vertices));
    geometry.compute_bounding_sphere();
    geometry
}

/// Appends one ribbon quad (`a`±`offset`, `b`±`offset`) as two triangles.
fn push_ribbon_quad(vertices: &mut Vec<[f32; 3]>, a: [f32; 3], b: [f32; 3], offset: [f32; 3]) {
    let a0 = sub(a, offset);
    let a1 = add(a, offset);
    let b0 = sub(b, offset);
    let b1 = add(b, offset);
    vertices.push(a0);
    vertices.push(a1);
    vertices.push(b0);
    vertices.push(a1);
    vertices.push(b1);
    vertices.push(b0);
}

/// 3-component vector helpers for the wireframe builder.
fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// 3-component vector addition.
fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// 3-component cross product.
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Scales a 3-component vector.
fn scale(a: [f32; 3], factor: f32) -> [f32; 3] {
    [a[0] * factor, a[1] * factor, a[2] * factor]
}

/// Normalises a 3-component vector (zero vector stays zero).
fn normalize(a: [f32; 3]) -> [f32; 3] {
    let length = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    if length < 1e-8 {
        return [0.0, 0.0, 0.0];
    }
    scale(a, 1.0 / length)
}

/// Copies every mesh geometry's bounding sphere into the SoA hot array.
///
/// The renderer's frustum culling reads
/// [`three_core::World::bounding_spheres`], which is only seeded with an empty
/// sphere at insertion time.
fn sync_bounding_spheres(scene: &mut Scene) {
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

// ===========================================================================
// HUD stack (wgpu 25 / egui-wgpu 0.32)
// ===========================================================================

/// A window-handle producer that lets the wgpu-25 stack create a surface for
/// the winit-0.31 window (both use `raw-window-handle` 0.6).
struct WindowHandleSource(Arc<dyn Window>);

impl winit::raw_window_handle::HasWindowHandle for WindowHandleSource {
    fn window_handle(
        &self,
    ) -> Result<winit::raw_window_handle::WindowHandle<'_>, winit::raw_window_handle::HandleError>
    {
        self.0.window_handle()
    }
}

impl winit::raw_window_handle::HasDisplayHandle for WindowHandleSource {
    fn display_handle(
        &self,
    ) -> Result<winit::raw_window_handle::DisplayHandle<'_>, winit::raw_window_handle::HandleError>
    {
        self.0.display_handle()
    }
}

/// Creates the CPU-uploaded 3D frame texture (Rgba8Unorm) and its view.
fn create_scene_texture(
    device: &wgpu25::Device,
    size: [u32; 2],
) -> (wgpu25::Texture, wgpu25::TextureView) {
    let texture = device.create_texture(&wgpu25::TextureDescriptor {
        label: Some("three-rs egui_hud scene texture"),
        size: wgpu25::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu25::TextureDimension::D2,
        format: wgpu25::TextureFormat::Rgba8Unorm,
        usage: wgpu25::TextureUsages::TEXTURE_BINDING | wgpu25::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu25::TextureViewDescriptor::default());
    (texture, view)
}

/// Creates the blit bind group (scene texture + sampler).
fn create_blit_bind_group(
    device: &wgpu25::Device,
    layout: &wgpu25::BindGroupLayout,
    view: &wgpu25::TextureView,
    sampler: &wgpu25::Sampler,
) -> wgpu25::BindGroup {
    device.create_bind_group(&wgpu25::BindGroupDescriptor {
        label: Some("three-rs egui_hud blit bind group"),
        layout,
        entries: &[
            wgpu25::BindGroupEntry {
                binding: 0,
                resource: wgpu25::BindingResource::TextureView(view),
            },
            wgpu25::BindGroupEntry {
                binding: 1,
                resource: wgpu25::BindingResource::Sampler(sampler),
            },
        ],
    })
}

/// The wgpu-25 / egui-wgpu stack that composites the 3D frame and the egui
/// layer into the window swapchain.
struct Hud {
    /// The window surface (swapchain).
    surface: wgpu25::Surface<'static>,
    /// The wgpu-25 device.
    device: wgpu25::Device,
    /// The wgpu-25 queue.
    queue: wgpu25::Queue,
    /// The swapchain configuration.
    config: wgpu25::SurfaceConfiguration,
    /// The egui renderer.
    egui_renderer: egui_wgpu::Renderer,
    /// The CPU-uploaded 3D frame texture.
    scene_texture: wgpu25::Texture,
    /// The scene texture view.
    scene_view: wgpu25::TextureView,
    /// The full-screen-triangle blit pipeline.
    blit_pipeline: wgpu25::RenderPipeline,
    /// The blit bind-group layout.
    blit_bind_group_layout: wgpu25::BindGroupLayout,
    /// The blit bind group.
    blit_bind_group: wgpu25::BindGroup,
    /// The blit sampler.
    blit_sampler: wgpu25::Sampler,
    /// Current swapchain size in physical pixels.
    size: [u32; 2],
    /// Maximum font texture side (from the device limits).
    max_texture_side: usize,
    /// Human-readable adapter name (for the HUD).
    adapter_info: String,
}

impl Hud {
    /// Creates the wgpu-25 device, swapchain, blit pipeline and egui renderer.
    ///
    /// # Errors
    ///
    /// Propagates wgpu instance / adapter / device / surface errors.
    fn new(window: &Arc<dyn Window>, width: u32, height: u32) -> Result<Self, Box<dyn Error>> {
        let instance = wgpu25::Instance::new(&wgpu25::InstanceDescriptor {
            backends: wgpu25::Backends::all(),
            ..Default::default()
        });
        let surface = instance.create_surface(WindowHandleSource(Arc::clone(window)))?;
        let adapter = pollster::block_on(instance.request_adapter(
            &wgpu25::RequestAdapterOptions {
                power_preference: wgpu25::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: Some(&surface),
            },
        ))
        .map_err(|error| format!("egui_hud: wgpu-25 adapter request failed: {error}"))?;
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu25::DeviceDescriptor {
                label: Some("three-rs egui_hud (wgpu 25)"),
                required_features: wgpu25::Features::empty(),
                required_limits: wgpu25::Limits::default(),
                memory_hints: wgpu25::MemoryHints::default(),
                trace: wgpu25::Trace::Off,
            },
        ))?;
        let mut config = surface
            .get_default_config(&adapter, width, height)
            .ok_or("egui_hud: the window surface has no default configuration")?;
        // The swapchain receives the blitted 3D frame via a render pass, so it
        // only needs RENDER_ATTACHMENT; COPY_DST is harmless and future-proof.
        config.usage |= wgpu25::TextureUsages::COPY_DST;
        surface.configure(&device, &config);

        let shader = device.create_shader_module(wgpu25::ShaderModuleDescriptor {
            label: Some("three-rs egui_hud blit shader"),
            source: wgpu25::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(BLIT_WGSL)),
        });
        let blit_bind_group_layout =
            device.create_bind_group_layout(&wgpu25::BindGroupLayoutDescriptor {
                label: Some("three-rs egui_hud blit layout"),
                entries: &[
                    wgpu25::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu25::ShaderStages::FRAGMENT,
                        ty: wgpu25::BindingType::Texture {
                            multisampled: false,
                            view_dimension: wgpu25::TextureViewDimension::D2,
                            sample_type: wgpu25::TextureSampleType::Float { filterable: true },
                        },
                        count: None,
                    },
                    wgpu25::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu25::ShaderStages::FRAGMENT,
                        ty: wgpu25::BindingType::Sampler(wgpu25::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });
        let pipeline_layout =
            device.create_pipeline_layout(&wgpu25::PipelineLayoutDescriptor {
                label: Some("three-rs egui_hud blit pipeline layout"),
                bind_group_layouts: &[&blit_bind_group_layout],
                push_constant_ranges: &[],
            });
        let blit_pipeline = device.create_render_pipeline(&wgpu25::RenderPipelineDescriptor {
            label: Some("three-rs egui_hud blit"),
            layout: Some(&pipeline_layout),
            vertex: wgpu25::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu25::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu25::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu25::BlendState::REPLACE),
                    write_mask: wgpu25::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu25::PrimitiveState {
                topology: wgpu25::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu25::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        let blit_sampler = device.create_sampler(&wgpu25::SamplerDescriptor {
            label: Some("three-rs egui_hud blit sampler"),
            mag_filter: wgpu25::FilterMode::Linear,
            min_filter: wgpu25::FilterMode::Linear,
            ..Default::default()
        });
        let egui_renderer = egui_wgpu::Renderer::new(&device, config.format, None, 1, false);
        let max_texture_side =
            usize::try_from(device.limits().max_texture_dimension_2d).unwrap_or(2048);
        let adapter_info = {
            let info = adapter.get_info();
            format!("{} ({:?})", info.name, info.backend)
        };

        let size = [width.max(1), height.max(1)];
        let (scene_texture, scene_view) = create_scene_texture(&device, size);
        let blit_bind_group = create_blit_bind_group(
            &device,
            &blit_bind_group_layout,
            &scene_view,
            &blit_sampler,
        );
        Ok(Self {
            surface,
            device,
            queue,
            config,
            egui_renderer,
            scene_texture,
            scene_view,
            blit_pipeline,
            blit_bind_group_layout,
            blit_bind_group,
            blit_sampler,
            size,
            max_texture_side,
            adapter_info,
        })
    }

    /// Reconfigures the swapchain and recreates the scene texture on resize.
    fn resize(&mut self, size: [u32; 2]) {
        let width = size[0].max(1);
        let height = size[1].max(1);
        let mut config = self.config.clone();
        config.width = width;
        config.height = height;
        self.surface.configure(&self.device, &config);
        self.config = config;
        self.size = [width, height];
        let (scene_texture, scene_view) = create_scene_texture(&self.device, [width, height]);
        let blit_bind_group = create_blit_bind_group(
            &self.device,
            &self.blit_bind_group_layout,
            &scene_view,
            &self.blit_sampler,
        );
        self.scene_texture = scene_texture;
        self.scene_view = scene_view;
        self.blit_bind_group = blit_bind_group;
    }

    /// Composites one frame: uploads the 3D readback, blits it into the
    /// swapchain and draws the egui layer on top.
    ///
    /// # Errors
    ///
    /// Propagates swapchain (`get_current_texture`) errors.
    fn render(
        &mut self,
        frame: &Frame,
        output: &egui::FullOutput,
        primitives: &[egui::epaint::ClippedPrimitive],
    ) -> Result<(), Box<dyn Error>> {
        let size = [frame.width.max(1), frame.height.max(1)];
        if self.size != size {
            self.resize(size);
        }

        // Upload the 3D frame. Rows are padded to the 256-byte
        // `COPY_BYTES_PER_ROW_ALIGNMENT` (write_texture validates it).
        let width = usize::try_from(frame.width).unwrap_or(0);
        let height = usize::try_from(frame.height).unwrap_or(0);
        let row_bytes = 4 * width;
        let bytes_per_row = row_bytes.div_ceil(256) * 256;
        let mut padded = vec![0u8; bytes_per_row * height];
        for row in 0..height {
            let source = frame
                .rgba
                .get(row * row_bytes..(row + 1) * row_bytes);
            let destination = padded.get_mut(row * bytes_per_row..row * bytes_per_row + row_bytes);
            let (Some(source), Some(destination)) = (source, destination) else {
                continue;
            };
            destination.copy_from_slice(source);
        }
        self.queue.write_texture(
            wgpu25::TexelCopyTextureInfo {
                texture: &self.scene_texture,
                mip_level: 0,
                origin: wgpu25::Origin3d::ZERO,
                aspect: wgpu25::TextureAspect::All,
            },
            &padded,
            wgpu25::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(u32::try_from(bytes_per_row).unwrap_or(0)),
                rows_per_image: Some(frame.height),
            },
            wgpu25::Extent3d {
                width: frame.width,
                height: frame.height,
                depth_or_array_layers: 1,
            },
        );

        // Acquire the swapchain texture.
        let surface_texture = self
            .surface
            .get_current_texture()
            .map_err(|error| format!("egui_hud: get_current_texture: {error}"))?;
        let view = surface_texture
            .texture
            .create_view(&wgpu25::TextureViewDescriptor::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu25::CommandEncoderDescriptor {
                label: Some("three-rs egui_hud encoder"),
            });

        // 1. Blit the uploaded 3D frame into the swapchain.
        {
            let mut pass = encoder.begin_render_pass(&wgpu25::RenderPassDescriptor {
                label: Some("three-rs egui_hud blit"),
                color_attachments: &[Some(wgpu25::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu25::Operations {
                        load: wgpu25::LoadOp::Clear(wgpu25::Color::BLACK),
                        store: wgpu25::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&self.blit_pipeline);
            pass.set_bind_group(0, &self.blit_bind_group, &[]);
            pass.draw(0..3, 0..1);
        }

        // 2. Upload the egui textures / vertex / index buffers.
        let screen_descriptor = egui_wgpu::ScreenDescriptor {
            size_in_pixels: size,
            pixels_per_point: output.pixels_per_point,
        };
        for (id, delta) in &output.textures_delta.set {
            self.egui_renderer
                .update_texture(&self.device, &self.queue, *id, delta);
        }
        let user_cmd_bufs = self.egui_renderer.update_buffers(
            &self.device,
            &self.queue,
            &mut encoder,
            primitives,
            &screen_descriptor,
        );

        // 3. Draw the egui layer on top of the blitted 3D frame
        //    (LoadOp::Load keeps the blit result).
        {
            let pass = encoder.begin_render_pass(&wgpu25::RenderPassDescriptor {
                label: Some("three-rs egui_hud ui"),
                color_attachments: &[Some(wgpu25::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu25::Operations {
                        load: wgpu25::LoadOp::Load,
                        store: wgpu25::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            self.egui_renderer.render(
                &mut pass.forget_lifetime(),
                primitives,
                &screen_descriptor,
            );
        }

        self.queue
            .submit(user_cmd_bufs.into_iter().chain(Some(encoder.finish())));
        surface_texture.present();
        for id in &output.textures_delta.free {
            self.egui_renderer.free_texture(id);
        }
        Ok(())
    }
}

// ===========================================================================
// Application (winit 0.31 event loop + manual egui input translation)
// ===========================================================================

/// The `winit` application state.
struct App {
    /// The leaked-equivalent window (`Arc<dyn Window>` keeps it alive).
    window: Option<Arc<dyn Window>>,
    /// The three-rs renderer (wgpu 31, headless offscreen).
    renderer: Option<WebGpuRenderer>,
    /// The egui HUD stack (wgpu 25).
    hud: Option<Hud>,
    /// The 3D scene.
    world: Option<SceneWorld>,
    /// The egui context.
    egui_ctx: Option<egui::Context>,
    /// Human-readable 3D adapter name (for the HUD).
    renderer_info: String,
    /// egui events accumulated since the last frame.
    events: Vec<egui::Event>,
    /// Last pointer position in points (physical pixels / scale factor).
    pointer_pos: Option<egui::Pos2>,
    /// The pointer position sent in the previous frame.
    last_pointer_pos: Option<egui::Pos2>,
    /// Current winit modifier state.
    modifiers: ModifiersState,
    /// Window scale factor (physical pixels per logical point).
    scale_factor: f64,
    /// egui pixels-per-point (the scale factor, clamped positive).
    pixels_per_point: f32,
    /// Whether the window has keyboard focus.
    focused: bool,
    /// Smoothed FPS (updated twice per second).
    fps: f32,
    /// Last frame time in milliseconds.
    frame_ms: f32,
    /// Frames since the last FPS update.
    frame_count: u64,
    /// The instant of the last FPS update.
    fps_since: Instant,
    /// The instant of the last frame.
    last_frame: Instant,
    /// The instant the app started (egui animation time).
    started: Instant,
    /// Wireframe overlay toggle (egui checkbox).
    wireframe: bool,
    /// Key-light intensity (egui slider).
    light_intensity: f32,
    /// Auto-rotate camera toggle (egui checkbox).
    auto_rotate: bool,
    /// Camera orbit distance (egui slider).
    orbit_distance: f32,
}

impl App {
    /// Creates the application state (the window is created in
    /// `can_create_surfaces`).
    fn new() -> Self {
        Self {
            window: None,
            renderer: None,
            hud: None,
            world: None,
            egui_ctx: None,
            renderer_info: String::new(),
            events: Vec::new(),
            pointer_pos: None,
            last_pointer_pos: None,
            modifiers: ModifiersState::default(),
            scale_factor: 1.0,
            pixels_per_point: 1.0,
            focused: true,
            fps: 0.0,
            frame_ms: 0.0,
            frame_count: 0,
            fps_since: Instant::now(),
            last_frame: Instant::now(),
            started: Instant::now(),
            wireframe: false,
            light_intensity: KEY_LIGHT_INTENSITY,
            auto_rotate: true,
            orbit_distance: ORBIT_RADIUS,
        }
    }

    /// Creates the window, both renderers and the scene.
    ///
    /// # Errors
    ///
    /// Propagates window-creation, renderer and HUD-initialisation errors.
    fn init(&mut self, event_loop: &dyn ActiveEventLoop) -> Result<(), Box<dyn Error>> {
        let attributes = WindowAttributes::default()
            .with_title("three-rs — egui_hud")
            .with_surface_size(LogicalSize::new(f64::from(WIDTH), f64::from(HEIGHT)))
            .with_min_surface_size(LogicalSize::new(480.0, 320.0));
        let window = event_loop.create_window(attributes)?;
        let window: Arc<dyn Window> = Arc::from(window);
        let physical = window.surface_size();
        let width = physical.width.max(1);
        let height = physical.height.max(1);
        let scale_factor = window.scale_factor();
        let pixels_per_point = (if scale_factor > 0.0 { scale_factor } else { 1.0 }) as f32;

        // 3D stack: headless three-rs renderer (wgpu 31).
        let mut renderer = WebGpuRenderer::new_headless(width, height)?;
        renderer.set_clear_color(Color::new_hex(BACKGROUND), 1.0);
        let renderer_info = renderer.adapter_info();

        // HUD stack: wgpu 25 + egui-wgpu.
        let hud = Hud::new(&window, width, height)?;

        let mut world = SceneWorld::build();
        world.set_aspect(width as f32 / height as f32);
        world.update_matrix_world();
        sync_bounding_spheres(&mut world.scene);

        self.window = Some(window);
        self.renderer = Some(renderer);
        self.hud = Some(hud);
        self.world = Some(world);
        self.egui_ctx = Some(egui::Context::default());
        self.renderer_info = renderer_info;
        self.scale_factor = scale_factor;
        self.pixels_per_point = pixels_per_point;
        self.fps_since = Instant::now();
        self.last_frame = Instant::now();
        self.started = Instant::now();
        if let Some(window) = &self.window {
            window.request_redraw();
        }
        Ok(())
    }

    /// Builds the egui `RawInput` for this frame.
    fn build_raw_input(&mut self) -> egui::RawInput {
        let (width, height) = self
            .hud
            .as_ref()
            .map_or((WIDTH, HEIGHT), |hud| (hud.size[0], hud.size[1]));
        let pixels_per_point = self.pixels_per_point.max(1e-6);
        let mut input = egui::RawInput::default();
        input.screen_rect = Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(
                width as f32 / pixels_per_point,
                height as f32 / pixels_per_point,
            ),
        ));
        input.max_texture_side = self.hud.as_ref().map(|hud| hud.max_texture_side);
        input.time = Some(self.started.elapsed().as_secs_f64());
        input.predicted_dt = 1.0 / 60.0;
        input.modifiers = self.egui_modifiers();
        input.focused = self.focused;
        input.viewports.insert(
            egui::ViewportId::ROOT,
            egui::ViewportInfo {
                native_pixels_per_point: Some(pixels_per_point),
                title: Some("three-rs egui_hud".to_string()),
                ..Default::default()
            },
        );
        // egui 0.32 has no `RawInput::pointer_pos`: the position is an event.
        if let Some(pos) = self.pointer_pos
            && Some(pos) != self.last_pointer_pos
        {
            input.events.push(egui::Event::PointerMoved(pos));
            self.last_pointer_pos = Some(pos);
        }
        input.events.append(&mut self.events);
        input
    }

    /// Runs the egui UI (the debug panel).
    fn run_ui(&mut self, ctx: &egui::Context) {
        let fps = self.fps;
        let frame_ms = self.frame_ms;
        let resolution = self
            .hud
            .as_ref()
            .map_or_else(String::new, |hud| format!("{}x{}", hud.size[0], hud.size[1]));
        let adapter = self.hud.as_ref().map_or_else(String::new, |hud| hud.adapter_info.clone());
        let renderer = self.renderer_info.clone();
        egui::Window::new("three-rs HUD")
            .default_width(340.0)
            .show(ctx, |ui| {
                ui.heading("three-rs egui_hud");
                ui.add_space(4.0);
                ui.label(format!("FPS: {fps:.1}"));
                ui.label(format!("frame: {frame_ms:.2} ms"));
                ui.label(format!("resolution: {resolution}"));
                ui.label(format!("adapter (wgpu 25): {adapter}"));
                ui.label(format!("adapter (wgpu 31): {renderer}"));
                ui.add_space(8.0);
                ui.checkbox(&mut self.wireframe, "Wireframe overlay");
                ui.add(
                    egui::Slider::new(&mut self.light_intensity, 0.0..=3.0)
                        .text("Key light intensity"),
                );
                ui.checkbox(&mut self.auto_rotate, "Auto-rotate camera");
                ui.add(
                    egui::Slider::new(&mut self.orbit_distance, 4.0..=30.0)
                        .text("Camera distance"),
                );
                ui.add_space(8.0);
                if ui.button("Reset view").clicked()
                    && let Some(world) = self.world.as_mut()
                {
                    world.reset_view();
                }
                ui.add_space(4.0);
                ui.label(egui::RichText::new("Esc quits · drag the panel to move it").small());
            });
    }

    /// Converts a winit physical position to egui points.
    fn to_pos(&self, position: PhysicalPosition<f64>) -> egui::Pos2 {
        let scale = if self.scale_factor > 0.0 {
            self.scale_factor
        } else {
            1.0
        };
        egui::pos2(
            (position.x / scale) as f32,
            (position.y / scale) as f32,
        )
    }

    /// The current winit modifiers as egui modifiers.
    fn egui_modifiers(&self) -> egui::Modifiers {
        egui::Modifiers {
            alt: self.modifiers.alt_key(),
            ctrl: self.modifiers.control_key(),
            shift: self.modifiers.shift_key(),
            mac_cmd: false,
            command: self.modifiers.control_key(),
        }
    }

    /// Queues one egui event for the next frame.
    fn push_event(&mut self, event: egui::Event) {
        self.events.push(event);
    }

    /// Translates one winit key event into egui key + text events.
    fn handle_key(&mut self, event: KeyEvent) {
        let pressed = event.state.is_pressed();
        if let Some(key) = egui_key(&event.logical_key) {
            self.push_event(egui::Event::Key {
                key,
                physical_key: None,
                pressed,
                repeat: event.repeat,
                modifiers: self.egui_modifiers(),
            });
        }
        if pressed
            && let Some(text) = event.text
            && !text.is_empty()
            && text.chars().all(|character| !character.is_control())
        {
            self.push_event(egui::Event::Text(text.to_string()));
        }
    }

    /// Resizes the renderers after a window resize.
    fn resize(&mut self, width: u32, height: u32) {
        let width = width.max(1);
        let height = height.max(1);
        if let Some(renderer) = self.renderer.as_mut() {
            renderer.set_size(width, height);
        }
        if let Some(hud) = self.hud.as_mut() {
            hud.resize([width, height]);
        }
        if let Some(world) = self.world.as_mut() {
            world.set_aspect(width as f32 / height as f32);
            world.update_matrix_world();
        }
    }

    /// Renders one frame: egui pass → 3D pass → composite + present.
    ///
    /// # Errors
    ///
    /// Propagates renderer / readback / swapchain errors.
    fn redraw(&mut self) -> Result<(), Box<dyn Error>> {
        let now = Instant::now();
        let dt = now.duration_since(self.last_frame);
        self.last_frame = now;
        self.frame_ms = dt.as_secs_f32() * 1000.0;
        self.frame_count += 1;
        let fps_elapsed = now.duration_since(self.fps_since);
        if fps_elapsed >= Duration::from_secs_f32(0.5) {
            self.fps = self.frame_count as f32 / fps_elapsed.as_secs_f32();
            self.frame_count = 0;
            self.fps_since = now;
        }

        // 1. egui pass: build the input, run the UI, tessellate.
        let Some(ctx) = self.egui_ctx.clone() else {
            return Ok(());
        };
        let raw_input = self.build_raw_input();
        let mut full_output = ctx.run(raw_input, |ctx| self.run_ui(ctx));
        let clipped_primitives = ctx.tessellate(
            std::mem::take(&mut full_output.shapes),
            full_output.pixels_per_point,
        );

        // 2. Apply the UI state to the scene and animate it.
        if let Some(world) = self.world.as_mut() {
            world.set_wireframe(self.wireframe);
            world.set_light_intensity(self.light_intensity);
            world.set_orbit_distance(self.orbit_distance);
            world.set_time(
                self.started.elapsed().as_secs_f32(),
                dt.as_secs_f32(),
                self.auto_rotate,
            );
            world.update_matrix_world();
        }

        // 3. 3D pass: render offscreen (wgpu 31) and read the pixels back.
        let (Some(renderer), Some(world)) = (self.renderer.as_mut(), self.world.as_mut()) else {
            return Ok(());
        };
        let camera = world.scene.camera(world.camera);
        renderer.render(&world.scene, camera)?;
        let frame = renderer.capture_frame()?;

        // 4. Composite the 3D frame + egui layer and present (wgpu 25).
        let hud = self.hud.as_mut().ok_or("egui_hud: HUD not initialized")?;
        hud.render(&frame, &full_output, &clipped_primitives)?;
        Ok(())
    }
}

impl ApplicationHandler for App {
    fn can_create_surfaces(&mut self, event_loop: &dyn ActiveEventLoop) {
        if let Err(error) = self.init(event_loop) {
            eprintln!("egui_hud: initialization failed: {error}");
            event_loop.exit();
        }
    }

    fn window_event(
        &mut self,
        event_loop: &dyn ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        if let Some(window) = &self.window
            && window.id() != window_id
        {
            return;
        }
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::RedrawRequested => {
                if let Err(error) = self.redraw() {
                    eprintln!("egui_hud: redraw failed: {error}");
                    event_loop.exit();
                }
            }
            WindowEvent::SurfaceResized(size) => self.resize(size.width, size.height),
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                self.scale_factor = scale_factor;
                self.pixels_per_point = (if scale_factor > 0.0 { scale_factor } else { 1.0 }) as f32;
            }
            WindowEvent::Focused(focused) => {
                self.focused = focused;
                self.push_event(egui::Event::WindowFocused(focused));
            }
            WindowEvent::ModifiersChanged(modifiers) => {
                self.modifiers = modifiers.state();
            }
            WindowEvent::PointerEntered { position, .. } => {
                self.pointer_pos = Some(self.to_pos(position));
            }
            WindowEvent::PointerLeft { .. } => {
                self.pointer_pos = None;
                self.last_pointer_pos = None;
                self.push_event(egui::Event::PointerGone);
            }
            WindowEvent::PointerMoved { position, .. } => {
                self.pointer_pos = Some(self.to_pos(position));
            }
            WindowEvent::PointerButton {
                state,
                position,
                button,
                ..
            } => {
                let pos = self.to_pos(position);
                self.pointer_pos = Some(pos);
                if let Some(button) = egui_pointer_button(button) {
                    self.push_event(egui::Event::PointerButton {
                        pos,
                        button,
                        pressed: state.is_pressed(),
                        modifiers: self.egui_modifiers(),
                    });
                }
            }
            WindowEvent::MouseWheel { delta, phase, .. } => {
                // DOM has no gesture phase: only the continuous phase scrolls.
                if phase == TouchPhase::Moved {
                    let (unit, delta) = match delta {
                        MouseScrollDelta::LineDelta(x, y) => {
                            (egui::MouseWheelUnit::Line, egui::vec2(x, y))
                        }
                        MouseScrollDelta::PixelDelta(position) => (
                            egui::MouseWheelUnit::Point,
                            egui::vec2(position.x as f32, position.y as f32),
                        ),
                        _ => (egui::MouseWheelUnit::Point, egui::Vec2::ZERO),
                    };
                    self.push_event(egui::Event::MouseWheel {
                        unit,
                        delta,
                        modifiers: self.egui_modifiers(),
                    });
                }
            }
            WindowEvent::KeyboardInput {
                event,
                is_synthetic,
                ..
            } if !is_synthetic => {
                self.handle_key(event);
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &dyn ActiveEventLoop) {
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }
}

/// Maps a winit mouse button to an egui pointer button.
fn egui_pointer_button(button: ButtonSource) -> Option<egui::PointerButton> {
    match button.mouse_button()? {
        MouseButton::Left => Some(egui::PointerButton::Primary),
        MouseButton::Right => Some(egui::PointerButton::Secondary),
        MouseButton::Middle => Some(egui::PointerButton::Middle),
        MouseButton::Back => Some(egui::PointerButton::Extra1),
        MouseButton::Forward => Some(egui::PointerButton::Extra2),
        _ => None,
    }
}

/// Maps a winit logical key to an egui key.
fn egui_key(key: &Key) -> Option<egui::Key> {
    match key {
        Key::Named(named) => egui_named_key(*named),
        Key::Character(character) => egui::Key::from_name(character.as_str()),
        Key::Dead(_) | Key::Unidentified(_) => None,
    }
}

/// Maps a winit named key to an egui key (adapted from egui-winit).
fn egui_named_key(named: NamedKey) -> Option<egui::Key> {
    use egui::Key;
    Some(match named {
        NamedKey::Enter => Key::Enter,
        NamedKey::Tab => Key::Tab,
        NamedKey::ArrowDown => Key::ArrowDown,
        NamedKey::ArrowLeft => Key::ArrowLeft,
        NamedKey::ArrowRight => Key::ArrowRight,
        NamedKey::ArrowUp => Key::ArrowUp,
        NamedKey::End => Key::End,
        NamedKey::Home => Key::Home,
        NamedKey::PageDown => Key::PageDown,
        NamedKey::PageUp => Key::PageUp,
        NamedKey::Backspace => Key::Backspace,
        NamedKey::Delete => Key::Delete,
        NamedKey::Insert => Key::Insert,
        NamedKey::Escape => Key::Escape,
        NamedKey::Copy => Key::Copy,
        NamedKey::Cut => Key::Cut,
        NamedKey::Paste => Key::Paste,
        NamedKey::F1 => Key::F1,
        NamedKey::F2 => Key::F2,
        NamedKey::F3 => Key::F3,
        NamedKey::F4 => Key::F4,
        NamedKey::F5 => Key::F5,
        NamedKey::F6 => Key::F6,
        NamedKey::F7 => Key::F7,
        NamedKey::F8 => Key::F8,
        NamedKey::F9 => Key::F9,
        NamedKey::F10 => Key::F10,
        NamedKey::F11 => Key::F11,
        NamedKey::F12 => Key::F12,
        _ => return None,
    })
}

/// Runs the interactive `winit` window.
///
/// # Errors
///
/// Propagates `winit` event-loop errors.
fn main() -> Result<(), Box<dyn Error>> {
    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);
    event_loop.run_app(Box::new(App::new()))?;
    Ok(())
}
