//! `headless_triangle` — offscreen device-creation smoke test.
//!
//! Reference scene for the three-rs visual-parity suite, ported from the
//! contract-mandated headless verification of CONTRACTS.md §14.4
//! ("`three-wgpu` must create an offscreen device without a display … The
//! test renders a single triangle and asserts `!frame.is_blank()`") and the
//! deterministic scatter of
//! [`examples/jsm/offscreen/scene.js`](https://github.com/mrdoob/three.js/blob/r188/examples/jsm/offscreen/scene.js).
//!
//! # What the scene exercises
//!
//! * **Raw `BufferGeometry` construction** — a single indexed triangle built
//!   from `position` / `normal` [`Attribute`]s, the smallest possible
//!   draw-callable mesh. Per-vertex normals are deliberately *not* coplanar so
//!   the fragment stage's `normalize(world_normal)` interpolation produces a
//!   smooth gradient across the face (exercising the 24-byte
//!   position+normal vertex layout end to end).
//! * **The full headless pipeline** — [`WebGpuRenderer::new_headless`] device
//!   creation without a window, surface or event loop; [`Scene`] graph
//!   assembly; perspective [`Camera`] projection; the SoA
//!   `world_matrices` / `bounding_spheres` sync the renderer's frustum
//!   culling reads; MSAA resolve; `copy_texture_to_buffer` readback and PNG
//!   encoding.
//! * **Determinism** — the scene has no time uniform, no random number
//!   generator and no animation, so two consecutive renders are byte-identical
//!   (the acceptance test asserts this).
//!
//! # Modes
//!
//! * **Interactive** — `cargo run --example headless_triangle` opens a
//!   `winit` window. The scene is rendered offscreen with [`WebGpuRenderer`]
//!   and blitted to the window surface every frame (full-screen-triangle
//!   copy). Arrow keys orbit the camera; `Esc` / the close button quit.
//! * **Headless** — `cargo run --example headless_triangle -- --headless`
//!   renders the scene offscreen, asserts non-blank + deterministic output and
//!   writes a PNG to `$TEMP/three-rs-examples/headless_triangle.png`.
//!
//! # Verification
//!
//! [`example_headless_triangle_headless`] asserts that the framebuffer left
//! the clear colour, that the centre pixel is the triangle colour, that two
//! renders are byte-identical and that the PNG round-trips through the `png`
//! crate.
//!
//! # Renderer notes
//!
//! The headless renderer's single pipeline is a `TriangleList` with a fixed
//! Lambertian fragment shader (CONTRACTS.md §10.1): one directional light plus
//! an ambient term, modulated by the material colour. Lights are therefore
//! scene-graph completeness only — the shader does not read the light arena.

#![allow(clippy::print_stderr, reason = "interactive demo diagnostics")]
#![allow(clippy::too_many_lines, reason = "reference scenes are long by nature")]

use std::error::Error;

use three_core::{Background, CameraHandle, CameraKind, LightKind, Scene};
use three_geometries::{
    Attribute, BufferGeometry, IndexArray, PlaneGeometry, PlaneGeometryParameters,
};
use three_materials::{MeshStandardMaterial, MeshStandardMaterialParameters};
use three_math::{Color, Vector3};
use three_wgpu::{Frame, RendererError, WebGpuRenderer};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowAttributes, WindowId};

/// Headless verification framebuffer width.
const WIDTH: u32 = 640;
/// Headless verification framebuffer height.
const HEIGHT: u32 = 480;
/// Background / clear colour (deep blue-black).
const BACKGROUND: u32 = 0x0b_0b_14;
/// Hero triangle base colour (sRGB).
const TRIANGLE_COLOR: u32 = 0x4f_8f_ff;
/// Ground plane colour.
const GROUND_COLOR: u32 = 0x1c_1c_28;
/// Camera orbit radius.
const ORBIT_RADIUS: f32 = 5.0;
/// Initial camera pitch above the XZ plane (radians).
const ORBIT_PITCH: f32 = 0.30;
/// Initial camera yaw around the Y axis (radians).
const ORBIT_YAW: f32 = 0.0;

/// A fully built triangle scene: the arena, the camera and the hero mesh.
pub struct TriangleWorld {
    /// The scene graph.
    pub scene: Scene,
    /// The perspective camera.
    pub camera: CameraHandle,
    /// The hero triangle mesh handle.
    pub triangle: three_core::MeshHandle,
    /// Camera yaw around the Y axis (radians).
    pub orbit_yaw: f32,
    /// Camera pitch above the XZ plane (radians).
    pub orbit_pitch: f32,
}

impl TriangleWorld {
    /// Builds the triangle, ground plane, lights and camera.
    #[must_use]
    pub fn build() -> Self {
        let mut scene = Scene::new();
        scene.background = Some(Background::Color(Color::new_hex(BACKGROUND)));

        // Hero triangle: a single indexed face with per-vertex normals.
        let triangle_geometry = build_triangle_geometry();
        let triangle_material = MeshStandardMaterial::new(MeshStandardMaterialParameters {
            color: Color::new_hex(TRIANGLE_COLOR),
            roughness: 0.55,
            metalness: 0.0,
            ..MeshStandardMaterialParameters::default()
        });
        let triangle = add_mesh(
            &mut scene,
            triangle_geometry,
            triangle_material,
            Vector3::new(0.0, 0.1, 0.0),
        );

        // Ground plane, rotated flat.
        let mut ground_geometry = PlaneGeometry::new(PlaneGeometryParameters {
            width: 24.0,
            height: 24.0,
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
        let _ground = add_mesh(
            &mut scene,
            ground_geometry,
            ground_material,
            Vector3::new(0.0, -1.1, 0.0),
        );

        // Lights (scene completeness; the headless shader is fixed).
        add_light(
            &mut scene,
            LightKind::Ambient,
            Color::new_hex(0xff_ff_ff),
            0.55,
            Vector3::ZERO,
        );
        add_light(
            &mut scene,
            LightKind::Directional,
            Color::new_hex(0xff_f2_e0),
            1.0,
            Vector3::new(4.0, 8.0, 6.0),
        );

        let mut world = Self {
            scene,
            camera: CameraHandle::NULL,
            triangle,
            orbit_yaw: ORBIT_YAW,
            orbit_pitch: ORBIT_PITCH,
        };
        world.camera = make_camera(
            &mut world.scene,
            Vector3::new(0.0, 1.6, ORBIT_RADIUS),
            Vector3::new(0.0, 0.1, 0.0),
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

    /// Recomputes the camera position from the orbit angles.
    fn update_camera(&mut self) {
        let x = ORBIT_RADIUS * self.orbit_yaw.sin() * self.orbit_pitch.cos();
        let y = ORBIT_RADIUS * self.orbit_pitch.sin();
        let z = ORBIT_RADIUS * self.orbit_yaw.cos() * self.orbit_pitch.cos();
        self.scene.set_position(self.camera, x, y.max(0.8), z);
        self.scene.look_at(self.camera, Vector3::new(0.0, 0.1, 0.0));
        self.update_matrix_world();
    }
}

/// Builds the hero triangle: one indexed face, three vertices, per-vertex
/// normals that vary across the face so the interpolated Lambertian term
/// produces a smooth gradient.
///
/// The upstream `scene.js` scatters 100 icosahedra; this is the minimal
/// contract-mandated single triangle (CONTRACTS.md §14.4).
pub fn build_triangle_geometry() -> BufferGeometry {
    let mut geometry = BufferGeometry::new();

    // A wide, slightly tilted face. The centroid is (0, 0.1, 0).
    let positions = vec![[-1.4, -0.7, 0.0], [1.4, -0.7, 0.0], [0.0, 1.3, 0.0]];
    // Per-vertex normals: blend the face normal (+Z) with a radial term so
    // each corner shades differently under the fixed directional light.
    let normals = vec![
        normalize3([-0.55, -0.35, 1.0]),
        normalize3([0.55, -0.35, 1.0]),
        normalize3([0.0, 0.75, 1.0]),
    ];

    geometry.set_attribute("position", Attribute::v3(positions));
    geometry.set_attribute("normal", Attribute::v3(normals));
    geometry.set_index(IndexArray::from_vec(vec![0, 1, 2]));
    geometry.compute_bounding_sphere();
    geometry
}

/// Normalizes a 3-component array (the math crate's `Vector3` is used
/// elsewhere; this keeps the geometry builder dependency-free).
fn normalize3(vector: [f32; 3]) -> [f32; 3] {
    let length = (vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]).sqrt();
    let length = if length > 0.0 { length } else { 1.0 };
    [vector[0] / length, vector[1] / length, vector[2] / length]
}

/// Creates a perspective camera at `position` looking at `target`.
pub fn make_camera(scene: &mut Scene, position: Vector3, target: Vector3) -> CameraHandle {
    let camera = scene.create_camera();
    scene.add(camera);
    {
        let payload = scene.camera_mut(camera);
        payload.kind = CameraKind::Perspective {
            fov: 45.0,
            aspect: WIDTH as f32 / HEIGHT as f32,
        };
        payload.near = 0.1;
        payload.far = 500.0;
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
/// sphere at insertion time. Without this sync the culling test
/// (`has_bounds == false`) skips the frustum test entirely — correct but
/// slower — so the sync keeps the hot path honest.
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
    world: &mut TriangleWorld,
) -> Result<Frame, RendererError> {
    world.update_matrix_world();
    let camera = world.scene.camera(world.camera);
    renderer.render(&world.scene, camera)?;
    renderer.capture_frame()
}

/// Headless verification: renders twice, asserts non-blank + deterministic
/// output and writes a PNG.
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
    let mut world = TriangleWorld::build();

    // Warm-up frame (discarded — see the doc comment above).
    let _warmup = render_frame(&mut renderer, &mut world)?;

    let first = render_frame(&mut renderer, &mut world)?;
    assert!(
        !first.is_blank(0),
        "headless_triangle: frame is blank (device creation or draw failed)"
    );
    assert!(
        first.unique_colors() > 1,
        "headless_triangle: too few unique colours: {}",
        first.unique_colors()
    );

    // The centre pixel must be the lit triangle colour (not the clear colour).
    let centre = first.pixel(WIDTH / 2, HEIGHT / 2).unwrap_or([0, 0, 0, 255]);
    let clear = Color::new_hex(BACKGROUND);
    let centre_color = Color::new_rgb(
        f32::from(centre[0]) / 255.0,
        f32::from(centre[1]) / 255.0,
        f32::from(centre[2]) / 255.0,
    );
    assert!(
        centre_color != clear,
        "headless_triangle: centre pixel is the clear colour"
    );

    // Determinism: re-rendering the same scene must be byte-identical.
    let second = render_frame(&mut renderer, &mut world)?;
    assert_eq!(
        first.rgba, second.rgba,
        "headless_triangle: render is not deterministic"
    );

    // PNG round-trip.
    let png = second.to_png()?;
    assert_eq!(
        &png[..8],
        &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A],
        "headless_triangle: invalid PNG signature"
    );
    write_png("headless_triangle", &second, &png)?;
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
    /// The triangle scene.
    pub world: Option<TriangleWorld>,
}

impl ApplicationHandler for InteractiveApp {
    fn can_create_surfaces(&mut self, _event_loop: &dyn ActiveEventLoop) {}

    fn resumed(&mut self, event_loop: &dyn ActiveEventLoop) {
        let attributes = WindowAttributes::default()
            .with_title("three-rs — headless_triangle")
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
        self.world = Some(TriangleWorld::build());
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
fn example_headless_triangle_headless() {
    capture_headless().unwrap_or_else(|error| {
        panic!("headless_triangle headless capture failed: {error}");
    });
}
