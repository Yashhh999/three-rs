//! `raycaster_picking` — interactive cube picking with `Raycaster`.
//!
//! Reference scene for Three.js r188
//! [`examples/webgl_interactive_cubes.html`](https://github.com/mrdoob/three.js/blob/r188/examples/webgl_interactive_cubes.html):
//! a 9×9 grid of coloured cubes on a ground plane. Moving the pointer casts a
//! ray from the camera through the cursor NDC coordinate and highlights the
//! cube under the pointer (scale-up + white material), exactly like the
//! upstream `onDocumentMouseMove` handler.
//!
//! # Modes
//!
//! * **Interactive** — `cargo run --example raycaster_picking` opens a `winit`
//!   window. The scene is rendered offscreen with [`WebGpuRenderer`] and
//!   blitted to the window surface every frame. Pointer movement picks; the
//!   arrow keys orbit the camera; `Esc` / the close button quit.
//! * **Headless** — `cargo run --example raycaster_picking -- --headless`
//!   renders the scene offscreen, picks the centre cube, highlights it and
//!   writes a deterministic PNG to `$TEMP/three-rs-examples/raycaster_picking.png`.
//!
//! # Verification
//!
//! [`example_raycaster_picking_headless`] asserts that both frames are
//! non-blank, that the centre ray hits the expected cube, that highlighting
//! changes the framebuffer and that two renders of the same scene are
//! byte-identical.
//!
//! # Renderer notes
//!
//! The headless renderer's single pipeline is a `TriangleList` with a fixed
//! Lambertian fragment shader (CONTRACTS.md §10.1). Picking therefore uses the
//! broad-phase bounding-sphere intersection of [`Raycaster`] (the same code
//! path the upstream example uses for its first hit test), and the highlight is
//! a transform + material-colour change rather than a shader edit.

#![allow(clippy::print_stderr, reason = "interactive demo diagnostics")]

use std::error::Error;

use three_core::{
    Background, CameraHandle, CameraKind, Intersection, LightHandle, LightKind, MeshHandle,
    ObjectHandle, ObjectKind, Raycaster, Scene,
};
use three_geometries::{
    BoxGeometry, BoxGeometryParameters, BufferGeometry, PlaneGeometry, PlaneGeometryParameters,
};
use three_materials::{MeshBasicMaterial, MeshBasicMaterialParameters};
use three_math::{Color, Vector2, Vector3};
use three_wgpu::{Frame, RendererError, WebGpuRenderer};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowAttributes, WindowId};

/// Headless framebuffer width.
const WIDTH: u32 = 640;
/// Headless framebuffer height.
const HEIGHT: u32 = 480;
/// Number of cubes along each grid axis (odd, so a cube sits exactly at the
/// origin and the centre ray has an unambiguous hit).
const GRID: u32 = 9;
/// Centre-to-centre spacing of the grid.
const SPACING: f32 = 1.1;
/// Edge length of every cube.
const CUBE_SIZE: f32 = 0.8;
/// Background / clear colour (deep indigo).
const BACKGROUND: u32 = 0x1a_1a_2e;
/// Ground plane colour.
const GROUND_COLOR: u32 = 0x2a_2a_3e;
/// Highlight colour applied to the picked cube.
const HIGHLIGHT_COLOR: u32 = 0xff_ff_ff;
/// Scale applied to the picked cube.
const HIGHLIGHT_SCALE: f32 = 1.25;
/// Camera orbit radius.
const ORBIT_RADIUS: f32 = 16.0;
/// Initial camera pitch (radians).
const ORBIT_PITCH: f32 = 0.35;

/// A fully built picking scene: the arena, the camera and the cube handles.
struct PickingWorld {
    /// The scene graph.
    scene: Scene,
    /// The perspective camera.
    camera: CameraHandle,
    /// Every cube mesh, row-major (`z * GRID + x`).
    cubes: Vec<MeshHandle>,
    /// The original colour of every cube (for restoring after a pick).
    base_colors: Vec<Color>,
    /// Index of the currently highlighted cube, if any.
    hovered: Option<usize>,
    /// Camera yaw around the Y axis (radians).
    orbit_yaw: f32,
    /// Camera pitch above the XZ plane (radians).
    orbit_pitch: f32,
}

impl PickingWorld {
    /// Builds the grid, ground plane, lights and camera.
    #[must_use]
    pub fn build() -> Self {
        let mut scene = Scene::new();
        scene.background = Some(Background::Color(Color::new_hex(BACKGROUND)));

        // Ground plane.
        let ground = PlaneGeometry::new(PlaneGeometryParameters {
            width: 30.0,
            height: 30.0,
            ..PlaneGeometryParameters::new()
        });
        let ground_material = MeshBasicMaterial::new(MeshBasicMaterialParameters {
            color: Color::new_hex(GROUND_COLOR),
            ..MeshBasicMaterialParameters::default()
        });
        add_mesh(
            &mut scene,
            ground.into_buffer_geometry(),
            ground_material,
            Vector3::new(0.0, -0.6, 0.0),
        );

        // Cube grid.
        let mut cubes = Vec::new();
        let mut base_colors = Vec::new();
        let half = (GRID as f32 - 1.0) * SPACING / 2.0;
        for z in 0..GRID {
            for x in 0..GRID {
                let index = z * GRID + x;
                let hue = index as f32 / (GRID * GRID) as f32;
                let color = Color::new_hsl(hue, 0.7, 0.55);
                let geometry = BoxGeometry::new(BoxGeometryParameters {
                    width: CUBE_SIZE,
                    height: CUBE_SIZE,
                    depth: CUBE_SIZE,
                    ..BoxGeometryParameters::new()
                });
                let material = MeshBasicMaterial::new(MeshBasicMaterialParameters {
                    color,
                    ..MeshBasicMaterialParameters::default()
                });
                let mesh = add_mesh(
                    &mut scene,
                    geometry.into_buffer_geometry(),
                    material,
                    Vector3::new(
                        x as f32 * SPACING - half,
                        0.0,
                        z as f32 * SPACING - half,
                    ),
                );
                cubes.push(mesh);
                base_colors.push(color);
            }
        }

        // Lights (scene completeness; the headless shader is fixed).
        add_light(
            &mut scene,
            LightKind::Ambient,
            Color::new_hex(0xff_ff_ff),
            0.6,
            Vector3::ZERO,
        );
        add_light(
            &mut scene,
            LightKind::Directional,
            Color::new_hex(0xff_ff_ff),
            1.0,
            Vector3::new(5.0, 10.0, 7.0),
        );

        let mut world = Self {
            scene,
            camera: CameraHandle::NULL,
            cubes,
            base_colors,
            hovered: None,
            orbit_yaw: 0.0,
            orbit_pitch: ORBIT_PITCH,
        };
        world.camera = make_camera(
            &mut world.scene,
            Vector3::new(0.0, 5.5, 15.0),
            Vector3::ZERO,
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

    /// Casts a ray through `ndc` and returns the sorted intersections.
    #[must_use]
    pub fn pick(&self, ndc: Vector2) -> Vec<Intersection> {
        let mut raycaster = Raycaster::new();
        if raycaster
            .set_from_camera(&ndc, &self.scene, self.camera)
            .is_err()
        {
            return Vec::new();
        }
        let objects: Vec<ObjectHandle> = self
            .cubes
            .iter()
            .map(|&cube| ObjectHandle::from(cube))
            .collect();
        raycaster.intersect_objects(&self.scene, &objects, false)
    }

    /// Highlights `index` (or restores the previous highlight when `None`).
    pub fn set_hovered(&mut self, index: Option<usize>) {
        if self.hovered == index {
            return;
        }
        if let Some(previous) = self.hovered {
            self.scene.set_scale(self.cubes[previous], 1.0, 1.0, 1.0);
            let material_handle = self.scene.mesh(self.cubes[previous]).material;
            if let Some(material) = self
                .scene
                .world
                .material_mut::<MeshBasicMaterial>(material_handle)
            {
                material.parameters.color = self.base_colors[previous];
            }
        }
        if let Some(next) = index {
            self.scene.set_scale(
                self.cubes[next],
                HIGHLIGHT_SCALE,
                HIGHLIGHT_SCALE,
                HIGHLIGHT_SCALE,
            );
            let material_handle = self.scene.mesh(self.cubes[next]).material;
            if let Some(material) = self
                .scene
                .world
                .material_mut::<MeshBasicMaterial>(material_handle)
            {
                material.parameters.color = Color::new_hex(HIGHLIGHT_COLOR);
            }
        }
        self.hovered = index;
    }

    /// Orbits the camera yaw by `delta` radians.
    pub fn orbit(&mut self, delta: f32) {
        self.orbit_yaw += delta;
        self.update_camera();
    }

    /// Orbits the camera pitch by `delta` radians (clamped to the upper hemisphere).
    pub fn orbit_pitch(&mut self, delta: f32) {
        self.orbit_pitch = (self.orbit_pitch + delta).clamp(-0.2, 1.4);
        self.update_camera();
    }

    /// Recomputes the camera position from the orbit angles.
    fn update_camera(&mut self) {
        let x = ORBIT_RADIUS * self.orbit_yaw.sin() * self.orbit_pitch.cos();
        let y = ORBIT_RADIUS * self.orbit_pitch.sin();
        let z = ORBIT_RADIUS * self.orbit_yaw.cos() * self.orbit_pitch.cos();
        self.scene.set_position(self.camera, x, y.max(1.0), z);
        self.scene.look_at(self.camera, Vector3::ZERO);
        self.update_matrix_world();
    }
}

/// Creates a perspective camera at `position` looking at `target`.
fn make_camera(scene: &mut Scene, position: Vector3, target: Vector3) -> CameraHandle {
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
fn add_mesh(
    scene: &mut Scene,
    geometry: BufferGeometry,
    material: MeshBasicMaterial,
    position: Vector3,
) -> MeshHandle {
    let geometry_handle = scene.world.insert_geometry(geometry);
    let material_handle = scene.world.insert_material(material);
    let mesh = scene.create_mesh(geometry_handle, material_handle);
    scene.add(mesh);
    scene.set_position(mesh, position.x, position.y, position.z);
    mesh
}

/// Inserts a light payload and parents it to the root.
fn add_light(
    scene: &mut Scene,
    kind: LightKind,
    color: Color,
    intensity: f32,
    position: Vector3,
) -> LightHandle {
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

/// Computes every mesh geometry's bounding sphere and copies it into the SoA
/// hot array.
///
/// The renderer's frustum culling and [`Raycaster`]'s broad phase both read
/// [`three_core::World::bounding_spheres`], which is only seeded with an empty
/// sphere at insertion time. Primitive generators leave `bounding_sphere` as
/// `None` (Three.js computes it lazily), so it is computed here on first use.
fn sync_bounding_spheres(scene: &mut Scene) {
    let mut meshes = Vec::new();
    for (index, object) in scene.world.objects.iter() {
        if let ObjectKind::Mesh(mesh_handle) = object.kind {
            meshes.push((usize::try_from(index).unwrap_or(usize::MAX), mesh_handle));
        }
    }
    for (index, mesh_handle) in meshes {
        let Some(mesh) = scene.world.mesh(mesh_handle) else {
            continue;
        };
        let geometry_handle = mesh.geometry;
        let sphere = {
            let Some(geometry) = scene.world.geometry_mut::<BufferGeometry>(geometry_handle) else {
                continue;
            };
            if geometry.bounding_sphere.is_none() {
                geometry.compute_bounding_sphere();
            }
            geometry.bounding_sphere
        };
        if let Some(sphere) = sphere {
            if let Some(slot) = scene.world.bounding_spheres.get_mut(index) {
                *slot = sphere;
            }
        }
    }
}

/// Renders the scene offscreen and returns the frame.
fn render_frame(
    renderer: &mut WebGpuRenderer,
    world: &mut PickingWorld,
) -> Result<Frame, RendererError> {
    world.update_matrix_world();
    let camera = world.scene.camera(world.camera);
    renderer.render(&world.scene, camera)?;
    renderer.capture_frame()
}

/// Headless verification: renders, picks, highlights and writes a PNG.
///
/// # Errors
///
/// Propagates renderer, PNG-encoding and I/O errors.
pub fn capture_headless() -> Result<(), Box<dyn Error>> {
    let mut renderer = WebGpuRenderer::new_headless(WIDTH, HEIGHT)?;
    renderer.set_clear_color(Color::new_hex(BACKGROUND), 1.0);
    let mut world = PickingWorld::build();

    // Frame 1: the untouched grid.
    let first = render_frame(&mut renderer, &mut world)?;
    assert!(
        !first.is_blank(0),
        "raycaster_picking: first frame is blank"
    );
    assert!(
        first.unique_colors() > 8,
        "raycaster_picking: first frame has too few colours"
    );

    // Pick the centre of the grid. `Raycaster`'s broad phase reports every
    // bounding sphere the ray intersects, sorted by distance, so the centre
    // cube is among the hits even when a nearer cube's sphere is clipped
    // first (the upstream example refines with a triangle test).
    let hits = world.pick(Vector2::new(0.0, 0.0));
    assert!(
        !hits.is_empty(),
        "raycaster_picking: centre ray missed every cube"
    );
    let centre_index = usize::try_from((GRID / 2) * GRID + GRID / 2).unwrap_or(0);
    let centre_object = ObjectHandle::from(world.cubes[centre_index]);
    assert!(
        hits.iter().any(|hit| hit.object == centre_object),
        "raycaster_picking: centre ray must pass through the centre cube"
    );
    let picked = hits[0].object;
    let picked_index = world
        .cubes
        .iter()
        .position(|&cube| ObjectHandle::from(cube) == picked)
        .unwrap_or(usize::MAX);
    assert!(
        picked_index < world.cubes.len(),
        "raycaster_picking: picked object is not a cube"
    );
    assert!(
        hits[0].distance > 0.0 && hits[0].distance < 100.0,
        "raycaster_picking: hit distance out of range"
    );

    // Frame 2: highlight the picked cube.
    eprintln!(
        "DEBUG picked_index={picked_index} hits={} first_unique={} draw_calls={} triangles={} list_len={}",
        hits.len(),
        first.unique_colors(),
        renderer.info.render.draw_calls,
        renderer.info.render.triangles,
        renderer.render_list.len(),
    );
    for (x, y) in [(0, 0), (320, 240), (320, 100), (320, 400), (100, 240), (540, 240)] {
        eprintln!("DEBUG pixel({x},{y})={:?}", first.pixel(x, y));
    }
    let material_handle = world.scene.mesh(world.cubes[40]).material;
    eprintln!(
        "DEBUG cube40 material={:?}",
        world.scene.world.material::<MeshBasicMaterial>(material_handle).map(|m| m.parameters.color)
    );
    world.set_hovered(Some(picked_index));
    eprintln!(
        "DEBUG cube scale={:?}",
        world.scene.object(ObjectHandle::from(world.cubes[picked_index])).scale
    );
    let second = render_frame(&mut renderer, &mut world)?;
    eprintln!("DEBUG second_unique={}", second.unique_colors());
    assert!(
        !second.is_blank(0),
        "raycaster_picking: highlighted frame is blank"
    );
    assert_ne!(
        first.rgba, second.rgba,
        "raycaster_picking: highlighting must change the framebuffer"
    );

    // Determinism: re-rendering the same scene must be byte-identical.
    let third = render_frame(&mut renderer, &mut world)?;
    assert_eq!(
        second.rgba, third.rgba,
        "raycaster_picking: render is not deterministic"
    );

    // PNG round-trip.
    let png = second.to_png()?;
    assert_eq!(
        &png[..8],
        &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A],
        "raycaster_picking: invalid PNG signature"
    );
    write_png("raycaster_picking", &second, &png)?;
    Ok(())
}

/// Writes `png` to `$TEMP/three-rs-examples/<name>.png`.
fn write_png(name: &str, frame: &Frame, png: &[u8]) -> Result<(), Box<dyn Error>> {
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
/// writes it to the window surface, flipping Y (the render target is
/// top-to-bottom, the window framebuffer is top-to-bottom as well, so the
/// flip compensates for the projection's Y orientation).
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

/// Blits the headless renderer's render target to a `winit` window surface.
struct Presenter {
    /// The window surface.
    surface: wgpu::Surface<'static>,
    /// The surface colour format.
    format: wgpu::TextureFormat,
    /// The blit bind-group layout.
    bind_group_layout: wgpu::BindGroupLayout,
    /// The blit render pipeline.
    pipeline: wgpu::RenderPipeline,
    /// The blit texture sampler.
    sampler: wgpu::Sampler,
    /// Current surface width.
    width: u32,
    /// Current surface height.
    height: u32,
}

impl Presenter {
    /// Creates the surface, blit pipeline and sampler for `window`.
    ///
    /// # Errors
    ///
    /// Propagates `wgpu` surface-creation errors.
    fn new(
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

        let shader = device.inner.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("three-rs blit shader"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(BLIT_WGSL)),
        });
        let bind_group_layout = device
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
        let pipeline_layout = device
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
    fn resize(&mut self, renderer: &WebGpuRenderer, width: u32, height: u32) {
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
    fn present(&self, renderer: &WebGpuRenderer) -> Result<(), RendererError> {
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
        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = renderer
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
struct InteractiveApp {
    /// The leaked window (the surface borrows it for `'static`).
    window: Option<&'static dyn Window>,
    /// The surface blitter.
    presenter: Option<Presenter>,
    /// The offscreen renderer.
    renderer: Option<WebGpuRenderer>,
    /// The picking scene.
    world: Option<PickingWorld>,
}

impl ApplicationHandler for InteractiveApp {
    fn can_create_surfaces(&mut self, _event_loop: &dyn ActiveEventLoop) {}

    fn resumed(&mut self, event_loop: &dyn ActiveEventLoop) {
        let attributes = WindowAttributes::default()
            .with_title("three-rs — raycaster_picking")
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
        self.world = Some(PickingWorld::build());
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
            WindowEvent::PointerMoved { position, .. } => {
                let ndc = Vector2::new(
                    (2.0 * position.x / WIDTH as f64 - 1.0) as f32,
                    (1.0 - 2.0 * position.y / HEIGHT as f64) as f32,
                );
                if let Some(world) = self.world.as_mut() {
                    let hits = world.pick(ndc);
                    let index = hits.first().and_then(|hit| {
                        world
                            .cubes
                            .iter()
                            .position(|&cube| ObjectHandle::from(cube) == hit.object)
                    });
                    world.set_hovered(index);
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if event.state == ElementState::Pressed {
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
    fn redraw(&mut self) -> Result<(), RendererError> {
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
fn run_interactive() -> Result<(), Box<dyn Error>> {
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
fn example_raycaster_picking_headless() {
    capture_headless().unwrap_or_else(|error| {
        panic!("raycaster_picking headless capture failed: {error}");
    });
}
