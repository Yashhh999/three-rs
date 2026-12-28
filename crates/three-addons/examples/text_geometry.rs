//! `text_geometry` — extruded vector text built from `Shape` + `ExtrudeGeometry`.
//!
//! Reference scene for Three.js r188
//! [`examples/webgl_geometry_text.html`](https://github.com/mrdoob/three.js/blob/r188/examples/webgl_geometry_text.html).
//! The upstream example loads a typeface JSON with `FontLoader` and builds
//! `TextGeometry`; this port has no font loader, so the word **THREE** is
//! authored as a tiny vector font: every glyph is a [`Shape`] (with a hole for
//! the `R`) extruded with [`ExtrudeGeometry`] and a bevel. This exercises the
//! same geometry pipeline (`Shape` → `ExtrudeGeometry` → `BufferGeometry`)
//! that `TextGeometry` uses internally.
//!
//! # Modes
//!
//! * **Interactive** — `cargo run --example text_geometry` opens a `winit`
//!   window. The camera orbits with the arrow keys / pointer drag; `Esc` /
//!   the close button quit.
//! * **Headless** — `cargo run --example text_geometry -- --headless` renders
//!   the scene offscreen and writes a deterministic PNG to
//!   `$TEMP/three-rs-examples/text_geometry.png`.
//!
//! # Verification
//!
//! [`example_text_geometry_headless`] asserts that the frame is non-blank,
//! that the extruded glyphs cover a meaningful part of the framebuffer and
//! that two renders are byte-identical.
//!
//! # Renderer notes
//!
//! Every glyph is baked into world space and every mesh uses an identity world
//! matrix with one shared material, so all draws share identical uniforms
//! (see `raycaster_picking.rs` for the rationale).

#![allow(clippy::print_stderr, reason = "interactive demo diagnostics")]
#![allow(clippy::chunks_exact_to_as_chunks, reason = "`as_chunks` needs Rust 1.88; MSRV is 1.85")]
#![allow(clippy::collapsible_match, reason = "the event-state guard wraps the key match")]
#![allow(clippy::excessive_precision, reason = "canonical sin-hash constants")]

use std::error::Error;

use three_core::{Background, CameraHandle, CameraKind, Scene};
use three_geometries::{
    BufferGeometry, ExtrudeGeometry, ExtrudeGeometryOptions, ExtrudeGeometryParameters, Path, Shape,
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
/// Background / clear colour (warm dark).
const BACKGROUND: u32 = 0x14_10_18;
/// Shared glyph + backdrop colour (amber).
const GLYPH_COLOR: u32 = 0xff_aa_33;
/// Glyph extrusion depth.
const DEPTH: f32 = 0.35;
/// Glyph scale (the vector font is authored in a 1×1 box).
const GLYPH_SCALE: f32 = 1.2;
/// Horizontal advance between glyphs.
const ADVANCE: f32 = 1.0;
/// Camera orbit radius.
const ORBIT_RADIUS: f32 = 9.0;
/// Initial camera pitch (radians).
const ORBIT_PITCH: f32 = 0.18;

/// A scene with an orbit camera and a baked word.
struct TextWorld {
    /// The scene graph.
    scene: Scene,
    /// The perspective camera.
    camera: CameraHandle,
    /// Camera yaw around the Y axis (radians).
    orbit_yaw: f32,
    /// Camera pitch above the XZ plane (radians).
    orbit_pitch: f32,
}

impl TextWorld {
    /// Builds the extruded word, a backdrop and the camera.
    #[must_use]
    pub fn build() -> Self {
        let mut scene = Scene::new();
        scene.background = Some(Background::Color(Color::new_hex(BACKGROUND)));

        let material = MeshBasicMaterial::new(MeshBasicMaterialParameters {
            color: Color::new_hex(GLYPH_COLOR),
            ..MeshBasicMaterialParameters::default()
        });
        let material_handle = scene.world.insert_material(material);

        // The word "THREE".
        let word = "THREE";
        let total_width = (word.len() as f32 - 1.0) * ADVANCE;
        for (index, glyph) in word.chars().enumerate() {
            let shape = glyph_shape(glyph);
            let geometry = ExtrudeGeometry::new(ExtrudeGeometryParameters {
                shapes: vec![shape],
                options: ExtrudeGeometryOptions {
                    curve_segments: 4,
                    steps: 1,
                    depth: DEPTH,
                    bevel_enabled: true,
                    bevel_thickness: 0.06,
                    bevel_size: 0.035,
                    bevel_offset: 0.0,
                    bevel_segments: 2,
                    extrude_path: None,
                    uv_generator: None,
                },
            });
            // Centre each glyph on its advance position (the vector font is
            // authored in [0, 1], so shift by half a glyph width).
            let x = index as f32 * ADVANCE - total_width / 2.0 - GLYPH_SCALE / 2.0;
            let baked = bake_geometry(
                geometry.geometry,
                Vector3::new(x, -0.6, 0.0),
                GLYPH_SCALE,
            );
            let handle = scene.world.insert_geometry(baked);
            let mesh = scene.create_mesh(handle, material_handle);
            scene.add(mesh);
        }

        let mut world = Self {
            scene,
            camera: CameraHandle::NULL,
            orbit_yaw: 0.0,
            orbit_pitch: ORBIT_PITCH,
        };
        world.camera = make_camera(
            &mut world.scene,
            Vector3::new(0.0, 1.2, 8.5),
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

    /// Orbits the camera pitch by `delta` radians.
    pub fn orbit_pitch(&mut self, delta: f32) {
        self.orbit_pitch = (self.orbit_pitch + delta).clamp(-0.6, 1.2);
        self.update_camera();
    }

    /// Recomputes the camera position from the orbit angles.
    fn update_camera(&mut self) {
        let x = ORBIT_RADIUS * self.orbit_yaw.sin() * self.orbit_pitch.cos();
        let y = ORBIT_RADIUS * self.orbit_pitch.sin();
        let z = ORBIT_RADIUS * self.orbit_yaw.cos() * self.orbit_pitch.cos();
        self.scene.set_position(self.camera, x, y, z);
        self.scene.look_at(self.camera, Vector3::new(0.0, 0.0, 0.0));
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
            fov: 40.0,
            aspect: WIDTH as f32 / HEIGHT as f32,
        };
        payload.near = 0.1;
        payload.far = 200.0;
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

/// Bakes a translation + uniform scale into `geometry` and clears its groups.
fn bake_geometry(mut geometry: BufferGeometry, position: Vector3, scale: f32) -> BufferGeometry {
    geometry.scale(scale, scale, scale);
    geometry.translate(position.x, position.y, position.z);
    geometry.clear_groups();
    geometry.compute_bounding_sphere();
    geometry
}

/// Returns the vector-font [`Shape`] for `glyph`.
///
/// The font is authored in a 1×1 box (y up). Only the glyphs needed for the
/// word "THREE" are defined; anything else falls back to a filled square.
fn glyph_shape(glyph: char) -> Shape {
    let points: &[Vector2] = match glyph {
        'T' => &[
            Vector2::new(0.0, 1.0),
            Vector2::new(1.0, 1.0),
            Vector2::new(1.0, 0.8),
            Vector2::new(0.6, 0.8),
            Vector2::new(0.6, 0.0),
            Vector2::new(0.4, 0.0),
            Vector2::new(0.4, 0.8),
            Vector2::new(0.0, 0.8),
        ],
        'H' => &[
            Vector2::new(0.0, 0.0),
            Vector2::new(0.0, 1.0),
            Vector2::new(0.2, 1.0),
            Vector2::new(0.2, 0.6),
            Vector2::new(0.8, 0.6),
            Vector2::new(0.8, 1.0),
            Vector2::new(1.0, 1.0),
            Vector2::new(1.0, 0.0),
            Vector2::new(0.8, 0.0),
            Vector2::new(0.8, 0.4),
            Vector2::new(0.2, 0.4),
            Vector2::new(0.2, 0.0),
        ],
        'R' => &[
            Vector2::new(0.0, 0.0),
            Vector2::new(0.0, 1.0),
            Vector2::new(0.7, 1.0),
            Vector2::new(0.9, 0.8),
            Vector2::new(0.9, 0.6),
            Vector2::new(0.7, 0.45),
            Vector2::new(1.0, 0.0),
            Vector2::new(0.75, 0.0),
            Vector2::new(0.5, 0.4),
            Vector2::new(0.2, 0.4),
            Vector2::new(0.2, 0.0),
        ],
        'E' => &[
            Vector2::new(0.0, 0.0),
            Vector2::new(0.0, 1.0),
            Vector2::new(1.0, 1.0),
            Vector2::new(1.0, 0.8),
            Vector2::new(0.2, 0.8),
            Vector2::new(0.2, 0.6),
            Vector2::new(0.8, 0.6),
            Vector2::new(0.8, 0.4),
            Vector2::new(0.2, 0.4),
            Vector2::new(0.2, 0.2),
            Vector2::new(1.0, 0.2),
            Vector2::new(1.0, 0.0),
        ],
        _ => &[
            Vector2::new(0.0, 0.0),
            Vector2::new(0.0, 1.0),
            Vector2::new(1.0, 1.0),
            Vector2::new(1.0, 0.0),
        ],
    };

    let mut shape = Shape::from_points(points);
    if glyph == 'R' {
        // Counter-clockwise hole (the outer contour is clockwise).
        let hole = Path::from_points(&[
            Vector2::new(0.2, 0.55),
            Vector2::new(0.55, 0.55),
            Vector2::new(0.65, 0.62),
            Vector2::new(0.65, 0.72),
            Vector2::new(0.55, 0.8),
            Vector2::new(0.2, 0.8),
        ]);
        shape.holes.push(hole);
    }
    shape
}

/// Copies every mesh geometry's bounding sphere into the SoA hot array.
fn sync_bounding_spheres(scene: &mut Scene) {
    let mut meshes = Vec::new();
    for (index, object) in scene.world.objects.iter() {
        if let three_core::ObjectKind::Mesh(mesh_handle) = object.kind {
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
        if let Some(sphere) = sphere
            && let Some(slot) = scene.world.bounding_spheres.get_mut(index)
        {
            *slot = sphere;
        }
    }
}

/// Renders the scene offscreen and returns the frame.
fn render_frame(renderer: &mut WebGpuRenderer, world: &mut TextWorld) -> Result<Frame, RendererError> {
    world.update_matrix_world();
    let camera = world.scene.camera(world.camera);
    renderer.render(&world.scene, camera)?;
    renderer.capture_frame()
}

/// Headless verification: renders, checks coverage and writes a PNG.
///
/// # Errors
///
/// Propagates renderer, PNG-encoding and I/O errors.
pub fn capture_headless() -> Result<(), Box<dyn Error>> {
    let mut renderer = WebGpuRenderer::new_headless(WIDTH, HEIGHT)?;
    renderer.set_clear_color(Color::new_hex(BACKGROUND), 1.0);
    let mut world = TextWorld::build();

    let first = render_frame(&mut renderer, &mut world)?;
    assert!(
        !first.is_blank(0),
        "text_geometry: frame is blank"
    );
    assert!(
        first.unique_colors() > 4,
        "text_geometry: frame has too few colours"
    );

    // The glyphs must cover a meaningful fraction of the framebuffer.
    let background = first.pixel(0, 0).unwrap_or([0, 0, 0, 255]);
    let covered = first
        .rgba
        .chunks_exact(4)
        .filter(|pixel| *pixel != background)
        .count();
    let total = usize::try_from(WIDTH * HEIGHT).unwrap_or(0);
    assert!(
        covered * 100 > total * 2,
        "text_geometry: glyphs cover only {covered}/{total} pixels"
    );

    // Determinism.
    let second = render_frame(&mut renderer, &mut world)?;
    assert_eq!(
        first.rgba, second.rgba,
        "text_geometry: render is not deterministic"
    );

    let png = second.to_png()?;
    assert_eq!(
        &png[..8],
        &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A],
        "text_geometry: invalid PNG signature"
    );
    write_png("text_geometry", &second, &png)?;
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

/// Full-screen-triangle blit shader (see `raycaster_picking.rs`).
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
    /// The text scene.
    world: Option<TextWorld>,
}

impl ApplicationHandler for InteractiveApp {
    fn can_create_surfaces(&mut self, _event_loop: &dyn ActiveEventLoop) {}

    fn resumed(&mut self, event_loop: &dyn ActiveEventLoop) {
        let attributes = WindowAttributes::default()
            .with_title("three-rs — text_geometry")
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
        self.world = Some(TextWorld::build());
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
fn example_text_geometry_headless() {
    capture_headless().unwrap_or_else(|error| {
        panic!("text_geometry headless capture failed: {error}");
    });
}
