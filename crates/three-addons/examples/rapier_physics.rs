//! `rapier_physics` — a `rapier3d` rigid-body simulation synced into an
//! `InstancedMesh`.
//!
//! 2,048 dynamic rigid bodies (1,024 cubes + 1,024 spheres) are spawned in a
//! grid above a fixed ground plane and fall under gravity. Every physics step
//! each body's translation + rotation is written into the `instanceMatrix`
//! attribute of its shape's [`InstancedBufferGeometry`], and the stream is
//! uploaded once per frame.
//!
//! # Renderer note: two instanced meshes
//!
//! The storage-instancing path stages per-object data at buffer offset 0, so a
//! single render pass containing two instanced meshes would collapse both
//! draws onto the last write. This example therefore draws the cubes and the
//! spheres in two separate [`WebGpuRenderer::render`] passes (into two render
//! targets) and composites them with a fullscreen alpha blit. The renderer's
//! instance cache is keyed by `(GeometryHandle, instance_count)`, so the
//! alternating geometry handles also force a per-pass re-collection of the
//! instance stream — no explicit cache invalidation is needed.
//!
//! # Running
//!
//! ```bash
//! cargo run --example rapier_physics -- --headless
//! cargo run --example rapier_physics -- --headless --frames 240
//! cargo run --example rapier_physics
//! cargo test --example rapier_physics
//! ```
//!
//! The interactive mode opens a `winit` window: arrow keys / WASD orbit,
//! mouse drag orbits, wheel zooms, `R` resets, `Space` pauses, `Esc` quits.

#![allow(
    clippy::too_many_lines,
    reason = "reference scenes are long by nature"
)]

use std::error::Error;
use std::path::{Path, PathBuf};
use std::time::Instant;

use rapier3d::prelude::*;
use three_core::{
    Background, CameraHandle, CameraKind, GeometryHandle, LightKind, ObjectHandle, Scene,
};
use three_geometries::{
    Attribute, BoxGeometry, BoxGeometryParameters, BufferGeometry, InstancedBufferGeometry,
    PlaneGeometry, PlaneGeometryParameters, SphereGeometry, SphereGeometryParameters,
};
use three_materials::{MeshStandardMaterial, MeshStandardMaterialParameters};
use three_math::{Color, Matrix4, Quaternion, Vector3};
use three_wgpu::{
    Device, Frame, RendererError, RenderTarget, WebGpuRenderer, WindowedRenderer,
    WindowedRendererConfig,
};
use winit::application::ApplicationHandler;
use winit::event::{
    ButtonSource, ElementState, MouseButton, MouseScrollDelta, WindowEvent,
};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::WindowId;

/// Headless verification framebuffer width.
const WIDTH: u32 = 960;
/// Headless verification framebuffer height.
const HEIGHT: u32 = 540;
/// Interactive window width.
const INTERACTIVE_WIDTH: u32 = 1280;
/// Interactive window height.
const INTERACTIVE_HEIGHT: u32 = 720;
/// Clear colour (deep space blue), matching `scene.background`.
const CLEAR_COLOR: u32 = 0x0a_0a_14;
/// Total dynamic body count (cubes + spheres).
const BODY_COUNT: u32 = 2048;
/// Cube body count.
const CUBE_COUNT: u32 = BODY_COUNT / 2;
/// Sphere body count.
const SPHERE_COUNT: u32 = BODY_COUNT / 2;
/// Cube edge length.
const CUBE_SIZE: f32 = 0.5;
/// Sphere radius.
const SPHERE_RADIUS: f32 = 0.25;
/// Ground plane half-extent (the arena is square).
const ARENA_HALF: f32 = 12.0;
/// Ground collider half-height; its top surface sits at `y = 0`.
const GROUND_HALF_HEIGHT: f32 = 0.5;
/// Spawn height of the first body layer.
const SPAWN_HEIGHT: f32 = 6.0;
/// Vertical gap between spawn layers.
const LAYER_GAP: f32 = 0.9;
/// Horizontal grid spacing (bodies are 0.5 wide, so this leaves a gap).
const GRID_SPACING: f32 = 0.7;
/// Fixed physics timestep (60 Hz).
const PHYSICS_DT: f32 = 1.0 / 60.0;
/// Default number of headless physics steps (4 simulated seconds).
const HEADLESS_STEPS: u32 = 240;
/// Maximum physics substeps per rendered frame (spiral-of-death guard).
const MAX_SUBSTEPS: u32 = 4;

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
    /// Total dynamic body count.
    body_count: u32,
    /// Cube body count.
    cube_count: u32,
    /// Sphere body count.
    sphere_count: u32,
    /// Mean body height before the simulation stepped.
    initial_mean_y: f32,
    /// Mean body height after the simulation stepped.
    final_mean_y: f32,
    /// Whether the bodies fell (`initial_mean_y - final_mean_y > 2`).
    bodies_moved: bool,
    /// Fraction of bodies sleeping after the simulation stepped.
    sleeping_fraction: f32,
    /// Mean linear speed after the simulation stepped.
    mean_speed: f32,
    /// Whether the bodies settled near the ground.
    settled: bool,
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
        writeln!(f, "body_count:       {}", self.body_count)?;
        writeln!(f, "cube_count:       {}", self.cube_count)?;
        writeln!(f, "sphere_count:     {}", self.sphere_count)?;
        writeln!(
            f,
            "mean_y:           {:.3} -> {:.3} (moved={})",
            self.initial_mean_y, self.final_mean_y, self.bodies_moved
        )?;
        writeln!(
            f,
            "sleeping:         {:.2}  mean_speed: {:.4}  settled={}",
            self.sleeping_fraction, self.mean_speed, self.settled
        )?;
        writeln!(f, "frame_time_ms:    {:.2}", self.frame_time_ms)?;
        writeln!(
            f,
            "png:              {} ({} bytes)",
            self.png_path.display(),
            self.png_bytes
        )
    }
}

/// The rapier simulation: a fixed ground plane plus 2,048 dynamic bodies.
struct PhysicsSim {
    /// The rapier world (gravity, integration parameters, body / collider sets).
    world: PhysicsWorld,
    /// Handles of the cube bodies.
    cubes: Vec<RigidBodyHandle>,
    /// Handles of the sphere bodies.
    spheres: Vec<RigidBodyHandle>,
}

impl PhysicsSim {
    /// Builds the world: a fixed ground cuboid and a 32x32x2 grid of dynamic
    /// bodies (alternating cubes and spheres) spawned above the arena.
    fn build() -> Self {
        let mut world = PhysicsWorld::new();
        world.integration_parameters.dt = PHYSICS_DT;
        world.integration_parameters.num_solver_iterations = 4;

        // Fixed ground: a cuboid whose top surface is at y = 0.
        world.insert(
            RigidBodyBuilder::fixed().translation(Vector::new(
                0.0,
                -GROUND_HALF_HEIGHT,
                0.0,
            )),
            ColliderBuilder::cuboid(ARENA_HALF, GROUND_HALF_HEIGHT, ARENA_HALF)
                .friction(0.9)
                .restitution(0.0),
        );

        // 32 x 32 x 2 grid, alternating cube / sphere by index parity.
        let per_layer = (BODY_COUNT / 2) as usize;
        let side = (per_layer as f64).sqrt() as usize;
        let half = (side as f32 - 1.0) * GRID_SPACING * 0.5;
        let mut cubes = Vec::with_capacity(CUBE_COUNT as usize);
        let mut spheres = Vec::with_capacity(SPHERE_COUNT as usize);
        for index in 0..BODY_COUNT as usize {
            let layer = index / per_layer;
            let cell = index % per_layer;
            let gx = cell % side;
            let gz = cell / side;
            let x = gx as f32 * GRID_SPACING - half;
            let z = gz as f32 * GRID_SPACING - half;
            let y = SPAWN_HEIGHT + layer as f32 * LAYER_GAP;
            // Deterministic sub-cell jitter so the pile is not a perfect lattice.
            let jitter = |seed: usize| -> f32 {
                (seed as f32 * 0.754_877_666_2).fract() - 0.5
            };
            let translation =
                Vector::new(x + jitter(index) * 0.08, y, z + jitter(index + 7919) * 0.08);
            let body = RigidBodyBuilder::dynamic()
                .translation(translation)
                .linear_damping(0.05)
                .angular_damping(0.05)
                .can_sleep(true);
            let collider = if index % 2 == 0 {
                ColliderBuilder::cuboid(
                    CUBE_SIZE * 0.5,
                    CUBE_SIZE * 0.5,
                    CUBE_SIZE * 0.5,
                )
                .friction(0.9)
                .restitution(0.15)
            } else {
                ColliderBuilder::ball(SPHERE_RADIUS)
                    .friction(0.9)
                    .restitution(0.15)
            };
            let (handle, _) = world.insert(body, collider);
            if index % 2 == 0 {
                cubes.push(handle);
            } else {
                spheres.push(handle);
            }
        }

        Self {
            world,
            cubes,
            spheres,
        }
    }

    /// Advances the simulation by one fixed timestep.
    fn step(&mut self) {
        self.world.step();
    }

    /// Returns the column-major transform of `handle` as a three-rs matrix.
    fn body_matrix(&self, handle: RigidBodyHandle) -> Matrix4 {
        let body = &self.world.bodies[handle];
        let translation = body.translation();
        let rotation = body.rotation();
        Matrix4::compose(
            &Vector3::new(translation.x, translation.y, translation.z),
            &Quaternion::new(rotation.x, rotation.y, rotation.z, rotation.w),
            &Vector3::ONE,
        )
    }

    /// Mean world-space height of every dynamic body.
    fn mean_height(&self) -> f32 {
        let mut total = 0.0;
        let mut count = 0usize;
        for handle in self.cubes.iter().chain(self.spheres.iter()) {
            total += self.world.bodies[*handle].translation().y;
            count += 1;
        }
        if count == 0 {
            0.0
        } else {
            total / count as f32
        }
    }

    /// Fraction of dynamic bodies that are sleeping.
    fn sleeping_fraction(&self) -> f32 {
        let mut sleeping = 0usize;
        let mut count = 0usize;
        for handle in self.cubes.iter().chain(self.spheres.iter()) {
            if self.world.bodies[*handle].is_sleeping() {
                sleeping += 1;
            }
            count += 1;
        }
        if count == 0 {
            0.0
        } else {
            sleeping as f32 / count as f32
        }
    }

    /// Mean linear speed of every dynamic body.
    fn mean_speed(&self) -> f32 {
        let mut total = 0.0;
        let mut count = 0usize;
        for handle in self.cubes.iter().chain(self.spheres.iter()) {
            let velocity = self.world.bodies[*handle].linvel();
            total += (velocity.x * velocity.x + velocity.y * velocity.y + velocity.z * velocity.z)
                .sqrt();
            count += 1;
        }
        if count == 0 {
            0.0
        } else {
            total / count as f32
        }
    }
}

/// One shape's instanced geometry: a base geometry plus an `instanceMatrix`
/// stream of `count` column-major transforms.
struct InstanceSet {
    /// The instanced geometry handle.
    geometry: GeometryHandle,
    /// The scene-graph object handle.
    object: ObjectHandle,
    /// The instance count.
    count: u32,
}

impl InstanceSet {
    /// Builds an instanced mesh with an identity `instanceMatrix` stream.
    fn build(
        scene: &mut Scene,
        base: BufferGeometry,
        count: u32,
        color: Color,
        name: &str,
    ) -> Self {
        let mut instanced = InstancedBufferGeometry::from_buffer_geometry(base);
        instanced.set_attribute(
            "instanceMatrix",
            Attribute::f32(vec![0.0; count as usize * 16], 16),
        );
        instanced.set_instance_count(count);
        instanced.compute_bounding_sphere();
        let geometry = scene.world.insert_geometry(instanced);
        let material = MeshStandardMaterial::new(MeshStandardMaterialParameters {
            color,
            roughness: 0.5,
            metalness: 0.1,
            ..MeshStandardMaterialParameters::default()
        });
        let material = scene.world.insert_material(material);
        let mesh = scene.create_mesh(geometry, material);
        scene.mesh_mut(mesh).instance_count = count;
        let object = ObjectHandle::from(mesh);
        scene.object_mut(object).frustum_culled = false;
        scene.object_mut(object).name = name.to_string();
        scene.add(object);
        Self {
            geometry,
            object,
            count,
        }
    }

    /// Writes every body's transform into the `instanceMatrix` stream.
    ///
    /// The renderer caches the device-resident instance stream by
    /// `(GeometryHandle, instance_count)`; because the cube and sphere passes
    /// alternate geometry handles, every pass is a cache miss and the stream
    /// is re-collected and re-uploaded once per frame.
    fn sync(&self, scene: &mut Scene, sim: &PhysicsSim, handles: &[RigidBodyHandle]) {
        debug_assert_eq!(handles.len() as u32, self.count);
        let Some(geometry) = scene
            .world
            .geometry_mut::<InstancedBufferGeometry>(self.geometry)
        else {
            return;
        };
        let Some(Attribute::F32(matrices)) = geometry.get_attribute_mut("instanceMatrix") else {
            return;
        };
        for (index, handle) in handles.iter().enumerate() {
            let matrix = sim.body_matrix(*handle);
            let start = index * 16;
            matrices.array[start..start + 16].copy_from_slice(&matrix.elements);
        }
        matrices.needs_update();
    }
}

/// A fullscreen alpha-blend blit from one texture into another.
struct Blit {
    /// The blit render pipeline.
    pipeline: wgpu::RenderPipeline,
    /// The blit bind-group layout.
    bind_group_layout: wgpu::BindGroupLayout,
    /// The blit texture sampler.
    sampler: wgpu::Sampler,
}

impl Blit {
    /// Creates the fullscreen-triangle pipeline for `format`.
    fn new(device: &Device, format: wgpu::TextureFormat) -> Self {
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
                        blend: Some(wgpu::BlendState {
                            color: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::SrcAlpha,
                                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                                operation: wgpu::BlendOperation::Add,
                            },
                            alpha: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::One,
                                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                                operation: wgpu::BlendOperation::Add,
                            },
                        }),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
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
        Self {
            pipeline,
            bind_group_layout,
            sampler,
        }
    }

    /// Alpha-blends `src` over `dst` (both single-sampled views).
    fn blit(
        &self,
        device: &Device,
        queue: &wgpu::Queue,
        src: &wgpu::TextureView,
        dst: &wgpu::TextureView,
    ) {
        let bind_group = device.inner.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("three-rs blit bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(src),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        let mut encoder = device
            .inner
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("three-rs blit encoder"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("three-rs blit"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: dst,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        queue.submit(Some(encoder.finish()));
    }
}

/// Fullscreen-triangle blit shader (see `lines_dashed.rs`).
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

/// The scene application: physics world + two instanced meshes + camera.
struct App {
    /// The scene graph (ground, lights, two instanced meshes, camera).
    scene: Scene,
    /// The perspective camera handle.
    camera: CameraHandle,
    /// The interactive orbit rig.
    rig: CameraRig,
    /// The rapier simulation.
    sim: PhysicsSim,
    /// The cube instanced mesh.
    cubes: InstanceSet,
    /// The sphere instanced mesh.
    spheres: InstanceSet,
    /// The ground plane (drawn only in the cube pass; the sphere pass leaves
    /// it transparent so the composite does not overwrite the cubes).
    ground: ObjectHandle,
    /// The offscreen target the sphere pass renders into.
    target_b: RenderTarget,
    /// The fullscreen composite blit.
    blit: Blit,
}

impl App {
    /// Builds the scene, the physics world and the GPU composite resources.
    fn build(renderer: &WebGpuRenderer) -> Self {
        let mut scene = Scene::new();
        scene.background = Some(Background::Color(Color::new_hex(CLEAR_COLOR)));
        add_lights(&mut scene);
        let ground = add_ground(&mut scene);

        let sim = PhysicsSim::build();
        let cube_base = BoxGeometry::new(BoxGeometryParameters {
            width: CUBE_SIZE,
            height: CUBE_SIZE,
            depth: CUBE_SIZE,
            width_segments: 1,
            height_segments: 1,
            depth_segments: 1,
        })
        .into_buffer_geometry();
        let sphere_base = SphereGeometry::new(SphereGeometryParameters {
            radius: SPHERE_RADIUS,
            width_segments: 12,
            height_segments: 8,
            ..SphereGeometryParameters::new()
        })
        .into_buffer_geometry();
        let cubes = InstanceSet::build(
            &mut scene,
            cube_base,
            CUBE_COUNT,
            Color::new_hex(0xcc_66_44),
            "PhysicsCubes",
        );
        let spheres = InstanceSet::build(
            &mut scene,
            sphere_base,
            SPHERE_COUNT,
            Color::new_hex(0x44_88_cc),
            "PhysicsSpheres",
        );

        let camera = scene.create_camera();
        {
            let aspect = renderer.width as f32 / renderer.height as f32;
            let cam = scene.camera_mut(camera);
            cam.kind = CameraKind::Perspective { fov: 50.0, aspect };
            cam.near = 0.1;
            cam.far = 200.0;
        }
        scene.add(camera);

        let rig = CameraRig {
            yaw: 0.0,
            pitch: 0.35,
            distance: 32.0,
            target: Vector3::new(0.0, 1.5, 0.0),
        };

        let target = &renderer.render_target;
        let target_b = RenderTarget::new(
            &renderer.device,
            target.width,
            target.height,
            target.format,
            target.sample_count,
        );
        let blit = Blit::new(&renderer.device, target.format);

        Self {
            scene,
            camera,
            rig,
            sim,
            cubes,
            spheres,
            ground,
            target_b,
            blit,
        }
    }

    /// Recreates the composite resources after a window resize.
    fn resize(&mut self, renderer: &WebGpuRenderer) {
        let target = &renderer.render_target;
        self.target_b = RenderTarget::new(
            &renderer.device,
            target.width,
            target.height,
            target.format,
            target.sample_count,
        );
        self.blit = Blit::new(&renderer.device, target.format);
        let aspect = target.width as f32 / target.height as f32;
        let cam = self.scene.camera_mut(self.camera);
        cam.kind = CameraKind::Perspective { fov: 50.0, aspect };
    }

    /// Writes every body transform into both instance streams.
    fn sync_instances(&mut self) {
        self.cubes
            .sync(&mut self.scene, &self.sim, &self.sim.cubes);
        self.spheres
            .sync(&mut self.scene, &self.sim, &self.sim.spheres);
    }

    /// Renders one frame: cubes pass, spheres pass, fullscreen composite.
    fn render_frame(&mut self, renderer: &mut WebGpuRenderer) -> Result<(), RendererError> {
        self.rig.apply(&mut self.scene, self.camera);
        self.scene.update_matrix_world(true);
        let camera_world = self.scene.object(self.camera.into()).matrix_world;
        {
            let cam = self.scene.camera_mut(self.camera);
            cam.update_projection_matrix();
            cam.update_matrix_world_inverse(&camera_world);
        }

        // Pass 1: cubes + ground into the default target (opaque background).
        self.scene.object_mut(self.spheres.object).visible = false;
        self.scene.object_mut(self.cubes.object).visible = true;
        self.scene.object_mut(self.ground).visible = true;
        renderer.render(&self.scene, self.scene.camera(self.camera))?;

        // Pass 2: spheres into target_b (transparent background, ground
        // hidden so it does not overwrite the cubes in the composite).
        self.scene.object_mut(self.cubes.object).visible = false;
        self.scene.object_mut(self.spheres.object).visible = true;
        self.scene.object_mut(self.ground).visible = false;
        let target_a = renderer.render_target.clone();
        let clear_alpha = renderer.clear_alpha;
        renderer.clear_alpha = 0.0;
        renderer.render_target = self.target_b.clone();
        renderer.render(&self.scene, self.scene.camera(self.camera))?;
        renderer.render_target = target_a;
        renderer.clear_alpha = clear_alpha;

        // Composite: target_b over target_a.
        let src = self
            .target_b
            .resolve_target
            .as_ref()
            .unwrap_or(&self.target_b.view);
        let dst = renderer
            .render_target
            .resolve_target
            .as_ref()
            .unwrap_or(&renderer.render_target.view);
        self.blit
            .blit(&renderer.device, &renderer.queue, src, dst);

        // Restore visibility for the next frame.
        self.scene.object_mut(self.cubes.object).visible = true;
        self.scene.object_mut(self.spheres.object).visible = true;
        self.scene.object_mut(self.ground).visible = true;
        Ok(())
    }

    /// Renders one frame and reads it back.
    fn render(&mut self, renderer: &mut WebGpuRenderer) -> Result<Frame, RendererError> {
        self.render_frame(renderer)?;
        renderer.capture_frame()
    }
}

/// Adds the key / fill / ambient lights (shadows off: the two-pass composite
/// would otherwise show only the second pass's shadow map).
fn add_lights(scene: &mut Scene) {
    let key = scene.create_light();
    {
        let light = scene.light_mut(key);
        light.kind = LightKind::Directional;
        light.color = Color::new_hex(0xff_f0_d8);
        light.intensity = 1.3;
        light.cast_shadow = false;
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

/// Adds the ground plane at `y = 0` and returns its object handle.
fn add_ground(scene: &mut Scene) -> ObjectHandle {
    let mut geometry = PlaneGeometry::new(PlaneGeometryParameters {
        width: 2.0 * ARENA_HALF,
        height: 2.0 * ARENA_HALF,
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
    scene.set_position(ground, 0.0, 0.0, 0.0);
    scene.add(ground);
    ObjectHandle::from(ground)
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
        self.distance = (self.distance * factor).clamp(8.0, 80.0);
    }

    /// Resets to the default pose.
    fn reset(&mut self) {
        self.yaw = 0.0;
        self.pitch = 0.35;
        self.distance = 32.0;
    }
}

/// Builds the scene, steps the simulation, renders it twice offscreen, asserts
/// non-blank + deterministic + moved + settled output and writes a PNG.
fn verify_in(
    name: &str,
    width: u32,
    height: u32,
    steps: u32,
    out_dir: &Path,
) -> Result<Report, Box<dyn Error>> {
    let mut renderer = WebGpuRenderer::new_headless(width, height)?;
    renderer.set_clear_color(Color::new_hex(CLEAR_COLOR), 1.0);
    let mut app = App::build(&renderer);

    let initial_mean_y = app.sim.mean_height();
    for _ in 0..steps {
        app.sim.step();
    }
    app.sync_instances();
    let final_mean_y = app.sim.mean_height();
    let sleeping_fraction = app.sim.sleeping_fraction();
    let mean_speed = app.sim.mean_speed();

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

    let body_count = app.sim.cubes.len() + app.sim.spheres.len();
    let bodies_moved = initial_mean_y - final_mean_y > 2.0;
    // A resting pile still jostles at the contact level, so "settled" is a
    // mean-speed bound rather than a sleeping fraction.
    let settled = final_mean_y < 3.0 && mean_speed < 0.2;

    assert_eq!(
        app.sim.cubes.len() as u32,
        CUBE_COUNT,
        "cube body count mismatch"
    );
    assert_eq!(
        app.sim.spheres.len() as u32,
        SPHERE_COUNT,
        "sphere body count mismatch"
    );

    Ok(Report {
        name: name.to_string(),
        non_blank,
        deterministic,
        mean_luma,
        stddev_luma,
        unique_colors,
        body_count: body_count as u32,
        cube_count: app.sim.cubes.len() as u32,
        sphere_count: app.sim.spheres.len() as u32,
        initial_mean_y,
        final_mean_y,
        bodies_moved,
        sleeping_fraction,
        mean_speed,
        settled,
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

/// The `winit` application state: a `WindowedRenderer` plus the scene app.
struct InteractiveApp {
    /// The windowed renderer (owns the winit window + swapchain).
    windowed: WindowedRenderer,
    /// The scene application, created once the GPU device exists.
    app: Option<App>,
    /// The last frame timestamp.
    last: Option<Instant>,
    /// Fixed-timestep accumulator.
    accumulator: f32,
    /// Whether the simulation is paused.
    paused: bool,
    /// Frames rendered since the last FPS report.
    fps_frames: u32,
    /// Seconds elapsed since the last FPS report.
    fps_elapsed: f32,
    /// Whether the left mouse button is held (orbit drag).
    dragging: bool,
    /// The last cursor position.
    last_cursor: Option<winit::dpi::PhysicalPosition<f64>>,
}

impl InteractiveApp {
    /// Creates the application with a default window configuration.
    fn build() -> Self {
        Self {
            windowed: WindowedRenderer::new(WindowedRendererConfig {
                title: "three-rs — rapier_physics".into(),
                width: INTERACTIVE_WIDTH,
                height: INTERACTIVE_HEIGHT,
                // Uncapped: vsync would clamp the FPS readout to the display
                // refresh rate and hide the sim's true frame rate.
                present_mode: wgpu::PresentMode::AutoNoVsync,
                ..WindowedRendererConfig::default()
            }),
            app: None,
            last: None,
            accumulator: 0.0,
            paused: false,
            fps_frames: 0,
            fps_elapsed: 0.0,
            dragging: false,
            last_cursor: None,
        }
    }

    /// Orbits the camera by `(dyaw, dpitch)`.
    fn orbit(&mut self, dyaw: f32, dpitch: f32) {
        if let Some(app) = self.app.as_mut() {
            app.rig.orbit(dyaw, dpitch);
        }
    }

    /// Dollies the camera by `factor`.
    fn zoom(&mut self, factor: f32) {
        if let Some(app) = self.app.as_mut() {
            app.rig.zoom(factor);
        }
    }

    /// Resets the camera to the default pose.
    fn reset(&mut self) {
        if let Some(app) = self.app.as_mut() {
            app.rig.reset();
        }
    }

    /// Runs one frame: fixed-timestep physics, instance sync, render, FPS.
    fn tick(&mut self) {
        let now = Instant::now();
        let dt = self
            .last
            .map_or(PHYSICS_DT, |last| now.duration_since(last).as_secs_f32())
            .min(0.1);
        self.last = Some(now);

        if !self.paused {
            self.accumulator += dt;
            let mut substeps = 0;
            while self.accumulator >= PHYSICS_DT && substeps < MAX_SUBSTEPS {
                if let Some(app) = self.app.as_mut() {
                    app.sim.step();
                }
                self.accumulator -= PHYSICS_DT;
                substeps += 1;
            }
        }
        if let Some(app) = self.app.as_mut() {
            app.sync_instances();
        }
        if let (Some(app), Some(renderer)) =
            (self.app.as_mut(), self.windowed.renderer_mut())
        {
            if let Err(error) = app.render_frame(renderer) {
                eprintln!("rapier_physics: render failed: {error}");
            } else if let Err(error) = renderer.present_frame() {
                eprintln!("rapier_physics: present failed: {error}");
            }
        }

        self.fps_frames += 1;
        self.fps_elapsed += dt;
        if self.fps_elapsed >= 0.5 {
            let fps = self.fps_frames as f32 / self.fps_elapsed;
            println!(
                "rapier_physics: {fps:.0} FPS  bodies={BODY_COUNT}  paused={}",
                self.paused
            );
            self.fps_frames = 0;
            self.fps_elapsed = 0.0;
        }
        self.windowed.request_redraw();
    }
}

impl ApplicationHandler for InteractiveApp {
    fn can_create_surfaces(&mut self, event_loop: &dyn ActiveEventLoop) {
        if let Err(error) = self.windowed.create_surfaces(event_loop) {
            eprintln!("rapier_physics: window creation failed: {error}");
            event_loop.exit();
            return;
        }
        self.windowed
            .set_clear_color(Color::new_hex(CLEAR_COLOR), 1.0);
        let app = match self.windowed.renderer() {
            Some(renderer) => App::build(renderer),
            None => return,
        };
        self.app = Some(app);
    }

    fn window_event(
        &mut self,
        event_loop: &dyn ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        // Input events are consumed here; window lifecycle events (close,
        // resize, redraw) are delegated to the WindowedRenderer.
        match &event {
            WindowEvent::KeyboardInput { event, .. } => {
                if event.state == ElementState::Pressed {
                    match &event.logical_key {
                        Key::Named(NamedKey::Escape) => {
                            event_loop.exit();
                            return;
                        }
                        Key::Named(NamedKey::ArrowLeft) => self.orbit(-0.08, 0.0),
                        Key::Named(NamedKey::ArrowRight) => self.orbit(0.08, 0.0),
                        Key::Named(NamedKey::ArrowUp) => self.orbit(0.0, 0.06),
                        Key::Named(NamedKey::ArrowDown) => self.orbit(0.0, -0.06),
                        Key::Character(key) => match key.as_str() {
                            "a" | "A" => self.orbit(-0.08, 0.0),
                            "d" | "D" => self.orbit(0.08, 0.0),
                            "w" | "W" => self.orbit(0.0, 0.06),
                            "s" | "S" => self.orbit(0.0, -0.06),
                            "+" | "=" => self.zoom(0.9),
                            "-" | "_" => self.zoom(1.1),
                            "r" | "R" => self.reset(),
                            " " => self.paused = !self.paused,
                            _ => {}
                        },
                        _ => {}
                    }
                }
                return;
            }
            WindowEvent::PointerButton { state, button, .. } => {
                if matches!(button, ButtonSource::Mouse(MouseButton::Left)) {
                    self.dragging = *state == ElementState::Pressed;
                }
                return;
            }
            WindowEvent::PointerMoved { position, .. } => {
                if self.dragging
                    && let Some(last) = self.last_cursor
                {
                    let dx = (position.x - last.x) as f32;
                    let dy = (position.y - last.y) as f32;
                    self.orbit(-dx * 0.005, -dy * 0.005);
                }
                self.last_cursor = Some(*position);
                return;
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let factor = match delta {
                    MouseScrollDelta::LineDelta(_, y) => {
                        if *y > 0.0 {
                            0.9
                        } else {
                            1.1
                        }
                    }
                    MouseScrollDelta::PixelDelta(position) => {
                        if position.y > 0.0 {
                            0.9
                        } else {
                            1.1
                        }
                    }
                    _ => 1.0,
                };
                self.zoom(factor);
                return;
            }
            WindowEvent::RedrawRequested => {
                self.tick();
                return;
            }
            _ => {}
        }

        let resized = matches!(
            &event,
            WindowEvent::SurfaceResized(_) | WindowEvent::ScaleFactorChanged { .. }
        );
        if let Err(error) = self.windowed.handle_window_event(event_loop, window_id, event) {
            eprintln!("rapier_physics: window event failed: {error}");
            event_loop.exit();
            return;
        }
        if resized
            && let Some(renderer) = self.windowed.renderer()
            && let Some(app) = self.app.as_mut()
        {
            app.resize(renderer);
        }
    }

    fn about_to_wait(&mut self, _event_loop: &dyn ActiveEventLoop) {
        self.windowed.request_redraw();
    }
}

/// Runs the interactive `winit` window.
fn run_interactive() -> Result<(), Box<dyn Error>> {
    let event_loop = EventLoop::new()?;
    let app = InteractiveApp::build();
    event_loop.run_app(Box::new(app))?;
    Ok(())
}

/// Command-line arguments.
#[derive(Clone, Debug)]
struct Args {
    /// Whether to render headlessly and exit.
    headless: bool,
    /// Number of physics steps to run (headless only).
    frames: u32,
    /// PNG output directory override.
    output: Option<PathBuf>,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            headless: false,
            frames: HEADLESS_STEPS,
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
                        .unwrap_or(HEADLESS_STEPS);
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
    println!("rapier_physics — rapier3d rigid-body simulation synced into an InstancedMesh");
    println!();
    println!("Usage: cargo run --example rapier_physics [options]");
    println!();
    println!("Options:");
    println!("  --headless        Render offscreen, verify and write a PNG");
    println!("  --frames <N>      Physics steps to run (with --headless)");
    println!("  --output <DIR>    PNG output directory");
    println!("  -h, --help        Print this help");
    println!();
    println!("Without --headless a winit window opens (arrow keys / WASD orbit,");
    println!("mouse drag orbits, wheel zooms, R resets, Space pauses, Esc quits).");
}

/// Entry point.
fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();
    if args.headless {
        let out_dir = args.output.clone().unwrap_or_else(output_dir);
        let report = verify_in("rapier_physics", WIDTH, HEIGHT, args.frames, &out_dir)?;
        println!("{report}");
        if !report.non_blank {
            return Err("rendered frame is blank".into());
        }
        if !report.deterministic {
            return Err("rendered frame is not deterministic".into());
        }
        if !report.bodies_moved {
            return Err("bodies did not move".into());
        }
        if !report.settled {
            return Err("bodies did not settle".into());
        }
    } else {
        run_interactive()?;
    }
    Ok(())
}

/// Acceptance test: the headless scene steps the simulation, renders a
/// deterministic non-blank framebuffer, verifies the bodies fell and settled,
/// and exports a PNG.
#[test]
fn example_rapier_physics_headless() {
    let report = verify_in(
        "rapier_physics",
        WIDTH,
        HEIGHT,
        HEADLESS_STEPS,
        &output_dir(),
    )
    .unwrap_or_else(|error| panic!("headless verification failed: {error}"));
    assert!(
        report.non_blank,
        "rapier_physics rendered a blank frame"
    );
    assert!(
        report.deterministic,
        "rapier_physics is not deterministic across two renders"
    );
    assert!(
        report.body_count >= 2000,
        "expected 2000+ bodies, got {}",
        report.body_count
    );
    assert_eq!(report.cube_count, CUBE_COUNT, "cube count mismatch");
    assert_eq!(
        report.sphere_count, SPHERE_COUNT,
        "sphere count mismatch"
    );
    assert!(
        report.bodies_moved,
        "bodies did not fall: initial {:.3} final {:.3}",
        report.initial_mean_y,
        report.final_mean_y
    );
    assert!(
        report.settled,
        "bodies did not settle: mean_y {:.3} sleeping {:.2} speed {:.3}",
        report.final_mean_y,
        report.sleeping_fraction,
        report.mean_speed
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
