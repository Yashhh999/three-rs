//! `skinned_animation` — skeleton, skinned mesh and animation blending.
//!
//! Reference scene for the three-rs visual-parity suite, ported from the
//! Three.js r188 example
//! [`webgl_animation_skinning_blending.html`](https://github.com/mrdoob/three.js/blob/r188/examples/webgl_animation_skinning_blending.html).
//!
//! # What the scene exercises
//!
//! * [`Skeleton`] + [`SkeletonStore`] — a 5-bone chain (hips → spine →
//!   chest → neck → head) with inverse bind matrices computed at bind time.
//! * [`SkinnedMesh`] — a cylinder whose vertices carry `skinIndex` /
//!   `skinWeight` attributes (linear blend between adjacent bones), bound to
//!   the skeleton with an identity bind matrix.
//! * [`AnimationMixer`] + [`AnimationClip`] + [`QuaternionKeyframeTrack`] —
//!   two clips (`Sway`, `Curl`) are played on the mixer and blended 60/40.
//! * **CPU skinning** — the v0.2.0 vertex pipeline has no GPU skinning stage
//!   yet, so the example re-poses the mesh on the CPU with
//!   [`SkinnedMesh::apply_bone_transform`] and uploads the deformed positions.
//!   This is the same code path a software-rasteriser fallback uses.
//! * The **property write-back seam**: `three-animation`'s `PropertyBinding`
//!   is parse-only (see its module docs), so the example evaluates the tracks
//!   with [`KeyframeTrack::evaluate`] and writes the blended quaternions to
//!   the bone nodes itself — the documented `World`-backed integration point.
//!
//! # Running
//!
//! ```bash
//! cargo run --example skinned_animation -- --headless
//! cargo run --example skinned_animation -- --headless --frames 24
//! cargo run --example skinned_animation
//! cargo test --example skinned_animation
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
    reason = "index loops mirror the upstream JS bone loops"
)]
#![allow(
    clippy::too_many_lines,
    reason = "reference scenes are long by nature"
)]

use std::error::Error;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use three_animation::{
    AnimationClip, AnimationMixer, Bone, PropertyBinding, QuaternionKeyframeTrack, Skeleton,
    SkeletonStore, SkinnedMesh,
};
use three_core::{
    Background, CameraHandle, CameraKind, LightKind, Mesh, ObjectHandle, Scene, ShadowConfig,
    SkeletonHandle,
};
use three_geometries::{
    Attribute, BufferGeometry, CylinderGeometry, CylinderGeometryParameters, PlaneGeometry,
    PlaneGeometryParameters, SphereGeometry, SphereGeometryParameters,
};
use three_materials::{
    MeshBasicMaterial, MeshBasicMaterialParameters, MeshStandardMaterial,
    MeshStandardMaterialParameters,
};
use three_math::{Color, Matrix4, Quaternion, Vector3, Vector4};
use three_wgpu::{Frame, RendererError, WebGpuRenderer};

/// Headless verification framebuffer width.
const WIDTH: u32 = 960;
/// Headless verification framebuffer height.
const HEIGHT: u32 = 540;
/// Interactive preview framebuffer width.
const INTERACTIVE_WIDTH: u32 = 320;
/// Interactive preview framebuffer height.
const INTERACTIVE_HEIGHT: u32 = 180;
/// Clear colour (deep plum), matching `scene.background`.
const CLEAR_COLOR: u32 = 0x14_0a_18;
/// Deterministic animation time used by the headless verification.
const FIXED_TIME: f32 = 0.85;
/// Blend weight of the `Sway` clip (the `Curl` clip gets `1 - SWAY_WEIGHT`).
const SWAY_WEIGHT: f32 = 0.6;
/// Bone chain names, root first.
const BONE_NAMES: [&str; 5] = ["hips", "spine", "chest", "neck", "head"];
/// Rest-pose world height of each bone (used for the skin weights).
const BONE_HEIGHTS: [f32; 5] = [0.4, 1.0, 1.6, 2.1, 2.4];
/// Keyframe times shared by both clips (seconds).
const KEY_TIMES: [f32; 5] = [0.0, 0.5, 1.0, 1.5, 2.0];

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
    /// Mixer time after `set_time(FIXED_TIME)`.
    mixer_time: f32,
    /// Number of bones whose pose differs from the bind pose.
    bones_moved: u32,
    /// Number of skinned vertices.
    skinned_vertices: u32,
    /// Maximum vertex displacement from the rest pose (world units).
    max_deformation: f32,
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
        writeln!(f, "mixer_time:       {:.3}", self.mixer_time)?;
        writeln!(f, "bones_moved:      {}", self.bones_moved)?;
        writeln!(f, "skinned_vertices: {}", self.skinned_vertices)?;
        writeln!(f, "max_deformation:  {:.4}", self.max_deformation)?;
        writeln!(f, "frame_time_ms:    {:.2}", self.frame_time_ms)?;
        writeln!(
            f,
            "png:              {} ({} bytes)",
            self.png_path.display(),
            self.png_bytes
        )
    }
}

/// Builds the scene, poses the skeleton, renders twice offscreen, asserts
/// non-blank + deterministic output and writes a PNG.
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

    let bones_moved = app.bones_moved();
    let max_deformation = app.max_deformation;
    let skinned_vertices = app.skinned_vertices;
    let mixer_time = app.mixer.time();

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

    // Animation assertions: the mixer advanced and the skeleton actually moved.
    assert!(
        (mixer_time - FIXED_TIME).abs() < 1e-4,
        "mixer time {mixer_time} != {FIXED_TIME}"
    );
    assert!(
        bones_moved > 0,
        "no bone left the bind pose at t={FIXED_TIME}"
    );
    assert!(
        max_deformation > 1e-3,
        "CPU skinning produced no deformation (max {max_deformation})"
    );

    Ok(Report {
        name: name.to_string(),
        non_blank,
        deterministic,
        mean_luma,
        stddev_luma,
        unique_colors,
        mixer_time,
        bones_moved,
        skinned_vertices,
        max_deformation,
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

/// Renders `frames` animated frames and writes one PNG per frame.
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
        app.set_time(t * 2.0);
        app.rig.yaw = 0.4 + t * std::f32::consts::TAU;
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
    /// The scene graph.
    scene: Scene,
    /// The perspective camera handle.
    camera: CameraHandle,
    /// The interactive orbit rig.
    rig: CameraRig,
    /// The animation mixer (rooted at the hips bone).
    mixer: AnimationMixer,
    /// The `Sway` clip.
    clip_sway: AnimationClip,
    /// The `Curl` clip.
    clip_curl: AnimationClip,
    /// The bone chain, root first.
    bones: Vec<ObjectHandle>,
    /// The skinned mesh (CPU skinning source of truth).
    skinned: SkinnedMesh,
    /// The skeleton handle (valid in `store`).
    skeleton_handle: SkeletonHandle,
    /// The skeleton store.
    store: SkeletonStore,
    /// The posed geometry resource handle (deformed positions uploaded here).
    posed_geometry: three_core::GeometryHandle,
    /// Rest-pose positions (one `[x, y, z]` per vertex).
    rest_positions: Vec<[f32; 3]>,
    /// Number of skinned vertices.
    skinned_vertices: u32,
    /// Maximum vertex displacement from the rest pose (last `set_time`).
    max_deformation: f32,
}

impl App {
    /// Builds the deterministic reference scene (bind pose).
    fn build() -> Self {
        let mut scene = Scene::new();
        scene.background = Some(Background::Color(Color::new_hex(CLEAR_COLOR)));
        add_lights(&mut scene);
        add_ground(&mut scene);

        // --- bone chain -------------------------------------------------
        let mut bones = Vec::with_capacity(BONE_NAMES.len());
        let mut parent: Option<ObjectHandle> = None;
        for (index, name) in BONE_NAMES.iter().enumerate() {
            let bone = Bone::with_name(name).insert(&mut scene.world);
            let local_y = BONE_HEIGHTS[index]
                - parent.map_or(0.0, |parent| BONE_HEIGHTS[parent_index(parent, &bones)]);
            scene.set_position(bone, 0.0, local_y, 0.0);
            if let Some(parent) = parent {
                scene.add_child(parent, bone);
            } else {
                scene.add(bone);
            }
            bones.push(bone);
            parent = Some(bone);
        }
        add_bone_markers(&mut scene, &bones);

        // --- skeleton (bind pose) ---------------------------------------
        scene.update_matrix_world(true);
        let mut skeleton = Skeleton::new(bones.clone());
        skeleton.init(&scene.world);
        let mut store = SkeletonStore::new();
        let skeleton_handle = store.insert(skeleton);

        // --- skinned geometry -------------------------------------------
        let (geometry, rest_positions, skin_indices, skin_weights) = build_skinned_geometry();
        let skinned_vertices = rest_positions.len() as u32;
        let posed_geometry = scene.world.insert_geometry(geometry);
        let material = MeshStandardMaterial::new(MeshStandardMaterialParameters {
            color: Color::new_hex(0x7f_9f_c8),
            roughness: 0.55,
            metalness: 0.1,
            ..MeshStandardMaterialParameters::default()
        });
        let material = scene.world.insert_material(material);

        let mesh = Mesh {
            geometry: posed_geometry,
            material,
            skeleton: Some(skeleton_handle),
            bind_matrix: Matrix4::identity(),
            bind_matrix_inverse: Matrix4::identity(),
            ..Mesh::default()
        };
        let skinned_object = scene.create_mesh(posed_geometry, material);
        scene.mesh_mut(skinned_object).skeleton = Some(skeleton_handle);
        scene.mesh_mut(skinned_object).bind_matrix = Matrix4::identity();
        scene.mesh_mut(skinned_object).bind_matrix_inverse = Matrix4::identity();
        scene.object_mut(skinned_object.into()).frustum_culled = false;
        scene.object_mut(skinned_object.into()).name = "SkinnedCharacter".to_string();
        scene.add(skinned_object);

        let mut skinned = SkinnedMesh::with_mesh(mesh);
        skinned.skin_indices = skin_indices;
        skinned.skin_weights = skin_weights;

        // --- animation ---------------------------------------------------
        let clip_sway = build_sway_clip();
        let clip_curl = build_curl_clip();
        let mut mixer = AnimationMixer::with_root(bones[0]);
        let mut action_sway = mixer.clip_action(&clip_sway);
        action_sway.play();
        let mut action_curl = mixer.clip_action(&clip_curl);
        action_curl.play();

        let camera = scene.create_camera();
        {
            let cam = scene.camera_mut(camera);
            cam.kind = CameraKind::Perspective {
                fov: 42.0,
                aspect: WIDTH as f32 / HEIGHT as f32,
            };
            cam.near = 0.1;
            cam.far = 100.0;
        }
        scene.add(camera);

        let rig = CameraRig {
            yaw: 0.45,
            pitch: 0.12,
            distance: 6.4,
            target: Vector3::new(0.0, 1.25, 0.0),
        };

        Self {
            scene,
            camera,
            rig,
            mixer,
            clip_sway,
            clip_curl,
            bones,
            skinned,
            skeleton_handle,
            store,
            posed_geometry,
            rest_positions,
            skinned_vertices,
            max_deformation: 0.0,
        }
    }

    /// Poses the skeleton at `time` (mixer + track blend + CPU skinning).
    fn set_time(&mut self, time: f32) {
        // 1. Run the mixer (action / interpolant pipeline).
        self.mixer.set_time(time);
        // 2. Evaluate + blend the tracks and write the bone quaternions
        //    (the World-backed write-back seam).
        self.pose_bones(time);
        // 3. Propagate world matrices, then update the skeleton offsets.
        self.scene.update_matrix_world(true);
        if let Some(skeleton) = self.store.get_mut(self.skeleton_handle) {
            skeleton.update(&self.scene.world);
        }
        // 4. CPU-skin the mesh into the posed geometry resource.
        self.skin_geometry();
    }

    /// Evaluates both clips at `time`, blends them and writes the bone poses.
    fn pose_bones(&mut self, time: f32) {
        for index in 0..self.bones.len() {
            let bone = self.bones[index];
            let name = self.scene.object(bone).name.clone();
            let sway = self.evaluate(&self.clip_sway, &name, time);
            let curl = self.evaluate(&self.clip_curl, &name, time);
            let mut blended = Quaternion::identity();
            blended.slerp_quaternions(&sway, &curl, 1.0 - SWAY_WEIGHT);
            self.scene.object_mut(bone).set_quaternion(&blended);
        }
    }

    /// Evaluates the first quaternion track targeting `bone_name` at `time`.
    fn evaluate(&self, clip: &AnimationClip, bone_name: &str, time: f32) -> Quaternion {
        for track in &clip.tracks {
            if track.value_type_name() != "quaternion" {
                continue;
            }
            if track_node_name(track.name()).as_deref() != Some(bone_name) {
                continue;
            }
            let mut result = [0.0_f32; 4];
            if track.evaluate(time, &mut result).is_ok() {
                return Quaternion::new(result[0], result[1], result[2], result[3]);
            }
        }
        Quaternion::identity()
    }

    /// CPU-skins the rest positions into the posed geometry resource.
    fn skin_geometry(&mut self) {
        let mut deformed = Vec::with_capacity(self.rest_positions.len());
        let mut max_deformation = 0.0_f32;
        for (index, position) in self.rest_positions.iter().enumerate() {
            let mut vertex = Vector3::from_array(position);
            self.skinned.apply_bone_transform(
                index as u32,
                &mut vertex,
                &self.scene.world,
                &self.store,
            );
            let rest = Vector3::from_array(position);
            max_deformation = max_deformation.max(vertex.distance_to(&rest));
            deformed.push(vertex);
        }
        self.max_deformation = max_deformation;

        let Some(geometry) = self
            .scene
            .world
            .geometry_mut::<BufferGeometry>(self.posed_geometry)
        else {
            return;
        };
        if let Some(Attribute::V3(attribute)) = geometry.get_attribute_mut("position") {
            for (slot, vertex) in attribute.array.iter_mut().zip(deformed.iter()) {
                *slot = [vertex.x, vertex.y, vertex.z];
            }
        }
        geometry.compute_vertex_normals();
        geometry.compute_bounding_sphere();
    }

    /// Counts the bones whose pose differs from the bind pose.
    fn bones_moved(&self) -> u32 {
        self.bones
            .iter()
            .filter(|&&bone| {
                let quaternion = self.scene.object(bone).quaternion;
                let angle = 2.0 * quaternion.w.abs().clamp(-1.0, 1.0).acos();
                angle > 1e-4
            })
            .count() as u32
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
        // TEMP DEBUG
        {
            let cam_pos = camera_world.extract_position();
            eprintln!("[dbg] camera pos = ({:.3}, {:.3}, {:.3})", cam_pos.x, cam_pos.y, cam_pos.z);
            let mut list = three_wgpu::RenderList::new();
            list.build(&self.scene, self.scene.camera(self.camera), &renderer.device);
            eprintln!("[dbg] opaque={} transparent={} transmissive={}", list.opaque.len(), list.transparent.len(), list.transmissive.len());
            for item in list.opaque.iter() {
                let obj = self.scene.object(item.object);
                let pos = obj.matrix_world.extract_position();
                let verts = self.scene.world.geometry::<three_geometries::BufferGeometry>(item.geometry).map_or(0, |g| g.vertex_count());
                let scale = obj.matrix_world.extract_scale();
                eprintln!("[dbg]   obj#{} name={:?} pos=({:.2},{:.2},{:.2}) scale=({:.2},{:.2},{:.2}) verts={}", item.object.index(), obj.name, pos.x, pos.y, pos.z, scale.x, scale.y, scale.z, verts);
            }
        }
        renderer.render(&self.scene, self.scene.camera(self.camera))?;
        renderer.capture_frame()
    }
}

/// Returns the index of `handle` in `bones` (the parent lookup helper).
fn parent_index(handle: ObjectHandle, bones: &[ObjectHandle]) -> usize {
    bones
        .iter()
        .position(|&bone| bone == handle)
        .unwrap_or(0)
}

/// Builds the skinned cylinder geometry and its rest positions / skin data.
///
/// The cylinder spans `y ∈ [0.2, 2.4]` after translation; each vertex is
/// linearly blended between the two adjacent bones of [`BONE_HEIGHTS`].
fn build_skinned_geometry(
) -> (BufferGeometry, Vec<[f32; 3]>, Vec<Vector4>, Vec<Vector4>) {
    let mut geometry = CylinderGeometry::new(CylinderGeometryParameters {
        radius_top: 0.30,
        radius_bottom: 0.42,
        height: 2.2,
        radial_segments: 20,
        height_segments: 16,
        open_ended: false,
        theta_start: 0.0,
        theta_length: std::f32::consts::TAU,
    })
    .into_buffer_geometry();
    // The cylinder is a single-material mesh: drop the torso/cap draw groups
    // so the render list emits one draw item (multi-group geometries expand
    // into same-batch items, which the v0.2.0 multi-draw-indirect path does
    // not yet size correctly).
    geometry.clear_groups();
    geometry.translate(0.0, 1.3, 0.0);
    geometry.compute_bounding_sphere();

    let positions = geometry
        .get_attribute("position")
        .expect("cylinder position attribute");
    let count = positions.count();
    let mut rest_positions = Vec::with_capacity(count as usize);
    let mut skin_indices = Vec::with_capacity(count as usize);
    let mut skin_weights = Vec::with_capacity(count as usize);
    let mut index_arrays = Vec::with_capacity(count as usize);
    let mut weight_arrays = Vec::with_capacity(count as usize);

    for vertex in 0..count {
        let y = positions.get_y(vertex);
        rest_positions.push([positions.get_x(vertex), y, positions.get_z(vertex)]);
        let (indices, weights) = skin_blend(y);
        skin_indices.push(indices);
        skin_weights.push(weights);
        index_arrays.push([indices.x, indices.y, indices.z, indices.w]);
        weight_arrays.push([weights.x, weights.y, weights.z, weights.w]);
    }

    geometry.set_attribute("skinIndex", Attribute::v4(index_arrays));
    geometry.set_attribute("skinWeight", Attribute::v4(weight_arrays));
    (geometry, rest_positions, skin_indices, skin_weights)
}

/// Computes the linear-blend skin data for a vertex at height `y`.
///
/// Returns `(skinIndex, skinWeight)` as 4-component vectors; the two active
/// influences are the adjacent bones of [`BONE_HEIGHTS`].
fn skin_blend(y: f32) -> (Vector4, Vector4) {
    let last = BONE_HEIGHTS.len() - 1;
    if y <= BONE_HEIGHTS[0] {
        return (
            Vector4::new(0.0, 0.0, 0.0, 0.0),
            Vector4::new(1.0, 0.0, 0.0, 0.0),
        );
    }
    if y >= BONE_HEIGHTS[last] {
        return (
            Vector4::new((last as u32) as f32, 0.0, 0.0, 0.0),
            Vector4::new(1.0, 0.0, 0.0, 0.0),
        );
    }
    for index in 0..last {
        let lower = BONE_HEIGHTS[index];
        let upper = BONE_HEIGHTS[index + 1];
        if y >= lower && y <= upper {
            let t = (y - lower) / (upper - lower);
            let mut indices = Vector4::ZERO;
            indices = indices.set_component(0, (index as u32) as f32);
            indices = indices.set_component(1, (index as u32 + 1) as f32);
            let mut weights = Vector4::ZERO;
            weights = weights.set_component(0, 1.0 - t);
            weights = weights.set_component(1, t);
            return (indices, weights);
        }
    }
    (
        Vector4::new(0.0, 0.0, 0.0, 0.0),
        Vector4::new(1.0, 0.0, 0.0, 0.0),
    )
}

/// Adds a small coloured sphere marker as a child of every bone so the
/// skeleton is visible in the render.
fn add_bone_markers(scene: &mut Scene, bones: &[ObjectHandle]) {
    let colors = [
        0xff_55_66, 0xff_aa_44, 0xff_ee_55, 0x66_ee_66, 0x55_aa_ff,
    ];
    for (index, &bone) in bones.iter().enumerate() {
        let geometry = SphereGeometry::new(SphereGeometryParameters {
            radius: 0.085,
            width_segments: 16,
            height_segments: 12,
            ..SphereGeometryParameters::new()
        })
        .into_buffer_geometry();
        let geometry = scene.world.insert_geometry(geometry);
        let material = MeshBasicMaterial::new(MeshBasicMaterialParameters {
            color: Color::new_hex(colors[index]),
            ..MeshBasicMaterialParameters::default()
        });
        let material = scene.world.insert_material(material);
        let marker = scene.create_mesh(geometry, material);
        scene.object_mut(marker.into()).name = format!("BoneMarker{}", index);
        scene.add_child(bone, marker);
    }
}

/// Builds the `Sway` clip: a travelling wave around Z, phase-shifted per bone.
fn build_sway_clip() -> AnimationClip {
    let mut clip = AnimationClip::new("Sway");
    for (index, name) in BONE_NAMES.iter().enumerate() {
        let phase = index as f32 * 0.7;
        let values: Vec<f32> = KEY_TIMES
            .iter()
            .enumerate()
            .flat_map(|(key, _)| {
                let angle = 0.24 * (key as f32 * std::f32::consts::FRAC_PI_2 - phase).sin();
                let quaternion = Quaternion::from_axis_angle(&Vector3::UNIT_Z, angle);
                [quaternion.x, quaternion.y, quaternion.z, quaternion.w]
            })
            .collect();
        clip = clip.with_track(QuaternionKeyframeTrack::new(
            &format!(".bones[{name}].quaternion"),
            KEY_TIMES.to_vec(),
            values,
        ));
    }
    clip
}

/// Builds the `Curl` clip: a progressive curl around X that grows down the chain.
fn build_curl_clip() -> AnimationClip {
    let mut clip = AnimationClip::new("Curl");
    for (index, name) in BONE_NAMES.iter().enumerate() {
        let depth = (index + 1) as f32 / BONE_NAMES.len() as f32;
        let values: Vec<f32> = KEY_TIMES
            .iter()
            .enumerate()
            .flat_map(|(key, _)| {
                let angle = 0.34 * (key as f32 / 4.0) * depth;
                let quaternion = Quaternion::from_axis_angle(&Vector3::UNIT_X, angle);
                [quaternion.x, quaternion.y, quaternion.z, quaternion.w]
            })
            .collect();
        clip = clip.with_track(QuaternionKeyframeTrack::new(
            &format!(".bones[{name}].quaternion"),
            KEY_TIMES.to_vec(),
            values,
        ));
    }
    clip
}

/// Extracts the target node name from a track path.
///
/// `.bones[hips].quaternion` → `Some("hips")`, `hips.quaternion` →
/// `Some("hips")`, `.position[x]` → `None`.
fn track_node_name(path: &str) -> Option<String> {
    let binding = PropertyBinding::parse(path);
    binding
        .parsed_path
        .object_index
        .clone()
        .or(binding.parsed_path.node_name.clone())
}

/// Adds the key / fill / ambient lights.
fn add_lights(scene: &mut Scene) {
    let key = scene.create_light();
    {
        let light = scene.light_mut(key);
        light.kind = LightKind::Directional;
        light.color = Color::new_hex(0xff_f0_e0);
        light.intensity = 1.3;
        light.cast_shadow = true;
        light.shadow = Some(ShadowConfig {
            map_size: [1024, 1024],
            ..ShadowConfig::default()
        });
    }
    scene.set_position(key, 3.5, 5.5, 4.5);
    scene.look_at(key, Vector3::new(0.0, 1.2, 0.0));
    scene.add(key);

    let fill = scene.create_light();
    {
        let light = scene.light_mut(fill);
        light.kind = LightKind::Directional;
        light.color = Color::new_hex(0x99_88_cc);
        light.intensity = 0.5;
        light.cast_shadow = false;
    }
    scene.set_position(fill, -4.0, 2.0, -3.5);
    scene.look_at(fill, Vector3::new(0.0, 1.2, 0.0));
    scene.add(fill);

    let ambient = scene.create_light();
    {
        let light = scene.light_mut(ambient);
        light.kind = LightKind::Ambient;
        light.color = Color::new_hex(0x88_90_b0);
        light.intensity = 0.55;
    }
    scene.add(ambient);
}

/// Adds the ground plane.
fn add_ground(scene: &mut Scene) {
    let mut geometry = PlaneGeometry::new(PlaneGeometryParameters {
        width: 20.0,
        height: 20.0,
        width_segments: 1,
        height_segments: 1,
    })
    .into_buffer_geometry();
    geometry.rotate_x(-std::f32::consts::FRAC_PI_2);
    let material = MeshStandardMaterial::new(MeshStandardMaterialParameters {
        color: Color::new_hex(0x24_1c_2c),
        roughness: 0.95,
        metalness: 0.0,
        ..MeshStandardMaterialParameters::default()
    });
    let geometry = scene.world.insert_geometry(geometry);
    let material = scene.world.insert_material(material);
    let ground = scene.create_mesh(geometry, material);
    scene.set_position(ground, 0.0, 0.0, 0.0);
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
        self.distance = (self.distance * factor).clamp(2.0, 30.0);
    }

    /// Resets to the default pose.
    fn reset(&mut self) {
        self.yaw = 0.45;
        self.pitch = 0.12;
        self.distance = 6.4;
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

    let mut time = 0.0_f32;
    loop {
        app.set_time(time);
        let frame = app.render(&mut renderer)?;
        print!("\x1b[2J\x1b[H");
        print!("{}", ascii_preview(&frame, 80));
        println!(
            "t={:.2} luma={:.3} unique={} bones_moved={} deform={:.3}",
            time,
            frame.mean_luma(),
            frame.unique_colors(),
            app.bones_moved(),
            app.max_deformation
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
            "r" => {
                app.rig.reset();
                time = 0.0;
            }
            "f" => time += 1.0 / 60.0,
            " " => time += 1.0 / 60.0,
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
    println!("skinned_animation — skeleton, skinned mesh and animation blending");
    println!();
    println!("Usage: cargo run --example skinned_animation [options]");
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
            render_frame_sequence("skinned_animation", args.frames, &out_dir)?;
        } else {
            let report = verify_in("skinned_animation", WIDTH, HEIGHT, &out_dir)?;
            println!("{report}");
            if !report.non_blank {
                return Err("rendered frame is blank".into());
            }
            if !report.deterministic {
                return Err("rendered frame is not deterministic".into());
            }
        }
    } else {
        run_interactive("skinned_animation")?;
    }
    Ok(())
}

/// Acceptance test: the headless reference scene poses the skeleton, renders
/// a deterministic non-blank framebuffer and exports a PNG.
#[test]
fn example_skinned_animation_headless() {
    let report = verify_in("skinned_animation", WIDTH, HEIGHT, &output_dir())
        .unwrap_or_else(|error| panic!("headless verification failed: {error}"));
    assert!(
        report.non_blank,
        "skinned_animation rendered a blank frame"
    );
    assert!(
        report.deterministic,
        "skinned_animation is not deterministic across two renders"
    );
    assert!(
        report.bones_moved > 0,
        "no bone was animated"
    );
    assert!(
        report.max_deformation > 1e-3,
        "CPU skinning produced no deformation"
    );
    assert!(
        report.skinned_vertices > 100,
        "too few skinned vertices: {}",
        report.skinned_vertices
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
        report.frame_time_ms < 10_000.0,
        "frame took too long: {} ms",
        report.frame_time_ms
    );
}
