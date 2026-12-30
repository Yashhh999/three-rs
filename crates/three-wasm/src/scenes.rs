//! Procedural, asset-free reference scenes for the browser demo.
//!
//! Every scene is built from embedded geometry/data so there are **zero
//! external fetches** that could fail on GitHub Pages. The four scenes mirror
//! the v0.3.0 performance showcases:
//!
//! 0. **100k Instanced PBR Cubes** — one `InstancedBufferGeometry` carrying a
//!    100,000-instance `instanceMatrix` stream → a single `draw_indexed`.
//! 1. **PBR Spheres + IBL** — a grid of metallic/roughness-varied spheres under
//!    a key/fill/rim + hemisphere rig.
//! 2. **Cascaded Shadows** — a directional light with a high-resolution PCF
//!    shadow map casting across a ground plane and a field of boxes.
//! 3. **Morph Targets** — a sphere whose `position` attribute is CPU-blended
//!    between a base and a target every frame (genuine morph-target blending).

use three_animation::{AnimationClip, KeyframeTrack, PropertyBinding};
use three_core::{
    Background, Camera, CameraHandle, CameraKind, LightKind, ObjectHandle, Scene, ShadowConfig,
};
use three_geometries::{
    Attribute, BoxGeometry, BoxGeometryParameters, BufferGeometry, InstancedBufferGeometry,
    PlaneGeometry, PlaneGeometryParameters, SphereGeometry, SphereGeometryParameters,
};
use three_materials::{MeshStandardMaterial, MeshStandardMaterialParameters};
use three_math::{Color, Quaternion, Vector3};

/// Number of switchable scenes.
pub const SCENE_COUNT: usize = 4;

/// Display names for the scene switcher.
pub const SCENE_NAMES: [&str; SCENE_COUNT] = [
    "100k Instanced Cubes",
    "PBR Spheres + IBL",
    "Cascaded Shadows",
    "Morph Targets",
];

/// A built scene: the graph, its camera, the default orbit rig, and optional
/// per-frame morph / animation state.
pub struct BuiltScene {
    /// The scene graph.
    pub scene: Scene,
    /// The perspective camera handle.
    pub camera: CameraHandle,
    /// Default orbit rig (yaw/pitch/distance/target).
    pub rig: Rig,
    /// Morph-target state (only scene 3).
    pub morph: Option<MorphState>,
    /// glTF animation playback state (only the model view).
    pub animation: Option<AnimationState>,
}

/// Morph-target blend state for the morph scene.
pub struct MorphState {
    /// The geometry whose `position` attribute is rewritten each frame.
    pub geometry: three_core::GeometryHandle,
    /// Base (rest) positions, flat `xyz`.
    pub base: Vec<f32>,
    /// Morph-target positions, flat `xyz`.
    pub target: Vec<f32>,
}

/// Looping playback state for the animation clips of a loaded glTF asset.
///
/// Every clip's tracks are resolved to scene-node handles once at load time
/// ([`AnimationState::new`]). Each frame [`AnimationState::advance`] moves the
/// looping clock of the *active* clip and [`apply_animation`] evaluates the
/// tracks and writes the transforms into the scene graph. The browser demo's
/// inspector exposes the clip list plus play/pause/scrub controls
/// ([`AnimationState::set_active_clip`], [`AnimationState::set_playing`],
/// [`AnimationState::set_time`]).
pub struct AnimationState {
    /// Every clip in the asset (the inspector's clip selector).
    clips: Vec<AnimationClip>,
    /// Per-clip track target resolution, parallel to `clips`.
    bindings: Vec<Vec<TrackBinding>>,
    /// Index of the active clip in `clips`.
    active: usize,
    /// Looping playback time in seconds, in `[0, duration()]`.
    time: f32,
    /// Whether the playback clock advances (the inspector's play/pause).
    playing: bool,
}

impl AnimationState {
    /// Resolves every track of every clip against `scene`.
    ///
    /// Called once at load time, after the scene graph is final (the model is
    /// reparented under its `Model` group, which preserves node names).
    pub fn new(clips: Vec<AnimationClip>, scene: &Scene) -> Self {
        let bindings = clips
            .iter()
            .map(|clip| {
                clip.tracks
                    .iter()
                    .map(|track| {
                        let (name, property) = parse_track_target(track);
                        let node = name.and_then(|name| scene.get_object_by_name(&name));
                        TrackBinding { node, property }
                    })
                    .collect()
            })
            .collect();
        Self {
            clips,
            bindings,
            active: 0,
            time: 0.0,
            playing: true,
        }
    }

    /// Advances the looping playback clock by `dt` seconds (when playing).
    pub fn advance(&mut self, dt: f32) {
        if !self.playing {
            return;
        }
        let duration = self.duration();
        if duration > 0.0 {
            self.time = (self.time + dt.max(0.0)) % duration;
        }
    }

    /// Number of clips in the asset.
    #[must_use]
    pub fn clip_count(&self) -> usize {
        self.clips.len()
    }

    /// Name of clip `index`, or `None` when out of range.
    #[must_use]
    pub fn clip_name(&self, index: usize) -> Option<&str> {
        self.clips.get(index).map(|clip| clip.name())
    }

    /// Duration of clip `index` in seconds, or `None` when out of range.
    #[must_use]
    pub fn clip_duration(&self, index: usize) -> Option<f32> {
        self.clips.get(index).map(|clip| clip.duration())
    }

    /// Index of the active clip.
    #[must_use]
    pub fn active_clip(&self) -> usize {
        self.active
    }

    /// Switches the active clip, resetting the playback clock to `0`.
    pub fn set_active_clip(&mut self, index: usize) {
        if index < self.clips.len() {
            self.active = index;
            self.time = 0.0;
        }
    }

    /// Whether the playback clock is advancing.
    #[must_use]
    pub fn playing(&self) -> bool {
        self.playing
    }

    /// Plays or pauses the playback clock.
    pub fn set_playing(&mut self, playing: bool) {
        self.playing = playing;
    }

    /// Current playback time in seconds.
    #[must_use]
    pub fn time(&self) -> f32 {
        self.time
    }

    /// Duration of the active clip in seconds (`0` when there is no clip).
    #[must_use]
    pub fn duration(&self) -> f32 {
        self.clips
            .get(self.active)
            .map_or(0.0, |clip| clip.duration())
    }

    /// Scrubs the playback clock to `time` (clamped to `[0, duration]`).
    pub fn set_time(&mut self, time: f32) {
        self.time = time.clamp(0.0, self.duration());
    }
}

/// A keyframe track bound to its target node.
struct TrackBinding {
    /// The animated node (`None` when no scene object matches the track name).
    node: Option<ObjectHandle>,
    /// Which transform the track drives.
    property: TrackProperty,
}

/// The transform component a keyframe track drives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TrackProperty {
    /// `position` — a 3-component translation.
    Position,
    /// `quaternion` — a 4-component rotation.
    Quaternion,
    /// `scale` — a 3-component scale.
    Scale,
    /// Any other property (e.g. `morphTargetInfluences`) — skipped.
    Unsupported,
}

impl TrackProperty {
    /// Number of floats the property reads from an evaluated track, or
    /// `None` for unsupported properties.
    const fn value_size(self) -> Option<usize> {
        match self {
            Self::Position | Self::Scale => Some(3),
            Self::Quaternion => Some(4),
            Self::Unsupported => None,
        }
    }
}

/// Parses a track name into its target node name + transform property.
///
/// glTF track names are `"{node_name}.{property}"` (e.g.
/// `"Driving_Wheelset_3.quaternion"`), where the node name is the sanitized
/// object name the loader assigned (see [`PropertyBinding`]).
fn parse_track_target(track: &KeyframeTrack) -> (Option<String>, TrackProperty) {
    let Ok(parsed) = PropertyBinding::try_parse_track_name(track.name()) else {
        return (None, TrackProperty::Unsupported);
    };
    let name = parsed.object_index.or(parsed.node_name);
    let property = match parsed.property_name.as_str() {
        "position" => TrackProperty::Position,
        "quaternion" => TrackProperty::Quaternion,
        "scale" => TrackProperty::Scale,
        _ => TrackProperty::Unsupported,
    };
    (name, property)
}

/// Closest orbit distance (zoom clamp lower bound). Small enough for close
/// inspection of a loaded glTF model.
pub const MIN_DISTANCE: f32 = 0.3;
/// Farthest orbit distance (zoom clamp upper bound).
pub const MAX_DISTANCE: f32 = 200.0;

/// An orbit camera rig around a fixed world-space target.
#[derive(Clone, Copy, Debug)]
pub struct Rig {
    /// Azimuth in radians.
    pub yaw: f32,
    /// Elevation in radians.
    pub pitch: f32,
    /// Distance to the target.
    pub distance: f32,
    /// Orbit target in world space.
    pub target: Vector3,
}

impl Default for Rig {
    fn default() -> Self {
        Self {
            yaw: 0.6,
            pitch: 0.42,
            distance: 16.0,
            target: Vector3::new(0.0, 0.4, 0.0),
        }
    }
}

impl Rig {
    /// Applies the rig pose to the camera.
    pub fn apply(&self, scene: &mut Scene, camera: CameraHandle) {
        let cos_pitch = self.pitch.cos();
        let x = self.target.x + self.distance * self.yaw.sin() * cos_pitch;
        let y = self.target.y + self.distance * self.pitch.sin();
        let z = self.target.z + self.distance * self.yaw.cos() * cos_pitch;
        scene.set_position(camera, x, y, z);
        scene.look_at(camera, self.target);
    }

    /// Orbits the camera by `(dyaw, dpitch)`.
    pub fn orbit(&mut self, dyaw: f32, dpitch: f32) {
        self.yaw += dyaw;
        self.pitch = (self.pitch + dpitch).clamp(-1.35, 1.35);
    }

    /// Dollies the camera by `factor` (< 1 zooms in).
    ///
    /// The distance is clamped to [`MIN_DISTANCE`]..[`MAX_DISTANCE`] so the
    /// camera can move in close for model inspection without ever crossing
    /// the orbit target or losing the scene entirely.
    pub fn zoom(&mut self, factor: f32) {
        self.distance = (self.distance * factor).clamp(MIN_DISTANCE, MAX_DISTANCE);
    }

    /// Restores the initial (auto-framed) orbit distance, clamped to the
    /// zoom range. Used by the browser demo's Fit button.
    pub fn reset_distance(&mut self, distance: f32) {
        self.distance = distance.clamp(MIN_DISTANCE, MAX_DISTANCE);
    }
}

/// Builds scene `index` at the given drawing-buffer aspect.
pub fn build(index: usize, width: u32, height: u32) -> BuiltScene {
    let aspect = width as f32 / height as f32;
    match index {
        0 => build_instanced(aspect),
        1 => build_spheres(aspect),
        2 => build_shadows(aspect),
        3 => build_morph(aspect),
        _ => build_instanced(aspect),
    }
}

/// Creates a perspective camera at the rig pose and adds it to the scene.
///
/// Shared with the glTF model view ([`crate::model`]) so a loaded asset gets
/// the same camera defaults as the procedural scenes.
pub fn make_camera(scene: &mut Scene, rig: &Rig, aspect: f32, fov: f32) -> CameraHandle {
    let camera = scene.create_camera();
    {
        let cam = scene.camera_mut(camera);
        cam.kind = CameraKind::Perspective { fov, aspect };
        cam.near = 0.1;
        cam.far = 500.0;
    }
    scene.add(camera);
    rig.apply(scene, camera);
    camera
}

/// Adds a key / fill / rim / ambient light rig.
///
/// Shared with the glTF model view ([`crate::model`]) so a loaded asset is lit
/// like the procedural scenes.
pub fn add_lights(scene: &mut Scene, shadows: bool) {
    let key = scene.create_light();
    {
        let light = scene.light_mut(key);
        light.kind = LightKind::Directional;
        light.color = Color::new_hex(0xff_f2_e0);
        light.intensity = 1.4;
        light.cast_shadow = shadows;
        if shadows {
            light.shadow = Some(ShadowConfig {
                map_size: [2048, 2048],
                radius: 2.0,
                blur_samples: 12,
                normal_bias: 0.02,
                camera_near: 0.5,
                camera_far: 200.0,
                camera_left: -30.0,
                camera_right: 30.0,
                camera_top: 30.0,
                camera_bottom: -30.0,
                ..ShadowConfig::default()
            });
        }
    }
    scene.set_position(key, 12.0, 20.0, 8.0);
    scene.look_at(key, Vector3::new(0.0, 0.0, 0.0));
    scene.add(key);

    let fill = scene.create_light();
    {
        let light = scene.light_mut(fill);
        light.kind = LightKind::Directional;
        light.color = Color::new_hex(0x66_88_cc);
        light.intensity = 0.55;
    }
    scene.set_position(fill, -14.0, 8.0, -10.0);
    scene.look_at(fill, Vector3::new(0.0, 0.0, 0.0));
    scene.add(fill);

    let rim = scene.create_light();
    {
        let light = scene.light_mut(rim);
        light.kind = LightKind::Directional;
        light.color = Color::new_hex(0xff_88_aa);
        light.intensity = 0.35;
    }
    scene.set_position(rim, 0.0, 6.0, -18.0);
    scene.look_at(rim, Vector3::new(0.0, 0.0, 0.0));
    scene.add(rim);

    let ambient = scene.create_light();
    {
        let light = scene.light_mut(ambient);
        light.kind = LightKind::Ambient;
        light.color = Color::new_hex(0x88_90_a8);
        light.intensity = 0.45;
    }
    scene.add(ambient);
}

/// Scene 0 — 100,000 instanced PBR cubes (golden-angle-free grid, 1 draw call).
fn build_instanced(aspect: f32) -> BuiltScene {
    const COUNT: usize = 100_000;
    let mut scene = Scene::new();
    scene.background = Some(Background::Color(Color::new_hex(0x0b_0b_14)));

    let base: BufferGeometry = BoxGeometry::new(BoxGeometryParameters {
        width: 0.28,
        height: 0.28,
        depth: 0.28,
        ..BoxGeometryParameters::new()
    })
    .into_buffer_geometry();
    // The box's 6 face groups are intentionally LEFT IN PLACE — the v0.3.0
    // render-list root-cause fix draws a single-material mesh in ONE item.
    let mut instanced = InstancedBufferGeometry::from_buffer_geometry(base);
    let cols = (COUNT as f64).sqrt().ceil() as usize;
    let mut matrices = Vec::with_capacity(COUNT * 16);
    for i in 0..COUNT {
        let x = (i % cols) as f32 * 0.9 - cols as f32 * 0.45;
        let z = (i / cols) as f32 * 0.9 - cols as f32 * 0.45;
        // A gentle travelling wave lifts the field into a readable 3D surface
        // (a flat grid of sub-pixel cubes reads as a dot screen).
        let y = 1.8 * (x * 0.1).sin() * (z * 0.1).cos();
        // Column-major translation matrix.
        matrices.extend_from_slice(&[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, x, y, z, 1.0]);
    }
    instanced.set_attribute("instanceMatrix", Attribute::f32(matrices, 16));
    instanced.set_instance_count(COUNT as u32);
    instanced.compute_bounding_sphere();

    let geometry = scene.world.insert_geometry(instanced);
    let material = scene.world.insert_material(MeshStandardMaterial::new(
        MeshStandardMaterialParameters {
            color: Color::new_hex(0xcc_d6_e8),
            roughness: 0.45,
            metalness: 0.35,
            ..MeshStandardMaterialParameters::default()
        },
    ));
    let mesh = scene.create_mesh(geometry, material);
    scene.add(mesh);
    scene.mesh_mut(mesh).instance_count = COUNT as u32;
    // The instance stream spans a wide wave; disable culling so the whole field
    // is never dropped by a stale bounds sphere.
    scene.object_mut(mesh.into()).frustum_culled = false;

    add_lights(&mut scene, false);
    let rig = Rig {
        yaw: 0.6,
        pitch: 0.45,
        distance: 24.0,
        target: Vector3::new(0.0, 0.0, 0.0),
    };
    let camera = make_camera(&mut scene, &rig, aspect, 50.0);
    BuiltScene {
        scene,
        camera,
        rig,
        morph: None,
        animation: None,
    }
}

/// Scene 1 — a grid of PBR spheres with varied metalness / roughness / colour.
fn build_spheres(aspect: f32) -> BuiltScene {
    const GRID: usize = 10;
    let mut scene = Scene::new();
    scene.background = Some(Background::Color(Color::new_hex(0x0d_10_20)));

    let sphere: BufferGeometry = SphereGeometry::new(SphereGeometryParameters {
        radius: 0.6,
        ..SphereGeometryParameters::new()
    })
    .into_buffer_geometry();

    for i in 0..GRID * GRID {
        let gx = i % GRID;
        let gy = i / GRID;
        // A deterministic sweep across the metalness/roughness space.
        let metalness = (gx as f32) / (GRID - 1) as f32;
        let roughness = (gy as f32) / (GRID - 1) as f32;
        let hue = (i as f32 * 0.618_033_988_75) % 1.0;
        let color = Color::new_hsl(hue, 0.65, 0.55);
        let geometry = scene.world.insert_geometry(sphere.clone());
        let material = scene.world.insert_material(MeshStandardMaterial::new(
            MeshStandardMaterialParameters {
                color,
                roughness: 0.05 + 0.9 * roughness,
                metalness,
                ..MeshStandardMaterialParameters::default()
            },
        ));
        let mesh = scene.create_mesh(geometry, material);
        scene.add(mesh);
        let x = gx as f32 * 2.0 - GRID as f32;
        let z = gy as f32 * 2.0 - GRID as f32;
        scene.set_position(mesh, x, 0.0, z);
    }

    add_lights(&mut scene, false);
    let rig = Rig {
        yaw: 0.7,
        pitch: 0.5,
        distance: 24.0,
        target: Vector3::new(0.0, 0.0, 0.0),
    };
    let camera = make_camera(&mut scene, &rig, aspect, 50.0);
    BuiltScene {
        scene,
        camera,
        rig,
        morph: None,
        animation: None,
    }
}

/// Scene 2 — directional PCF shadows across a ground plane and a field of boxes.
fn build_shadows(aspect: f32) -> BuiltScene {
    let mut scene = Scene::new();
    scene.background = Some(Background::Color(Color::new_hex(0x1a_20_30)));

    // Ground plane (receives shadows).
    let mut ground: BufferGeometry = PlaneGeometry::new(PlaneGeometryParameters {
        width: 120.0,
        height: 120.0,
        width_segments: 1,
        height_segments: 1,
    })
    .into_buffer_geometry();
    ground.rotate_x(-std::f32::consts::FRAC_PI_2);
    let ground_geo = scene.world.insert_geometry(ground);
    let ground_mat = scene.world.insert_material(MeshStandardMaterial::new(
        MeshStandardMaterialParameters {
            color: Color::new_hex(0x2a_30_40),
            roughness: 0.95,
            metalness: 0.0,
            ..MeshStandardMaterialParameters::default()
        },
    ));
    let ground_mesh = scene.create_mesh(ground_geo, ground_mat);
    scene.add(ground_mesh);
    scene.set_position(ground_mesh, 0.0, -1.0, 0.0);

    // A field of boxes + a few spheres, all casting shadows.
    let box_base: BufferGeometry = BoxGeometry::new(BoxGeometryParameters {
        width: 1.0,
        height: 1.0,
        depth: 1.0,
        ..BoxGeometryParameters::new()
    })
    .into_buffer_geometry();
    for i in 0..80 {
        let gx = i % 10;
        let gz = i / 10;
        // Bounded, varied box sizes (the earlier `0.5 + 0.15*i` grew to ~12 and
        // swallowed the camera). Deterministic pseudo-random in [0.6, 1.2].
        let scale = 0.6 + 0.15 * ((i * 7) % 5) as f32;
        let height = 0.5 + 0.3 * ((i * 3) % 6) as f32;
        let geometry = scene.world.insert_geometry(box_base.clone());
        let material = scene.world.insert_material(MeshStandardMaterial::new(
            MeshStandardMaterialParameters {
                color: Color::new_hsl((i as f32 * 0.13) % 1.0, 0.6, 0.55),
                roughness: 0.5,
                metalness: 0.2,
                ..MeshStandardMaterialParameters::default()
            },
        ));
        let mesh = scene.create_mesh(geometry, material);
        scene.add(mesh);
        let x = gx as f32 * 3.0 - 13.5;
        let z = gz as f32 * 3.0 - 10.5;
        scene.set_position(mesh, x, height * 0.5 - 1.0, z);
        let obj: ObjectHandle = mesh.into();
        scene.object_mut(obj).scale = Vector3::new(scale, height, scale);
    }

    // A large sphere casting a soft shadow in the centre.
    let sphere: BufferGeometry = SphereGeometry::new(SphereGeometryParameters {
        radius: 2.0,
        ..SphereGeometryParameters::new()
    })
    .into_buffer_geometry();
    let sphere_geo = scene.world.insert_geometry(sphere);
    let sphere_mat = scene.world.insert_material(MeshStandardMaterial::new(
        MeshStandardMaterialParameters {
            color: Color::new_hex(0xdd_e6_f5),
            roughness: 0.3,
            metalness: 0.4,
            ..MeshStandardMaterialParameters::default()
        },
    ));
    let sphere_mesh = scene.create_mesh(sphere_geo, sphere_mat);
    scene.add(sphere_mesh);
    scene.set_position(sphere_mesh, 0.0, 1.0, 0.0);

    add_lights(&mut scene, true);
    let rig = Rig {
        yaw: 0.8,
        pitch: 0.45,
        distance: 34.0,
        target: Vector3::new(0.0, 0.0, 0.0),
    };
    let camera = make_camera(&mut scene, &rig, aspect, 50.0);
    BuiltScene {
        scene,
        camera,
        rig,
        morph: None,
        animation: None,
    }
}

/// Scene 3 — a sphere with a CPU-blended morph target (pulse + twist).
fn build_morph(aspect: f32) -> BuiltScene {
    let mut scene = Scene::new();
    scene.background = Some(Background::Color(Color::new_hex(0x10_0a_1e)));

    let sphere: BufferGeometry = SphereGeometry::new(SphereGeometryParameters {
        radius: 2.0,
        width_segments: 48,
        height_segments: 32,
        ..SphereGeometryParameters::new()
    })
    .into_buffer_geometry();

    // Capture the base positions, then build a "pulse + twist" target.
    let base_attr = sphere
        .get_attribute("position")
        .expect("sphere position");
    let count = base_attr.count();
    let mut base = Vec::with_capacity(count as usize * 3);
    let mut target = Vec::with_capacity(count as usize * 3);
    for v in 0..count {
        let x = base_attr.get_x(v);
        let y = base_attr.get_y(v);
        let z = base_attr.get_z(v);
        base.extend_from_slice(&[x, y, z]);
        // Radial pulse (stronger at the poles) + a height-based twist.
        let pulse = 1.0 + 0.35 * (y / 2.0).abs();
        let twist = 0.6 * (y / 2.0);
        let (sin, cos) = twist.sin_cos();
        target.extend_from_slice(&[
            (x * cos + z * sin) * pulse,
            y * 1.15,
            (-x * sin + z * cos) * pulse,
        ]);
    }

    let geometry = scene.world.insert_geometry(sphere);
    let material = scene.world.insert_material(MeshStandardMaterial::new(
        MeshStandardMaterialParameters {
            color: Color::new_hex(0xc0_88_ff),
            roughness: 0.25,
            metalness: 0.55,
            ..MeshStandardMaterialParameters::default()
        },
    ));
    let mesh = scene.create_mesh(geometry, material);
    scene.add(mesh);

    add_lights(&mut scene, false);
    let rig = Rig {
        yaw: 0.6,
        pitch: 0.25,
        distance: 9.0,
        target: Vector3::new(0.0, 0.0, 0.0),
    };
    let camera = make_camera(&mut scene, &rig, aspect, 50.0);
    let morph = MorphState {
        geometry,
        base,
        target,
    };
    BuiltScene {
        scene,
        camera,
        rig,
        morph: Some(morph),
        animation: None,
    }
}

/// Blends the morph scene's `position` attribute and flags the renderer to
/// re-upload it. `influence` is in `[0, 1]`.
pub fn apply_morph(scene: &mut Scene, morph: &MorphState, influence: f32) {
    let influence = influence.clamp(0.0, 1.0);
    let blended: Vec<f32> = morph
        .base
        .iter()
        .zip(morph.target.iter())
        .map(|(a, b)| a * (1.0 - influence) + b * influence)
        .collect();
    if let Some(geometry) = scene.world.geometry_mut::<BufferGeometry>(morph.geometry) {
        geometry.set_attribute("position", Attribute::f32(blended, 3));
        geometry.compute_bounding_sphere();
    }
}

/// Evaluates the clip at its current playback time and writes the results
/// into the scene graph.
///
/// This is the World write-back seam: `PropertyBinding`'s default
/// `get_value` / `set_value` are no-ops, so `AnimationMixer::update` alone
/// never touches the scene. The demo therefore evaluates each track directly
/// and applies the result to the resolved node — the same pattern as the
/// `three-addons` `skinned_animation` example.
pub fn apply_animation(scene: &mut Scene, animation: &AnimationState) {
    let Some(clip) = animation.clips.get(animation.active) else {
        return;
    };
    if clip.duration() <= 0.0 {
        return;
    }
    let time = animation.time;
    let bindings: &[TrackBinding] = animation
        .bindings
        .get(animation.active)
        .map_or(&[], |bindings| bindings.as_slice());
    // Reusable scratch buffer: glTF tracks evaluate to VEC3 (position /
    // scale) or VEC4 (quaternion) values.
    let mut buffer = [0.0_f32; 4];
    for (track, binding) in clip.tracks.iter().zip(bindings) {
        let Some(handle) = binding.node else {
            continue;
        };
        let Some(required) = binding.property.value_size() else {
            continue;
        };
        let value_size = track.value_size();
        if value_size < required || value_size > buffer.len() {
            continue;
        }
        if track.evaluate(time, &mut buffer).is_err() {
            continue;
        }
        let object = scene.object_mut(handle);
        match binding.property {
            TrackProperty::Position => object.set_position(buffer[0], buffer[1], buffer[2]),
            TrackProperty::Quaternion => {
                object.set_quaternion(&Quaternion::new(buffer[0], buffer[1], buffer[2], buffer[3]));
            }
            TrackProperty::Scale => object.set_scale(buffer[0], buffer[1], buffer[2]),
            TrackProperty::Unsupported => {}
        }
    }
}

/// Updates the camera matrices for the current frame (call after rig.apply).
pub fn update_camera(scene: &mut Scene, camera: CameraHandle) {
    scene.update_matrix_world(true);
    let camera_world = scene.object(camera.into()).matrix_world;
    let cam: &mut Camera = scene.camera_mut(camera);
    cam.update_projection_matrix();
    cam.update_matrix_world_inverse(&camera_world);
}
