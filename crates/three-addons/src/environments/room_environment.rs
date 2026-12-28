//! [`RoomEnvironment`] — 1:1 Rust port of Three.js r188's
//! [`examples/jsm/environments/RoomEnvironment.js`].
//!
//! # What it is
//!
//! A tiny procedural "room" scene — a box shell, six floating boxes, six
//! emissive area-light panels and one point light — used as the input to
//! `PMREMGenerator.fromScene`. The resulting PMREM is an image-based lighting
//! (IBL) environment map: assign it to `Scene.environment` or directly to a
//! PBR material's `envMap`.
//!
//! ```ignore
//! let environment = RoomEnvironment::new();
//! let pmrem_generator = PMREMGenerator::new(&renderer);
//! let env_map = pmrem_generator.from_scene(&environment.scene, 0.04).texture;
//! scene.environment = Some(env_map);
//! ```
//!
//! # Port notes
//!
//! * Upstream `class RoomEnvironment extends Scene`. Rust has no inheritance,
//!   so the scene graph is owned by the [`RoomEnvironment::scene`] field and
//!   [`RoomEnvironment`] dereferences to it: `env.update_matrix_world(true)`
//!   works exactly like upstream.
//! * Upstream builds the six floating boxes as a single `InstancedMesh`.
//!   `three-core` has no `InstancedMesh` object kind and the renderer does not
//!   consume per-instance matrices yet, so the six boxes are six separate mesh
//!   objects that share one geometry and one material. The rendered result is
//!   identical; [`RoomEnvironment::box_meshes`] and
//!   [`RoomEnvironment::box_transforms`] preserve the instance data.
//! * [`RoomEnvironment::dispose`] is a no-op: GPU resources are owned by the
//!   renderer, and CPU resources live in the `World` arenas and are freed when
//!   the scene is dropped.
//! * [`RoomEnvironment::new`] ends with `scene.update_matrix_world(true)` so
//!   the graph is immediately renderable — the headless IBL consumer reads
//!   world matrices without a separate update pass.
//!
//! The implementation is based on the
//! [EnvironmentScene](https://github.com/google/model-viewer/blob/master/packages/model-viewer/src/three-components/EnvironmentScene.ts)
//! component from the `model-viewer` project.

#![allow(clippy::float_cmp)] // 1:1 JS parity: exact `==` comparisons in tests.
#![allow(clippy::missing_const_for_fn)] // Parity with JS is the goal, not const-ness.

use std::ops::{Deref, DerefMut};

use three_core::{GeometryHandle, LightHandle, LightKind, MeshHandle, Scene};
use three_geometries::{BoxGeometry, BoxGeometryParameters, BufferGeometry};
use three_lights::PointLight;
use three_materials::{
    MeshLambertMaterial, MeshLambertMaterialParameters, MeshStandardMaterial,
    MeshStandardMaterialParameters, Side,
};
use three_math::{Color, Euler, EulerOrder, Matrix4};

/// Upstream `this.name = 'RoomEnvironment'`.
const NAME: &str = "RoomEnvironment";

/// Upstream `this.position.y = -3.5`.
const POSITION_Y: f32 = -3.5;

/// Number of floating boxes (upstream `new InstancedMesh(geometry, boxMaterial, 6)`).
const BOX_COUNT: usize = 6;

/// Number of emissive area-light panels (upstream `light1` … `light6`).
const AREA_LIGHT_COUNT: usize = 6;

/// Upstream `mainLight.position.set(0.418, 16.199, 0.300)`.
const MAIN_LIGHT_POSITION: [f32; 3] = [0.418, 16.199, 0.300];

/// Upstream `room.position.set(-0.757, 13.219, 0.717)`.
const ROOM_POSITION: [f32; 3] = [-0.757, 13.219, 0.717];

/// Upstream `room.scale.set(31.713, 28.305, 28.591)`.
const ROOM_SCALE: [f32; 3] = [31.713, 28.305, 28.591];

/// The six box instances, 1:1 with the upstream `transform.position.set(...)`,
/// `transform.rotation.set(0, y, 0)` and `transform.scale.set(...)` blocks:
/// `[position.x, position.y, position.z, rotation.y, scale.x, scale.y, scale.z]`.
const BOXES: [[f32; 7]; BOX_COUNT] = [
    [-10.906, 2.009, 1.846, -0.195, 2.328, 7.905, 4.651],
    [-5.607, -0.754, -0.758, 0.994, 1.970, 1.534, 3.955],
    [6.167, 0.857, 7.803, 0.561, 3.927, 6.285, 3.687],
    [-2.017, 0.018, 6.124, 0.333, 2.002, 4.566, 2.064],
    [2.291, -0.756, -2.621, -0.286, 1.546, 1.552, 1.496],
    [-2.193, -0.369, -5.547, 0.516, 3.875, 3.487, 2.986],
];

/// The six emissive area-light panels, 1:1 with the upstream
/// `createAreaLightMaterial(intensity)` / `lightN.position.set(...)` /
/// `lightN.scale.set(...)` blocks:
/// `[intensity, position.x, position.y, position.z, scale.x, scale.y, scale.z]`.
const AREA_LIGHTS: [[f32; 7]; AREA_LIGHT_COUNT] = [
    [50.0, -16.116, 14.37, 8.208, 0.1, 2.428, 2.739],
    [50.0, -16.109, 18.021, -8.207, 0.1, 2.425, 2.751],
    [17.0, 14.904, 12.198, -1.832, 0.15, 4.265, 6.331],
    [43.0, -0.462, 8.89, 14.520, 4.38, 5.441, 0.088],
    [20.0, 3.235, 11.486, -12.541, 2.5, 2.0, 0.1],
    [100.0, 0.0, 20.0, 0.0, 1.0, 0.1, 1.0],
];

/// A scene with a basic room setup that can be used as input for
/// `PMREMGenerator.fromScene`, 1:1 with Three.js r188 `RoomEnvironment`.
///
/// The resulting PMREM represents the room's lighting and can be used for
/// image-based lighting (IBL) by assigning it to `Scene.environment` or
/// directly as an environment map to PBR materials.
///
/// Upstream `class RoomEnvironment extends Scene`; Rust models the subclass
/// with composition: the scene graph lives in [`RoomEnvironment::scene`] and
/// [`RoomEnvironment`] dereferences to it, so every `Scene` method is
/// available directly on the instance.
///
/// ```ignore
/// let environment = RoomEnvironment::new();
/// // `environment.scene` is the room graph; `environment` derefs to it.
/// environment.update_matrix_world(true);
/// ```
#[derive(Debug)]
pub struct RoomEnvironment {
    /// The room scene graph. Upstream `class RoomEnvironment extends Scene`;
    /// Rust models the subclass with composition. The root object is named
    /// `"RoomEnvironment"` and sits at `(0, -3.5, 0)`.
    pub scene: Scene,
    /// The shared unit box geometry with the `uv` attribute deleted
    /// (upstream `geometry.deleteAttribute('uv')`). Every mesh in the room
    /// references a snapshot of this geometry stored in [`RoomEnvironment::scene`].
    pub geometry: BufferGeometry,
    /// Handle of the geometry snapshot stored in [`RoomEnvironment::scene`].
    /// Equal to `scene.mesh(room_mesh).geometry` and to the geometry handle of
    /// every box / area-light mesh.
    pub geometry_handle: GeometryHandle,
    /// The two `MeshStandardMaterial`s in upstream construction order:
    /// `[room_material, box_material]`. `room_material` uses `side = BackSide`;
    /// `box_material` is a default standard material.
    pub materials: Vec<MeshStandardMaterial>,
    /// The six emissive `MeshLambertMaterial`s for the area-light panels, in
    /// upstream construction order (intensities `50, 50, 17, 43, 20, 100`).
    /// Each is `color = 0x000000`, `emissive = 0xffffff`.
    pub area_light_materials: Vec<MeshLambertMaterial>,
    /// The main point light (upstream `mainLight`): white, intensity `900`,
    /// distance `28`, decay `2`. The core `Light` payload in
    /// [`RoomEnvironment::scene`] mirrors `color` / `intensity` / `kind`; this
    /// payload keeps the full `distance` / `decay` surface.
    pub main_light: PointLight,
    /// The six box instance transforms (upstream `transform.updateMatrix();
    /// boxes.setMatrixAt(i, transform.matrix)`), in instance order. Each is the
    /// local TRS matrix of the corresponding [`RoomEnvironment::box_meshes`]
    /// entry.
    pub box_transforms: [Matrix4; BOX_COUNT],
    /// Scene-graph handle of the room shell mesh (upstream `room`).
    pub room_mesh: MeshHandle,
    /// Scene-graph handles of the six floating boxes (upstream `boxes`
    /// instances), in instance order.
    pub box_meshes: Vec<MeshHandle>,
    /// Scene-graph handles of the six area-light panels (upstream `light1` …
    /// `light6`), in upstream construction order.
    pub area_light_meshes: Vec<MeshHandle>,
    /// Scene-graph handle of the main point light (upstream `mainLight`).
    pub main_light_handle: LightHandle,
}

impl RoomEnvironment {
    /// Builds the room scene graph, 1:1 with the upstream constructor.
    ///
    /// The returned environment contains:
    ///
    /// * a root object named `"RoomEnvironment"` at `(0, -3.5, 0)`;
    /// * one `PointLight` (`0xffffff`, `900`, `28`, `2`) at
    ///   `(0.418, 16.199, 0.300)`;
    /// * one room shell mesh at `(-0.757, 13.219, 0.717)` scaled by
    ///   `(31.713, 28.305, 28.591)` with a `BackSide` standard material;
    /// * six floating boxes sharing the unit-box geometry and one standard
    ///   material, each with its own position / Y-rotation / scale;
    /// * six emissive area-light panels at the upstream positions and scales.
    ///
    /// World matrices are precomputed (`scene.update_matrix_world(true)`) so
    /// the graph is immediately renderable.
    #[must_use]
    pub fn new() -> Self {
        let mut scene = Scene::new();

        // Upstream `this.name = 'RoomEnvironment'` / `this.position.y = -3.5`.
        let root = scene.root();
        scene.object_mut(root).name = NAME.to_string();
        scene.set_position(root, 0.0, POSITION_Y, 0.0);

        // Shared unit-box geometry with the `uv` attribute deleted
        // (upstream `geometry.deleteAttribute('uv')`).
        let mut geometry = BoxGeometry::new(BoxGeometryParameters::new()).into_buffer_geometry();
        let _ = geometry.delete_attribute("uv");
        let geometry_handle = scene.world.insert_geometry(geometry.clone());

        // roomMaterial / boxMaterial (upstream construction order).
        let room_material = MeshStandardMaterial::new(MeshStandardMaterialParameters {
            side: Side::Back,
            ..Default::default()
        });
        let box_material = MeshStandardMaterial::new(MeshStandardMaterialParameters::default());
        let room_material_handle = scene.world.insert_material(room_material.clone());
        let box_material_handle = scene.world.insert_material(box_material.clone());

        // mainLight: PointLight(0xffffff, 900, 28, 2).
        let main_light = PointLight::new_with(Color::new_hex(0xff_ffff), 900.0, 28.0, 2.0);
        let main_light_handle = scene.create_light();
        {
            let light = scene.light_mut(main_light_handle);
            light.kind = LightKind::Point;
            light.color = main_light.color;
            light.intensity = main_light.intensity;
            light.cast_shadow = main_light.cast_shadow;
            light.shadow = None;
        }
        scene.set_position(
            main_light_handle,
            MAIN_LIGHT_POSITION[0],
            MAIN_LIGHT_POSITION[1],
            MAIN_LIGHT_POSITION[2],
        );
        scene.add(main_light_handle);

        // room: Mesh(geometry, roomMaterial).
        let room_mesh = scene.create_mesh(geometry_handle, room_material_handle);
        scene.set_position(
            room_mesh,
            ROOM_POSITION[0],
            ROOM_POSITION[1],
            ROOM_POSITION[2],
        );
        scene.set_scale(room_mesh, ROOM_SCALE[0], ROOM_SCALE[1], ROOM_SCALE[2]);
        scene.add(room_mesh);

        // boxes: six transforms of the shared geometry (upstream InstancedMesh).
        let mut box_meshes = Vec::with_capacity(BOX_COUNT);
        let mut box_transforms = [Matrix4::identity(); BOX_COUNT];
        for (index, box_def) in BOXES.iter().enumerate() {
            let mesh = scene.create_mesh(geometry_handle, box_material_handle);
            scene.set_position(mesh, box_def[0], box_def[1], box_def[2]);
            scene
                .object_mut(mesh.into())
                .set_rotation_from_euler(&Euler::new(0.0, box_def[3], 0.0, EulerOrder::XYZ));
            scene.set_scale(mesh, box_def[4], box_def[5], box_def[6]);
            scene.add(mesh);
            // Upstream `transform.updateMatrix(); boxes.setMatrixAt(index, ...)`.
            let object = scene.object_mut(mesh.into());
            object.update_matrix();
            box_transforms[index] = object.matrix;
            box_meshes.push(mesh);
        }

        // light1..light6: emissive area-light panels.
        let mut area_light_meshes = Vec::with_capacity(AREA_LIGHT_COUNT);
        let mut area_light_materials = Vec::with_capacity(AREA_LIGHT_COUNT);
        for light_def in &AREA_LIGHTS {
            let material = create_area_light_material(light_def[0]);
            let material_handle = scene.world.insert_material(material.clone());
            let mesh = scene.create_mesh(geometry_handle, material_handle);
            scene.set_position(mesh, light_def[1], light_def[2], light_def[3]);
            scene.set_scale(mesh, light_def[4], light_def[5], light_def[6]);
            scene.add(mesh);
            area_light_materials.push(material);
            area_light_meshes.push(mesh);
        }

        let mut environment = Self {
            scene,
            geometry,
            geometry_handle,
            materials: vec![room_material, box_material],
            area_light_materials,
            main_light,
            box_transforms,
            room_mesh,
            box_meshes,
            area_light_meshes,
            main_light_handle,
        };
        // Headless IBL consumers read world matrices immediately.
        environment.scene.update_matrix_world(true);
        environment
    }

    /// Consumes the environment and returns the room [`Scene`].
    ///
    /// Equivalent to upstream passing the `RoomEnvironment` instance itself to
    /// `PMREMGenerator.fromScene` (it *is* a `Scene`).
    #[must_use]
    pub fn into_scene(self) -> Scene {
        self.scene
    }

    /// Frees internal resources.
    ///
    /// Upstream traverses the graph and disposes every geometry and material.
    /// In `three-rs` the resources live in the `World` arenas and GPU
    /// resources are owned by the renderer, so there is nothing to release
    /// here: dropping the [`Scene`] (or the whole [`RoomEnvironment`]) frees
    /// everything. Kept for upstream API parity (`RoomEnvironment.dispose()`).
    pub fn dispose(&self) {}
}

impl Default for RoomEnvironment {
    /// Returns [`RoomEnvironment::new`].
    fn default() -> Self {
        Self::new()
    }
}

impl Deref for RoomEnvironment {
    type Target = Scene;

    /// Upstream `class RoomEnvironment extends Scene`: every `Scene` method is
    /// available directly on the environment.
    fn deref(&self) -> &Self::Target {
        &self.scene
    }
}

impl DerefMut for RoomEnvironment {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.scene
    }
}

/// Creates an emissive-only Lambert material, 1:1 with the upstream
/// `createAreaLightMaterial(intensity)` helper (see three.js issue #31348).
///
/// The material is `color = 0x000000`, `emissive = 0xffffff`,
/// `emissiveIntensity = intensity`.
fn create_area_light_material(intensity: f32) -> MeshLambertMaterial {
    MeshLambertMaterial::new(MeshLambertMaterialParameters {
        color: Color::new_hex(0x000000),
        emissive: Color::new_hex(0xff_ffff),
        emissive_intensity: intensity,
        ..Default::default()
    })
}

#[cfg(test)]
// Hex literals are clearer without digit separators in parity tests, and
// `assert!(x.is_empty())` is the idiomatic Rust assertion.
#[allow(clippy::unreadable_literal, clippy::assert_is_empty)]
mod tests {
    use super::*;
    use std::mem::size_of;

    use three_core::ObjectKind;
    use three_geometries::{Attribute, IndexArray};
    use three_materials::Material;
    use three_math::{Quaternion, Vector3};

    /// Asserts a `Vector3` against three exact f32 literals (the same values
    /// the upstream JavaScript source hard-codes).
    fn assert_vec3(actual: Vector3, expected: [f32; 3]) {
        assert_eq!(actual.x, expected[0], "x component");
        assert_eq!(actual.y, expected[1], "y component");
        assert_eq!(actual.z, expected[2], "z component");
    }

    /// Asserts a world-matrix translation against `expected` within `1e-6`
    /// (the workspace epsilon for approximate float comparisons).
    fn assert_world_translation(matrix: Matrix4, expected: [f32; 3]) {
        assert!((matrix.elements[12] - expected[0]).abs() < 1e-6, "world x");
        assert!((matrix.elements[13] - expected[1]).abs() < 1e-6, "world y");
        assert!((matrix.elements[14] - expected[2]).abs() < 1e-6, "world z");
    }

    // ------------------------------------------------------------------
    // Construction
    // ------------------------------------------------------------------

    #[test]
    fn room_environment_new_construction() {
        let env = RoomEnvironment::new();

        // Upstream `this.name = 'RoomEnvironment'` / `this.position.y = -3.5`.
        let root = env.scene.root();
        assert_eq!(env.scene.object(root).name, NAME);
        assert_vec3(env.scene.object(root).position, [0.0, POSITION_Y, 0.0]);
        assert_eq!(env.scene.object(root).quaternion, Quaternion::identity());
        assert_vec3(env.scene.object(root).scale, [1.0, 1.0, 1.0]);

        // 1 light + 1 room + 6 boxes + 6 area lights.
        assert_eq!(
            env.scene.object(root).children.len(),
            1 + 1 + BOX_COUNT + AREA_LIGHT_COUNT
        );

        assert_eq!(env.materials.len(), 2);
        assert_eq!(env.area_light_materials.len(), AREA_LIGHT_COUNT);
        assert_eq!(env.box_meshes.len(), BOX_COUNT);
        assert_eq!(env.area_light_meshes.len(), AREA_LIGHT_COUNT);
        assert_eq!(env.box_transforms.len(), BOX_COUNT);
        assert!(!env.geometry_handle.is_null());
        assert!(!env.room_mesh.is_null());
        assert!(!env.main_light_handle.is_null());
    }

    #[test]
    fn room_environment_default_matches_new() {
        let env = RoomEnvironment::default();
        assert_eq!(env.scene.object(env.scene.root()).name, NAME);
        assert_eq!(env.materials.len(), 2);
        assert_eq!(env.scene.object(env.scene.root()).children.len(), 14);
    }

    // ------------------------------------------------------------------
    // Scene graph
    // ------------------------------------------------------------------

    #[test]
    fn room_environment_scene_graph_children() {
        let env = RoomEnvironment::new();
        let root = env.scene.root();
        let children = env.scene.object(root).children.clone();
        assert_eq!(children.len(), 14);

        // mainLight
        assert!(matches!(
            env.scene.object(children[0]).kind,
            ObjectKind::Light(handle) if handle == env.main_light_handle
        ));
        // room
        assert!(matches!(
            env.scene.object(children[1]).kind,
            ObjectKind::Mesh(handle) if handle == env.room_mesh
        ));
        // boxes 1..6
        for (index, child) in children[2..8].iter().enumerate() {
            assert!(
                matches!(env.scene.object(*child).kind, ObjectKind::Mesh(handle) if handle == env.box_meshes[index]),
                "box {index} kind"
            );
        }
        // area lights 1..6
        for (index, child) in children[8..14].iter().enumerate() {
            assert!(
                matches!(env.scene.object(*child).kind, ObjectKind::Mesh(handle) if handle == env.area_light_meshes[index]),
                "area light {index} kind"
            );
        }

        // Every child is parented to the root.
        for child in &children {
            assert_eq!(env.scene.object(*child).parent, Some(root));
        }
    }

    #[test]
    fn room_environment_shared_geometry_and_materials() {
        let env = RoomEnvironment::new();

        // Every mesh references the shared geometry snapshot.
        let room_geometry = env.scene.mesh(env.room_mesh).geometry;
        assert_eq!(room_geometry, env.geometry_handle);
        for mesh in &env.box_meshes {
            assert_eq!(env.scene.mesh(*mesh).geometry, env.geometry_handle);
        }
        for mesh in &env.area_light_meshes {
            assert_eq!(env.scene.mesh(*mesh).geometry, env.geometry_handle);
        }

        // The six boxes share one material; the room has its own.
        let box_material = env.scene.mesh(env.box_meshes[0]).material;
        for mesh in &env.box_meshes {
            assert_eq!(env.scene.mesh(*mesh).material, box_material);
        }
        let room_material = env.scene.mesh(env.room_mesh).material;
        assert_ne!(room_material, box_material);

        // The world copies downcast back to the concrete types.
        let world_geometry = env
            .scene
            .world
            .geometry::<BufferGeometry>(env.geometry_handle)
            .expect("geometry snapshot");
        assert_eq!(world_geometry.vertex_count(), 24);
        let world_room = env
            .scene
            .world
            .material::<MeshStandardMaterial>(room_material)
            .expect("room material");
        assert_eq!(world_room.side(), Side::Back);
    }

    // ------------------------------------------------------------------
    // Numerical parity: transforms
    // ------------------------------------------------------------------

    #[test]
    fn room_environment_room_transform_parity() {
        let env = RoomEnvironment::new();
        let room = env.scene.object(env.room_mesh.into());
        assert_vec3(room.position, ROOM_POSITION);
        assert_vec3(room.scale, ROOM_SCALE);
        assert_eq!(room.quaternion, Quaternion::identity());
    }

    #[test]
    fn room_environment_box_transforms_parity() {
        let env = RoomEnvironment::new();
        for (index, expected) in BOXES.iter().enumerate() {
            let object = env.scene.object(env.box_meshes[index].into());
            assert_vec3(object.position, [expected[0], expected[1], expected[2]]);
            assert_vec3(object.scale, [expected[4], expected[5], expected[6]]);

            // Upstream `transform.rotation.set(0, y, 0)` — a pure Y rotation.
            let euler = Euler::new(0.0, expected[3], 0.0, EulerOrder::XYZ);
            assert_eq!(object.quaternion, euler.to_quaternion());
            assert_eq!(object.quaternion.x, 0.0);
            assert_eq!(object.quaternion.z, 0.0);

            // The recorded instance matrix is the local TRS matrix.
            let expected_matrix =
                Matrix4::compose(&object.position, &object.quaternion, &object.scale);
            assert_eq!(env.box_transforms[index], expected_matrix);
        }
    }

    #[test]
    fn room_environment_area_light_transforms_parity() {
        let env = RoomEnvironment::new();
        for (index, expected) in AREA_LIGHTS.iter().enumerate() {
            let object = env.scene.object(env.area_light_meshes[index].into());
            assert_vec3(object.position, [expected[1], expected[2], expected[3]]);
            assert_vec3(object.scale, [expected[4], expected[5], expected[6]]);
            assert_eq!(object.quaternion, Quaternion::identity());
        }
    }

    #[test]
    fn room_environment_main_light_parity() {
        let env = RoomEnvironment::new();

        // Object3D transform.
        assert_vec3(
            env.scene.object(env.main_light_handle.into()).position,
            MAIN_LIGHT_POSITION,
        );

        // Core Light payload mirrored onto the scene graph.
        let payload = env.scene.light(env.main_light_handle);
        assert_eq!(payload.kind, LightKind::Point);
        assert_eq!(payload.color, Color::new_hex(0xff_ffff));
        assert_eq!(payload.intensity, 900.0);
        assert!(!payload.cast_shadow);
        assert!(payload.shadow.is_none());

        // Full PointLight payload (distance / decay live here).
        let point = &env.main_light;
        assert_eq!(point.color, Color::new_hex(0xff_ffff));
        assert_eq!(point.intensity, 900.0);
        assert_eq!(point.distance, 28.0);
        assert_eq!(point.decay, 2.0);
        assert!(!point.cast_shadow);
        assert!(point.visible);
        assert_eq!(point.power(), 900.0 * 4.0 * std::f32::consts::PI);
    }

    #[test]
    fn room_environment_world_matrices() {
        let env = RoomEnvironment::new();
        let root = env.scene.root();

        // The root world matrix is the translation (0, -3.5, 0).
        let root_world = env.scene.object(root).matrix_world;
        assert_eq!(root_world.elements[12], 0.0);
        assert_eq!(root_world.elements[13], POSITION_Y);
        assert_eq!(root_world.elements[14], 0.0);

        // Child world translation = local translation + (0, -3.5, 0).
        assert_world_translation(
            env.scene.object(env.room_mesh.into()).matrix_world,
            [
                ROOM_POSITION[0],
                ROOM_POSITION[1] + POSITION_Y,
                ROOM_POSITION[2],
            ],
        );
        assert_world_translation(
            env.scene.object(env.main_light_handle.into()).matrix_world,
            [
                MAIN_LIGHT_POSITION[0],
                MAIN_LIGHT_POSITION[1] + POSITION_Y,
                MAIN_LIGHT_POSITION[2],
            ],
        );
        for (index, expected) in BOXES.iter().enumerate() {
            assert_world_translation(
                env.scene.object(env.box_meshes[index].into()).matrix_world,
                [expected[0], expected[1] + POSITION_Y, expected[2]],
            );
        }
        for (index, expected) in AREA_LIGHTS.iter().enumerate() {
            assert_world_translation(
                env.scene
                    .object(env.area_light_meshes[index].into())
                    .matrix_world,
                [expected[1], expected[2] + POSITION_Y, expected[3]],
            );
        }
    }

    // ------------------------------------------------------------------
    // Numerical parity: geometry
    // ------------------------------------------------------------------

    #[test]
    fn room_environment_geometry_parity() {
        let env = RoomEnvironment::new();

        // Upstream `geometry.deleteAttribute('uv')`.
        assert!(env.geometry.get_attribute("uv").is_none());
        assert!(env.geometry.get_attribute("position").is_some());
        assert!(env.geometry.get_attribute("normal").is_some());

        // Unit box: 24 vertices, 36 indices, 6 material groups.
        assert_eq!(env.geometry.vertex_count(), 24);
        assert_eq!(env.geometry.index_count(), 36);
        assert_eq!(env.geometry.groups.len(), 6);
        for (index, group) in env.geometry.groups.iter().enumerate() {
            assert_eq!(group.start, index as u32 * 6);
            assert_eq!(group.count, 6);
            assert_eq!(group.material_index, index as u32);
        }

        // Position / normal are flat F32 attributes with item_size 3; the
        // index buffer is u16 (24 vertices < 65535).
        let position = env
            .geometry
            .get_attribute("position")
            .expect("position attribute");
        assert!(matches!(position, Attribute::F32(_)));
        assert_eq!(position.item_size(), 3);
        let normal = env
            .geometry
            .get_attribute("normal")
            .expect("normal attribute");
        assert!(matches!(normal, Attribute::F32(_)));
        assert_eq!(normal.item_size(), 3);
        assert!(matches!(env.geometry.index, Some(IndexArray::U16(_))));

        // The snapshot stored in the scene graph matches.
        let world_geometry = env
            .scene
            .world
            .geometry::<BufferGeometry>(env.geometry_handle)
            .expect("geometry snapshot");
        assert!(world_geometry.get_attribute("uv").is_none());
        assert_eq!(world_geometry.vertex_count(), 24);
        assert_eq!(world_geometry.index_count(), 36);
    }

    // ------------------------------------------------------------------
    // Numerical parity: materials
    // ------------------------------------------------------------------

    #[test]
    fn room_environment_materials_parity() {
        let env = RoomEnvironment::new();

        // roomMaterial: MeshStandardMaterial({ side: BackSide }).
        let room = &env.materials[0];
        assert_eq!(room.side(), Side::Back);
        assert_eq!(room.color(), Color::WHITE);
        assert_eq!(room.roughness(), 1.0);
        assert_eq!(room.metalness(), 0.0);
        assert_eq!(room.emissive(), Color::BLACK);

        // boxMaterial: MeshStandardMaterial().
        let box_material = &env.materials[1];
        assert_eq!(box_material.side(), Side::Front);
        assert_eq!(box_material.color(), Color::WHITE);
        assert_eq!(box_material.roughness(), 1.0);
        assert_eq!(box_material.metalness(), 0.0);
    }

    #[test]
    fn room_environment_area_light_materials_parity() {
        let env = RoomEnvironment::new();
        let intensities = [50.0, 50.0, 17.0, 43.0, 20.0, 100.0];
        assert_eq!(env.area_light_materials.len(), intensities.len());
        for (index, material) in env.area_light_materials.iter().enumerate() {
            // createAreaLightMaterial: emissive-only Lambert material.
            assert_eq!(material.color(), Color::new_hex(0x000000));
            assert_eq!(material.emissive(), Color::new_hex(0xff_ffff));
            assert_eq!(material.emissive_intensity(), intensities[index]);
            assert_eq!(material.side(), Side::Front);
            assert_eq!(material.emissive_map(), None);
        }
    }

    #[test]
    fn create_area_light_material_parity() {
        let material = create_area_light_material(50.0);
        assert_eq!(material.color(), Color::new_hex(0x000000));
        assert_eq!(material.emissive(), Color::new_hex(0xff_ffff));
        assert_eq!(material.emissive_intensity(), 50.0);
        assert_eq!(material.side(), Side::Front);
    }

    // ------------------------------------------------------------------
    // Edge cases
    // ------------------------------------------------------------------

    #[test]
    fn room_environment_dispose_is_noop() {
        let mut env = RoomEnvironment::new();
        let root = env.scene.root();
        let children = env.scene.object(root).children.clone();

        // Upstream dispose() frees resources; here it must leave the graph
        // fully usable.
        env.dispose();
        assert_eq!(env.scene.object(root).children, children);
        assert_eq!(env.scene.mesh(env.room_mesh).geometry, env.geometry_handle);

        // The scene is still renderable after dispose.
        env.scene.update_matrix_world(true);
        env.dispose();
        assert_eq!(env.scene.object(root).children.len(), 14);
    }

    #[test]
    fn room_environment_into_scene_and_deref() {
        let mut env = RoomEnvironment::new();

        // Deref / DerefMut: `env` behaves like the upstream Scene subclass.
        let root = env.root();
        assert_eq!(root.index(), 0);
        assert_eq!(env.get_object_by_name(NAME), Some(root));
        env.update_matrix_world(true);

        // into_scene consumes the environment and returns the graph.
        let scene = env.into_scene();
        assert_eq!(scene.object(scene.root()).children.len(), 14);
        assert_eq!(scene.object(scene.root()).name, NAME);
    }

    #[test]
    fn room_environment_instances_are_independent() {
        let mut a = RoomEnvironment::new();
        let b = RoomEnvironment::new();

        // Fresh UUIDs: the two environments share no material state.
        assert_ne!(a.materials[0].uuid, b.materials[0].uuid);
        assert_ne!(a.materials[1].uuid, b.materials[1].uuid);
        assert_ne!(
            a.area_light_materials[0].uuid,
            b.area_light_materials[0].uuid
        );

        // Mutating one environment does not affect the other.
        a.scene.set_position(a.room_mesh, 1.0, 2.0, 3.0);
        a.scene.update_matrix_world(true);
        assert_vec3(a.scene.object(a.room_mesh.into()).position, [1.0, 2.0, 3.0]);
        assert_vec3(b.scene.object(b.room_mesh.into()).position, ROOM_POSITION);
    }

    #[test]
    fn room_environment_drop_is_clean() {
        // Dropping the environment (and with it the scene graph) must not
        // panic or leak in a way tests can observe.
        let env = RoomEnvironment::new();
        drop(env);

        let env = RoomEnvironment::new();
        let _scene = env.into_scene();
    }

    // ------------------------------------------------------------------
    // Round-trips / trait impls
    // ------------------------------------------------------------------

    #[test]
    fn room_environment_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<RoomEnvironment>();
        assert_send_sync::<Scene>();
    }

    #[test]
    fn room_environment_gpu_upload_layout() {
        // The box instance matrices are `bytemuck::Pod` and upload zero-copy.
        let env = RoomEnvironment::new();
        let matrix = Matrix4::identity();
        assert_eq!(bytemuck::bytes_of(&matrix).len(), size_of::<Matrix4>());
        assert_eq!(size_of::<Matrix4>(), 64);
        let bytes: &[u8] = bytemuck::cast_slice(&env.box_transforms);
        assert_eq!(bytes.len(), BOX_COUNT * 64);
    }

    #[test]
    fn room_environment_debug_format() {
        let env = RoomEnvironment::new();
        let debug = format!("{env:?}");
        assert!(debug.contains("RoomEnvironment"));
        assert!(debug.contains("scene"));
        assert!(debug.contains("geometry"));
        assert!(debug.contains("materials"));
    }
}
