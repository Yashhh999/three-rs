//! Upstream parity tests for `three-core`.
//!
//! Test names follow `parity_<upstream_file>_<behavior>` as required by
//! CONTRACTS.md §14.2. The upstream references are Three.js r188
//! `src/core/Object3D.js`, `src/core/Layers.js`, `src/scenes/Scene.js` and
//! `src/cameras/PerspectiveCamera.js`.

use three_core::prelude::*;
use three_math::{Matrix4, Quaternion, Vector3};

/// Epsilon for all floating-point comparisons (Three.js uses 1e-6 in places;
/// f32 accumulation needs a little more headroom).
const EPS: f32 = 1e-4;

fn assert_near(a: f32, b: f32) {
    assert!((a - b).abs() <= EPS, "{a} != {b} (eps {EPS})");
}

fn assert_matrix_near(a: &Matrix4, b: &Matrix4) {
    for (i, (x, y)) in a.elements.iter().zip(b.elements.iter()).enumerate() {
        assert!((x - y).abs() <= EPS, "element {i}: {x} != {y} (eps {EPS})");
    }
}

/// Link `child` under `parent` in the arena-backed graph.
///
/// `Scene::add` only attaches to the scene root, so nested hierarchies are
/// built by writing the public `parent` / `children` fields directly — exactly
/// what `Scene::add` does internally. The child is detached from any previous
/// parent first, so linking is idempotent.
fn link(scene: &mut Scene, parent: ObjectHandle, child: ObjectHandle) {
    if let Some(old_parent) = scene.object(child).parent {
        scene
            .object_mut(old_parent)
            .children
            .retain(|existing| *existing != child);
    }
    scene.object_mut(child).parent = Some(parent);
    scene.object_mut(parent).children.push(child);
}

/// Transform a point by a column-major 4x4 matrix with a perspective divide.
fn transform_point(m: &Matrix4, p: Vector3) -> Vector3 {
    let e = &m.elements;
    let w = e[3] * p.x + e[7] * p.y + e[11] * p.z + e[15];
    Vector3::new(
        (e[0] * p.x + e[4] * p.y + e[8] * p.z + e[12]) / w,
        (e[1] * p.x + e[5] * p.y + e[9] * p.z + e[13]) / w,
        (e[2] * p.x + e[6] * p.y + e[10] * p.z + e[14]) / w,
    )
}

/// `Object3D.js` constructor defaults.
#[test]
fn parity_object3d_defaults() {
    let mut scene = Scene::new();
    let group = scene.create_group();
    let obj = scene.object(group);

    assert_eq!(obj.name, "");
    assert!(obj.parent.is_none());
    assert_eq!(obj.children, []);

    assert_eq!(obj.position, Vector3::ZERO);
    assert_eq!(obj.quaternion, Quaternion::identity());
    assert_eq!(obj.scale, Vector3::ONE);
    assert_matrix_near(&obj.matrix, &Matrix4::identity());
    assert_matrix_near(&obj.matrix_world, &Matrix4::identity());

    assert!(obj.matrix_auto_update);
    assert!(!obj.matrix_world_needs_update);
    assert!(obj.visible);
    // `Object3D.js` defaults `layers` to `Layers::all()` (every channel).
    assert_eq!(obj.layers, Layers::ALL);
    assert_eq!(obj.layers.mask, u32::MAX);
    assert_eq!(obj.render_order, 0);
    assert!(obj.frustum_culled);
    assert_eq!(obj.up, Vector3::UNIT_Y);
    assert!(matches!(&obj.kind, ObjectKind::Group));
}

/// `Object3D.js` `add` / `remove` maintain both sides of the parent link.
#[test]
fn parity_object3d_add_remove_child() {
    let mut scene = Scene::new();
    let root = scene.root();
    let child = scene.create_group();

    link(&mut scene, root, child);
    assert_eq!(scene.object(child).parent, Some(root));
    assert_eq!(scene.object(root).children, vec![child]);

    // `Scene::remove` detaches the child from its parent.
    let _ = scene.remove(child);
    assert_eq!(scene.object(root).children, []);
}

/// `Object3D.js` `traverse` is pre-order depth-first: root, then children.
#[test]
fn parity_object3d_traverse_preorder() {
    let mut scene = Scene::new();
    let root = scene.root();
    scene.object_mut(root).name = "root".into();

    let a = scene.create_group();
    let b = scene.create_group();
    let a1 = scene.create_group();
    let a2 = scene.create_group();
    let b1 = scene.create_group();
    scene.object_mut(a).name = "a".into();
    scene.object_mut(b).name = "b".into();
    scene.object_mut(a1).name = "a1".into();
    scene.object_mut(a2).name = "a2".into();
    scene.object_mut(b1).name = "b1".into();

    link(&mut scene, root, a);
    link(&mut scene, root, b);
    link(&mut scene, a, a1);
    link(&mut scene, a, a2);
    link(&mut scene, b, b1);

    let mut names = Vec::new();
    scene.traverse(root, &mut |obj| names.push(obj.name.clone()));
    assert_eq!(names, vec!["root", "a", "a1", "a2", "b", "b1"]);
}

/// `Object3D.js` `updateMatrix` composes position/quaternion/scale.
#[test]
fn parity_object3d_update_matrix() {
    let mut scene = Scene::new();
    let root = scene.root();
    let obj = scene.create_group();
    link(&mut scene, root, obj);

    scene.object_mut(obj).position = Vector3::new(1.0, 2.0, 3.0);
    scene.object_mut(obj).scale = Vector3::new(2.0, 3.0, 4.0);
    scene.update_matrix_world(true);

    // T * S with an identity rotation.
    let mut expected = Matrix4::identity();
    expected.elements = [
        2.0, 0.0, 0.0, 0.0, //
        0.0, 3.0, 0.0, 0.0, //
        0.0, 0.0, 4.0, 0.0, //
        1.0, 2.0, 3.0, 1.0, //
    ];
    assert_matrix_near(&scene.object(obj).matrix, &expected);
    // The root is at the origin, so the world matrix is identical.
    assert_matrix_near(&scene.object(obj).matrix_world, &expected);
}

/// `Object3D.js` `updateMatrix` applies the quaternion as a rotation.
#[test]
fn parity_object3d_rotation_matrix() {
    let mut scene = Scene::new();
    let root = scene.root();
    let obj = scene.create_group();
    link(&mut scene, root, obj);

    scene.object_mut(obj).position = Vector3::new(1.0, 2.0, 3.0);
    // 90 degrees about +Z: q = (0, 0, sin45, cos45).
    let mut q = Quaternion::identity();
    q.z = std::f32::consts::FRAC_1_SQRT_2;
    q.w = std::f32::consts::FRAC_1_SQRT_2;
    scene.object_mut(obj).quaternion = q;
    scene.update_matrix_world(true);

    let m = scene.object(obj).matrix;
    let x = transform_point(&m, Vector3::new(1.0, 0.0, 0.0));
    let y = transform_point(&m, Vector3::new(0.0, 1.0, 0.0));
    let z = transform_point(&m, Vector3::new(0.0, 0.0, 1.0));

    assert_near(x.x, 1.0);
    assert_near(x.y, 3.0);
    assert_near(x.z, 3.0);
    assert_near(y.x, 0.0);
    assert_near(y.y, 2.0);
    assert_near(y.z, 3.0);
    assert_near(z.x, 1.0);
    assert_near(z.y, 2.0);
    assert_near(z.z, 4.0);
}

/// `Object3D.js` `lookAt` orients a non-camera object's +Z axis at the target.
#[test]
fn parity_object3d_look_at() {
    let mut scene = Scene::new();
    let root = scene.root();
    let group = scene.create_group();
    link(&mut scene, root, group);

    scene.object_mut(group).position = Vector3::new(0.0, 0.0, 5.0);
    scene.look_at(group, Vector3::new(0.0, 0.0, 0.0));
    scene.update_matrix_world(true);

    let m = scene.object(group).matrix_world;
    let z_axis = Vector3::new(m.elements[8], m.elements[9], m.elements[10]);
    let to_target = Vector3::new(0.0, 0.0, -1.0);
    assert!(
        z_axis.dot(&to_target) > 0.999,
        "+Z axis {z_axis:?} must point at the target"
    );
}

/// `Object3D.js` world matrices compose down the hierarchy.
#[test]
fn parity_object3d_local_to_world() {
    let mut scene = Scene::new();
    let root = scene.root();
    let parent = scene.create_group();
    let child = scene.create_group();
    link(&mut scene, root, parent);
    link(&mut scene, parent, child);

    scene.object_mut(parent).position = Vector3::new(10.0, 0.0, 0.0);
    scene.object_mut(child).position = Vector3::new(5.0, 0.0, 0.0);
    scene.update_matrix_world(true);

    let world = scene.object(child).matrix_world;
    let origin = transform_point(&world, Vector3::ZERO);
    assert_near(origin.x, 15.0);
    assert_near(origin.y, 0.0);
    assert_near(origin.z, 0.0);
}

/// `Scene.js` / `Object3D.js` root, add, remove and clear.
#[test]
fn parity_scene_root_add_remove_clear() {
    let mut scene = Scene::new();
    let root = scene.root();
    assert!(scene.object(root).parent.is_none());

    let a = scene.create_group();
    let b = scene.create_group();
    let _ = scene.add(a);
    let _ = scene.add(b);
    assert_eq!(scene.object(root).children.len(), 2);
    assert_eq!(scene.world.objects.len(), 3);

    let _ = scene.remove(a);
    assert_eq!(scene.object(root).children.len(), 1);
    // `remove` detaches but keeps the object allocated.
    assert_eq!(scene.world.objects.len(), 3);

    // `clear` detaches every child but (like Three.js) keeps the objects
    // allocated in the arena.
    scene.clear();
    assert_eq!(scene.object(root).children, []);
    assert_eq!(scene.world.objects.len(), 3);
}

/// `Scene.js` `getObjectByName` searches the graph.
#[test]
fn parity_scene_get_object_by_name() {
    let mut scene = Scene::new();
    let root = scene.root();
    let a = scene.create_group();
    let b = scene.create_group();
    scene.object_mut(a).name = "hello".into();
    scene.object_mut(b).name = "world".into();
    link(&mut scene, root, a);
    link(&mut scene, root, b);

    assert_eq!(scene.get_object_by_name("hello"), Some(a));
    assert_eq!(scene.get_object_by_name("world"), Some(b));
    assert_eq!(scene.get_object_by_name("missing"), None);
}

/// `Scene.js` constructor defaults for the render-state fields.
#[test]
fn parity_scene_fog_background_defaults() {
    let scene = Scene::new();
    assert!(scene.background.is_none());
    assert!(scene.environment.is_none());
    assert!(scene.fog.is_none());
    assert!(scene.override_material.is_none());
    assert!(scene.auto_update);
}

/// `Layers.js` construction and bitmask operations.
#[test]
fn parity_layers_default_and_ops() {
    let mut layers = Layers::new();
    assert_eq!(layers.mask, 1);
    assert!(layers.is_enabled(0));
    assert!(!layers.is_enabled(1));

    layers.set(1);
    assert_eq!(layers.mask, 2);
    layers.enable(0);
    assert_eq!(layers.mask, 3);
    layers.disable(0);
    assert_eq!(layers.mask, 2);
    layers.toggle(0);
    assert_eq!(layers.mask, 3);
    layers.toggle(0);
    assert_eq!(layers.mask, 2);

    layers.enable_all();
    assert_eq!(layers.mask, u32::MAX);
    layers.disable_all();
    assert_eq!(layers.mask, 0);
}

/// `Layers.js` `test` is `mask & other.mask != 0`.
#[test]
fn parity_layers_test() {
    let mut a = Layers::new();
    let mut b = Layers::new();
    assert!(a.test(&b));

    b.set(1);
    assert!(!a.test(&b));

    a.enable(1);
    assert!(a.test(&b));

    let all = Layers::ALL;
    assert!(all.test(&b));
    assert!(all.test(&Layers::new()));
}

/// `PerspectiveCamera.js` `updateProjectionMatrix` matches the Three.js
/// `makePerspective` element layout for fov=50, aspect=1, near=0.1, far=100.
#[test]
fn parity_perspective_camera_projection_matrix_matches_js() {
    let fov = 50.0f32.to_radians();
    let aspect = 1.0f32;
    let near = 0.1f32;
    let far = 100.0f32;

    let top = near * (fov / 2.0).tan();
    let height = 2.0 * top;
    let width = aspect * height;
    let left = -0.5 * width;
    let right = 0.5 * width;
    let bottom = -0.5 * height;

    let m = Matrix4::make_perspective(left, right, top, bottom, near, far);

    // Expected values copied from the Three.js `makePerspective` formula.
    let x = 2.0 * near / (right - left);
    let y = 2.0 * near / (top - bottom);
    let a = (right + left) / (right - left);
    let b = (top + bottom) / (top - bottom);
    let c = -(far + near) / (far - near);
    let d = -2.0 * far * near / (far - near);
    let mut expected = Matrix4::identity();
    expected.elements = [
        x, 0.0, 0.0, 0.0, //
        0.0, y, 0.0, 0.0, //
        a, b, c, -1.0, //
        0.0, 0.0, d, 0.0, //
    ];

    assert_matrix_near(&m, &expected);

    // Hard-coded spot checks (f32) from the same formula.
    assert_near(x, 2.144_507);
    assert_near(y, 2.144_507);
    assert_near(c, -1.002_002);
    assert_near(d, -0.200_200_2);
}

/// `PerspectiveCamera.js` projection * inverse is the identity.
#[test]
#[allow(
    clippy::needless_range_loop,
    reason = "deliberate 4x4 column-major matrix multiplication"
)]
fn parity_camera_projection_matrix_inverse_roundtrip() {
    let fov = 60.0f32.to_radians();
    let aspect = 1.5f32;
    let near = 0.5f32;
    let far = 500.0f32;

    let top = near * (fov / 2.0).tan();
    let height = 2.0 * top;
    let width = aspect * height;
    let left = -0.5 * width;
    let right = 0.5 * width;
    let bottom = -0.5 * height;

    let projection = Matrix4::make_perspective(left, right, top, bottom, near, far);
    let mut inverse = Matrix4::identity();
    inverse.elements = [
        (right - left) / (2.0 * near),
        0.0,
        0.0,
        0.0, //
        0.0,
        (top - bottom) / (2.0 * near),
        0.0,
        0.0, //
        0.0,
        0.0,
        0.0,
        -(far - near) / (2.0 * far * near), //
        (right + left) / (2.0 * near),
        (top + bottom) / (2.0 * near),
        -1.0,
        (far + near) / (2.0 * far * near), //
    ];

    // P * P^-1 == I (column-major element access).
    let e = &projection.elements;
    let i = &inverse.elements;
    for row in 0..4 {
        for col in 0..4 {
            let mut sum = 0.0f32;
            for k in 0..4 {
                sum += e[k * 4 + row] * i[col * 4 + k];
            }
            let expected = if row == col { 1.0 } else { 0.0 };
            assert!((sum - expected).abs() < 1e-3, "P*P^-1[{row},{col}] = {sum}");
        }
    }
}
