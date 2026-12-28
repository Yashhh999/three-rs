//! Integration tests for the `three-core` scene graph.
//!
//! These tests build real arena-backed hierarchies and exercise the public API
//! end-to-end: traversal, world-matrix propagation, raycasting, camera
//! projection round-trips, SoA consistency and safe removal during traversal.
//!
//! The deep-hierarchy tests deliberately use an explicit stack (never
//! recursion) so that a 1000-level chain cannot overflow the test thread's
//! stack.

use three_core::prelude::*;
use three_math::{Matrix4, Quaternion, Sphere, Vector3};

/// Small epsilon used for all floating-point comparisons in this file.
const EPS: f32 = 1e-4;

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

/// Create a chain of `depth` groups below `root`, each named `node_{i}`.
///
/// The resulting chain is `root -> node_0 -> node_1 -> ... -> node_{depth-1}`.
/// Returns the deepest handle.
fn build_chain(scene: &mut Scene, root: ObjectHandle, depth: usize) -> ObjectHandle {
    let mut parent = root;
    let mut deepest = root;
    for i in 0..depth {
        let node = scene.create_group();
        scene.object_mut(node).name = format!("node_{i}");
        link(scene, parent, node);
        parent = node;
        deepest = node;
    }
    deepest
}

/// Multiply a column-major 4x4 matrix by a homogeneous 4-vector.
fn mat4_mul_vec4(m: &Matrix4, v: [f32; 4]) -> [f32; 4] {
    let e = &m.elements;
    [
        e[0] * v[0] + e[4] * v[1] + e[8] * v[2] + e[12] * v[3],
        e[1] * v[0] + e[5] * v[1] + e[9] * v[2] + e[13] * v[3],
        e[2] * v[0] + e[6] * v[1] + e[10] * v[2] + e[14] * v[3],
        e[3] * v[0] + e[7] * v[1] + e[11] * v[2] + e[15] * v[3],
    ]
}

/// Build the inverse of `Matrix4::make_perspective(left, right, top, bottom, near, far)`.
///
/// Derived analytically from the Three.js `makePerspective` layout so the
/// round-trip test does not depend on a particular `Matrix4::invert` signature.
fn perspective_inverse(
    left: f32,
    right: f32,
    top: f32,
    bottom: f32,
    near: f32,
    far: f32,
) -> Matrix4 {
    let x = (right - left) / (2.0 * near);
    let y = (top - bottom) / (2.0 * near);
    let a = (right + left) / (2.0 * near);
    let b = (top + bottom) / (2.0 * near);
    let c = (far + near) / (2.0 * far * near);
    let d = -(far - near) / (2.0 * far * near);
    let mut m = Matrix4::identity();
    // Column-major storage of:
    //   [ 1/x  0    0    a/x ]
    //   [ 0    1/y  0    b/y ]
    //   [ 0    0    0    -1  ]
    //   [ 0    0    1/d  c/d ]
    m.elements = [
        x, 0.0, 0.0, 0.0, //
        0.0, y, 0.0, 0.0, //
        0.0, 0.0, 0.0, d, //
        a, b, -1.0, c, //
    ];
    m
}

/// Build the Three.js `makePerspective` matrix directly from its elements.
fn perspective_matrix(
    left: f32,
    right: f32,
    top: f32,
    bottom: f32,
    near: f32,
    far: f32,
) -> Matrix4 {
    let x = 2.0 * near / (right - left);
    let y = 2.0 * near / (top - bottom);
    let a = (right + left) / (right - left);
    let b = (top + bottom) / (top - bottom);
    let c = -(far + near) / (far - near);
    let d = -2.0 * far * near / (far - near);
    let mut m = Matrix4::identity();
    m.elements = [
        x, 0.0, 0.0, 0.0, //
        0.0, y, 0.0, 0.0, //
        a, b, c, -1.0, //
        0.0, 0.0, d, 0.0, //
    ];
    m
}

/// Isolate the `Raycaster` call so the test body stays readable.
fn raycast(
    raycaster: &Raycaster,
    scene: &Scene,
    object: ObjectHandle,
    recursive: bool,
) -> Vec<Intersection> {
    raycaster.intersect_object(scene, object, recursive)
}

/// A minimal type-erased geometry resource. `three-core` only requires
/// `Send + Sync + 'static` for resources, so a unit struct is enough to
/// exercise the geometry/material arenas.
#[derive(Debug)]
struct TestGeometry;

/// A minimal type-erased material resource.
#[derive(Debug)]
struct TestMaterial;

/// Every public type from every module must be reachable through the prelude.
#[test]
fn prelude_reexports() {
    fn check<T: 'static + ?Sized>() {
        let _ = core::any::TypeId::of::<T>();
    }

    // Scene graph.
    check::<Scene>();
    check::<World>();
    check::<Object3D>();
    check::<ObjectKind>();
    check::<Layers>();
    check::<Mesh>();
    check::<Camera>();
    check::<CameraKind>();
    check::<Light>();
    check::<Background>();
    check::<Fog>();
    check::<FogExp2>();

    // Handles & arenas.
    check::<Handle>();
    check::<ObjectHandle>();
    check::<MeshHandle>();
    check::<CameraHandle>();
    check::<LightHandle>();
    check::<GeometryHandle>();
    check::<MaterialHandle>();
    check::<TextureHandle>();
    check::<SkeletonHandle>();
    check::<Arena<Object3D>>();
    check::<DirtyFlags>();
    check::<dyn Resource>();

    // Cameras.
    check::<PerspectiveCamera>();
    check::<OrthographicCamera>();
    check::<ArrayCamera>();
    check::<CubeCamera>();
    check::<StereoCamera>();

    // Raycasting, events, time.
    check::<Raycaster>();
    check::<Intersection>();
    check::<Clock>();
    check::<Timer>();
    check::<Event>();
    check::<EventDispatcher>();
    check::<Uuid>();
}

/// Adding 1000 objects and traversing them must visit every node exactly once.
#[test]
fn integration_add_traverse_1000_objects() {
    let mut scene = Scene::new();
    let root = scene.root();
    let deepest = build_chain(&mut scene, root, 1000);

    // Root + 1000 chain nodes.
    assert_eq!(scene.world.objects.len(), 1001);
    assert!(scene.object(deepest).parent.is_some());

    // Public traversal visits root first, then depth-first.
    let mut count = 0usize;
    let mut deepest_seen = false;
    scene.traverse(root, &mut |obj| {
        count += 1;
        if obj.name == "node_999" {
            deepest_seen = true;
        }
    });
    assert_eq!(count, 1001);
    assert!(deepest_seen);

    // Independent iterative DFS with an explicit stack (no recursion).
    let mut stack = vec![root];
    let mut visited = 0usize;
    while let Some(handle) = stack.pop() {
        visited += 1;
        let obj = scene.object(handle);
        for &child in &obj.children {
            stack.push(child);
        }
    }
    assert_eq!(visited, 1001);
}

/// A 1000-level hierarchy must propagate world matrices without stack overflow.
#[test]
fn integration_update_matrix_world_deep_hierarchy() {
    let mut scene = Scene::new();
    let root = scene.root();
    let deepest = build_chain(&mut scene, root, 1000);

    // Every node is translated by (1, 0, 0) in its parent's space.
    let mut handle = deepest;
    let mut depth = 0usize;
    while let Some(parent) = scene.object(handle).parent {
        scene.object_mut(handle).position = Vector3::new(1.0, 0.0, 0.0);
        handle = parent;
        depth += 1;
    }
    assert_eq!(depth, 1000);

    scene.update_matrix_world(true);

    // The deepest world position is exactly (1000, 0, 0): f32 can represent
    // every integer up to 2^24, so this must be exact.
    let world = scene.object(deepest).matrix_world;
    assert!(
        (world.elements[12] - 1000.0).abs() < EPS,
        "x = {}",
        world.elements[12]
    );
    assert!(world.elements[13].abs() < EPS);
    assert!(world.elements[14].abs() < EPS);

    // Spot-check every level from the deepest back to the root.
    let mut handle = deepest;
    for expected in (0..=1000u32).rev() {
        let m = scene.object(handle).matrix_world;
        assert!(
            (m.elements[12] - expected as f32).abs() < EPS,
            "depth {expected}: {}",
            m.elements[12]
        );
        if let Some(parent) = scene.object(handle).parent {
            handle = parent;
        } else {
            assert_eq!(expected, 0);
            break;
        }
    }

    // The local matrix of every non-root node is a translation by (1, 0, 0).
    let mut handle = deepest;
    while let Some(parent) = scene.object(handle).parent {
        let local = scene.object(handle).matrix;
        assert!((local.elements[12] - 1.0).abs() < EPS);
        handle = parent;
    }

    // A second, non-forced update is idempotent.
    let before = scene.object(deepest).matrix_world;
    scene.update_matrix_world(false);
    let after = scene.object(deepest).matrix_world;
    for (x, y) in before.elements.iter().zip(after.elements.iter()) {
        assert!((x - y).abs() < EPS);
    }

    // A forced update picks up a moved leaf.
    scene.object_mut(deepest).position = Vector3::new(2.0, 0.0, 0.0);
    scene.update_matrix_world(true);
    let world = scene.object(deepest).matrix_world;
    assert!(
        (world.elements[12] - 1001.0).abs() < EPS,
        "x = {}",
        world.elements[12]
    );
}

/// Collecting handles during traversal and removing them afterwards must not
/// panic or leave dangling children behind.
#[test]
fn integration_remove_during_traversal_is_safe() {
    let mut scene = Scene::new();
    let root = scene.root();

    // Three levels of 10 children each: 1 + 10 + 100 + 1000 = 1111 objects.
    // Every node gets a globally unique name so `get_object_by_name` can
    // address each leaf individually.
    let mut counter = 0usize;
    let mut parents = vec![root];
    for level in 0..3 {
        let mut next = Vec::new();
        for &parent in &parents {
            for _ in 0..10 {
                let node = scene.create_group();
                scene.object_mut(node).name = format!("l{level}_n{counter}");
                counter += 1;
                link(&mut scene, parent, node);
                next.push(node);
            }
        }
        parents = next;
    }
    assert_eq!(scene.world.objects.len(), 1111);

    // Phase 1: collect the leaves while only borrowing the scene immutably.
    let mut doomed = Vec::new();
    scene.traverse(root, &mut |obj| {
        if obj.name.starts_with("l2_n") {
            doomed.push(obj.name.clone());
        }
    });
    assert_eq!(doomed.len(), 1000);

    // Phase 2: remove them after the traversal has finished.
    for name in doomed {
        if let Some(handle) = scene.get_object_by_name(&name) {
            let _ = scene.remove(handle);
        }
    }

    // Only the root and the two internal levels remain reachable.
    let mut count = 0usize;
    scene.traverse(root, &mut |_| count += 1);
    assert_eq!(count, 111);
    // `Scene::remove` mirrors Three.js `removeFromParent`: it detaches the
    // object but keeps it allocated so the handle stays valid.
    assert_eq!(scene.world.objects.len(), 1111);

    // The removed leaves are no longer findable by name.
    assert_eq!(scene.get_object_by_name("l2_n110"), None);
    assert_eq!(scene.get_object_by_name("l2_n1109"), None);
    // Internal nodes are untouched.
    assert!(scene.get_object_by_name("l0_n0").is_some());
    assert!(scene.get_object_by_name("l1_n10").is_some());
}

/// The SoA hot arrays must stay consistent with the object arena.
#[test]
fn integration_soa_arrays_consistent() {
    let mut scene = Scene::new();
    let root = scene.root();

    let mut handles = Vec::new();
    for i in 0..256 {
        let node = scene.create_group();
        scene.object_mut(node).name = format!("soa_{i}");
        let visible = i % 2 == 0;
        // Keep the AoS object and the SoA hot array in sync (the public setters
        // update one side each).
        scene.object_mut(node).visible = visible;
        let _ = scene.world.set_visible(node, visible);
        let _ = scene.world.mark_dirty(node, DirtyFlags::LOCAL);
        link(&mut scene, root, node);
        handles.push(node);
    }
    assert_eq!(handles.len(), 256);
    scene.update_matrix_world(true);

    let world = &scene.world;
    let live = world.objects.len();
    let slots = world.objects.slots_len();
    assert!(slots >= live);
    assert_eq!(world.world_matrices.len(), slots);
    assert_eq!(world.bounding_spheres.len(), slots);
    assert_eq!(world.dirty.len(), slots);
    assert_eq!(world.visible.len(), slots);

    // SoA arrays are indexed by the dense `ObjectHandle::index()`.
    for (index, obj) in world.objects.iter() {
        let index = usize::try_from(index).expect("dense index fits in usize");
        assert_eq!(
            world.visible[index], obj.visible,
            "visible mismatch at {index}"
        );
        assert!(
            world.dirty[index].contains(DirtyFlags::LOCAL),
            "dirty flags missing LOCAL at {index}"
        );
        // Merely indexing these must be in bounds.
        let _ = world.bounding_spheres[index];
        let _ = world.world_matrices[index];
    }

    // The root is always the first live object, and its SoA world matrix is
    // seeded from the object at insertion time.
    let root_index = root.get().index();
    assert!(world.visible[root_index]);
    assert_eq!(
        world.world_matrices[root_index],
        scene.object(root).matrix_world
    );
}

/// Projecting a world point to NDC and unprojecting it must round-trip.
#[test]
fn integration_camera_projection_roundtrip() {
    let mut scene = Scene::new();
    let camera = scene.create_camera();
    let camera_index = u32::try_from(camera.get().index()).expect("camera index fits in u32");

    // `CameraKind::Perspective::fov` is in DEGREES (upstream convention).
    let fov = 50.0f32;
    let aspect = 16.0 / 9.0;
    let near = 0.1f32;
    let far = 100.0f32;

    {
        let cam = scene
            .world
            .cameras
            .get_mut(camera_index)
            .expect("create_camera must insert a Camera");
        cam.kind = CameraKind::Perspective { fov, aspect };
        cam.near = near;
        cam.far = far;
        cam.zoom = 1.0;
        cam.update_projection_matrix();
    }

    // Place the camera at (0, 0, 5) with identity rotation (looking down -Z).
    let camera_object: ObjectHandle = camera.into();
    let _ = scene.add(camera_object);
    scene.object_mut(camera_object).position = Vector3::new(0.0, 0.0, 5.0);
    scene.object_mut(camera_object).quaternion = Quaternion::identity();
    scene.object_mut(camera_object).scale = Vector3::new(1.0, 1.0, 1.0);
    scene.update_matrix_world(true);

    let camera_world = scene.object(camera_object).matrix_world;
    {
        let cam = scene
            .world
            .cameras
            .get_mut(camera_index)
            .expect("camera must still exist");
        cam.update_matrix_world_inverse(&camera_world);
    }

    // The projection must match the Three.js `makePerspective` formula.
    let top = near * (fov.to_radians() / 2.0).tan();
    let height = 2.0 * top;
    let width = aspect * height;
    let left = -0.5 * width;
    let right = 0.5 * width;
    let bottom = -0.5 * height;
    let expected_projection = perspective_matrix(left, right, top, bottom, near, far);
    let expected_inverse = perspective_inverse(left, right, top, bottom, near, far);
    let expected_make_perspective = Matrix4::make_perspective(left, right, top, bottom, near, far);

    let (projection, projection_inverse, camera_world_inverse) = {
        let cam = scene
            .world
            .cameras
            .get(camera_index)
            .expect("camera must still exist");
        for (x, y) in cam
            .projection_matrix
            .elements
            .iter()
            .zip(expected_projection.elements.iter())
        {
            assert!((x - y).abs() < EPS, "projection mismatch: {x} != {y}");
        }
        for (x, y) in expected_make_perspective
            .elements
            .iter()
            .zip(expected_projection.elements.iter())
        {
            assert!((x - y).abs() < EPS, "make_perspective mismatch: {x} != {y}");
        }
        for (x, y) in cam
            .projection_matrix_inverse
            .elements
            .iter()
            .zip(expected_inverse.elements.iter())
        {
            assert!((x - y).abs() < 1e-3, "inverse mismatch: {x} != {y}");
        }
        (
            cam.projection_matrix,
            cam.projection_matrix_inverse,
            cam.matrix_world_inverse,
        )
    };

    // The camera world matrix is a pure translation by (0, 0, 5).
    assert!(camera_world.elements[12].abs() < EPS);
    assert!(camera_world.elements[13].abs() < EPS);
    assert!((camera_world.elements[14] - 5.0).abs() < EPS);

    let points = [
        Vector3::new(0.0, 0.0, 0.0),
        Vector3::new(1.0, 2.0, -3.0),
        Vector3::new(-4.0, 0.5, -10.0),
        Vector3::new(0.25, -0.75, 4.0),
    ];

    for point in points {
        // world -> view -> clip -> NDC.
        let view = mat4_mul_vec4(&camera_world_inverse, [point.x, point.y, point.z, 1.0]);
        let clip = mat4_mul_vec4(&projection, view);
        assert!(clip[3] > 0.0, "point behind camera: {point:?}");
        let ndc = [clip[0] / clip[3], clip[1] / clip[3], clip[2] / clip[3], 1.0];

        // NDC -> clip -> view -> world.
        let view2 = mat4_mul_vec4(&projection_inverse, ndc);
        assert!(view2[3] > 0.0, "unprojection produced non-positive w");
        let world = mat4_mul_vec4(
            &camera_world,
            [
                view2[0] / view2[3],
                view2[1] / view2[3],
                view2[2] / view2[3],
                1.0,
            ],
        );

        assert!(
            (world[0] - point.x).abs() < 1e-3,
            "x: {} != {}",
            world[0],
            point.x
        );
        assert!(
            (world[1] - point.y).abs() < 1e-3,
            "y: {} != {}",
            world[1],
            point.y
        );
        assert!(
            (world[2] - point.z).abs() < 1e-3,
            "z: {} != {}",
            world[2],
            point.z
        );
    }
}

/// `Scene::add_child` builds nested hierarchies through the public API.
#[test]
fn integration_add_child_nested() {
    let mut scene = Scene::new();
    let root = scene.root();
    let a = scene.create_group();
    let b = scene.create_group();
    let a1 = scene.create_group();

    let _ = scene.add_child(root, a);
    let _ = scene.add_child(root, b);
    let _ = scene.add_child(a, a1);

    assert_eq!(scene.object(a1).parent, Some(a));
    assert_eq!(scene.object(a).children, vec![a1]);
    assert_eq!(scene.object(root).children.len(), 2);

    // Re-parenting detaches from the old parent first.
    let _ = scene.add_child(b, a1);
    assert_eq!(scene.object(a1).parent, Some(b));
    assert_eq!(scene.object(a).children, []);
    assert_eq!(scene.object(b).children, vec![a1]);
}

/// `Scene::traverse_mut` gives mutable access to every node, root included.
#[test]
fn integration_traverse_mut_updates_objects() {
    let mut scene = Scene::new();
    let root = scene.root();
    let a = scene.create_group();
    let b = scene.create_group();
    link(&mut scene, root, a);
    link(&mut scene, root, b);

    scene.traverse_mut(root, &mut |obj| {
        obj.render_order += 1;
    });

    assert_eq!(scene.object(root).render_order, 1);
    assert_eq!(scene.object(a).render_order, 1);
    assert_eq!(scene.object(b).render_order, 1);
}

/// `get_object_by_name` searches recursively, depth-first.
#[test]
fn integration_get_object_by_name_nested() {
    let mut scene = Scene::new();
    let root = scene.root();
    let a = scene.create_group();
    let a1 = scene.create_group();
    let a1x = scene.create_group();
    scene.object_mut(a1x).name = "deep".into();
    link(&mut scene, root, a);
    link(&mut scene, a, a1);
    link(&mut scene, a1, a1x);

    assert_eq!(scene.get_object_by_name("deep"), Some(a1x));
    assert_eq!(scene.get_object_by_name("nope"), None);
}

/// A ray cast through a mesh's bounding sphere must produce an intersection.
#[test]
fn integration_raycaster_hits_mesh() {
    let mut scene = Scene::new();
    let root = scene.root();

    // Create a mesh with type-erased geometry/material resources.
    let geometry = scene.world.insert_geometry(TestGeometry);
    let material = scene.world.insert_material(TestMaterial);
    let mesh = scene.create_mesh(geometry, material);
    let mesh_object: ObjectHandle = mesh.into();
    let _ = scene.add(mesh_object);
    scene.object_mut(mesh_object).name = "target".into();

    // Give the mesh a unit bounding sphere at the origin in the SoA array.
    let index = mesh_object.get().index();
    if scene.world.bounding_spheres.len() <= index {
        scene.world.bounding_spheres.resize(
            index + 1,
            Sphere {
                center: Vector3::ZERO,
                radius: 0.0,
            },
        );
    }
    scene.world.bounding_spheres[index] = Sphere {
        center: Vector3::new(0.0, 0.0, 0.0),
        radius: 1.0,
    };

    // Cast a ray from (0, 0, 5) toward -Z: it must hit the sphere at z = 1.
    let mut raycaster = Raycaster::new();
    let _ = raycaster.set(Vector3::new(0.0, 0.0, 5.0), Vector3::new(0.0, 0.0, -1.0));

    let hits = raycast(&raycaster, &scene, mesh_object, true);
    assert_ne!(hits, [], "ray must hit the mesh bounding sphere");
    assert_eq!(hits[0].object, mesh_object);
    assert!(
        (hits[0].distance - 4.0).abs() < 1e-3,
        "distance = {}",
        hits[0].distance
    );
    assert!(
        (hits[0].point.z - 1.0).abs() < 1e-3,
        "point = {:?}",
        hits[0].point
    );

    // A ray pointing away must miss.
    let mut away = Raycaster::new();
    let _ = away.set(Vector3::new(0.0, 0.0, 5.0), Vector3::new(0.0, 0.0, 1.0));
    assert_eq!(raycast(&away, &scene, mesh_object, true), []);

    // Non-recursive intersection still finds the mesh itself.
    let direct = raycast(&raycaster, &scene, root, false);
    assert_eq!(direct, [], "root has no geometry of its own");
}
