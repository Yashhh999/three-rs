//! Integration / parity tests for `three-animation`.
//!
//! These exercise the public API end-to-end (arena scene graph + skeleton +
//! skinned mesh + morph targets) and mirror the acceptance-test names from
//! `.three-rs/TASKS/agent_28.json`. Unit tests live inside each module; this
//! file focuses on cross-module integration and numerical parity with the
//! Three.js r188 reference.

// Integration tests chain the JS-style `&mut Self` setters and discard the
// result, and use `assert!(x.is_empty())` / `index * 16` idioms.
#![allow(unused_results)]
#![allow(clippy::assert_is_empty)]
#![allow(clippy::identity_op)]

use three_animation::prelude::*;
use three_core::{Object3D, ObjectKind, World};
use three_math::{Matrix4, Vector3, Vector4};

/// Approximate f32 equality with the workspace epsilon (1e-6).
fn approx(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-6
}

fn matrix_approx(a: Matrix4, b: Matrix4) -> bool {
    a.elements
        .iter()
        .zip(b.elements.iter())
        .all(|(x, y)| approx(*x, *y))
}

/// A world with `count` bone nodes (no parent links), all at the origin.
fn world_with_bones(count: usize) -> (World, Vec<three_core::ObjectHandle>) {
    let mut world = World::new();
    let mut bones = Vec::with_capacity(count);
    for _ in 0..count {
        bones.push(world.insert_object(Object3D::with_kind(ObjectKind::Bone)));
    }
    (world, bones)
}

// ---------------------------------------------------------------------------
// skeleton_init_calculate_inverses
// ---------------------------------------------------------------------------

#[test]
fn skeleton_init_calculate_inverses() {
    // init() computes boneInverses from the bone world matrices.
    let mut world = World::new();
    let mut bone = Object3D::with_kind(ObjectKind::Bone);
    bone.position = Vector3::new(2.0, 0.0, 0.0);
    bone.update_matrix();
    bone.matrix_world = bone.matrix;
    let handle = world.insert_object(bone);

    let mut skeleton = Skeleton::new(vec![handle]);
    assert!(skeleton.bone_inverses.is_empty());
    skeleton.init(&world);

    assert_eq!(skeleton.bone_inverses.len(), 1);
    let mut expected = Matrix4::make_translation(2.0, 0.0, 0.0);
    expected.invert();
    assert!(matrix_approx(skeleton.bone_inverses[0], expected));
    // bone_matrices allocated (zero-filled upstream).
    assert_eq!(skeleton.bone_matrices.len(), 1);
}

#[test]
fn skeleton_calculate_inverses_resets() {
    // calculate_inverses() clears and refills the inverse array.
    let mut world = World::new();
    let mut bone = Object3D::with_kind(ObjectKind::Bone);
    bone.position = Vector3::new(1.0, 0.0, 0.0);
    bone.update_matrix();
    bone.matrix_world = bone.matrix;
    let handle = world.insert_object(bone);

    let mut skeleton = Skeleton::new(vec![handle]);
    skeleton.init(&world);
    let first = skeleton.bone_inverses[0];

    // Move the bone and recompute.
    let node = world.object_mut(handle).expect("bone");
    node.position = Vector3::new(4.0, 0.0, 0.0);
    node.update_matrix();
    node.matrix_world = node.matrix;
    skeleton.calculate_inverses(&world);

    let mut expected = Matrix4::make_translation(4.0, 0.0, 0.0);
    expected.invert();
    assert!(matrix_approx(skeleton.bone_inverses[0], expected));
    assert!(!matrix_approx(first, skeleton.bone_inverses[0]));
}

// ---------------------------------------------------------------------------
// skeleton_update
// ---------------------------------------------------------------------------

#[test]
fn skeleton_update() {
    // update() fills boneMatrices[i] = boneWorld[i] * boneInverse[i].
    let mut world = World::new();
    let mut bone = Object3D::with_kind(ObjectKind::Bone);
    bone.position = Vector3::new(3.0, 0.0, 0.0);
    bone.update_matrix();
    bone.matrix_world = bone.matrix;
    let handle = world.insert_object(bone);

    let mut skeleton = Skeleton::new(vec![handle]);
    skeleton.init(&world);
    skeleton.update(&world);
    assert!(matrix_approx(
        skeleton.bone_matrices[0],
        Matrix4::identity()
    ));

    // Translate the bone by (2, 0, 0): the offset becomes T(2).
    let node = world.object_mut(handle).expect("bone");
    node.position = Vector3::new(5.0, 0.0, 0.0);
    node.update_matrix();
    node.matrix_world = node.matrix;
    skeleton.update(&world);
    assert!(matrix_approx(
        skeleton.bone_matrices[0],
        Matrix4::make_translation(2.0, 0.0, 0.0)
    ));
}

// ---------------------------------------------------------------------------
// skeleton_pose
// ---------------------------------------------------------------------------

#[test]
fn skeleton_pose() {
    // pose() restores the bind-time world matrices and local transforms.
    let mut world = World::new();
    let mut root = Object3D::with_kind(ObjectKind::Bone);
    root.position = Vector3::new(1.0, 0.0, 0.0);
    root.update_matrix();
    root.matrix_world = root.matrix;
    let root_matrix_world = root.matrix_world;
    let root_handle = world.insert_object(root);

    let mut child = Object3D::with_kind(ObjectKind::Bone);
    child.position = Vector3::new(0.0, 2.0, 0.0);
    child.update_matrix();
    child.parent = Some(root_handle);
    child
        .matrix_world
        .multiply_matrices(&root_matrix_world, &child.matrix);
    let child_handle = world.insert_object(child);

    let mut skeleton = Skeleton::new(vec![root_handle, child_handle]);
    skeleton.init(&world);

    // Deform both bones.
    for (handle, y) in [(root_handle, 10.0f32), (child_handle, 20.0)] {
        let node = world.object_mut(handle).expect("bone");
        node.position = Vector3::new(node.position.x, y, node.position.z);
        node.update_matrix();
        node.matrix_world = node.matrix;
    }

    skeleton.pose(&mut world);

    // World matrices restored to the bind pose.
    let root_world = world.object(root_handle).expect("root").matrix_world;
    assert!(matrix_approx(
        root_world,
        Matrix4::make_translation(1.0, 0.0, 0.0)
    ));
    let child = world.object(child_handle).expect("child");
    assert!(approx(child.position.y, 2.0));
    assert!(approx(child.position.x, 0.0));
}

// ---------------------------------------------------------------------------
// skeleton_bone_matrices
// ---------------------------------------------------------------------------

#[test]
fn skeleton_bone_matrices() {
    // The flattened bone matrices are column-major, 16 floats per bone.
    let (world, bones) = world_with_bones(2);
    let mut skeleton = Skeleton::new(bones);
    skeleton.init(&world);
    skeleton.update(&world);

    let flat = skeleton.bone_matrices_flat();
    assert_eq!(flat.len(), 32);
    assert_eq!(&flat[0..16], &Matrix4::identity().elements);
    assert_eq!(&flat[16..32], &Matrix4::identity().elements);

    // bone_texture_size: 2 bones -> 4 (minimum), 16 bones -> 8.
    assert_eq!(skeleton.bone_texture_size(), 4);
    let many: Vec<three_core::ObjectHandle> =
        (0..16).map(|_| three_core::ObjectHandle::NULL).collect();
    assert_eq!(Skeleton::new(many).bone_texture_size(), 8);
}

// ---------------------------------------------------------------------------
// bone_is_bone
// ---------------------------------------------------------------------------

#[test]
fn bone_is_bone() {
    let bone = Bone::new();
    assert!(bone.is_bone);
    assert_eq!(bone.object.kind, ObjectKind::Bone);

    let named = Bone::with_name("shoulder");
    assert_eq!(named.object.name, "shoulder");
    assert!(named.is_bone);

    // A plain Object3D promoted to a bone.
    let promoted = Bone::from_object3d(Object3D::with_name("plain"));
    assert_eq!(promoted.object.kind, ObjectKind::Bone);
    assert!(promoted.is_bone);
}

#[test]
fn bone_insert_into_world() {
    let mut world = World::new();
    let handle = Bone::with_name("hand").insert(&mut world);
    let stored = world.object(handle).expect("bone");
    assert_eq!(stored.kind, ObjectKind::Bone);
    assert_eq!(stored.name, "hand");
}

// ---------------------------------------------------------------------------
// skinned_mesh_bind
// ---------------------------------------------------------------------------

#[test]
fn skinned_mesh_bind() {
    // bind() sets bind_matrix and bind_matrix_inverse = invert(bind_matrix).
    let (mut world, bones) = world_with_bones(1);
    let mut skeleton = Skeleton::new(bones);
    skeleton.init(&world);
    let mut store = SkeletonStore::new();
    let skeleton_handle = store.insert(skeleton);
    let object = world.insert_object(Object3D::new());

    let mut mesh = SkinnedMesh::new();
    let bind = Matrix4::make_translation(1.0, 2.0, 3.0);
    mesh.bind(object, skeleton_handle, Some(&bind), &mut world, &mut store);

    assert_eq!(mesh.mesh.skeleton, Some(skeleton_handle));
    assert!(matrix_approx(mesh.mesh.bind_matrix, bind));
    let mut expected_inverse = bind;
    expected_inverse.invert();
    assert!(matrix_approx(
        mesh.mesh.bind_matrix_inverse,
        expected_inverse
    ));
}

#[test]
fn skinned_mesh_bind_defaults_to_world_matrix() {
    // bind(None) uses the mesh world matrix and recomputes inverses.
    let (mut world, bones) = world_with_bones(1);
    let mut skeleton = Skeleton::new(bones);
    skeleton.init(&world);
    let mut store = SkeletonStore::new();
    let skeleton_handle = store.insert(skeleton);
    let object = world.insert_object(Object3D::new());

    let node = world.object_mut(object).expect("object");
    node.position = Vector3::new(4.0, 5.0, 6.0);
    node.update_matrix();

    let mut mesh = SkinnedMesh::new();
    mesh.bind(object, skeleton_handle, None, &mut world, &mut store);

    let expected = Matrix4::make_translation(4.0, 5.0, 6.0);
    assert!(matrix_approx(mesh.mesh.bind_matrix, expected));
}

// ---------------------------------------------------------------------------
// skinned_mesh_pose
// ---------------------------------------------------------------------------

#[test]
fn skinned_mesh_pose() {
    let (mut world, bones) = world_with_bones(1);
    let mut skeleton = Skeleton::new(bones);
    skeleton.init(&world);
    let bone_handle = skeleton.bones[0];
    let mut store = SkeletonStore::new();
    let skeleton_handle = store.insert(skeleton);
    let object = world.insert_object(Object3D::new());

    let mut mesh = SkinnedMesh::new();
    mesh.bind(
        object,
        skeleton_handle,
        Some(&Matrix4::identity()),
        &mut world,
        &mut store,
    );

    // Deform the bone, then pose() restores it.
    {
        let node = world.object_mut(bone_handle).expect("bone");
        node.position = Vector3::new(7.0, 0.0, 0.0);
        node.update_matrix();
        node.matrix_world = node.matrix;
    }
    mesh.pose(&mut world, &mut store);
    let node = world.object(bone_handle).expect("bone");
    assert!(approx(node.position.x, 0.0));
}

// ---------------------------------------------------------------------------
// skinned_mesh_apply_bone_transform
// ---------------------------------------------------------------------------

#[test]
fn skinned_mesh_apply_bone_transform() {
    // Identity skeleton: the vertex is unchanged.
    let (mut world, bones) = world_with_bones(1);
    let mut skeleton = Skeleton::new(bones);
    skeleton.init(&world);
    let mut store = SkeletonStore::new();
    let skeleton_handle = store.insert(skeleton);
    let object = world.insert_object(Object3D::new());

    let mut mesh = SkinnedMesh::new();
    mesh.bind(
        object,
        skeleton_handle,
        Some(&Matrix4::identity()),
        &mut world,
        &mut store,
    );
    mesh.skin_indices = vec![Vector4::new(0.0, 0.0, 0.0, 0.0)];
    mesh.skin_weights = vec![Vector4::new(1.0, 0.0, 0.0, 0.0)];

    let mut vertex = Vector3::new(1.0, 2.0, 3.0);
    mesh.apply_bone_transform(0, &mut vertex, &world, &store);
    assert!(approx(vertex.x, 1.0) && approx(vertex.y, 2.0) && approx(vertex.z, 3.0));
}

#[test]
fn skinned_mesh_apply_bone_transform_with_translation() {
    // Bind at the origin, then translate the bone by (10, 0, 0): a
    // fully-weighted vertex moves by 10.
    let mut world = World::new();
    let mut bone = Object3D::with_kind(ObjectKind::Bone);
    bone.update_matrix();
    bone.matrix_world = bone.matrix;
    let bone_handle = world.insert_object(bone);

    let mut skeleton = Skeleton::new(vec![bone_handle]);
    skeleton.init(&world);
    let mut store = SkeletonStore::new();
    let skeleton_handle = store.insert(skeleton);

    // Move the bone *after* binding.
    {
        let node = world.object_mut(bone_handle).expect("bone");
        node.position = Vector3::new(10.0, 0.0, 0.0);
        node.update_matrix();
        node.matrix_world = node.matrix;
    }

    let mut mesh = SkinnedMesh::new();
    mesh.mesh.skeleton = Some(skeleton_handle);
    mesh.skin_indices = vec![Vector4::new(0.0, 0.0, 0.0, 0.0)];
    mesh.skin_weights = vec![Vector4::new(1.0, 0.0, 0.0, 0.0)];

    let mut vertex = Vector3::new(1.0, 0.0, 0.0);
    mesh.apply_bone_transform(0, &mut vertex, &world, &store);
    assert!(approx(vertex.x, 11.0));
}

#[test]
fn skinned_mesh_apply_bone_transform_bind_matrix() {
    // The bind matrix is applied before the bone transform and undone after.
    // Bind at the origin, then move the bone to T(10); bind = T(5):
    // vertex 0 -> base T(5) -> bone T(10) -> T(15) -> undo T(5) -> 10.
    let mut world = World::new();
    let mut bone = Object3D::with_kind(ObjectKind::Bone);
    bone.update_matrix();
    bone.matrix_world = bone.matrix;
    let bone_handle = world.insert_object(bone);

    let mut skeleton = Skeleton::new(vec![bone_handle]);
    skeleton.init(&world);
    let mut store = SkeletonStore::new();
    let skeleton_handle = store.insert(skeleton);

    // Move the bone *after* binding.
    {
        let node = world.object_mut(bone_handle).expect("bone");
        node.position = Vector3::new(10.0, 0.0, 0.0);
        node.update_matrix();
        node.matrix_world = node.matrix;
    }

    let mut mesh = SkinnedMesh::new();
    mesh.mesh.skeleton = Some(skeleton_handle);
    mesh.skin_indices = vec![Vector4::new(0.0, 0.0, 0.0, 0.0)];
    mesh.skin_weights = vec![Vector4::new(1.0, 0.0, 0.0, 0.0)];
    let bind = Matrix4::make_translation(5.0, 0.0, 0.0);
    mesh.mesh.bind_matrix.copy(&bind);
    mesh.mesh.bind_matrix_inverse.copy(&bind);
    mesh.mesh.bind_matrix_inverse.invert();

    let mut vertex = Vector3::new(0.0, 0.0, 0.0);
    mesh.apply_bone_transform(0, &mut vertex, &world, &store);
    assert!(approx(vertex.x, 10.0));
}

#[test]
fn skinned_mesh_apply_bone_transform_vec4_preserves_w() {
    let (mut world, bones) = world_with_bones(1);
    let mut skeleton = Skeleton::new(bones);
    skeleton.init(&world);
    let mut store = SkeletonStore::new();
    let skeleton_handle = store.insert(skeleton);
    let object = world.insert_object(Object3D::new());

    let mut mesh = SkinnedMesh::new();
    mesh.bind(
        object,
        skeleton_handle,
        Some(&Matrix4::identity()),
        &mut world,
        &mut store,
    );
    mesh.skin_indices = vec![Vector4::new(0.0, 0.0, 0.0, 0.0)];
    mesh.skin_weights = vec![Vector4::new(1.0, 0.0, 0.0, 0.0)];

    // The Vector4 variant preserves w (here 0, as for normals/tangents).
    let mut target = Vector4::new(1.0, 2.0, 3.0, 0.0);
    mesh.apply_bone_transform_vec4(0, &mut target, &world, &store);
    assert!(approx(target.x, 1.0) && approx(target.y, 2.0) && approx(target.z, 3.0));
    assert!(approx(target.w, 0.0));
}

// ---------------------------------------------------------------------------
// skinned_mesh_update_matrix_world
// ---------------------------------------------------------------------------

#[test]
fn skinned_mesh_update_matrix_world() {
    let (mut world, bones) = world_with_bones(1);
    let mut skeleton = Skeleton::new(bones);
    skeleton.init(&world);
    let mut store = SkeletonStore::new();
    let skeleton_handle = store.insert(skeleton);
    let object = world.insert_object(Object3D::new());

    let mut mesh = SkinnedMesh::new();
    mesh.bind(
        object,
        skeleton_handle,
        Some(&Matrix4::identity()),
        &mut world,
        &mut store,
    );

    // Attached mode: bindMatrixInverse tracks the world matrix.
    mesh.bind_mode = BindMode::Attached;
    {
        let node = world.object_mut(object).expect("object");
        node.position = Vector3::new(2.0, 0.0, 0.0);
        node.update_matrix();
    }
    mesh.update_matrix_world(object, true, &mut world);
    let node = world.object(object).expect("object");
    let mut expected = node.matrix_world;
    expected.invert();
    assert!(matrix_approx(mesh.mesh.bind_matrix_inverse, expected));

    // Detached mode: bindMatrixInverse is the inverse of the fixed bind matrix.
    mesh.bind_mode = BindMode::Detached;
    let bind = Matrix4::make_translation(3.0, 0.0, 0.0);
    mesh.mesh.bind_matrix.copy(&bind);
    mesh.update_matrix_world(object, true, &mut world);
    let mut expected = bind;
    expected.invert();
    assert!(matrix_approx(mesh.mesh.bind_matrix_inverse, expected));
}

// ---------------------------------------------------------------------------
// morph_target_influences
// ---------------------------------------------------------------------------

#[test]
fn morph_target_influences() {
    // update_morph_targets initialises influences to 0 and maps names.
    let names = vec!["smile".to_string(), "frown".to_string()];
    let (influences, dictionary) = update_morph_targets(&names);
    assert_eq!(influences, vec![0.0, 0.0]);
    assert_eq!(dictionary.get("smile"), Some(&0));
    assert_eq!(dictionary.get("frown"), Some(&1));

    // Points / Line expose the same initialisation.
    let mut points = Points::new();
    points.update_morph_targets(&names);
    assert_eq!(points.morph_target_influences, vec![0.0, 0.0]);
    assert_eq!(points.morph_target_dictionary.get("smile"), Some(&0));
}

// ---------------------------------------------------------------------------
// morph_targets_relative
// ---------------------------------------------------------------------------

#[test]
fn morph_targets_relative() {
    // Relative: base + delta * influence.
    let delta = MorphTarget::with_positions("delta", vec![1.0, 0.0, 0.0]);
    let mut vertex = Vector3::new(2.0, 0.0, 0.0);
    apply_morph_positions(&mut vertex, 0, &[delta], &[0.5], true);
    assert!(approx(vertex.x, 2.5));

    // Absolute: base + (morph - base) * influence. morph = 10, base = 2,
    // influence 0.5 -> 2 + (10 - 2) * 0.5 = 6.
    let absolute = MorphTarget::with_positions("abs", vec![10.0, 0.0, 0.0]);
    let mut vertex = Vector3::new(2.0, 0.0, 0.0);
    apply_morph_positions(&mut vertex, 0, &[absolute], &[0.5], false);
    assert!(approx(vertex.x, 6.0));
}

// ---------------------------------------------------------------------------
// instanced_mesh_set_matrix_at
// ---------------------------------------------------------------------------

#[test]
fn instanced_mesh_set_matrix_at() {
    // set_matrix_at writes into instance_matrix at index * 16.
    let mut mesh = InstancedMesh::new(3);
    let translation = Matrix4::make_translation(1.0, 2.0, 3.0);
    mesh.set_matrix_at(1, &translation);

    let offset = 1 * 16;
    assert_eq!(
        &mesh.instance_matrix[offset..offset + 16],
        &translation.elements
    );
    // Other instances untouched (identity).
    assert_eq!(&mesh.instance_matrix[0..16], &Matrix4::identity().elements);

    let mut out = Matrix4::identity();
    mesh.get_matrix_at(1, &mut out);
    assert_eq!(out, translation);
}

// ---------------------------------------------------------------------------
// instanced_mesh_count
// ---------------------------------------------------------------------------

#[test]
fn instanced_mesh_count() {
    let mesh = InstancedMesh::new(5);
    assert_eq!(mesh.count, 5);
    assert_eq!(mesh.instance_matrix.len(), 5 * 16);
    assert_eq!(mesh.mesh.instance_count, 5);
    // Constructor fills every instance with the identity matrix.
    for i in 0..5 {
        let offset = i * 16;
        assert_eq!(
            &mesh.instance_matrix[offset..offset + 16],
            &Matrix4::identity().elements
        );
    }
}

// ---------------------------------------------------------------------------
// anim_prelude_reexports
// ---------------------------------------------------------------------------

#[test]
fn anim_prelude_reexports() {
    // Every core type is reachable through the prelude glob.
    fn assert_types() {
        let _: Option<AnimationClip> = None;
        let _: Option<AnimationMixer> = None;
        let _: Option<AnimationAction> = None;
        let _: Option<Bone> = None;
        let _: Option<Skeleton> = None;
        let _: Option<SkeletonStore> = None;
        let _: Option<SkinnedMesh> = None;
        let _: Option<InstancedMesh> = None;
        let _: Option<Points> = None;
        let _: Option<Line> = None;
        let _: Option<Sprite> = None;
        let _: Option<LOD> = None;
        let _: Option<BatchedMesh> = None;
        let _: Option<MorphTarget> = None;
        let _: Option<BindMode> = None;
        let _: Option<MorphTargets> = None;
        let _: Option<MorphNormals> = None;
    }
    assert_types();

    // The prelude glob actually brings the names into scope.
    let skeleton = Skeleton::new(Vec::new());
    assert!(skeleton.is_empty());
    let bone = Bone::new();
    assert!(bone.is_bone);
    let mesh = SkinnedMesh::new();
    assert!(mesh.is_skinned_mesh);
    let instanced = InstancedMesh::new(1);
    assert_eq!(instanced.count, 1);
    let lod = LOD::new();
    assert!(lod.is_lod);
    let sprite = Sprite::new();
    assert!(sprite.is_sprite);
    let points = Points::new();
    assert!(points.is_points);
    let line = Line::new();
    assert!(line.is_line);
}

// ---------------------------------------------------------------------------
// Extra numerical parity / edge cases
// ---------------------------------------------------------------------------

#[test]
fn skeleton_uuid_and_clone() {
    let (world, bones) = world_with_bones(1);
    let mut skeleton = Skeleton::new(bones);
    skeleton.init(&world);
    assert_eq!(skeleton.uuid.to_string().len(), 36); // v4 UUID string

    let cloned = skeleton.clone();
    assert_eq!(cloned, skeleton);
}

#[test]
fn skeleton_get_bone_by_name() {
    let mut world = World::new();
    let mut named = Object3D::with_kind(ObjectKind::Bone);
    named.name = "hand".to_string();
    let handle = world.insert_object(named);

    let skeleton = Skeleton::new(vec![handle]);
    assert_eq!(skeleton.get_bone_by_name(&world, "hand"), Some(handle));
    assert_eq!(skeleton.get_bone_by_name(&world, "missing"), None);
    assert_eq!(skeleton.get_bone_list(), &[handle]);
}

#[test]
fn skeleton_store_generation_validation() {
    let mut store = SkeletonStore::new();
    let handle = store.insert(Skeleton::new(Vec::new()));
    assert!(store.contains(handle));
    let removed = store.remove(handle);
    assert!(removed.is_some());
    // Stale handle is dead.
    assert!(store.get(handle).is_none());
    assert!(!store.contains(handle));
}

#[test]
fn instanced_mesh_set_color_at_lazy_allocation() {
    let mut mesh = InstancedMesh::new(2);
    assert!(mesh.instance_color.is_none());
    mesh.set_color_at(0, &three_math::Color::new_rgb(0.5, 0.25, 0.75));
    let colors = mesh.instance_color.as_ref().expect("colors");
    assert_eq!(colors.len(), 6);
    assert_eq!(&colors[0..3], &[0.5, 0.25, 0.75]);
    // Unset instance is white.
    assert_eq!(&colors[3..6], &[1.0, 1.0, 1.0]);

    let mut out = three_math::Color::new_rgb(0.0, 0.0, 0.0);
    mesh.get_color_at(0, &mut out);
    assert_eq!(out, three_math::Color::new_rgb(0.5, 0.25, 0.75));
}

#[test]
fn skinned_mesh_normalize_skin_weights() {
    let mut mesh = SkinnedMesh::new();
    mesh.skin_weights = vec![
        Vector4::new(2.0, 0.0, 0.0, 0.0), // -> (1, 0, 0, 0)
        Vector4::new(0.0, 0.0, 0.0, 0.0), // zero -> (1, 0, 0, 0)
    ];
    mesh.normalize_skin_weights();
    assert_eq!(mesh.skin_weights[0], Vector4::new(1.0, 0.0, 0.0, 0.0));
    assert_eq!(mesh.skin_weights[1], Vector4::new(1.0, 0.0, 0.0, 0.0));
}

#[test]
fn line_compute_line_distances_parity() {
    // 3-4-5 triangle polyline: cumulative distances 0, 3, 7.
    let positions = vec![
        Vector3::new(0.0, 0.0, 0.0),
        Vector3::new(3.0, 0.0, 0.0),
        Vector3::new(3.0, 4.0, 0.0),
    ];
    assert_eq!(
        Line::compute_line_distances(&positions),
        vec![0.0, 3.0, 7.0]
    );
}

#[test]
fn lod_update_and_levels() {
    let mut world = World::new();
    let lod_node = world.insert_object(Object3D::new());
    let near = world.insert_object(Object3D::new());
    let far = world.insert_object(Object3D::new());

    let mut lod = LOD::new();
    lod.add_level(&mut world.objects, lod_node, near, 0.0, 0.0);
    lod.add_level(&mut world.objects, lod_node, far, 100.0, 0.0);
    assert_eq!(lod.len(), 2);

    let camera = Matrix4::make_translation(150.0, 0.0, 0.0);
    lod.update(&mut world.objects, &Matrix4::identity(), &camera, 1.0);
    assert_eq!(lod.get_current_level(), 1);
    assert!(!world.object(near).expect("near").visible);
    assert!(world.object(far).expect("far").visible);

    assert!(lod.remove_level(&mut world.objects, lod_node, 100.0));
    assert_eq!(lod.len(), 1);
}

#[test]
fn batched_mesh_instance_lifecycle() {
    let mut mesh = BatchedMesh::new(2, 10, 20, three_core::MaterialHandle::NULL);
    assert_eq!(mesh.add_instance(), Some(0));
    assert_eq!(mesh.add_instance(), Some(1));
    assert_eq!(mesh.add_instance(), None);

    let m = Matrix4::make_translation(1.0, 0.0, 0.0);
    mesh.set_matrix_at(1, &m);
    assert!(mesh.delete_instance(0));
    assert_eq!(mesh.count, 1);
    let mut out = Matrix4::identity();
    mesh.get_matrix_at(0, &mut out);
    assert_eq!(out, m); // swapped from slot 1
}

#[test]
fn bind_mode_roundtrip() {
    assert_eq!(BindMode::Attached.to_string(), "attached");
    assert_eq!("detached".parse::<BindMode>().unwrap(), BindMode::Detached);
    assert_eq!("attached".parse::<BindMode>().unwrap(), BindMode::Attached);
}
