//! Regression tests for the scene-graph write-back seam (gap #3).
//!
//! `AnimationMixer::update_with_world` resolves each track path against the
//! `World` and writes the animated values into the arena objects, so playing a
//! clip actually moves the scene graph instead of only filling the mixer's
//! internal `bound_value` buffer.

use three_animation::prelude::*;
use three_core::{Mesh, Object3D, ObjectKind, World};
use three_math::{Quaternion, Vector3};

fn near(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-5
}

/// A world with a named root and a named child.
fn world_with_child() -> (World, three_core::ObjectHandle, three_core::ObjectHandle) {
    let mut world = World::new();
    let root = world.insert_object(Object3D::with_name("root"));
    let mut child = Object3D::with_name("cube");
    child.parent = Some(root);
    let child = world.insert_object(child);
    world.object_mut(root).expect("root").children.push(child);
    (world, root, child)
}

#[test]
fn update_with_world_writes_position() {
    let (mut world, root, child) = world_with_child();
    let clip = AnimationClip::new("move").with_track(NumberKeyframeTrack::new(
        "cube.position[x]",
        vec![0.0, 1.0],
        vec![0.0, 4.0],
    ));

    let mut mixer = AnimationMixer::with_root(root);
    mixer.clip_action(&clip).play();
    mixer.update_with_world(0.5, &mut world);

    let object = world.object(child).expect("cube");
    assert!(
        near(object.position.x, 2.0),
        "position.x = {} (expected 2.0)",
        object.position.x
    );
    assert!(
        object.matrix_world_needs_update,
        "the transform write must flag matrix_world_needs_update"
    );
}

#[test]
fn update_with_world_writes_quaternion() {
    let (mut world, root, child) = world_with_child();
    let clip = AnimationClip::new("spin").with_track(QuaternionKeyframeTrack::new(
        "cube.quaternion",
        vec![0.0, 1.0],
        vec![
            0.0, 0.0, 0.0, 1.0, //
            0.0, 0.0, 0.707_106_78, 0.707_106_78, //
        ],
    ));

    let mut mixer = AnimationMixer::with_root(root);
    mixer.clip_action(&clip).play();
    mixer.update_with_world(0.5, &mut world);

    let object = world.object(child).expect("cube");
    let expected = Quaternion::from_euler(&three_math::Euler::new(
        0.0,
        0.0,
        std::f32::consts::FRAC_PI_4,
        three_math::EulerOrder::XYZ,
    ));
    let delta = [
        object.quaternion.x - expected.x,
        object.quaternion.y - expected.y,
        object.quaternion.z - expected.z,
        object.quaternion.w - expected.w,
    ];
    assert!(
        delta.iter().all(|component| component.abs() < 1e-5),
        "quaternion = {:?} (expected {:?})",
        object.quaternion,
        expected
    );
}

#[test]
fn update_with_world_blends_from_original_state() {
    // The object starts at x = 10. A half-weight clip animating x from 0 to 4
    // must blend from the object's current value: 2 * 0.5 + 10 * 0.5 = 6.
    let (mut world, root, child) = world_with_child();
    world.object_mut(child).expect("cube").position = Vector3::new(10.0, 0.0, 0.0);

    let clip = AnimationClip::new("move").with_track(NumberKeyframeTrack::new(
        "cube.position[x]",
        vec![0.0, 1.0],
        vec![0.0, 4.0],
    ));

    let mut mixer = AnimationMixer::with_root(root);
    let mut action = mixer.clip_action(&clip);
    // `clip_action` returns a clone; drive the authoritative copy through
    // `with_action` (the bridge's `AnimationAction` does the same).
    mixer.with_action(0, |action| {
        action.set_effective_weight(0.5);
    });
    action.play();
    mixer.update_with_world(0.5, &mut world);

    let object = world.object(child).expect("cube");
    assert!(
        near(object.position.x, 6.0),
        "position.x = {} (expected 6.0)",
        object.position.x
    );
}

#[test]
fn update_with_world_writes_morph_weights() {
    let mut world = World::new();
    let root = world.insert_object(Object3D::with_name("root"));
    let mut mesh = Mesh::default();
    mesh.morph_target_influences = vec![0.0, 0.0];
    mesh.morph_target_dictionary
        .insert("smile".to_string(), 0);
    mesh.morph_target_dictionary
        .insert("frown".to_string(), 1);
    let mesh_handle = world.insert_mesh(mesh);
    let mut object = Object3D::with_name("face");
    object.parent = Some(root);
    object.kind = ObjectKind::Mesh(mesh_handle);
    let face = world.insert_object(object);
    world.object_mut(root).expect("root").children.push(face);

    let clip = AnimationClip::new("smile").with_track(VectorKeyframeTrack::new(
        "face.morphTargetInfluences",
        vec![0.0, 1.0],
        vec![0.0, 0.0, 1.0, 0.0],
    ));

    let mut mixer = AnimationMixer::with_root(root);
    mixer.clip_action(&clip).play();
    mixer.update_with_world(0.5, &mut world);

    let mesh = world.mesh(mesh_handle).expect("mesh");
    assert!(
        near(mesh.morph_target_influences[0], 0.5),
        "smile = {}",
        mesh.morph_target_influences[0]
    );
    assert!(
        near(mesh.morph_target_influences[1], 0.0),
        "frown = {}",
        mesh.morph_target_influences[1]
    );
}

#[test]
fn stop_all_action_restores_original_state() {
    let (mut world, root, child) = world_with_child();
    world.object_mut(child).expect("cube").position = Vector3::new(10.0, 0.0, 0.0);

    let clip = AnimationClip::new("move").with_track(NumberKeyframeTrack::new(
        "cube.position[x]",
        vec![0.0, 1.0],
        vec![0.0, 4.0],
    ));

    let mut mixer = AnimationMixer::with_root(root);
    mixer.clip_action(&clip).play();
    mixer.update_with_world(0.5, &mut world);
    assert!(near(
        world.object(child).expect("cube").position.x,
        2.0
    ));

    mixer.stop_all_action();
    mixer.write_back(&mut world);
    assert!(
        near(
            world.object(child).expect("cube").position.x,
            10.0
        ),
        "stop_all_action must restore the original value"
    );
}

#[test]
fn set_time_with_world_scrubs_the_clip() {
    let (mut world, root, child) = world_with_child();
    let clip = AnimationClip::new("move").with_track(NumberKeyframeTrack::new(
        "cube.position[x]",
        vec![0.0, 1.0],
        vec![0.0, 4.0],
    ));

    let mut mixer = AnimationMixer::with_root(root);
    mixer.clip_action(&clip).play();
    mixer.set_time_with_world(0.25, &mut world);

    let object = world.object(child).expect("cube");
    assert!(
        near(object.position.x, 1.0),
        "position.x = {} (expected 1.0)",
        object.position.x
    );
}

#[test]
fn update_without_world_keeps_the_bound_value_seam() {
    // API stability: `update` (no `World`) must not touch the scene graph.
    let (world, root, child) = world_with_child();
    let clip = AnimationClip::new("move").with_track(NumberKeyframeTrack::new(
        "cube.position[x]",
        vec![0.0, 1.0],
        vec![0.0, 4.0],
    ));

    let mut mixer = AnimationMixer::with_root(root);
    mixer.clip_action(&clip).play();
    mixer.update(0.5);

    let object = world.object(child).expect("cube");
    assert_eq!(object.position, Vector3::ZERO);
}
