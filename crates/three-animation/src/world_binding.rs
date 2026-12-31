//! `World`-backed property binding resolution.
//!
//! [`PropertyBinding`] parses a track path (`.position[x]`,
//! `node.quaternion`, `.bones[Armature.DEF_cog].quaternion`, ...) into a
//! [`ParsedTrackName`](crate::keyframe_track::ParsedTrackName). This module
//! resolves the parsed path against a [`World`] scene graph and reads/writes
//! the animated property on the arena objects. It is the write-through seam
//! between [`PropertyMixer`](crate::PropertyMixer)'s `bound_value` buffer and
//! the scene graph.
//!
//! # Supported properties
//!
//! * `position`, `scale` — [`three_math::Vector3`] (optionally one component)
//! * `quaternion` — [`three_math::Quaternion`] (optionally one component)
//! * `rotation` — Euler XYZ (the Rust [`Object3D`](three_core::Object3D) stores
//!   only the quaternion; the Euler order is not part of the frozen contract)
//! * `morphTargetInfluences` — the mesh payload's weight array (optionally one
//!   element, addressed by index or by morph-target name)
//! * `visible` — boolean (numeric reads/writes only; discrete tracks are not
//!   written by the numeric seam)
//!
//! Material / texture properties (`node.material.*`, `node.materials[...]`,
//! `node.map.*`) are not part of the scene-graph seam: materials are
//! type-erased resources owned by `three-materials`, which `three-animation`
//! cannot depend on. They do not resolve (`None`).
//!
//! # Node resolution
//!
//! Mirrors upstream `PropertyBinding.findNode`: an absent / empty / `"."` /
//! `"-1"` node name addresses the root, otherwise the subtree rooted at the
//! binding root is searched depth-first for a matching `Object3D.name`. Bones
//! are ordinary arena nodes (`ObjectKind::Bone`), so `.bones[name]` resolves
//! through the same subtree search; a numeric `.bones[index]` walks the
//! subtree's bones in depth-first order (the skeleton store is not available
//! to the mixer).

use three_core::{ObjectHandle, ObjectKind, World, object3d};
use three_math::{Euler, EulerOrder, Quaternion, Vector3};

use crate::keyframe_track::PropertyBinding;

/// The resolved target of a [`PropertyBinding`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedProperty {
    /// The arena object that owns the animated property.
    pub node: ObjectHandle,
    /// The property accessor.
    pub property: PropertyAccessor,
}

/// The property accessor after path resolution.
///
/// The `Option<usize>` payload is the component / element index: `None`
/// addresses the whole property, `Some(i)` a single component.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PropertyAccessor {
    /// `object.position`, optionally one component (`x` / `y` / `z`).
    Position(Option<usize>),
    /// `object.quaternion`, optionally one component (`x` / `y` / `z` / `w`).
    Quaternion(Option<usize>),
    /// `object.rotation` (Euler XYZ), optionally one component.
    Rotation(Option<usize>),
    /// `object.scale`, optionally one component.
    Scale(Option<usize>),
    /// `mesh.morph_target_influences`, optionally one element.
    MorphTargetInfluences(Option<usize>),
    /// `object.visible` (discrete; the numeric seam does not write it).
    Visible,
    /// An unsupported property (material, string, ...).
    Unsupported,
}

/// Resolves `binding` against `world`.
///
/// The resolved node handle is cached on [`PropertyBinding::node`] (upstream
/// `PropertyBinding.bind`), so subsequent frames skip the subtree search.
/// Returns `None` when the path does not address a scene-graph property.
pub fn resolve_binding(world: &World, binding: &mut PropertyBinding) -> Option<ResolvedProperty> {
    let root = binding.root_node.or(binding.node)?;

    let node = match binding.node {
        Some(node) if world.objects.contains_handle(node.get()) => node,
        _ => find_node(
            world,
            root,
            binding.parsed_path.node_name.as_deref(),
        )?,
    };

    let object_name = binding.parsed_path.object_name.as_deref();
    let object_index = binding.parsed_path.object_index.as_deref();
    let node = match object_name {
        None => node,
        Some("bones") => {
            let index = object_index?;
            find_bone(world, node, index)?
        }
        // Material / texture animation is not part of the scene-graph seam.
        Some("material" | "materials" | "map") => return None,
        Some(_) => return None,
    };

    let property_name = binding.parsed_path.property_name.as_str();
    let property_index = binding.parsed_path.property_index.as_deref();
    let property = match property_name {
        "position" => PropertyAccessor::Position(component_index(property_index)),
        "quaternion" => PropertyAccessor::Quaternion(component_index(property_index)),
        "rotation" => PropertyAccessor::Rotation(component_index(property_index)),
        "scale" => PropertyAccessor::Scale(component_index(property_index)),
        "morphTargetInfluences" => {
            let index = match property_index {
                None => None,
                Some(index) => Some(morph_target_index(world, node, index)?),
            };
            PropertyAccessor::MorphTargetInfluences(index)
        }
        "visible" => PropertyAccessor::Visible,
        _ => PropertyAccessor::Unsupported,
    };

    binding.node = Some(node);
    Some(ResolvedProperty { node, property })
}

/// Mirrors upstream `PropertyBinding.findNode`.
fn find_node(
    world: &World,
    root: ObjectHandle,
    node_name: Option<&str>,
) -> Option<ObjectHandle> {
    match node_name {
        None | Some("") | Some(".") | Some("-1") => Some(root),
        Some(name) => object3d::get_object_by_name(&world.objects, root, name),
    }
}

/// Resolves a `.bones[index]` accessor.
///
/// A numeric index walks the subtree's bones in depth-first order; any other
/// string is matched against `Object3D.name` (the common glTF / FBX form).
fn find_bone(world: &World, root: ObjectHandle, index: &str) -> Option<ObjectHandle> {
    let Ok(target) = index.parse::<usize>() else {
        return object3d::get_object_by_name(&world.objects, root, index);
    };

    let mut stack = vec![root];
    let mut bone_index = 0usize;
    while let Some(handle) = stack.pop() {
        let Some(object) = world.object(handle) else {
            continue;
        };
        if object.kind == ObjectKind::Bone {
            if bone_index == target {
                return Some(handle);
            }
            bone_index += 1;
        }
        stack.extend(object.children.iter().rev());
    }
    None
}

/// Parses a property index accessor (`x` / `y` / `z` / `w` or a number).
fn component_index(index: Option<&str>) -> Option<usize> {
    match index {
        None => None,
        Some("x") => Some(0),
        Some("y") => Some(1),
        Some("z") => Some(2),
        Some("w") => Some(3),
        Some(other) => other.parse::<usize>().ok(),
    }
}

/// Resolves a morph-target name to its weight index.
fn morph_target_index(world: &World, node: ObjectHandle, name: &str) -> Option<usize> {
    if let Ok(index) = name.parse::<usize>() {
        return Some(index);
    }
    let object = world.object(node)?;
    let ObjectKind::Mesh(mesh_handle) = object.kind else {
        return None;
    };
    let mesh = world.mesh(mesh_handle)?;
    mesh.morph_target_dictionary
        .get(name)
        .copied()
        .map(|index| index as usize)
}

/// Returns the mesh payload addressed by `node`, if it is a mesh.
fn mesh_payload(world: &World, node: ObjectHandle) -> Option<&three_core::Mesh> {
    let object = world.object(node)?;
    let ObjectKind::Mesh(mesh_handle) = object.kind else {
        return None;
    };
    world.mesh(mesh_handle)
}

/// Reads the resolved property from `world` into `out`.
///
/// `out` is the [`PropertyMixer`](crate::PropertyMixer) `bound_value` buffer:
/// its length is the track's value size. A component accessor reads exactly
/// one component (upstream `_getValue_arrayElement`); a whole-property
/// accessor reads up to `out.len()` components.
pub fn read_property(world: &World, resolved: &ResolvedProperty, out: &mut [f32]) {
    if out.is_empty() {
        return;
    }
    let Some(object) = world.object(resolved.node) else {
        return;
    };
    match resolved.property {
        PropertyAccessor::Position(index) => read_vector(&object.position, index, out),
        PropertyAccessor::Quaternion(index) => read_quaternion(&object.quaternion, index, out),
        PropertyAccessor::Rotation(index) => {
            let euler = Euler::from_quaternion(&object.quaternion);
            let vector = Vector3::new(euler.x, euler.y, euler.z);
            read_vector(&vector, index, out);
        }
        PropertyAccessor::Scale(index) => read_vector(&object.scale, index, out),
        PropertyAccessor::MorphTargetInfluences(index) => {
            let Some(mesh) = mesh_payload(world, resolved.node) else {
                return;
            };
            read_array(&mesh.morph_target_influences, index, out);
        }
        PropertyAccessor::Visible => {
            out[0] = if object.visible { 1.0 } else { 0.0 };
        }
        PropertyAccessor::Unsupported => {}
    }
}

/// Writes `value` into the resolved property in `world`.
///
/// `value` is the [`PropertyMixer`](crate::PropertyMixer) `bound_value`
/// buffer. A component accessor writes exactly one component (upstream
/// `_setValue_arrayElement`); a whole-property accessor writes up to
/// `value.len()` components. Transform writes flag
/// [`Object3D::matrix_world_needs_update`](three_core::Object3D::matrix_world_needs_update)
/// so the next `update_matrix_world` recomposes the local matrix.
pub fn write_property(world: &mut World, resolved: &ResolvedProperty, value: &[f32]) {
    if value.is_empty() {
        return;
    }
    match resolved.property {
        PropertyAccessor::MorphTargetInfluences(index) => {
            let Some(mesh_handle) = world.object(resolved.node).and_then(|object| {
                match object.kind {
                    ObjectKind::Mesh(mesh_handle) => Some(mesh_handle),
                    _ => None,
                }
            }) else {
                return;
            };
            if let Some(mesh) = world.mesh_mut(mesh_handle) {
                write_array(&mut mesh.morph_target_influences, index, value);
            }
        }
        PropertyAccessor::Visible => {
            if let Some(object) = world.object_mut(resolved.node) {
                object.visible = value[0] != 0.0;
            }
        }
        PropertyAccessor::Unsupported => {}
        _ => {
            let Some(object) = world.object_mut(resolved.node) else {
                return;
            };
            match resolved.property {
                PropertyAccessor::Position(index) => {
                    write_vector(&mut object.position, index, value)
                }
                PropertyAccessor::Quaternion(index) => {
                    write_quaternion(&mut object.quaternion, index, value)
                }
                PropertyAccessor::Rotation(index) => {
                    let euler = Euler::from_quaternion(&object.quaternion);
                    let mut x = euler.x;
                    let mut y = euler.y;
                    let mut z = euler.z;
                    match index {
                        Some(0) => x = value[0],
                        Some(1) => y = value[0],
                        Some(2) => z = value[0],
                        Some(_) => {}
                        None => {
                            if let Some(&component) = value.first() {
                                x = component;
                            }
                            if let Some(&component) = value.get(1) {
                                y = component;
                            }
                            if let Some(&component) = value.get(2) {
                                z = component;
                            }
                        }
                    }
                    object.quaternion = Euler::new(x, y, z, EulerOrder::XYZ).to_quaternion();
                }
                PropertyAccessor::Scale(index) => write_vector(&mut object.scale, index, value),
                _ => {}
            }
            object.matrix_world_needs_update = true;
        }
    }
}

/// Reads a [`Vector3`] property into `out`.
fn read_vector(vector: &Vector3, index: Option<usize>, out: &mut [f32]) {
    match index {
        Some(index) => {
            if let Some(slot) = out.first_mut() {
                *slot = vector.get_component(index as u32);
            }
        }
        None => {
            let components = [vector.x, vector.y, vector.z];
            for (slot, component) in out.iter_mut().zip(components) {
                *slot = component;
            }
        }
    }
}

/// Writes `value` into a [`Vector3`] property.
fn write_vector(vector: &mut Vector3, index: Option<usize>, value: &[f32]) {
    match index {
        Some(index) => {
            if let Some(&component) = value.first() {
                match index {
                    0 => vector.x = component,
                    1 => vector.y = component,
                    2 => vector.z = component,
                    _ => {}
                }
            }
        }
        None => {
            if let Some(&component) = value.first() {
                vector.x = component;
            }
            if let Some(&component) = value.get(1) {
                vector.y = component;
            }
            if let Some(&component) = value.get(2) {
                vector.z = component;
            }
        }
    }
}

/// Reads a [`Quaternion`] property into `out`.
fn read_quaternion(quaternion: &Quaternion, index: Option<usize>, out: &mut [f32]) {
    match index {
        Some(index) => {
            if let Some(slot) = out.first_mut() {
                *slot = match index {
                    0 => quaternion.x,
                    1 => quaternion.y,
                    2 => quaternion.z,
                    3 => quaternion.w,
                    _ => 0.0,
                };
            }
        }
        None => {
            let components = [quaternion.x, quaternion.y, quaternion.z, quaternion.w];
            for (slot, component) in out.iter_mut().zip(components) {
                *slot = component;
            }
        }
    }
}

/// Writes `value` into a [`Quaternion`] property.
fn write_quaternion(quaternion: &mut Quaternion, index: Option<usize>, value: &[f32]) {
    match index {
        Some(index) => {
            if let Some(&component) = value.first() {
                match index {
                    0 => quaternion.x = component,
                    1 => quaternion.y = component,
                    2 => quaternion.z = component,
                    3 => quaternion.w = component,
                    _ => {}
                }
            }
        }
        None => {
            if let Some(&component) = value.first() {
                quaternion.x = component;
            }
            if let Some(&component) = value.get(1) {
                quaternion.y = component;
            }
            if let Some(&component) = value.get(2) {
                quaternion.z = component;
            }
            if let Some(&component) = value.get(3) {
                quaternion.w = component;
            }
        }
    }
}

/// Reads an array property (morph weights) into `out`.
fn read_array(array: &[f32], index: Option<usize>, out: &mut [f32]) {
    match index {
        Some(index) => {
            if let Some(slot) = out.first_mut() {
                *slot = array.get(index).copied().unwrap_or(0.0);
            }
        }
        None => {
            for (slot, component) in out.iter_mut().zip(array) {
                *slot = *component;
            }
        }
    }
}

/// Writes `value` into an array property (morph weights).
fn write_array(array: &mut [f32], index: Option<usize>, value: &[f32]) {
    match index {
        Some(index) => {
            if let (Some(slot), Some(&component)) = (array.get_mut(index), value.first()) {
                *slot = component;
            }
        }
        None => {
            for (slot, &component) in array.iter_mut().zip(value) {
                *slot = component;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use three_core::Object3D;
    use three_math::Vector3;

    fn world_with_child() -> (World, ObjectHandle, ObjectHandle) {
        let mut world = World::new();
        let root = world.insert_object(Object3D::with_name("root"));
        let mut child = Object3D::with_name("cube");
        child.parent = Some(root);
        let child = world.insert_object(child);
        world.object_mut(root).expect("root").children.push(child);
        (world, root, child)
    }

    #[test]
    fn resolve_position_component() {
        let (world, root, child) = world_with_child();
        let mut binding = PropertyBinding::parse("cube.position[x]");
        binding.root_node = Some(root);
        let resolved = resolve_binding(&world, &mut binding).expect("resolve");
        assert_eq!(resolved.node, child);
        assert_eq!(resolved.property, PropertyAccessor::Position(Some(0)));
    }

    #[test]
    fn resolve_root_property() {
        let (world, root, _) = world_with_child();
        let mut binding = PropertyBinding::parse(".quaternion");
        binding.root_node = Some(root);
        let resolved = resolve_binding(&world, &mut binding).expect("resolve");
        assert_eq!(resolved.node, root);
        assert_eq!(resolved.property, PropertyAccessor::Quaternion(None));
    }

    #[test]
    fn resolve_bones_accessor() {
        let mut world = World::new();
        let root = world.insert_object(Object3D::with_name("armature"));
        let mut bone = Object3D::with_kind(ObjectKind::Bone);
        bone.name = "DEF_cog".to_string();
        bone.parent = Some(root);
        let bone = world.insert_object(bone);
        world.object_mut(root).expect("root").children.push(bone);

        let mut binding = PropertyBinding::parse(".bones[DEF_cog].quaternion");
        binding.root_node = Some(root);
        let resolved = resolve_binding(&world, &mut binding).expect("resolve");
        assert_eq!(resolved.node, bone);
        assert_eq!(resolved.property, PropertyAccessor::Quaternion(None));
    }

    #[test]
    fn read_write_position_roundtrip() {
        let (mut world, root, child) = world_with_child();
        let mut binding = PropertyBinding::parse("cube.position");
        binding.root_node = Some(root);
        let resolved = resolve_binding(&world, &mut binding).expect("resolve");

        let mut buffer = [0.0f32; 3];
        read_property(&world, &resolved, &mut buffer);
        assert_eq!(buffer, [0.0, 0.0, 0.0]);

        write_property(&mut world, &resolved, &[1.0, 2.0, 3.0]);
        let object = world.object(child).expect("cube");
        assert_eq!(object.position, Vector3::new(1.0, 2.0, 3.0));
        assert!(object.matrix_world_needs_update);
    }

    #[test]
    fn write_component_only_touches_one_axis() {
        let (mut world, root, child) = world_with_child();
        let mut binding = PropertyBinding::parse("cube.scale[y]");
        binding.root_node = Some(root);
        let resolved = resolve_binding(&world, &mut binding).expect("resolve");

        write_property(&mut world, &resolved, &[4.0]);
        let object = world.object(child).expect("cube");
        assert_eq!(object.scale, Vector3::new(1.0, 4.0, 1.0));
    }

    #[test]
    fn unsupported_material_property_resolves_to_none() {
        let (world, root, _) = world_with_child();
        let mut binding = PropertyBinding::parse("cube.material.color");
        binding.root_node = Some(root);
        assert!(resolve_binding(&world, &mut binding).is_none());
    }
}
