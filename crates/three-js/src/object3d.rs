//! `Object3D` / `Group` — scene-graph nodes with transform, hierarchy and
//! traversal, mirroring Three.js `src/core/Object3D.js` / `src/scenes/Group.js`.
//!
//! [`Group`] **extends** [`Object3D`] (Three.js parity), so a single
//! `add` / `remove` / `traverse` surface serves both. The transform is cached
//! in `Cell`s so setters work before the node is attached
//! (`scene.addObject(node)`); attaching replays the cached transform into the
//! arena, and every later setter writes through to the arena.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use js_sys::{Float32Array, Function};
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsValue;

use three_core::{ObjectHandle, Scene as CoreScene};
use three_math::{Euler, EulerOrder, Vector3};

use crate::{current_scene_link, SceneLink};

/// Cached transform + arena link shared by [`Object3D`] and [`Group`].
#[derive(Clone)]
pub(crate) struct NodeState {
    /// The scene that owns the arena handle, once attached.
    pub scene: RefCell<Option<SceneLink>>,
    /// The arena handle, once attached.
    pub handle: RefCell<Option<ObjectHandle>>,
    position: Cell<[f32; 3]>,
    rotation: Cell<[f32; 3]>,
    scale: Cell<[f32; 3]>,
    visible: Cell<bool>,
    name: RefCell<String>,
}

impl NodeState {
    pub(crate) fn new() -> Self {
        Self {
            scene: RefCell::new(None),
            handle: RefCell::new(None),
            position: Cell::new([0.0, 0.0, 0.0]),
            rotation: Cell::new([0.0, 0.0, 0.0]),
            scale: Cell::new([1.0, 1.0, 1.0]),
            visible: Cell::new(true),
            name: RefCell::new(String::new()),
        }
    }

    /// Stores the arena link without touching the scene (the caller has already
    /// applied the transform while holding the scene borrow).
    pub(crate) fn set_attached(&self, link: SceneLink, handle: ObjectHandle) {
        *self.scene.borrow_mut() = Some(link);
        *self.handle.borrow_mut() = Some(handle);
    }

    /// Writes the cached transform into an already-created arena object.
    pub(crate) fn apply_to(&self, object: &mut three_core::Object3D) {
        let [px, py, pz] = self.position.get();
        object.position = Vector3::new(px, py, pz);
        let [sx, sy, sz] = self.scale.get();
        object.scale = Vector3::new(sx, sy, sz);
        let [rx, ry, rz] = self.rotation.get();
        let euler = Euler::new(rx, ry, rz, EulerOrder::XYZ);
        object.set_rotation_from_euler(&euler);
        object.visible = self.visible.get();
        object.name.clone_from(&self.name.borrow());
        object.matrix_world_needs_update = true;
    }

    /// Writes the cached transform into the arena object (no-op when detached).
    pub(crate) fn apply(&self) {
        let Some(link) = current_scene_link(&self.scene) else {
            return;
        };
        let Some(handle) = *self.handle.borrow() else {
            return;
        };
        let mut sc = link.scene.borrow_mut();
        let Some(object) = sc.world.object_mut(handle) else {
            return;
        };
        self.apply_to(object);
    }

    pub(crate) fn scene_link(&self) -> Option<SceneLink> {
        current_scene_link(&self.scene)
    }

    pub(crate) fn object_handle(&self) -> Option<ObjectHandle> {
        *self.handle.borrow()
    }

    fn visible_from_arena(&self) -> Option<bool> {
        let link = self.scene_link()?;
        let handle = self.object_handle()?;
        let sc = link.scene.borrow();
        sc.world.object(handle).map(|object| object.visible)
    }

    fn name_from_arena(&self) -> Option<String> {
        let link = self.scene_link()?;
        let handle = self.object_handle()?;
        let sc = link.scene.borrow();
        sc.world.object(handle).map(|object| object.name.clone())
    }

    /// Collects the subtree handles (pre-order) rooted at the attached handle.
    fn subtree_handles(&self) -> Option<(SceneLink, Vec<ObjectHandle>)> {
        let link = self.scene_link()?;
        let handle = self.object_handle()?;
        let mut handles = Vec::new();
        {
            let sc = link.scene.borrow();
            let mut stack = vec![handle];
            while let Some(current) = stack.pop() {
                handles.push(current);
                let Some(object) = sc.world.object(current) else {
                    continue;
                };
                for &child in object.children.iter().rev() {
                    stack.push(child);
                }
            }
        }
        Some((link, handles))
    }

    /// Builds a detached view of the arena node at `handle` (used by
    /// `traverse` and `Scene::traverse`).
    pub(crate) fn view(link: SceneLink, handle: ObjectHandle) -> Object3D {
        let state = NodeState::new();
        state.set_attached(link, handle);
        Object3D { state }
    }
}

/// Shared behaviour of every non-`Object3D` node wrapper (Mesh, camera, light)
/// so `addMesh` / `addCamera` / `addLight` can reparent through one helper.
pub(crate) trait ObjectNodeRef {
    /// Returns the scene link when the node is attached and current.
    fn node_scene(&self) -> Option<SceneLink>;
    /// Returns the arena object handle when attached.
    fn node_handle(&self) -> Option<ObjectHandle>;
}

impl ObjectNodeRef for Object3D {
    fn node_scene(&self) -> Option<SceneLink> {
        self.state.scene_link()
    }
    fn node_handle(&self) -> Option<ObjectHandle> {
        self.state.object_handle()
    }
}

/// Creates an arena object of `kind`, applies the cached transform, parents it
/// to the scene root and stores the link on `state`.
pub(crate) fn attach_node(
    state: &NodeState,
    scene: &mut CoreScene,
    link: SceneLink,
    kind: three_core::ObjectKind,
) -> ObjectHandle {
    let handle = scene.world.insert_object(three_core::Object3D::with_kind(kind));
    {
        let object = scene
            .world
            .object_mut(handle)
            .expect("freshly inserted object");
        state.apply_to(object);
    }
    scene.add(handle);
    state.set_attached(link, handle);
    handle
}

/// Reparents `child` under `parent` (both must be attached to the same scene).
fn reparent(parent: &NodeState, child: &dyn ObjectNodeRef) -> Result<(), JsValue> {
    let child_link = child
        .node_scene()
        .ok_or_else(|| JsValue::from_str("add: child not attached to a scene"))?;
    let child_handle = child
        .node_handle()
        .ok_or_else(|| JsValue::from_str("add: child not attached to a scene"))?;
    let (parent_link, parent_handle) = parent
        .scene_link()
        .zip(parent.object_handle())
        .ok_or_else(|| JsValue::from_str("add: parent not attached to a scene"))?;
    if !Rc::ptr_eq(&child_link.scene, &parent_link.scene) {
        return Err(JsValue::from_str("add: child belongs to a different scene"));
    }
    parent_link
        .scene
        .borrow_mut()
        .add_child(parent_handle, child_handle);
    Ok(())
}

/// Visits `node` and every descendant, calling `callback` with an `Object3D`
/// view of each node.
fn traverse(node: &NodeState, callback: &Function) -> Result<(), JsValue> {
    let (link, handles) = node
        .subtree_handles()
        .ok_or_else(|| JsValue::from_str("traverse: node not attached to a scene"))?;
    for handle in handles {
        let view = NodeState::view(link.clone(), handle);
        let value: JsValue = view.into();
        let _ = callback.call1(&JsValue::NULL, &value);
    }
    Ok(())
}

/// World position of `node` as `[x, y, z]`.
fn world_position(node: &NodeState, label: &str) -> Result<Float32Array, JsValue> {
    let link = node
        .scene_link()
        .ok_or_else(|| JsValue::from_str(&format!("worldPosition: {label} not attached")))?;
    let handle = node
        .object_handle()
        .ok_or_else(|| JsValue::from_str(&format!("worldPosition: {label} not attached")))?;
    let sc = link.scene.borrow();
    let Some(object) = sc.world.object(handle) else {
        return Err(JsValue::from_str("worldPosition: invalid handle"));
    };
    let mut position = Vector3::new(0.0, 0.0, 0.0);
    object.get_world_position(&mut position);
    Ok(Float32Array::from(&[position.x, position.y, position.z][..]))
}

/// Number of children of `node`.
fn child_count(node: &NodeState, label: &str) -> Result<u32, JsValue> {
    let link = node
        .scene_link()
        .ok_or_else(|| JsValue::from_str(&format!("childCount: {label} not attached")))?;
    let handle = node
        .object_handle()
        .ok_or_else(|| JsValue::from_str(&format!("childCount: {label} not attached")))?;
    let sc = link.scene.borrow();
    let Some(object) = sc.world.object(handle) else {
        return Err(JsValue::from_str("childCount: invalid handle"));
    };
    Ok(object.children.len() as u32)
}

/// Frees the arena slot of `node`.
fn dispose_node(node: &NodeState) {
    if let (Some(link), Some(handle)) = (
        current_scene_link(&node.scene),
        node.handle.borrow_mut().take(),
    ) {
        let _ = link.scene.borrow_mut().world.remove_object(handle);
    }
    *node.scene.borrow_mut() = None;
}

/// A plain scene-graph node (Three.js `Object3D`).
///
/// The transform / hierarchy surface is shared with [`Group`] (which extends
/// this class). Children that are not `Object3D`s (meshes, cameras, lights) are
/// added with the typed `addMesh` / `addCamera` / `addLight` methods.
#[wasm_bindgen]
pub struct Object3D {
    pub(crate) state: NodeState,
}

#[wasm_bindgen]
impl Object3D {
    /// Creates an unattached node; add it with `scene.addObject(node)`.
    #[wasm_bindgen(constructor)]
    pub fn new() -> Object3D {
        Object3D {
            state: NodeState::new(),
        }
    }

    /// Adds `child` (an `Object3D` or `Group`) as a child of this node.
    pub fn add(&self, child: &Object3D) -> Result<(), JsValue> {
        reparent(&self.state, child)
    }

    /// Adds a [`crate::Mesh`] as a child of this node.
    pub fn add_mesh(&self, child: &crate::Mesh) -> Result<(), JsValue> {
        // Three.js parity: a group can adopt a mesh that is not yet in a scene.
        if !child.is_attached() {
            let link = self
                .state
                .scene_link()
                .ok_or_else(|| JsValue::from_str("add: parent not attached to a scene"))?;
            let mut scene = link.scene.borrow_mut();
            crate::attach_mesh(&mut scene, link.clone(), child);
        }
        reparent(&self.state, child)
    }

    /// Adds an [`crate::InstancedMesh`] as a child of this node.
    pub fn add_instanced_mesh(&self, child: &crate::InstancedMesh) -> Result<(), JsValue> {
        reparent(&self.state, child)
    }

    /// Adds a [`crate::PerspectiveCamera`] as a child of this node.
    pub fn add_camera(&self, child: &crate::PerspectiveCamera) -> Result<(), JsValue> {
        reparent(&self.state, child)
    }

    /// Adds a [`crate::Light`] (any light kind) as a child of this node.
    pub fn add_light(&self, child: &crate::Light) -> Result<(), JsValue> {
        reparent(&self.state, child)
    }

    /// Removes this node from its parent (the subtree stays intact).
    pub fn remove(&self) {
        if let (Some(link), Some(handle)) = (self.state.scene_link(), self.state.object_handle()) {
            link.scene.borrow_mut().remove(handle);
        }
    }

    /// Sets the local position.
    pub fn set_position(&self, x: f32, y: f32, z: f32) {
        self.state.position.set([x, y, z]);
        self.state.apply();
    }

    /// Sets the local Euler rotation (radians, XYZ order).
    pub fn set_rotation(&self, x: f32, y: f32, z: f32) {
        self.state.rotation.set([x, y, z]);
        self.state.apply();
    }

    /// Sets a non-uniform local scale.
    pub fn set_scale(&self, x: f32, y: f32, z: f32) {
        self.state.scale.set([x, y, z]);
        self.state.apply();
    }

    /// Sets a uniform local scale.
    pub fn set_scale_uniform(&self, s: f32) {
        self.state.scale.set([s, s, s]);
        self.state.apply();
    }

    /// Sets visibility.
    pub fn set_visible(&self, visible: bool) {
        self.state.visible.set(visible);
        self.state.apply();
    }

    /// Returns `true` when the node is visible.
    pub fn visible(&self) -> bool {
        self.state
            .visible_from_arena()
            .unwrap_or_else(|| self.state.visible.get())
    }

    /// Points the node at `(x, y, z)` in world space.
    pub fn look_at(&self, x: f32, y: f32, z: f32) {
        if let (Some(link), Some(handle)) = (self.state.scene_link(), self.state.object_handle()) {
            link.scene
                .borrow_mut()
                .look_at(handle, Vector3::new(x, y, z));
        }
    }

    /// Sets the node name (usable with `scene.getObjectByName`).
    pub fn set_name(&self, name: &str) {
        self.state.name.borrow_mut().clear();
        self.state.name.borrow_mut().push_str(name);
        self.state.apply();
    }

    /// Returns the node name.
    pub fn name(&self) -> String {
        self.state
            .name_from_arena()
            .unwrap_or_else(|| self.state.name.borrow().clone())
    }

    /// Visits this node and every descendant depth-first, calling `callback`
    /// with an `Object3D` view of each node (Three.js `traverse`).
    pub fn traverse(&self, callback: &Function) -> Result<(), JsValue> {
        traverse(&self.state, callback)
    }

    /// Returns the world position as `[x, y, z]`.
    pub fn world_position(&self) -> Result<Float32Array, JsValue> {
        world_position(&self.state, "node")
    }

    /// Returns the number of children.
    pub fn child_count(&self) -> Result<u32, JsValue> {
        child_count(&self.state, "node")
    }

    /// Frees the node's arena slot. A second call is a safe no-op.
    pub fn dispose(&self) {
        dispose_node(&self.state)
    }
}

/// A grouping node (Three.js `Group`, extends [`Object3D`]).
#[wasm_bindgen(extends = Object3D)]
pub struct Group {}

impl Group {
    /// Borrows the inherited `Object3D` state (internal).
    pub(crate) fn with_state<R>(&self, f: impl FnOnce(&NodeState) -> R) -> R {
        let parent = self.parent.borrow();
        f(&parent.state)
    }
}

#[wasm_bindgen]
impl Group {
    /// Creates an unattached group; add it with `scene.addGroup(group)`.
    #[wasm_bindgen(constructor)]
    pub fn new() -> Group {
        Group {
            parent: Object3D::new().into(),
        }
    }
}
