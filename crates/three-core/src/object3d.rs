//! `Object3D` — the scene-graph node, a 1:1 Rust port of Three.js r188's
//! [`src/core/Object3D.js`](https://github.com/mrdoob/three.js/blob/dev/src/core/Object3D.js).
//!
//! # Design
//!
//! Three.js `Object3D` is a self-contained graph node: `children` holds object
//! references and every traversal method recurses through them. In `three-rs`
//! the graph is stored in an [`Arena<Object3D>`] addressed by [`ObjectHandle`]
//! (see [`crate::World`]), so `Object3D` is a plain `AoS` data node and the
//! graph operations that need to reach siblings / parents / children are free
//! functions in this module taking `&Arena<Object3D>` / `&mut Arena<Object3D>`
//! plus handles:
//!
//! * **Local transform** methods (`update_matrix`, `translate_on_axis`,
//!   `rotate_on_axis`, `look_at`, `local_to_world`, ...) only need `&mut self`
//!   and mirror the upstream methods one-to-one.
//! * **Graph** operations (`add`, `remove`, `traverse`, `update_matrix_world`,
//!   `get_object_by_name`, ...) are free functions operating on the arena. They
//!   are iterative (explicit stack) so deep hierarchies cannot overflow the
//!   stack, and they dispatch the upstream `added` / `removed` /
//!   `childadded` / `childremoved` events.
//!
//! # Fields
//!
//! The public fields are exactly the frozen contract in `.three-rs/CONTRACTS.md`
//! §3.1. The only extra field is the private `events: EventDispatcher`, which
//! models Three.js's `class Object3D extends EventDispatcher` mixin; it is not
//! part of the public data surface and is reachable through the `add_event_listener`
//! / `remove_event_listener` / `has_event_listener` / `dispatch_event` methods.
//!
//! # Numerical parity
//!
//! `update_matrix` composes `position` / `quaternion` / `scale` with
//! `Matrix4::compose`; `look_at` uses `Matrix4::make_look_at` and negates the
//! eye→target direction for cameras and lights (they look down `-Z`);
//! `update_matrix_world` propagates `matrix_world_needs_update` to descendants
//! exactly like upstream.

use crate::{
    Arena, CameraHandle, Event, EventDispatcher, Layers, LightHandle, ListenerId, MeshHandle,
    ObjectHandle, SkeletonHandle,
};
use three_math::{Euler, Matrix4, Quaternion, Vector3};

/// The concrete role of an [`Object3D`] node.
///
/// Mirrors the `isMesh` / `isCamera` / `isLight` / `isBone` flags of the
/// JavaScript class hierarchy. The renderer uses it for type testing and to
/// decide how to draw / cull a node.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum ObjectKind {
    /// A plain grouping node (`THREE.Group`).
    Group,
    /// A renderable mesh (`THREE.Mesh`).
    Mesh(MeshHandle),
    /// A camera node (`THREE.Camera` and subclasses).
    Camera(CameraHandle),
    /// A light node (`THREE.Light` and subclasses).
    Light(LightHandle),
    /// A skeleton bone (`THREE.Bone`).
    Bone,
    /// The root of a skeleton (`THREE.Skeleton`).
    SkeletonRoot(SkeletonHandle),
    /// Any other node, including a bare [`Object3D`]. This is the default.
    #[default]
    Other,
}

/// A node in the scene graph.
///
/// Stored inline in `Arena<Object3D>`; graph edges are [`ObjectHandle`]s.
/// See the [module documentation](self) for the split between local transform
/// methods and arena-level graph functions.
#[derive(Debug)]
pub struct Object3D {
    /// The name of the 3D object. Empty by default.
    pub name: String,
    /// A reference to the parent object, or `None` for a root node.
    pub parent: Option<ObjectHandle>,
    /// The child objects of this node, in insertion order.
    pub children: Vec<ObjectHandle>,
    /// The object's local position. Default `(0, 0, 0)`.
    pub position: Vector3,
    /// The object's local rotation as a quaternion. Default identity.
    pub quaternion: Quaternion,
    /// The object's local scale. Default `(1, 1, 1)`.
    pub scale: Vector3,
    /// The object's local transformation matrix.
    pub matrix: Matrix4,
    /// The object's world transformation matrix.
    pub matrix_world: Matrix4,
    /// When `true`, `update_matrix_world` recomputes `matrix` from
    /// `position` / `quaternion` / `scale` every frame. Default `true`.
    pub matrix_auto_update: bool,
    /// When `true`, `matrix_world` must be recomputed. Set by `update_matrix`
    /// and cleared by `update_matrix_world`. Default `false`.
    pub matrix_world_needs_update: bool,
    /// When `true`, the object is rendered. Default `true`.
    pub visible: bool,
    /// The layer membership bitmask. Default [`Layers::ALL`].
    pub layers: Layers,
    /// The default rendering order override. Default `0`.
    pub render_order: i32,
    /// When `true`, the object is honored by view-frustum culling. Default `true`.
    pub frustum_culled: bool,
    /// The `up` direction used by [`Object3D::look_at`]. Default `(0, 1, 0)`.
    pub up: Vector3,
    /// The concrete role of this node.
    pub kind: ObjectKind,
    /// The `EventDispatcher` mixin (Three.js `Object3D extends EventDispatcher`).
    /// Private: use the event methods on this struct.
    events: EventDispatcher,
}

impl Object3D {
    /// Creates a new `Object3D` with the upstream default values.
    ///
    /// * `name = ""`, `parent = None`, `children = []`
    /// * `position = (0, 0, 0)`, `quaternion = identity`, `scale = (1, 1, 1)`
    /// * `matrix = matrix_world = identity`
    /// * `matrix_auto_update = true`, `matrix_world_needs_update = false`
    /// * `visible = true`, `layers = Layers::ALL`, `render_order = 0`
    /// * `frustum_culled = true`, `up = (0, 1, 0)`, `kind = ObjectKind::Other`
    #[must_use]
    pub fn new() -> Self {
        Self {
            name: String::new(),
            parent: None,
            children: Vec::new(),
            position: Vector3::new(0.0, 0.0, 0.0),
            quaternion: Quaternion::identity(),
            scale: Vector3::new(1.0, 1.0, 1.0),
            matrix: Matrix4::identity(),
            matrix_world: Matrix4::identity(),
            matrix_auto_update: true,
            matrix_world_needs_update: false,
            visible: true,
            layers: Layers::ALL,
            render_order: 0,
            frustum_culled: true,
            up: Vector3::UNIT_Y,
            kind: ObjectKind::Other,
            events: EventDispatcher::new(),
        }
    }

    /// Creates a new `Object3D` with the given `name`.
    #[must_use]
    pub fn with_name(name: &str) -> Self {
        let mut object = Self::new();
        object.name = name.to_string();
        object
    }

    /// Creates a new `Object3D` with the given [`ObjectKind`].
    #[must_use]
    pub fn with_kind(kind: ObjectKind) -> Self {
        let mut object = Self::new();
        object.kind = kind;
        object
    }

    // ------------------------------------------------------------------
    // Local transform (upstream 1:1)
    // ------------------------------------------------------------------

    /// Recomputes [`Object3D::matrix`] from `position` / `quaternion` / `scale`
    /// via [`Matrix4::compose`] and sets `matrix_world_needs_update = true`.
    ///
    /// Upstream `updateMatrix()`.
    pub fn update_matrix(&mut self) {
        let position = self.position;
        let quaternion = self.quaternion;
        let scale = self.scale;
        self.matrix = Matrix4::compose(&position, &quaternion, &scale);
        self.matrix_world_needs_update = true;
    }

    /// Applies `matrix` to the object and decomposes the result back into
    /// `position` / `quaternion` / `scale`.
    ///
    /// Upstream `applyMatrix4(matrix)`.
    pub fn apply_matrix4(&mut self, matrix: &Matrix4) {
        if self.matrix_auto_update {
            self.update_matrix();
        }
        self.matrix.premultiply(matrix);
        let local = self.matrix;
        local.decompose(&mut self.position, &mut self.quaternion, &mut self.scale);
        self.matrix_world_needs_update = true;
    }

    /// Premultiplies the object's quaternion by `q`.
    ///
    /// Upstream `applyQuaternion(q)`.
    pub fn apply_quaternion(&mut self, q: &Quaternion) {
        self.quaternion.premultiply(q);
        self.matrix_world_needs_update = true;
    }

    /// Sets the rotation from an axis/angle pair (axis assumed normalized).
    ///
    /// Upstream `setRotationFromAxisAngle(axis, angle)`.
    pub fn set_rotation_from_axis_angle(&mut self, axis: &Vector3, angle: f32) {
        self.quaternion.set_from_axis_angle(axis, angle);
        self.matrix_world_needs_update = true;
    }

    /// Sets the rotation from Euler angles.
    ///
    /// Upstream `setRotationFromEuler(euler)`.
    pub fn set_rotation_from_euler(&mut self, euler: &Euler) {
        self.quaternion = euler.to_quaternion();
        self.matrix_world_needs_update = true;
    }

    /// Sets the rotation from a rotation matrix (upper 3×3 must be a pure
    /// rotation).
    ///
    /// Upstream `setRotationFromMatrix(m)`.
    pub fn set_rotation_from_matrix(&mut self, m: &Matrix4) {
        self.quaternion.set_from_rotation_matrix(m);
        self.matrix_world_needs_update = true;
    }

    /// Sets the rotation from a quaternion (assumed normalized).
    ///
    /// Upstream `setRotationFromQuaternion(q)`.
    pub fn set_rotation_from_quaternion(&mut self, q: &Quaternion) {
        self.quaternion = *q;
        self.matrix_world_needs_update = true;
    }

    /// Rotates the object around `axis` in **local** space by `angle` radians.
    ///
    /// Upstream `rotateOnAxis(axis, angle)`.
    pub fn rotate_on_axis(&mut self, axis: &Vector3, angle: f32) {
        let mut q = Quaternion::identity();
        q.set_from_axis_angle(axis, angle);
        self.quaternion.multiply(&q);
        self.matrix_world_needs_update = true;
    }

    /// Rotates the object around `axis` in **world** space by `angle` radians.
    ///
    /// Upstream `rotateOnWorldAxis(axis, angle)`.
    pub fn rotate_on_world_axis(&mut self, axis: &Vector3, angle: f32) {
        let mut q = Quaternion::identity();
        q.set_from_axis_angle(axis, angle);
        self.quaternion.premultiply(&q);
        self.matrix_world_needs_update = true;
    }

    /// Rotates the object around its local X axis.
    ///
    /// Upstream `rotateX(angle)`.
    pub fn rotate_x(&mut self, angle: f32) {
        self.rotate_on_axis(&Vector3::UNIT_X, angle);
    }

    /// Rotates the object around its local Y axis.
    ///
    /// Upstream `rotateY(angle)`.
    pub fn rotate_y(&mut self, angle: f32) {
        self.rotate_on_axis(&Vector3::UNIT_Y, angle);
    }

    /// Rotates the object around its local Z axis.
    ///
    /// Upstream `rotateZ(angle)`.
    pub fn rotate_z(&mut self, angle: f32) {
        self.rotate_on_axis(&Vector3::UNIT_Z, angle);
    }

    /// Translates the object by `distance` along `axis` in **local** space.
    ///
    /// Upstream `translateOnAxis(axis, distance)`.
    pub fn translate_on_axis(&mut self, axis: &Vector3, distance: f32) {
        let v = axis
            .apply_quaternion(&self.quaternion)
            .multiply_scalar(distance);
        self.position = self.position.add(&v);
        self.matrix_world_needs_update = true;
    }

    /// Translates the object by `distance` along its local X axis.
    ///
    /// Upstream `translateX(distance)`.
    pub fn translate_x(&mut self, distance: f32) {
        self.translate_on_axis(&Vector3::UNIT_X, distance);
    }

    /// Translates the object by `distance` along its local Y axis.
    ///
    /// Upstream `translateY(distance)`.
    pub fn translate_y(&mut self, distance: f32) {
        self.translate_on_axis(&Vector3::UNIT_Y, distance);
    }

    /// Translates the object by `distance` along its local Z axis.
    ///
    /// Upstream `translateZ(distance)`.
    pub fn translate_z(&mut self, distance: f32) {
        self.translate_on_axis(&Vector3::UNIT_Z, distance);
    }

    /// Converts `vector` from local space to world space using
    /// [`Object3D::matrix_world`]. The caller must ensure `matrix_world` is up
    /// to date (see [`update_matrix_world`]).
    ///
    /// Upstream `localToWorld(vector)`.
    pub fn local_to_world(&self, vector: &mut Vector3) {
        *vector = vector.apply_matrix4(&self.matrix_world);
    }

    /// Converts `vector` from world space to local space using the inverse of
    /// [`Object3D::matrix_world`]. The caller must ensure `matrix_world` is up
    /// to date.
    ///
    /// Upstream `worldToLocal(vector)`.
    pub fn world_to_local(&self, vector: &mut Vector3) {
        let mut m = self.matrix_world;
        m.invert();
        *vector = vector.apply_matrix4(&m);
    }

    /// Rotates the object to face `target` in world space.
    ///
    /// `parent_world` is the parent's world matrix (used to convert the world
    /// rotation into local space); pass `None` for a root object. The object's
    /// own [`Object3D::matrix_world`] must be up to date — it supplies the eye
    /// position. Cameras and lights look down `-Z`, so the eye→target direction
    /// is negated for them.
    ///
    /// Upstream `lookAt(x, y, z)`.
    pub fn look_at(&mut self, target: Vector3, parent_world: Option<&Matrix4>) {
        let position = Vector3::new(0.0, 0.0, 0.0).set_from_matrix_position(&self.matrix_world);

        let camera_like = matches!(self.kind, ObjectKind::Camera(_) | ObjectKind::Light(_));
        let m = if camera_like {
            // Cameras / lights look down -Z: make_look_at(eye, target, up).
            Matrix4::make_look_at(&position, &target, &self.up)
        } else {
            // Everything else points its +Z at the target.
            Matrix4::make_look_at(&target, &position, &self.up)
        };
        self.quaternion.set_from_rotation_matrix(&m);
        self.matrix_world_needs_update = true;

        if let Some(parent_world) = parent_world {
            let mut rotation = Matrix4::identity();
            rotation.extract_rotation(parent_world);
            let mut parent_quaternion = Quaternion::identity();
            parent_quaternion.set_from_rotation_matrix(&rotation);
            parent_quaternion.invert();
            self.quaternion.premultiply(&parent_quaternion);
        }
    }

    /// Writes the object's world position into `target`.
    ///
    /// Upstream `getWorldPosition(target)`.
    pub fn get_world_position(&self, target: &mut Vector3) {
        *target = target.set_from_matrix_position(&self.matrix_world);
    }

    /// Writes the object's world rotation into `target`.
    ///
    /// Upstream `getWorldQuaternion(target)`.
    pub fn get_world_quaternion(&self, target: &mut Quaternion) {
        let mut position = Vector3::new(0.0, 0.0, 0.0);
        let mut scale = Vector3::new(0.0, 0.0, 0.0);
        self.matrix_world
            .decompose(&mut position, target, &mut scale);
    }

    /// Writes the object's world scale into `target`.
    ///
    /// Upstream `getWorldScale(target)`.
    pub fn get_world_scale(&self, target: &mut Vector3) {
        let mut position = Vector3::new(0.0, 0.0, 0.0);
        let mut quaternion = Quaternion::identity();
        self.matrix_world
            .decompose(&mut position, &mut quaternion, target);
    }

    /// Writes the object's world look direction (the +Z column of
    /// `matrix_world`, normalized) into `target`.
    ///
    /// Upstream `getWorldDirection(target)`.
    pub fn get_world_direction(&self, target: &mut Vector3) {
        let e = &self.matrix_world.elements;
        *target = target.set(e[8], e[9], e[10]).normalize();
    }

    // ------------------------------------------------------------------
    // Copy / compare / dispose
    // ------------------------------------------------------------------

    /// Returns `true` when every public data field equals `other`'s.
    ///
    /// The event dispatcher is intentionally not compared (listeners are
    /// behaviour, not state).
    #[must_use]
    pub fn equals(&self, other: &Object3D) -> bool {
        self == other
    }

    /// Returns a deep copy of this node's data.
    ///
    /// `recursive` is accepted for upstream parity but children are arena
    /// handles, so a standalone node cannot clone them; use
    /// [`clone_subtree`] for a recursive graph clone. The clone has
    /// `parent = None`, an empty `children` list and an empty event dispatcher.
    #[must_use]
    pub fn clone_with(&self, recursive: bool) -> Object3D {
        let _ = recursive;
        self.clone()
    }

    /// Copies every public data field from `source` into `self`.
    ///
    /// `recursive` is accepted for upstream parity; use [`clone_subtree`] for
    /// recursive graph copies. The event dispatcher is left untouched.
    pub fn copy_from(&mut self, source: &Object3D, recursive: bool) {
        let _ = recursive;
        self.name.clone_from(&source.name);
        self.up = source.up;
        self.position = source.position;
        self.quaternion = source.quaternion;
        self.scale = source.scale;
        self.matrix = source.matrix;
        self.matrix_world = source.matrix_world;
        self.matrix_auto_update = source.matrix_auto_update;
        self.matrix_world_needs_update = source.matrix_world_needs_update;
        self.layers = source.layers;
        self.visible = source.visible;
        self.frustum_culled = source.frustum_culled;
        self.render_order = source.render_order;
        self.kind = source.kind;
    }

    /// Upstream alias for [`Object3D::copy_from`].
    pub fn copy(&mut self, source: &Object3D, recursive: bool) {
        self.copy_from(source, recursive);
    }

    /// Dispatches a `"dispose"` event.
    ///
    /// Upstream `dispose()`.
    pub fn dispose(&mut self) {
        let mut event = Event::new("dispose");
        self.dispatch_event(&mut event);
    }

    // ------------------------------------------------------------------
    // Convenience setters (not part of upstream's public surface)
    // ------------------------------------------------------------------

    /// Sets `position` to `(x, y, z)`.
    pub fn set_position(&mut self, x: f32, y: f32, z: f32) {
        self.position = self.position.set(x, y, z);
        self.matrix_world_needs_update = true;
    }

    /// Sets `quaternion` to `q`.
    pub fn set_quaternion(&mut self, q: &Quaternion) {
        self.quaternion = *q;
        self.matrix_world_needs_update = true;
    }

    /// Sets `scale` to `(x, y, z)`.
    pub fn set_scale(&mut self, x: f32, y: f32, z: f32) {
        self.scale = self.scale.set(x, y, z);
        self.matrix_world_needs_update = true;
    }

    /// Multiplies `scale` component-wise by `(x, y, z)`.
    pub fn multiply_scale(&mut self, x: f32, y: f32, z: f32) {
        self.scale.x *= x;
        self.scale.y *= y;
        self.scale.z *= z;
        self.matrix_world_needs_update = true;
    }

    // ------------------------------------------------------------------
    // EventDispatcher mixin
    // ------------------------------------------------------------------

    /// Registers a listener for `event_type`; returns its [`ListenerId`].
    pub fn add_event_listener<F>(&mut self, event_type: &str, listener: F) -> ListenerId
    where
        F: Fn(&Event) + Send + Sync + 'static,
    {
        self.events.add_event_listener(event_type, listener)
    }

    /// Returns `true` if listener `id` is registered for `event_type`.
    #[must_use]
    pub fn has_event_listener(&self, event_type: &str, id: ListenerId) -> bool {
        self.events.has_event_listener(event_type, id)
    }

    /// Removes listener `id` from `event_type`.
    pub fn remove_event_listener(&mut self, event_type: &str, id: ListenerId) -> bool {
        self.events.remove_event_listener(event_type, id)
    }

    /// Dispatches `event` to this object's listeners.
    pub fn dispatch_event(&mut self, event: &mut Event) {
        self.events.dispatch_event(event);
    }
}

impl Default for Object3D {
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for Object3D {
    /// Non-recursive clone: copies this node's data but not its children (they
    /// are arena handles). Use [`clone_subtree`] for a recursive graph clone.
    fn clone(&self) -> Self {
        Self {
            name: self.name.clone(),
            parent: None,
            children: Vec::new(),
            position: self.position,
            quaternion: self.quaternion,
            scale: self.scale,
            matrix: self.matrix,
            matrix_world: self.matrix_world,
            matrix_auto_update: self.matrix_auto_update,
            matrix_world_needs_update: self.matrix_world_needs_update,
            visible: self.visible,
            layers: self.layers,
            render_order: self.render_order,
            frustum_culled: self.frustum_culled,
            up: self.up,
            kind: self.kind,
            events: EventDispatcher::new(),
        }
    }
}

impl PartialEq for Object3D {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
            && self.parent == other.parent
            && self.children == other.children
            && self.position == other.position
            && self.quaternion == other.quaternion
            && self.scale == other.scale
            && self.matrix == other.matrix
            && self.matrix_world == other.matrix_world
            && self.matrix_auto_update == other.matrix_auto_update
            && self.matrix_world_needs_update == other.matrix_world_needs_update
            && self.visible == other.visible
            && self.layers == other.layers
            && self.render_order == other.render_order
            && self.frustum_culled == other.frustum_culled
            && self.up == other.up
            && self.kind == other.kind
    }
}

// ----------------------------------------------------------------------
// Graph operations (free functions over `Arena<Object3D>`)
// ----------------------------------------------------------------------

/// Returns the dense arena index of `handle`.
#[inline]
const fn index_of(handle: ObjectHandle) -> u32 {
    handle.get().index() as u32
}

/// Inserts `object` into `arena` and returns a generation-accurate handle for it.
fn insert_object(arena: &mut Arena<Object3D>, object: Object3D) -> ObjectHandle {
    ObjectHandle::from_handle(arena.insert_handle(object))
}

/// Adds `object` as a child of `parent`, detaching it from any previous parent
/// first. Dispatches `"added"` on `object` and `"childadded"` on `parent`.
///
/// Returns `false` (and does nothing) when `parent == object` or either handle
/// is not present in the arena. Upstream `add(object)`.
pub fn add(arena: &mut Arena<Object3D>, parent: ObjectHandle, object: ObjectHandle) -> bool {
    if parent == object {
        return false;
    }
    if arena.get(index_of(object)).is_none() || arena.get(index_of(parent)).is_none() {
        return false;
    }

    // Upstream calls `object.removeFromParent()` first.
    let _ = remove_from_parent(arena, object);

    {
        let Some(child) = arena.get_mut(index_of(object)) else {
            return false;
        };
        child.parent = Some(parent);
    }
    {
        let Some(parent_object) = arena.get_mut(index_of(parent)) else {
            return false;
        };
        parent_object.children.push(object);
    }

    let mut added = Event::new("added");
    added.target = Some(object);
    if let Some(child) = arena.get_mut(index_of(object)) {
        child.dispatch_event(&mut added);
    }

    let mut child_added = Event::with_child("childadded", object);
    child_added.target = Some(parent);
    if let Some(parent_object) = arena.get_mut(index_of(parent)) {
        parent_object.dispatch_event(&mut child_added);
    }
    true
}

/// Removes `object` from `parent`'s children, clearing `object.parent`.
/// Dispatches `"removed"` on `object` and `"childremoved"` on `parent`.
///
/// Returns `false` when `object` is not a child of `parent`. Upstream
/// `remove(object)`.
pub fn remove(arena: &mut Arena<Object3D>, parent: ObjectHandle, object: ObjectHandle) -> bool {
    {
        let Some(parent_object) = arena.get_mut(index_of(parent)) else {
            return false;
        };
        let Some(position) = parent_object
            .children
            .iter()
            .position(|&child| child == object)
        else {
            return false;
        };
        let _ = parent_object.children.remove(position);
    }

    {
        let Some(child) = arena.get_mut(index_of(object)) else {
            return true;
        };
        child.parent = None;
    }

    let mut removed = Event::new("removed");
    removed.target = Some(object);
    if let Some(child) = arena.get_mut(index_of(object)) {
        child.dispatch_event(&mut removed);
    }

    let mut child_removed = Event::with_child("childremoved", object);
    child_removed.target = Some(parent);
    if let Some(parent_object) = arena.get_mut(index_of(parent)) {
        parent_object.dispatch_event(&mut child_removed);
    }
    true
}

/// Removes `object` from its current parent, if any.
///
/// Returns `true` when the object had a parent and was removed. Upstream
/// `removeFromParent()`.
pub fn remove_from_parent(arena: &mut Arena<Object3D>, object: ObjectHandle) -> bool {
    let parent = arena.get(index_of(object)).and_then(|object| object.parent);
    match parent {
        Some(parent) => remove(arena, parent, object),
        None => false,
    }
}

/// Removes all children of `parent`, returning how many were removed.
///
/// Upstream `clear()`.
pub fn clear(arena: &mut Arena<Object3D>, parent: ObjectHandle) -> usize {
    let children: Vec<ObjectHandle> = {
        let Some(parent_object) = arena.get(index_of(parent)) else {
            return 0;
        };
        parent_object.children.clone()
    };
    let mut removed = 0;
    for child in children {
        if remove(arena, parent, child) {
            removed += 1;
        }
    }
    removed
}

/// Adds `object` as a child of `parent` while preserving its world transform.
///
/// Upstream `attach(object)`. Does not support non-uniformly scaled parents.
pub fn attach(arena: &mut Arena<Object3D>, parent: ObjectHandle, object: ObjectHandle) -> bool {
    if parent == object {
        return false;
    }
    if arena.get(index_of(object)).is_none() || arena.get(index_of(parent)).is_none() {
        return false;
    }

    let _ = update_world_matrix(arena, parent, true, false, false);
    let mut m = {
        let Some(parent_object) = arena.get(index_of(parent)) else {
            return false;
        };
        let mut m = parent_object.matrix_world;
        m.invert();
        m
    };

    let object_parent = arena.get(index_of(object)).and_then(|object| object.parent);
    if let Some(object_parent) = object_parent {
        let _ = update_world_matrix(arena, object_parent, true, false, false);
        if let Some(old_parent) = arena.get(index_of(object_parent)) {
            m.multiply(&old_parent.matrix_world);
        }
    }

    if let Some(object) = arena.get_mut(index_of(object)) {
        object.apply_matrix4(&m);
    }

    let _ = remove_from_parent(arena, object);
    {
        let Some(child) = arena.get_mut(index_of(object)) else {
            return false;
        };
        child.parent = Some(parent);
    }
    {
        let Some(parent_object) = arena.get_mut(index_of(parent)) else {
            return false;
        };
        parent_object.children.push(object);
    }

    let _ = update_world_matrix(arena, object, false, true, false);

    let mut added = Event::new("added");
    added.target = Some(object);
    if let Some(child) = arena.get_mut(index_of(object)) {
        child.dispatch_event(&mut added);
    }

    let mut child_added = Event::with_child("childadded", object);
    child_added.target = Some(parent);
    if let Some(parent_object) = arena.get_mut(index_of(parent)) {
        parent_object.dispatch_event(&mut child_added);
    }
    true
}

/// Visits `root` and every descendant depth-first in pre-order (parent before
/// children, children in insertion order).
///
/// Upstream `traverse(callback)`.
pub fn traverse<F>(arena: &Arena<Object3D>, root: ObjectHandle, mut callback: F)
where
    F: FnMut(&Object3D),
{
    let mut stack = vec![root];
    while let Some(handle) = stack.pop() {
        let Some(object) = arena.get(index_of(handle)) else {
            continue;
        };
        callback(object);
        for &child in object.children.iter().rev() {
            stack.push(child);
        }
    }
}

/// Like [`traverse`], but skips invisible objects and their entire subtrees.
///
/// Upstream `traverseVisible(callback)`.
pub fn traverse_visible<F>(arena: &Arena<Object3D>, root: ObjectHandle, mut callback: F)
where
    F: FnMut(&Object3D),
{
    let mut stack = vec![root];
    while let Some(handle) = stack.pop() {
        let Some(object) = arena.get(index_of(handle)) else {
            continue;
        };
        if !object.visible {
            continue;
        }
        callback(object);
        for &child in object.children.iter().rev() {
            stack.push(child);
        }
    }
}

/// Visits every ancestor of `object`, nearest parent first, up to the root.
///
/// Upstream `traverseAncestors(callback)`.
pub fn traverse_ancestors<F>(arena: &Arena<Object3D>, object: ObjectHandle, mut callback: F)
where
    F: FnMut(&Object3D),
{
    let mut current = arena.get(index_of(object)).and_then(|object| object.parent);
    while let Some(handle) = current {
        let Some(parent) = arena.get(index_of(handle)) else {
            break;
        };
        callback(parent);
        current = parent.parent;
    }
}

/// Returns the first object in the subtree rooted at `root` whose `name`
/// matches, or `None`.
///
/// Upstream `getObjectByName(name)`.
pub fn get_object_by_name(
    arena: &Arena<Object3D>,
    root: ObjectHandle,
    name: &str,
) -> Option<ObjectHandle> {
    let mut stack = vec![root];
    while let Some(handle) = stack.pop() {
        let Some(object) = arena.get(index_of(handle)) else {
            continue;
        };
        if object.name == name {
            return Some(handle);
        }
        for &child in object.children.iter().rev() {
            stack.push(child);
        }
    }
    None
}

/// Returns every object in the subtree rooted at `root` whose `name` matches.
///
/// Upstream `getObjectsByProperty('name', name)`.
pub fn get_objects_by_name(
    arena: &Arena<Object3D>,
    root: ObjectHandle,
    name: &str,
) -> Vec<ObjectHandle> {
    let mut result = Vec::new();
    let mut stack = vec![root];
    while let Some(handle) = stack.pop() {
        let Some(object) = arena.get(index_of(handle)) else {
            continue;
        };
        if object.name == name {
            result.push(handle);
        }
        for &child in object.children.iter().rev() {
            stack.push(child);
        }
    }
    result
}

/// Returns the object in the subtree rooted at `root` whose dense arena index
/// equals `id`, or `None`.
///
/// `Object3D` has no `id` field in the frozen contract, so the arena index is
/// used as the identity. Upstream `getObjectById(id)`.
pub fn get_object_by_id(
    arena: &Arena<Object3D>,
    root: ObjectHandle,
    id: u32,
) -> Option<ObjectHandle> {
    let mut stack = vec![root];
    while let Some(handle) = stack.pop() {
        if handle.get().index() == id as usize {
            return Some(handle);
        }
        let Some(object) = arena.get(index_of(handle)) else {
            continue;
        };
        for &child in object.children.iter().rev() {
            stack.push(child);
        }
    }
    None
}

/// Updates the world matrix of `root` and all descendants.
///
/// When `matrix_auto_update` is set, the local matrix is recomposed first.
/// When `matrix_world_needs_update` or `force` is set, `matrix_world` is
/// recomputed from the parent's world matrix and `force` is propagated to all
/// descendants (exactly like upstream). Iterative, so deep hierarchies are
/// safe.
///
/// Upstream `updateMatrixWorld(force)`.
pub fn update_matrix_world(arena: &mut Arena<Object3D>, root: ObjectHandle, force: bool) {
    let mut stack: Vec<(ObjectHandle, bool)> = vec![(root, force)];
    while let Some((handle, mut force)) = stack.pop() {
        let parent_world = arena
            .get(index_of(handle))
            .and_then(|object| object.parent)
            .and_then(|parent| {
                arena
                    .get(index_of(parent))
                    .map(|parent| parent.matrix_world)
            });

        {
            let Some(object) = arena.get_mut(index_of(handle)) else {
                continue;
            };
            if object.matrix_auto_update {
                object.update_matrix();
            }
            if object.matrix_world_needs_update || force {
                // NOTE: upstream gates this on `matrixWorldAutoUpdate`, but the
                // frozen contract (§3.1) does not expose that flag, so the
                // world matrix is always recomputed here.
                let local = object.matrix;
                if let Some(parent_world) = parent_world {
                    object.matrix_world.multiply_matrices(&parent_world, &local);
                } else {
                    object.matrix_world = local;
                }
                object.matrix_world_needs_update = false;
                force = true;
            }
        }

        if let Some(object) = arena.get(index_of(handle)) {
            for &child in object.children.iter().rev() {
                stack.push((child, force));
            }
        }
    }
}

/// Updates the world matrix of `object` with fine-grained control over
/// ancestor and descendant updates. Returns `true` when the world matrix was
/// recomputed.
///
/// Upstream `updateWorldMatrix(updateParents, updateChildren, force)`.
pub fn update_world_matrix(
    arena: &mut Arena<Object3D>,
    object: ObjectHandle,
    update_parents: bool,
    update_children: bool,
    force: bool,
) -> bool {
    // Collect ancestors nearest-first, then process root → self so parents are
    // always up to date before their children.
    let mut ancestors: Vec<ObjectHandle> = Vec::new();
    if update_parents {
        let mut current = arena.get(index_of(object)).and_then(|object| object.parent);
        while let Some(handle) = current {
            ancestors.push(handle);
            current = arena.get(index_of(handle)).and_then(|object| object.parent);
        }
    }

    let mut force = force;
    for &handle in ancestors.iter().rev() {
        if update_node_world(arena, handle, force) {
            force = true;
        }
    }

    let self_force = update_node_world(arena, object, force);

    if update_children {
        let mut stack: Vec<(ObjectHandle, bool)> = Vec::new();
        if let Some(object) = arena.get(index_of(object)) {
            for &child in object.children.iter().rev() {
                stack.push((child, self_force));
            }
        }
        while let Some((handle, child_force)) = stack.pop() {
            let next_force = update_node_world(arena, handle, child_force);
            if let Some(object) = arena.get(index_of(handle)) {
                for &child in object.children.iter().rev() {
                    stack.push((child, next_force));
                }
            }
        }
    }

    self_force
}

/// Recomputes one node's world matrix; returns the propagated `force` value.
fn update_node_world(arena: &mut Arena<Object3D>, handle: ObjectHandle, force: bool) -> bool {
    let parent_world = arena
        .get(index_of(handle))
        .and_then(|object| object.parent)
        .and_then(|parent| {
            arena
                .get(index_of(parent))
                .map(|parent| parent.matrix_world)
        });

    let mut force = force;
    if let Some(object) = arena.get_mut(index_of(handle)) {
        if object.matrix_auto_update {
            object.update_matrix();
        }
        if object.matrix_world_needs_update || force {
            // NOTE: upstream gates this on `matrixWorldAutoUpdate`, but the
            // frozen contract (§3.1) does not expose that flag, so the world
            // matrix is always recomputed here.
            let local = object.matrix;
            if let Some(parent_world) = parent_world {
                object.matrix_world.multiply_matrices(&parent_world, &local);
            } else {
                object.matrix_world = local;
            }
            object.matrix_world_needs_update = false;
            force = true;
        }
    }
    force
}

/// Updates the world matrix of `object` (and its parents) and writes its world
/// position into `target`.
pub fn get_world_position(arena: &mut Arena<Object3D>, object: ObjectHandle, target: &mut Vector3) {
    let _ = update_world_matrix(arena, object, true, false, false);
    if let Some(object) = arena.get(index_of(object)) {
        *target = target.set_from_matrix_position(&object.matrix_world);
    }
}

/// Updates the world matrix of `object` (and its parents) and writes its world
/// quaternion into `target`.
pub fn get_world_quaternion(
    arena: &mut Arena<Object3D>,
    object: ObjectHandle,
    target: &mut Quaternion,
) {
    let _ = update_world_matrix(arena, object, true, false, false);
    if let Some(object) = arena.get(index_of(object)) {
        object.get_world_quaternion(target);
    }
}

/// Updates the world matrix of `object` (and its parents) and writes its world
/// scale into `target`.
pub fn get_world_scale(arena: &mut Arena<Object3D>, object: ObjectHandle, target: &mut Vector3) {
    let _ = update_world_matrix(arena, object, true, false, false);
    if let Some(object) = arena.get(index_of(object)) {
        object.get_world_scale(target);
    }
}

/// Updates the world matrix of `object` (and its parents) and writes its world
/// look direction into `target`.
pub fn get_world_direction(
    arena: &mut Arena<Object3D>,
    object: ObjectHandle,
    target: &mut Vector3,
) {
    let _ = update_world_matrix(arena, object, true, false, false);
    if let Some(object) = arena.get(index_of(object)) {
        object.get_world_direction(target);
    }
}

/// Converts `vector` from local to world space, updating the world matrix first.
pub fn local_to_world(arena: &mut Arena<Object3D>, object: ObjectHandle, vector: &mut Vector3) {
    let _ = update_world_matrix(arena, object, true, false, false);
    if let Some(object) = arena.get(index_of(object)) {
        *vector = vector.apply_matrix4(&object.matrix_world);
    }
}

/// Converts `vector` from world to local space, updating the world matrix first.
pub fn world_to_local(arena: &mut Arena<Object3D>, object: ObjectHandle, vector: &mut Vector3) {
    let _ = update_world_matrix(arena, object, true, false, false);
    if let Some(object) = arena.get(index_of(object)) {
        let mut m = object.matrix_world;
        m.invert();
        *vector = vector.apply_matrix4(&m);
    }
}

/// Rotates `object` to face `target` in world space, updating the world matrix
/// first. Cameras and lights look down `-Z`.
pub fn look_at(arena: &mut Arena<Object3D>, object: ObjectHandle, target: Vector3) {
    let _ = update_world_matrix(arena, object, true, false, false);

    let parent_world = arena
        .get(index_of(object))
        .and_then(|object| object.parent)
        .and_then(|parent| {
            arena
                .get(index_of(parent))
                .map(|parent| parent.matrix_world)
        });
    let (position, up, camera_like) = {
        let Some(object) = arena.get(index_of(object)) else {
            return;
        };
        let position = Vector3::new(0.0, 0.0, 0.0).set_from_matrix_position(&object.matrix_world);
        (
            position,
            object.up,
            matches!(object.kind, ObjectKind::Camera(_) | ObjectKind::Light(_)),
        )
    };

    let m = if camera_like {
        Matrix4::make_look_at(&position, &target, &up)
    } else {
        Matrix4::make_look_at(&target, &position, &up)
    };
    let mut quaternion = Quaternion::identity();
    quaternion.set_from_rotation_matrix(&m);

    if let Some(parent_world) = parent_world {
        let mut rotation = Matrix4::identity();
        rotation.extract_rotation(&parent_world);
        let mut parent_quaternion = Quaternion::identity();
        parent_quaternion.set_from_rotation_matrix(&rotation);
        parent_quaternion.invert();
        quaternion.premultiply(&parent_quaternion);
    }

    if let Some(object) = arena.get_mut(index_of(object)) {
        object.quaternion = quaternion;
    }
}

/// Clones the subtree rooted at `root` into the same arena and returns the
/// handle of the clone. When `recursive` is `false` only the root node is
/// cloned.
///
/// The clone has no parent. Event listeners are not copied (upstream parity).
pub fn clone_subtree(
    arena: &mut Arena<Object3D>,
    root: ObjectHandle,
    recursive: bool,
) -> Option<ObjectHandle> {
    let mut clone = {
        let source = arena.get(index_of(root))?;
        source.clone()
    };
    clone.parent = None;
    let clone_handle = insert_object(arena, clone);

    if recursive {
        let mut stack: Vec<(ObjectHandle, ObjectHandle)> = Vec::new();
        {
            let source = arena.get(index_of(root))?;
            // Push in reverse so the LIFO stack pops children in insertion
            // order, preserving `children` ordering in the clone.
            for &child in source.children.iter().rev() {
                stack.push((child, clone_handle));
            }
        }
        while let Some((source_handle, parent_clone)) = stack.pop() {
            let mut child_clone = {
                let source = arena.get(index_of(source_handle))?;
                source.clone()
            };
            child_clone.parent = Some(parent_clone);
            let child_clone_handle = insert_object(arena, child_clone);
            {
                let Some(parent) = arena.get_mut(index_of(parent_clone)) else {
                    continue;
                };
                parent.children.push(child_clone_handle);
            }
            {
                let source = arena.get(index_of(source_handle))?;
                for &child in source.children.iter().rev() {
                    stack.push((child, child_clone_handle));
                }
            }
        }
    }

    Some(clone_handle)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Handle;
    use three_math::EulerOrder;

    fn insert(arena: &mut Arena<Object3D>, object: Object3D) -> ObjectHandle {
        ObjectHandle::from_handle(arena.insert_handle(object))
    }

    fn approx_eq(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-6
    }

    fn vector_approx_eq(a: Vector3, b: Vector3) -> bool {
        approx_eq(a.x, b.x) && approx_eq(a.y, b.y) && approx_eq(a.z, b.z)
    }

    fn quaternion_approx_eq(a: Quaternion, b: Quaternion) -> bool {
        approx_eq(a.x, b.x) && approx_eq(a.y, b.y) && approx_eq(a.z, b.z) && approx_eq(a.w, b.w)
    }

    #[test]
    fn object3d_default_values() {
        let object = Object3D::new();
        assert_eq!(object.name, "");
        assert_eq!(object.parent, None);
        assert!(object.children.is_empty());
        assert_eq!(object.position, Vector3::new(0.0, 0.0, 0.0));
        assert_eq!(object.quaternion, Quaternion::identity());
        assert_eq!(object.scale, Vector3::new(1.0, 1.0, 1.0));
        assert_eq!(object.matrix, Matrix4::identity());
        assert_eq!(object.matrix_world, Matrix4::identity());
        assert!(object.matrix_auto_update);
        assert!(!object.matrix_world_needs_update);
        assert!(object.visible);
        assert_eq!(object.layers, Layers::ALL);
        assert_eq!(object.render_order, 0);
        assert!(object.frustum_culled);
        assert_eq!(object.up, Vector3::UNIT_Y);
        assert_eq!(object.kind, ObjectKind::Other);

        let default = Object3D::default();
        assert_eq!(default, object);

        let named = Object3D::with_name("cube");
        assert_eq!(named.name, "cube");
        let grouped = Object3D::with_kind(ObjectKind::Group);
        assert_eq!(grouped.kind, ObjectKind::Group);
    }

    #[test]
    fn object3d_add_child_remove_child() {
        let mut arena = Arena::new();
        let parent = insert(&mut arena, Object3D::new());
        let child = insert(&mut arena, Object3D::new());
        let grandchild = insert(&mut arena, Object3D::new());
        let other = insert(&mut arena, Object3D::new());

        // Event bookkeeping: the closures assert the event shape when they fire.
        {
            let parent_object = arena.get_mut(index_of(parent)).unwrap();
            let id = parent_object.add_event_listener("childadded", |event| {
                assert!(event.is("childadded"));
                assert!(event.child.is_some());
            });
            assert!(parent_object.has_event_listener("childadded", id));
        }
        {
            let child_object = arena.get_mut(index_of(child)).unwrap();
            let _ = child_object.add_event_listener("added", |event| {
                assert!(event.is("added"));
            });
            let _ = child_object.add_event_listener("removed", |event| {
                assert!(event.is("removed"));
            });
        }

        assert!(add(&mut arena, parent, child));
        assert_eq!(arena.get(index_of(child)).unwrap().parent, Some(parent));
        assert_eq!(arena.get(index_of(parent)).unwrap().children, vec![child]);

        assert!(add(&mut arena, child, grandchild));
        assert_eq!(arena.get(index_of(grandchild)).unwrap().parent, Some(child));

        // Adding to a new parent detaches from the old one first.
        assert!(add(&mut arena, other, child));
        assert_eq!(arena.get(index_of(child)).unwrap().parent, Some(other));
        assert!(arena.get(index_of(parent)).unwrap().children.is_empty());
        assert_eq!(arena.get(index_of(other)).unwrap().children, vec![child]);

        // Remove reverses the operation.
        assert!(remove(&mut arena, other, child));
        assert_eq!(arena.get(index_of(child)).unwrap().parent, None);
        assert!(arena.get(index_of(other)).unwrap().children.is_empty());
        // Removing a non-child is a no-op.
        assert!(!remove(&mut arena, other, child));
        // Adding an object to itself is rejected.
        assert!(!add(&mut arena, child, child));

        // remove_from_parent.
        assert!(add(&mut arena, parent, child));
        assert!(remove_from_parent(&mut arena, child));
        assert_eq!(arena.get(index_of(child)).unwrap().parent, None);
        assert!(!remove_from_parent(&mut arena, child));

        // clear removes every child.
        assert!(add(&mut arena, parent, child));
        assert!(add(&mut arena, parent, grandchild));
        assert_eq!(clear(&mut arena, parent), 2);
        assert!(arena.get(index_of(parent)).unwrap().children.is_empty());
        assert_eq!(clear(&mut arena, parent), 0);
    }

    #[test]
    fn object3d_add_dispatches_events() {
        let mut arena = Arena::new();
        let parent = insert(&mut arena, Object3D::new());
        let child = insert(&mut arena, Object3D::new());

        let added = std::sync::Arc::new(std::sync::Mutex::new(Vec::<ObjectHandle>::new()));
        let child_added = std::sync::Arc::new(std::sync::Mutex::new(Vec::<ObjectHandle>::new()));
        let removed = std::sync::Arc::new(std::sync::Mutex::new(Vec::<ObjectHandle>::new()));
        let child_removed = std::sync::Arc::new(std::sync::Mutex::new(Vec::<ObjectHandle>::new()));

        {
            let added = std::sync::Arc::clone(&added);
            let child_added = std::sync::Arc::clone(&child_added);
            let removed = std::sync::Arc::clone(&removed);
            let child_removed = std::sync::Arc::clone(&child_removed);
            let parent_object = arena.get_mut(index_of(parent)).unwrap();
            let _ = parent_object.add_event_listener("childadded", move |event| {
                child_added.lock().unwrap().push(event.child.unwrap());
            });
            let _ = parent_object.add_event_listener("childremoved", move |event| {
                child_removed.lock().unwrap().push(event.child.unwrap());
            });
            let child_object = arena.get_mut(index_of(child)).unwrap();
            let _ = child_object.add_event_listener("added", move |event| {
                added.lock().unwrap().push(event.target.unwrap());
            });
            let _ = child_object.add_event_listener("removed", move |event| {
                removed.lock().unwrap().push(event.target.unwrap());
            });
        }

        assert!(add(&mut arena, parent, child));
        assert_eq!(*added.lock().unwrap(), vec![child]);
        assert_eq!(*child_added.lock().unwrap(), vec![child]);

        assert!(remove(&mut arena, parent, child));
        assert_eq!(*removed.lock().unwrap(), vec![child]);
        assert_eq!(*child_removed.lock().unwrap(), vec![child]);
    }

    #[test]
    fn object3d_traverse() {
        let mut arena = Arena::new();
        let root = insert(&mut arena, Object3D::with_name("root"));
        let a = insert(&mut arena, Object3D::with_name("a"));
        let b = insert(&mut arena, Object3D::with_name("b"));
        let a1 = insert(&mut arena, Object3D::with_name("a1"));
        let _ = add(&mut arena, root, a);
        let _ = add(&mut arena, root, b);
        let _ = add(&mut arena, a, a1);

        let mut visited = Vec::new();
        traverse(&arena, root, |object| {
            visited.push(object.name.clone());
        });
        assert_eq!(visited, vec!["root", "a", "a1", "b"]);

        // traverse_ancestors: nearest parent first.
        let mut ancestors = Vec::new();
        traverse_ancestors(&arena, a1, |object| {
            ancestors.push(object.name.clone());
        });
        assert_eq!(ancestors, vec!["a", "root"]);

        // get_object_by_name / get_objects_by_name / get_object_by_id.
        assert_eq!(get_object_by_name(&arena, root, "a1"), Some(a1));
        assert_eq!(get_object_by_name(&arena, root, "missing"), None);
        let mut named_a = get_objects_by_name(&arena, root, "a");
        assert_eq!(named_a, vec![a]);
        named_a.clear();
        assert_eq!(get_object_by_id(&arena, root, index_of(b)), Some(b));
        assert_eq!(get_object_by_id(&arena, root, 9999), None);
    }

    #[test]
    fn object3d_traverse_visible() {
        let mut arena = Arena::new();
        let root = insert(&mut arena, Object3D::with_name("root"));
        let a = insert(&mut arena, Object3D::with_name("a"));
        let b = insert(&mut arena, Object3D::with_name("b"));
        let a1 = insert(&mut arena, Object3D::with_name("a1"));
        let _ = add(&mut arena, root, a);
        let _ = add(&mut arena, root, b);
        let _ = add(&mut arena, a, a1);

        arena.get_mut(index_of(a)).unwrap().visible = false;

        let mut visited = Vec::new();
        traverse_visible(&arena, root, |object| {
            visited.push(object.name.clone());
        });
        assert_eq!(visited, vec!["root", "b"]);

        // An invisible root visits nothing.
        arena.get_mut(index_of(root)).unwrap().visible = false;
        let mut visited = Vec::new();
        traverse_visible(&arena, root, |object| {
            visited.push(object.name.clone());
        });
        assert!(visited.is_empty());
    }

    #[test]
    fn object3d_update_matrix() {
        let mut object = Object3D::new();

        // Translation + non-uniform scale, identity rotation.
        object.position = Vector3::new(1.0, 2.0, 3.0);
        object.scale = Vector3::new(2.0, 3.0, 4.0);
        object.update_matrix();
        let e = &object.matrix.elements;
        assert!(approx_eq(e[0], 2.0));
        assert!(approx_eq(e[5], 3.0));
        assert!(approx_eq(e[10], 4.0));
        assert!(approx_eq(e[12], 1.0));
        assert!(approx_eq(e[13], 2.0));
        assert!(approx_eq(e[14], 3.0));
        assert!(object.matrix_world_needs_update);

        // 90° Z rotation: column 0 = (0, 1, 0), column 1 = (-1, 0, 0).
        let mut object = Object3D::new();
        let mut q = Quaternion::identity();
        q.set_from_axis_angle(&Vector3::UNIT_Z, std::f32::consts::FRAC_PI_2);
        object.quaternion = q;
        object.update_matrix();
        let e = &object.matrix.elements;
        assert!(approx_eq(e[0], 0.0));
        assert!(approx_eq(e[1], 1.0));
        assert!(approx_eq(e[4], -1.0));
        assert!(approx_eq(e[5], 0.0));
        assert!(approx_eq(e[10], 1.0));

        // Compose parity: matrix == Matrix4::compose(position, quaternion, scale).
        let expected = Matrix4::compose(&object.position, &object.quaternion, &object.scale);
        assert_eq!(object.matrix, expected);
    }

    #[test]
    fn object3d_update_matrix_world() {
        let mut arena = Arena::new();
        let root = insert(&mut arena, Object3D::new());
        let child = insert(&mut arena, Object3D::new());
        let grandchild = insert(&mut arena, Object3D::new());

        arena.get_mut(index_of(root)).unwrap().position = Vector3::new(1.0, 0.0, 0.0);
        arena.get_mut(index_of(child)).unwrap().position = Vector3::new(0.0, 2.0, 0.0);
        arena.get_mut(index_of(grandchild)).unwrap().position = Vector3::new(0.0, 0.0, 3.0);
        let _ = add(&mut arena, root, child);
        let _ = add(&mut arena, child, grandchild);

        update_matrix_world(&mut arena, root, false);

        let mut position = Vector3::new(0.0, 0.0, 0.0);
        get_world_position(&mut arena, root, &mut position);
        assert_eq!(position, Vector3::new(1.0, 0.0, 0.0));
        get_world_position(&mut arena, child, &mut position);
        assert_eq!(position, Vector3::new(1.0, 2.0, 0.0));
        get_world_position(&mut arena, grandchild, &mut position);
        assert_eq!(position, Vector3::new(1.0, 2.0, 3.0));

        // All needs-update flags were cleared.
        assert!(!arena.get(index_of(root)).unwrap().matrix_world_needs_update);
        assert!(
            !arena
                .get(index_of(child))
                .unwrap()
                .matrix_world_needs_update
        );
        assert!(
            !arena
                .get(index_of(grandchild))
                .unwrap()
                .matrix_world_needs_update
        );

        // Moving a descendant and re-updating from the root propagates.
        arena.get_mut(index_of(grandchild)).unwrap().position = Vector3::new(0.0, 0.0, 6.0);
        update_matrix_world(&mut arena, root, false);
        get_world_position(&mut arena, grandchild, &mut position);
        assert_eq!(position, Vector3::new(1.0, 2.0, 6.0));

        // force = true recomputes even when nothing is flagged.
        arena.get_mut(index_of(root)).unwrap().matrix_auto_update = false;
        arena.get_mut(index_of(root)).unwrap().matrix = Matrix4::identity();
        update_matrix_world(&mut arena, root, true);
        get_world_position(&mut arena, root, &mut position);
        assert_eq!(position, Vector3::new(0.0, 0.0, 0.0));
    }

    #[test]
    fn object3d_update_world_matrix_partial() {
        let mut arena = Arena::new();
        let root = insert(&mut arena, Object3D::new());
        let child = insert(&mut arena, Object3D::new());
        let grandchild = insert(&mut arena, Object3D::new());
        arena.get_mut(index_of(root)).unwrap().position = Vector3::new(1.0, 0.0, 0.0);
        arena.get_mut(index_of(child)).unwrap().position = Vector3::new(0.0, 2.0, 0.0);
        arena.get_mut(index_of(grandchild)).unwrap().position = Vector3::new(0.0, 0.0, 3.0);
        let _ = add(&mut arena, root, child);
        let _ = add(&mut arena, child, grandchild);

        // update_parents = true, update_children = false: only ancestors + self.
        assert!(update_world_matrix(
            &mut arena, grandchild, true, false, false
        ));
        let mut position = Vector3::new(0.0, 0.0, 0.0);
        get_world_position(&mut arena, grandchild, &mut position);
        assert_eq!(position, Vector3::new(1.0, 2.0, 3.0));

        // update_children = true, update_parents = false.
        assert!(update_world_matrix(&mut arena, root, false, true, false));
        get_world_position(&mut arena, child, &mut position);
        assert_eq!(position, Vector3::new(1.0, 2.0, 0.0));
    }

    #[test]
    fn object3d_look_at() {
        // Non-camera at the origin looking at (0, 0, -1): +Z points at the
        // target, i.e. a 180° rotation around Y.
        let mut object = Object3D::new();
        object.look_at(Vector3::new(0.0, 0.0, -1.0), None);
        let expected = {
            let mut q = Quaternion::identity();
            q.set_from_axis_angle(&Vector3::UNIT_Y, std::f32::consts::PI);
            q
        };
        assert!(quaternion_approx_eq(object.quaternion, expected));

        // Camera at the origin looking at (0, 0, -1): identity, because a
        // camera looks down -Z by default.
        let camera_handle = CameraHandle::from_handle(Handle::new(0, 0));
        let mut camera = Object3D::with_kind(ObjectKind::Camera(camera_handle));
        camera.look_at(Vector3::new(0.0, 0.0, -1.0), None);
        assert!(quaternion_approx_eq(
            camera.quaternion,
            Quaternion::identity()
        ));

        // Non-camera offset from the origin: (0, 0, 5) looking at the origin.
        let mut object = Object3D::new();
        object.position = Vector3::new(0.0, 0.0, 5.0);
        object.update_matrix();
        object.matrix_world = object.matrix;
        object.look_at(Vector3::new(0.0, 0.0, 0.0), None);
        assert!(quaternion_approx_eq(object.quaternion, expected));

        // Light behaves like a camera.
        let light_handle = LightHandle::from_handle(Handle::new(0, 0));
        let mut light = Object3D::with_kind(ObjectKind::Light(light_handle));
        light.look_at(Vector3::new(0.0, 0.0, -1.0), None);
        assert!(quaternion_approx_eq(
            light.quaternion,
            Quaternion::identity()
        ));
    }

    #[test]
    fn object3d_look_at_graph() {
        let mut arena = Arena::new();
        let root = insert(&mut arena, Object3D::new());
        let child = insert(&mut arena, Object3D::new());
        arena.get_mut(index_of(root)).unwrap().position = Vector3::new(0.0, 0.0, 5.0);
        let _ = add(&mut arena, root, child);
        update_matrix_world(&mut arena, root, false);

        look_at(&mut arena, child, Vector3::new(0.0, 0.0, 0.0));
        let mut expected = Quaternion::identity();
        expected.set_from_axis_angle(&Vector3::UNIT_Y, std::f32::consts::PI);
        assert!(quaternion_approx_eq(
            arena.get(index_of(child)).unwrap().quaternion,
            expected
        ));
    }

    #[test]
    fn object3d_translate_rotate_scale() {
        let mut object = Object3D::new();
        object.translate_x(1.0);
        object.translate_y(2.0);
        object.translate_z(3.0);
        assert_eq!(object.position, Vector3::new(1.0, 2.0, 3.0));

        // translate_on_axis in local space: rotate 90° around Z, then translate
        // along local X by 1 → world (0, 1, 0).
        let mut object = Object3D::new();
        object.rotate_z(std::f32::consts::FRAC_PI_2);
        object.translate_x(1.0);
        assert!(vector_approx_eq(
            object.position,
            Vector3::new(0.0, 1.0, 0.0)
        ));

        // rotate_on_axis is local (post-multiply), rotate_on_world_axis is
        // world (pre-multiply).
        let mut local = Object3D::new();
        local.rotate_on_axis(&Vector3::UNIT_Z, std::f32::consts::FRAC_PI_2);
        let mut world = Object3D::new();
        world.rotate_on_world_axis(&Vector3::UNIT_Z, std::f32::consts::FRAC_PI_2);
        assert!(quaternion_approx_eq(local.quaternion, world.quaternion));

        // rotateX / rotateY / rotateZ compose.
        let mut object = Object3D::new();
        object.rotate_x(std::f32::consts::FRAC_PI_2);
        object.rotate_y(std::f32::consts::FRAC_PI_2);
        object.rotate_z(std::f32::consts::FRAC_PI_2);
        let mut expected = Quaternion::identity();
        expected.set_from_axis_angle(&Vector3::UNIT_Z, std::f32::consts::FRAC_PI_2);
        let mut qx = Quaternion::identity();
        qx.set_from_axis_angle(&Vector3::UNIT_X, std::f32::consts::FRAC_PI_2);
        let mut qy = Quaternion::identity();
        qy.set_from_axis_angle(&Vector3::UNIT_Y, std::f32::consts::FRAC_PI_2);
        // rotateX then rotateY then rotateZ == qx * qy * qz (local rotations
        // post-multiply, mirroring `quaternion.multiply(q)`).
        let mut qxy = Quaternion::identity();
        qxy.multiply_quaternions(&qx, &qy);
        let mut qxyz = Quaternion::identity();
        qxyz.multiply_quaternions(&qxy, &expected);
        assert!(quaternion_approx_eq(object.quaternion, qxyz));

        // Scale helpers.
        object.set_scale(2.0, 3.0, 4.0);
        assert_eq!(object.scale, Vector3::new(2.0, 3.0, 4.0));
        object.multiply_scale(2.0, 2.0, 2.0);
        assert_eq!(object.scale, Vector3::new(4.0, 6.0, 8.0));
    }

    #[test]
    fn object3d_get_world_position_direction_scale() {
        let mut arena = Arena::new();
        let root = insert(&mut arena, Object3D::new());
        let child = insert(&mut arena, Object3D::new());
        arena.get_mut(index_of(root)).unwrap().position = Vector3::new(1.0, 2.0, 3.0);
        arena.get_mut(index_of(root)).unwrap().scale = Vector3::new(2.0, 2.0, 2.0);
        arena.get_mut(index_of(child)).unwrap().position = Vector3::new(0.0, 1.0, 0.0);
        let _ = add(&mut arena, root, child);

        update_matrix_world(&mut arena, root, false);

        let mut position = Vector3::new(0.0, 0.0, 0.0);
        get_world_position(&mut arena, child, &mut position);
        assert_eq!(position, Vector3::new(1.0, 4.0, 3.0));

        let mut scale = Vector3::new(0.0, 0.0, 0.0);
        get_world_scale(&mut arena, child, &mut scale);
        assert_eq!(scale, Vector3::new(2.0, 2.0, 2.0));

        let mut direction = Vector3::new(0.0, 0.0, 0.0);
        get_world_direction(&mut arena, child, &mut direction);
        assert!(vector_approx_eq(direction, Vector3::new(0.0, 0.0, 1.0)));

        // World quaternion of an unrotated hierarchy is identity.
        let mut quaternion = Quaternion::identity();
        get_world_quaternion(&mut arena, child, &mut quaternion);
        assert!(quaternion_approx_eq(quaternion, Quaternion::identity()));

        // Local getters use matrix_world directly.
        let child_object = arena.get(index_of(child)).unwrap();
        let mut local_position = Vector3::new(0.0, 0.0, 0.0);
        child_object.get_world_position(&mut local_position);
        assert_eq!(local_position, Vector3::new(1.0, 4.0, 3.0));
    }

    #[test]
    fn object3d_local_to_world_world_to_local() {
        let mut arena = Arena::new();
        let root = insert(&mut arena, Object3D::new());
        arena.get_mut(index_of(root)).unwrap().position = Vector3::new(10.0, 20.0, 30.0);
        arena.get_mut(index_of(root)).unwrap().scale = Vector3::new(2.0, 2.0, 2.0);
        update_matrix_world(&mut arena, root, false);

        let original = Vector3::new(1.0, 2.0, 3.0);
        let mut vector = original;
        local_to_world(&mut arena, root, &mut vector);
        assert!(vector_approx_eq(vector, Vector3::new(12.0, 24.0, 36.0)));
        world_to_local(&mut arena, root, &mut vector);
        assert!(vector_approx_eq(vector, original));

        // Local methods on the node itself.
        let object = arena.get(index_of(root)).unwrap();
        let mut vector = original;
        object.local_to_world(&mut vector);
        assert!(vector_approx_eq(vector, Vector3::new(12.0, 24.0, 36.0)));
        object.world_to_local(&mut vector);
        assert!(vector_approx_eq(vector, original));
    }

    #[test]
    fn object3d_equals() {
        let a = Object3D::new();
        let b = Object3D::new();
        assert!(a.equals(&b));
        assert_eq!(a, b);

        let mut c = Object3D::new();
        c.name = "changed".to_string();
        assert!(!a.equals(&c));

        let mut c = Object3D::new();
        c.position = Vector3::new(1.0, 0.0, 0.0);
        assert!(!a.equals(&c));

        let mut c = Object3D::new();
        c.kind = ObjectKind::Group;
        assert!(!a.equals(&c));

        let mut c = Object3D::new();
        c.layers = Layers { mask: 0 };
        assert!(!a.equals(&c));
    }

    #[test]
    fn object3d_clone() {
        let mut source = Object3D::new();
        source.name = "source".to_string();
        source.position = Vector3::new(1.0, 2.0, 3.0);
        source.quaternion = {
            let mut q = Quaternion::identity();
            q.set_from_axis_angle(&Vector3::UNIT_Y, 0.5);
            q
        };
        source.scale = Vector3::new(2.0, 3.0, 4.0);
        source.matrix = Matrix4::compose(
            &Vector3::new(1.0, 2.0, 3.0),
            &Quaternion::identity(),
            &Vector3::ONE,
        );
        source.matrix_world = Matrix4::compose(
            &Vector3::new(4.0, 5.0, 6.0),
            &Quaternion::identity(),
            &Vector3::ONE,
        );
        source.matrix_auto_update = false;
        source.matrix_world_needs_update = true;
        source.visible = false;
        source.layers = Layers { mask: 0b101 };
        source.render_order = 7;
        source.frustum_culled = false;
        source.up = Vector3::new(0.0, 0.0, 1.0);
        source.kind = ObjectKind::Group;

        let clone = source.clone();
        assert_eq!(source, clone);
        assert_eq!(clone.parent, None);
        assert!(clone.children.is_empty());

        // Cloning is non-recursive: a standalone node cannot reach children.
        let clone_with = source.clone_with(true);
        assert_eq!(source, clone_with);
        let clone_without = source.clone_with(false);
        assert_eq!(source, clone_without);

        // copy_from copies every data field.
        let mut copied = Object3D::new();
        copied.copy_from(&source, false);
        assert_eq!(source, copied);
        let mut copied_alias = Object3D::new();
        copied_alias.copy(&source, true);
        assert_eq!(source, copied_alias);

        // Event listeners are not copied.
        let mut source_with_listener = Object3D::new();
        let _ = source_with_listener.add_event_listener("dispose", |_event| {});
        let clone = source_with_listener.clone();
        assert!(!clone.has_event_listener("dispose", ListenerId(0)));
    }

    #[test]
    fn object3d_clone_subtree() {
        let mut arena = Arena::new();
        let root = insert(&mut arena, Object3D::with_name("root"));
        let a = insert(&mut arena, Object3D::with_name("a"));
        let b = insert(&mut arena, Object3D::with_name("b"));
        let a1 = insert(&mut arena, Object3D::with_name("a1"));
        let _ = add(&mut arena, root, a);
        let _ = add(&mut arena, root, b);
        let _ = add(&mut arena, a, a1);
        arena.get_mut(index_of(a)).unwrap().position = Vector3::new(5.0, 0.0, 0.0);

        let clone = clone_subtree(&mut arena, root, true).unwrap();
        assert_eq!(arena.get(index_of(clone)).unwrap().parent, None);
        assert_eq!(arena.get(index_of(clone)).unwrap().name, "root");
        assert_eq!(arena.get(index_of(clone)).unwrap().children.len(), 2);

        let cloned_a = arena.get(index_of(clone)).unwrap().children[0];
        let cloned_b = arena.get(index_of(clone)).unwrap().children[1];
        assert_eq!(arena.get(index_of(cloned_a)).unwrap().name, "a");
        assert_eq!(arena.get(index_of(cloned_b)).unwrap().name, "b");
        assert_eq!(
            arena.get(index_of(cloned_a)).unwrap().position,
            Vector3::new(5.0, 0.0, 0.0)
        );
        assert_eq!(arena.get(index_of(cloned_a)).unwrap().children.len(), 1);
        let cloned_a1 = arena.get(index_of(cloned_a)).unwrap().children[0];
        assert_eq!(arena.get(index_of(cloned_a1)).unwrap().name, "a1");
        assert_eq!(
            arena.get(index_of(cloned_a1)).unwrap().parent,
            Some(cloned_a)
        );

        // Non-recursive clone only clones the root.
        let shallow = clone_subtree(&mut arena, root, false).unwrap();
        assert!(arena.get(index_of(shallow)).unwrap().children.is_empty());
    }

    #[test]
    fn object3d_attach_preserves_world_transform() {
        let mut arena = Arena::new();
        let root = insert(&mut arena, Object3D::new());
        let other = insert(&mut arena, Object3D::new());
        let child = insert(&mut arena, Object3D::new());
        arena.get_mut(index_of(other)).unwrap().position = Vector3::new(10.0, 0.0, 0.0);
        arena.get_mut(index_of(child)).unwrap().position = Vector3::new(1.0, 0.0, 0.0);
        let _ = add(&mut arena, other, child);
        update_matrix_world(&mut arena, root, false);

        let mut world_position = Vector3::new(0.0, 0.0, 0.0);
        get_world_position(&mut arena, child, &mut world_position);
        assert_eq!(world_position, Vector3::new(11.0, 0.0, 0.0));

        assert!(attach(&mut arena, root, child));
        assert_eq!(arena.get(index_of(child)).unwrap().parent, Some(root));
        assert_eq!(arena.get(index_of(root)).unwrap().children, vec![child]);
        assert!(arena.get(index_of(other)).unwrap().children.is_empty());

        // World transform is preserved.
        get_world_position(&mut arena, child, &mut world_position);
        assert!(vector_approx_eq(
            world_position,
            Vector3::new(11.0, 0.0, 0.0)
        ));
    }

    #[test]
    fn object3d_dispose_event() {
        let mut object = Object3D::new();
        let disposed = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counter = std::sync::Arc::clone(&disposed);
        let _ = object.add_event_listener("dispose", move |event| {
            assert!(event.is("dispose"));
            let _ = counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        });
        object.dispose();
        assert_eq!(disposed.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[test]
    fn object3d_setters() {
        let mut object = Object3D::new();
        object.set_position(1.0, 2.0, 3.0);
        assert_eq!(object.position, Vector3::new(1.0, 2.0, 3.0));
        let q = Quaternion::identity();
        object.set_quaternion(&q);
        assert_eq!(object.quaternion, q);
        object.set_scale(4.0, 5.0, 6.0);
        assert_eq!(object.scale, Vector3::new(4.0, 5.0, 6.0));
    }

    #[test]
    fn object3d_rotation_from_helpers() {
        let mut object = Object3D::new();

        let mut q = Quaternion::identity();
        q.set_from_axis_angle(&Vector3::UNIT_Y, 0.75);
        object.set_rotation_from_quaternion(&q);
        assert!(quaternion_approx_eq(object.quaternion, q));

        object.set_rotation_from_axis_angle(&Vector3::UNIT_X, 0.5);
        let mut expected = Quaternion::identity();
        expected.set_from_axis_angle(&Vector3::UNIT_X, 0.5);
        assert!(quaternion_approx_eq(object.quaternion, expected));

        let euler = Euler::new(0.0, 0.0, std::f32::consts::FRAC_PI_2, EulerOrder::XYZ);
        object.set_rotation_from_euler(&euler);
        let mut expected = Quaternion::identity();
        expected.set_from_axis_angle(&Vector3::UNIT_Z, std::f32::consts::FRAC_PI_2);
        assert!(quaternion_approx_eq(object.quaternion, expected));

        let rotation = Matrix4::compose(&Vector3::ZERO, &expected, &Vector3::ONE);
        object.set_rotation_from_matrix(&rotation);
        assert!(quaternion_approx_eq(object.quaternion, expected));
    }

    #[test]
    fn object3d_apply_matrix4_decomposes() {
        let mut object = Object3D::new();
        let translation = Matrix4::compose(
            &Vector3::new(1.0, 2.0, 3.0),
            &Quaternion::identity(),
            &Vector3::ONE,
        );
        object.apply_matrix4(&translation);
        assert!(vector_approx_eq(
            object.position,
            Vector3::new(1.0, 2.0, 3.0)
        ));
        assert!(quaternion_approx_eq(
            object.quaternion,
            Quaternion::identity()
        ));
        assert!(vector_approx_eq(object.scale, Vector3::new(1.0, 1.0, 1.0)));

        let scale = Matrix4::compose(
            &Vector3::ZERO,
            &Quaternion::identity(),
            &Vector3::new(2.0, 3.0, 4.0),
        );
        object.apply_matrix4(&scale);
        assert!(vector_approx_eq(object.scale, Vector3::new(2.0, 3.0, 4.0)));
    }

    #[test]
    fn object3d_apply_quaternion() {
        let mut object = Object3D::new();
        let mut q = Quaternion::identity();
        q.set_from_axis_angle(&Vector3::UNIT_Y, std::f32::consts::FRAC_PI_2);
        object.apply_quaternion(&q);
        assert!(quaternion_approx_eq(object.quaternion, q));
    }

    #[test]
    fn object3d_is_send_sync() {
        // The `EventDispatcher` mixin stores `Box<dyn Fn + Send + Sync>`, so
        // `Object3D` (and therefore `World`) stays `Send + Sync` for `rayon`.
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Object3D>();
        assert_send_sync::<ObjectKind>();
    }
}
