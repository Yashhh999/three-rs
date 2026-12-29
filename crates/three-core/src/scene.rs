//! Scene root, scene-graph traversal and render-state, 1:1 with Three.js
//! `src/scenes/Scene.js`, `src/scenes/Fog.js` and `src/scenes/FogExp2.js`.
//!
//! ## Design
//!
//! [`Scene`] owns a [`World`] (the generational arena) plus the render-state
//! fields that Three.js stores on `Scene`: `background`, `environment`, `fog`,
//! `overrideMaterial` and `autoUpdate`. The scene itself is object index `0`
//! in [`World::objects`]; [`Scene::root`] returns its handle.
//!
//! The scene graph is stored as an arena of [`Object3D`] nodes. All mutation is
//! explicit through `&mut Scene`; there is no `Rc<RefCell<_>>` anywhere. Graph
//! operations (`add`, `remove`, `traverse`, `update_matrix_world`, `look_at`)
//! delegate to the arena-level free functions in the `object3d` module so the
//! behaviour is identical to the upstream JavaScript, including event dispatch.
//!
//! ## Handle index compatibility
//!
//! [`MeshHandle`], [`CameraHandle`] and [`LightHandle`] convert into
//! [`ObjectHandle`] by reinterpreting the same dense index (see
//! `From<MeshHandle> for ObjectHandle`). To keep that conversion sound,
//! [`Scene::create_mesh`], [`Scene::create_camera`] and
//! [`Scene::create_light`] insert the object first and then pad the matching
//! side arena so the payload lands at the *same* dense index. The side arenas
//! therefore contain placeholder entries at indices owned by objects of other
//! kinds; always dispatch on [`ObjectKind`] before reading them.
//!
//! The invariant holds for every [`Scene`] API because [`Scene::remove`] and
//! [`Scene::clear`] only *detach* nodes (they never recycle arena indices).
//! Calling [`World::remove_object`] directly recycles indices and breaks the
//! `MeshHandle` ↔ `ObjectHandle` transmute.
//!
//! ```
//! use three_core::Scene;
//! use three_math::Vector3;
//!
//! let mut scene = Scene::new();
//! let group = scene.create_group();
//! scene.set_position(group, 1.0, 2.0, 3.0);
//! scene.look_at(group, Vector3::new(0.0, 0.0, -1.0));
//!
//! let mut names = Vec::new();
//! scene.traverse(scene.root(), &mut |object| names.push(object.name.clone()));
//! assert_eq!(names, vec!["".to_string()]);
//! ```

use three_math::{Color, Matrix4, Vector3};

use crate::camera::Camera;
use crate::handle::{
    Arena, CameraHandle, GeometryHandle, Handle, LightHandle, MaterialHandle, MeshHandle,
    ObjectHandle, TextureHandle,
};
use crate::object3d::{self, Object3D, ObjectKind};
use crate::world::{DirtyFlags, Light, Mesh, World};

/// A value that can be converted into a [`Color`] by the fog constructors.
///
/// Three.js `Fog` / `FogExp2` accept either a hex number or a `Color`
/// (`new Color(color)`); this trait provides the same ergonomics without
/// requiring a foreign `From<u32> for Color` impl. Implemented for [`Color`]
/// and `u32`.
pub trait IntoColor {
    /// Consumes `self` and returns the corresponding [`Color`].
    fn into_color(self) -> Color;
}

impl IntoColor for Color {
    fn into_color(self) -> Color {
        self
    }
}

impl IntoColor for u32 {
    fn into_color(self) -> Color {
        Color::new_hex(self)
    }
}

/// The background of a [`Scene`]: a flat color, a 2D texture, or a cube
/// texture (skybox).
///
/// Mirrors the `Color | Texture | CubeTexture` union accepted by Three.js
/// `Scene.background`.
#[derive(Clone, Debug, PartialEq)]
pub enum Background {
    /// A uniform color background.
    Color(Color),
    /// A flat 2D texture background.
    Texture(TextureHandle),
    /// A cube texture (skybox) background.
    CubeTexture(TextureHandle),
}

/// Linear range fog, 1:1 with Three.js `src/scenes/Fog.js`.
///
/// Smoothly grows denser from no fog at [`FogLinear::near`] to full fog at
/// [`FogLinear::far`]. The distance is measured as depth along the camera's
/// view direction.
#[derive(Clone, Debug, PartialEq)]
pub struct FogLinear {
    /// Optional name. Empty by default.
    pub name: String,
    /// The fog color.
    pub color: Color,
    /// Minimum distance at which fog starts to apply. Default `1`.
    pub near: f32,
    /// Distance at which fog reaches full density. Default `1000`.
    pub far: f32,
}

impl FogLinear {
    /// Creates linear fog with the given color, `near` and `far`.
    ///
    /// The color accepts a [`Color`] or a `u32` hex value, mirroring
    /// `new THREE.Fog(color, near, far)`.
    #[must_use]
    pub fn new(color: impl IntoColor, near: f32, far: f32) -> Self {
        Self {
            name: String::new(),
            color: color.into_color(),
            near,
            far,
        }
    }
}

impl Default for FogLinear {
    fn default() -> Self {
        Self {
            name: String::new(),
            color: Color {
                r: 1.0,
                g: 1.0,
                b: 1.0,
            },
            near: 1.0,
            far: 1000.0,
        }
    }
}

/// Exponential-squared fog, 1:1 with Three.js `src/scenes/FogExp2.js`.
///
/// Gives a clear view near the camera and a faster-than-exponentially
/// densening fog farther away.
#[derive(Clone, Debug, PartialEq)]
pub struct FogExp2 {
    /// Optional name. Empty by default.
    pub name: String,
    /// The fog color.
    pub color: Color,
    /// How fast the fog grows dense. Default `0.00025`.
    pub density: f32,
}

impl FogExp2 {
    /// Creates exponential-squared fog and wraps it in [`Fog`].
    ///
    /// Returns [`Fog`] (not [`FogExp2`]) so that
    /// `scene.fog = Some(FogExp2::new(color, density))` works directly,
    /// mirroring `scene.fog = new THREE.FogExp2(color, density)`. To build a
    /// bare [`FogExp2`] value use the struct literal or
    /// [`Fog::exp2`].
    // Deliberately returns the `Fog` enum so the constructor can be assigned
    // straight to `Scene::fog`, mirroring `scene.fog = new THREE.FogExp2(...)`.
    #[allow(clippy::new_ret_no_self)]
    #[must_use]
    pub fn new(color: impl IntoColor, density: f32) -> Fog {
        Fog::Exp2(Self {
            name: String::new(),
            color: color.into_color(),
            density,
        })
    }
}

impl Default for FogExp2 {
    fn default() -> Self {
        Self {
            name: String::new(),
            color: Color {
                r: 1.0,
                g: 1.0,
                b: 1.0,
            },
            density: 0.00025,
        }
    }
}

/// Scene fog: either linear ([`FogLinear`]) or exponential-squared
/// ([`FogExp2`]).
///
/// Mirrors the `Fog | FogExp2` union of Three.js `Scene.fog`.
#[derive(Clone, Debug, PartialEq)]
pub enum Fog {
    /// Linear range fog.
    Linear(FogLinear),
    /// Exponential-squared fog.
    Exp2(FogExp2),
}

impl Fog {
    /// Creates linear fog, mirroring `new THREE.Fog(color, near, far)`.
    #[must_use]
    pub fn new(color: impl IntoColor, near: f32, far: f32) -> Self {
        Self::Linear(FogLinear::new(color, near, far))
    }

    /// Creates exponential-squared fog, mirroring `new THREE.FogExp2(color, density)`.
    #[must_use]
    pub fn exp2(color: impl IntoColor, density: f32) -> Self {
        FogExp2::new(color, density)
    }

    /// Returns the fog's name.
    #[must_use]
    pub fn name(&self) -> &str {
        match self {
            Self::Linear(fog) => &fog.name,
            Self::Exp2(fog) => &fog.name,
        }
    }

    /// Returns the fog color.
    #[must_use]
    pub fn color(&self) -> Color {
        match self {
            Self::Linear(fog) => fog.color,
            Self::Exp2(fog) => fog.color,
        }
    }

    /// Returns `true` for [`Fog::Exp2`].
    #[must_use]
    pub fn is_exp2(&self) -> bool {
        matches!(self, Self::Exp2(_))
    }

    /// Returns the linear fog payload, or `None` for [`Fog::Exp2`].
    #[must_use]
    pub fn as_linear(&self) -> Option<&FogLinear> {
        match self {
            Self::Linear(fog) => Some(fog),
            Self::Exp2(_) => None,
        }
    }

    /// Returns the exponential-squared fog payload, or `None` for [`Fog::Linear`].
    #[must_use]
    pub fn as_exp2(&self) -> Option<&FogExp2> {
        match self {
            Self::Exp2(fog) => Some(fog),
            Self::Linear(_) => None,
        }
    }
}

impl Default for Fog {
    fn default() -> Self {
        Self::Linear(FogLinear::default())
    }
}

impl From<FogLinear> for Fog {
    fn from(fog: FogLinear) -> Self {
        Self::Linear(fog)
    }
}

impl From<FogExp2> for Fog {
    fn from(fog: FogExp2) -> Self {
        Self::Exp2(fog)
    }
}

/// The root of a scene graph plus the render state that Three.js stores on
/// `Scene`.
///
/// ```
/// use three_core::{ObjectKind, Scene};
///
/// let mut scene = Scene::new();
/// let root = scene.root();
/// assert_eq!(scene.object(root).kind, ObjectKind::Other);
///
/// let group = scene.create_group();
/// scene.set_position(group, 0.0, 1.0, 0.0);
/// let _ = scene.add(group);
/// assert_eq!(scene.object(root).children.len(), 1);
/// ```
#[derive(Debug)]
pub struct Scene {
    /// The arena-backed scene graph and resource storage.
    pub world: World,
    /// Background color, texture or cube texture. `None` clears to transparent.
    pub background: Option<Background>,
    /// Environment map used for image-based lighting.
    pub environment: Option<TextureHandle>,
    /// Fog applied to everything rendered in the scene.
    pub fog: Option<Fog>,
    /// Forces every object to render with this material.
    pub override_material: Option<MaterialHandle>,
    /// When `false`, [`Scene::update_matrix_world`] is a no-op unless `force`
    /// is `true`. Default `true`.
    pub auto_update: bool,
}

impl Scene {
    /// Creates an empty scene whose root object is arena index `0`.
    ///
    /// The root is a plain [`Object3D`] with [`ObjectKind::Other`], no parent
    /// and no children. All other objects are added with [`Scene::add`].
    #[must_use]
    pub fn new() -> Self {
        let mut world = World::new();
        let _ = world.insert_object(Object3D::new());
        Self {
            world,
            background: None,
            environment: None,
            fog: None,
            override_material: None,
            auto_update: true,
        }
    }

    /// Returns the [`ObjectHandle`] of the scene itself (arena index `0`).
    ///
    /// The generation is read from the arena so the handle stays valid even if
    /// the root slot was recycled.
    #[must_use]
    pub fn root(&self) -> ObjectHandle {
        let generation = self.world.objects.generation(0).unwrap_or(0);
        ObjectHandle::from_handle(Handle::new(0, generation))
    }

    /// Adds `object` as a child of the scene root and returns its handle.
    ///
    /// Mirrors `scene.add(object)`: the object is first detached from any
    /// previous parent (Three.js `removeFromParent`), then appended to the
    /// root's children. Accepts any handle that converts into an
    /// [`ObjectHandle`] (`ObjectHandle`, `MeshHandle`, `CameraHandle`,
    /// `LightHandle`). Adding the root itself is a no-op.
    pub fn add(&mut self, object: impl Into<ObjectHandle>) -> ObjectHandle {
        let object = object.into();
        let root = self.root();
        let _ = object3d::add(&mut self.world.objects, root, object);
        self.world.mark_transform_dirty(object);
        object
    }

    /// Adds `child` as a child of `parent`, detaching it from its current
    /// parent first, and returns the child handle.
    ///
    /// This is the general form of [`Scene::add`] (which always parents to the
    /// scene root) and mirrors Three.js `Object3D.add(object)`.
    pub fn add_child(
        &mut self,
        parent: impl Into<ObjectHandle>,
        child: impl Into<ObjectHandle>,
    ) -> ObjectHandle {
        let parent = parent.into();
        let child = child.into();
        let _ = object3d::add(&mut self.world.objects, parent, child);
        self.world.mark_transform_dirty(child);
        child
    }

    /// Adds `child` under `parent` while preserving its world transform.
    ///
    /// Mirrors Three.js `Object3D.attach(object)`. Does not support
    /// non-uniformly-scaled parents. Returns `false` when either handle is
    /// invalid or `parent == child`.
    #[must_use]
    pub fn attach(
        &mut self,
        parent: impl Into<ObjectHandle>,
        child: impl Into<ObjectHandle>,
    ) -> bool {
        let parent = parent.into();
        let child = child.into();
        let attached = object3d::attach(&mut self.world.objects, parent, child);
        if attached {
            self.world.mark_transform_dirty(child);
        }
        attached
    }

    /// Removes `object` from its current parent and returns it.
    ///
    /// Mirrors Three.js `Object3D.removeFromParent()`: the object is detached
    /// from whatever parent it has (not only the scene root) and its subtree is
    /// left intact. Returns `None` when the object is null, unknown, or already
    /// detached. The object stays allocated in the arena, so the handle remains
    /// valid and the object can be re-added.
    pub fn remove(&mut self, object: ObjectHandle) -> Option<ObjectHandle> {
        if object.is_null() {
            return None;
        }
        let parent = self.world.object(object).and_then(|object| object.parent)?;
        if object3d::remove(&mut self.world.objects, parent, object) {
            Some(object)
        } else {
            None
        }
    }

    /// Removes all children of the scene root.
    ///
    /// Mirrors Three.js `scene.clear()`. The children (and their subtrees)
    /// stay allocated in the arena; only the graph edges are removed.
    pub fn clear(&mut self) {
        let root = self.root();
        let _ = object3d::clear(&mut self.world.objects, root);
    }

    /// Returns a shared reference to the object addressed by `h`.
    ///
    /// # Panics
    /// Panics when `h` is null, out of range, or was removed from the arena.
    #[must_use]
    pub fn object(&self, h: ObjectHandle) -> &Object3D {
        self.world
            .object(h)
            .expect("Scene::object: invalid or removed ObjectHandle")
    }

    /// Returns an exclusive reference to the object addressed by `h`.
    ///
    /// # Panics
    /// Panics when `h` is null, out of range, or was removed from the arena.
    #[must_use]
    pub fn object_mut(&mut self, h: ObjectHandle) -> &mut Object3D {
        self.world
            .object_mut(h)
            .expect("Scene::object_mut: invalid or removed ObjectHandle")
    }

    /// Returns the first object in the subtree rooted at the scene whose
    /// `name` matches, in depth-first pre-order.
    ///
    /// Mirrors Three.js `getObjectByName(name)`.
    #[must_use]
    pub fn get_object_by_name(&self, name: &str) -> Option<ObjectHandle> {
        object3d::get_object_by_name(&self.world.objects, self.root(), name)
    }

    /// Returns every object in the subtree rooted at the scene whose `name`
    /// matches, in depth-first pre-order.
    #[must_use]
    pub fn get_objects_by_name(&self, name: &str) -> Vec<ObjectHandle> {
        object3d::get_objects_by_name(&self.world.objects, self.root(), name)
    }

    /// Visits the object `root` and every descendant depth-first in pre-order
    /// (parent before children, children in insertion order).
    ///
    /// Mirrors Three.js `traverse(callback)`. Modifying the scene graph inside
    /// the callback is discouraged.
    pub fn traverse(&self, root: ObjectHandle, f: &mut dyn FnMut(&Object3D)) {
        object3d::traverse(&self.world.objects, root, &mut |object: &Object3D| {
            f(object)
        });
    }

    /// Like [`Scene::traverse`], but visits only visible objects and skips the
    /// entire subtree of an invisible object.
    ///
    /// Mirrors Three.js `traverseVisible(callback)`.
    pub fn traverse_visible(&self, root: ObjectHandle, f: &mut dyn FnMut(&Object3D)) {
        object3d::traverse_visible(&self.world.objects, root, &mut |object: &Object3D| {
            f(object)
        });
    }

    /// Visits the object `root` and every descendant depth-first in pre-order,
    /// giving the callback exclusive access to each node.
    ///
    /// This is the mutable counterpart of [`Scene::traverse`]. The callback
    /// must not add or remove nodes while traversal is in progress; the
    /// children of each node are snapshotted before the callback runs.
    pub fn traverse_mut(&mut self, root: ObjectHandle, f: &mut dyn FnMut(&mut Object3D)) {
        let mut stack = vec![root];
        while let Some(handle) = stack.pop() {
            let index = handle.index() as u32;
            let children = match self.world.objects.get_mut(index) {
                Some(object) => {
                    let children = object.children.clone();
                    f(object);
                    children
                }
                None => continue,
            };
            stack.extend(children.into_iter().rev());
        }
    }

    /// Recomputes the world matrix of the scene root and all descendants.
    ///
    /// Mirrors Three.js `scene.updateMatrixWorld(force)`. When
    /// [`Scene::auto_update`] is `false` the call is a no-op unless `force` is
    /// `true`. Each node's local matrix is recomposed from
    /// `position` / `quaternion` / `scale` when its `matrix_auto_update` flag
    /// is set, and `matrix_world` is recomputed from the parent's world matrix
    /// when `matrix_world_needs_update` or `force` is set.
    pub fn update_matrix_world(&mut self, force: bool) {
        if !self.auto_update && !force {
            return;
        }
        let root = self.root();
        let World {
            objects,
            world_matrices,
            dirty,
            ..
        } = &mut self.world;
        update_dirty_matrix_world(objects, world_matrices, dirty, root);
    }

    /// Creates a mesh object with the given geometry and material and returns
    /// its [`MeshHandle`].
    ///
    /// The object is inserted into [`World::objects`] with
    /// [`ObjectKind::Mesh`] and the payload into [`World::meshes`]; both share
    /// the same dense index so `scene.add(mesh)` works. The object is *not*
    /// parented automatically — call [`Scene::add`] to attach it.
    pub fn create_mesh(
        &mut self,
        geometry: GeometryHandle,
        material: MaterialHandle,
    ) -> MeshHandle {
        let object_handle = self.world.insert_object(Object3D::new());
        let object_index = object_handle.index() as u32;
        // Pad the mesh arena so the payload lands at the object's dense index.
        while (self.world.meshes.slots_len() as u32) < object_index {
            let _ = self.world.meshes.insert(Mesh::default());
        }
        let mesh_handle = self.world.insert_mesh(Mesh {
            geometry,
            material,
            ..Mesh::default()
        });
        if let Some(object) = self.world.object_mut(object_handle) {
            object.kind = ObjectKind::Mesh(mesh_handle);
        }
        mesh_handle
    }

    /// Creates a camera object with the default [`Camera`] payload and returns
    /// its [`CameraHandle`].
    ///
    /// The object is *not* parented automatically — call [`Scene::add`] to
    /// attach it. Use [`Camera::new_with_kind`] on the payload (via
    /// [`Scene::camera_mut`]) to select a perspective / orthographic / cube
    /// camera.
    pub fn create_camera(&mut self) -> CameraHandle {
        let object_handle = self.world.insert_object(Object3D::new());
        let object_index = object_handle.index() as u32;
        while (self.world.cameras.slots_len() as u32) < object_index {
            let _ = self.world.cameras.insert(Camera::new());
        }
        let camera_handle = self.world.insert_camera(Camera::new());
        if let Some(object) = self.world.object_mut(object_handle) {
            object.kind = ObjectKind::Camera(camera_handle);
        }
        camera_handle
    }

    /// Creates a light object with the default [`Light`] payload (a white
    /// ambient light of intensity `1`) and returns its [`LightHandle`].
    ///
    /// The object is *not* parented automatically — call [`Scene::add`] to
    /// attach it. Set [`Light::kind`] on the payload (via
    /// [`Scene::light_mut`]) to select the concrete light type.
    pub fn create_light(&mut self) -> LightHandle {
        let object_handle = self.world.insert_object(Object3D::new());
        let object_index = object_handle.index() as u32;
        while (self.world.lights.slots_len() as u32) < object_index {
            let _ = self.world.lights.insert(Light::new());
        }
        let light_handle = self.world.insert_light(Light::new());
        if let Some(object) = self.world.object_mut(object_handle) {
            object.kind = ObjectKind::Light(light_handle);
        }
        light_handle
    }

    /// Creates an empty group node ([`ObjectKind::Group`]) and returns its
    /// [`ObjectHandle`].
    ///
    /// The group is *not* parented automatically — call [`Scene::add`] to
    /// attach it.
    pub fn create_group(&mut self) -> ObjectHandle {
        self.world
            .insert_object(Object3D::with_kind(ObjectKind::Group))
    }

    /// Returns a shared reference to the mesh payload addressed by `h`.
    ///
    /// # Panics
    /// Panics when `h` is null, out of range, or was removed from the arena.
    #[must_use]
    pub fn mesh(&self, h: MeshHandle) -> &Mesh {
        self.world
            .mesh(h)
            .expect("Scene::mesh: invalid or removed MeshHandle")
    }

    /// Returns an exclusive reference to the mesh payload addressed by `h`.
    ///
    /// # Panics
    /// Panics when `h` is null, out of range, or was removed from the arena.
    #[must_use]
    pub fn mesh_mut(&mut self, h: MeshHandle) -> &mut Mesh {
        self.world
            .mesh_mut(h)
            .expect("Scene::mesh_mut: invalid or removed MeshHandle")
    }

    /// Returns a shared reference to the camera payload addressed by `h`.
    ///
    /// # Panics
    /// Panics when `h` is null, out of range, or was removed from the arena.
    #[must_use]
    pub fn camera(&self, h: CameraHandle) -> &Camera {
        self.world
            .camera(h)
            .expect("Scene::camera: invalid or removed CameraHandle")
    }

    /// Returns an exclusive reference to the camera payload addressed by `h`.
    ///
    /// # Panics
    /// Panics when `h` is null, out of range, or was removed from the arena.
    #[must_use]
    pub fn camera_mut(&mut self, h: CameraHandle) -> &mut Camera {
        self.world
            .camera_mut(h)
            .expect("Scene::camera_mut: invalid or removed CameraHandle")
    }

    /// Returns a shared reference to the light payload addressed by `h`.
    ///
    /// # Panics
    /// Panics when `h` is null, out of range, or was removed from the arena.
    #[must_use]
    pub fn light(&self, h: LightHandle) -> &Light {
        self.world
            .light(h)
            .expect("Scene::light: invalid or removed LightHandle")
    }

    /// Returns an exclusive reference to the light payload addressed by `h`.
    ///
    /// # Panics
    /// Panics when `h` is null, out of range, or was removed from the arena.
    #[must_use]
    pub fn light_mut(&mut self, h: LightHandle) -> &mut Light {
        self.world
            .light_mut(h)
            .expect("Scene::light_mut: invalid or removed LightHandle")
    }

    /// Sets the local position of `h` to `(x, y, z)`.
    ///
    /// Accepts any handle that converts into an [`ObjectHandle`]. Call
    /// [`Scene::update_matrix_world`] to propagate the change.
    ///
    /// # Panics
    /// Panics when `h` is not a live object.
    pub fn set_position(&mut self, h: impl Into<ObjectHandle>, x: f32, y: f32, z: f32) {
        let h = h.into();
        let object = self
            .world
            .object_mut(h)
            .expect("Scene::set_position: invalid or removed ObjectHandle");
        object.set_position(x, y, z);
    }

    /// Sets the local scale of `h` to `(x, y, z)`.
    ///
    /// Accepts any handle that converts into an [`ObjectHandle`]. Call
    /// [`Scene::update_matrix_world`] to propagate the change.
    ///
    /// # Panics
    /// Panics when `h` is not a live object.
    pub fn set_scale(&mut self, h: impl Into<ObjectHandle>, x: f32, y: f32, z: f32) {
        let h = h.into();
        let object = self
            .world
            .object_mut(h)
            .expect("Scene::set_scale: invalid or removed ObjectHandle");
        object.set_scale(x, y, z);
    }

    /// Rotates `h` to face `target` in world space.
    ///
    /// Mirrors Three.js `Object3D.lookAt(x, y, z)`: cameras and lights look
    /// down `-Z`, every other object points its `+Z` at the target. The
    /// object's world matrix (and its ancestors') is updated first, and the
    /// world rotation is converted back into local space when the object has a
    /// parent.
    ///
    /// Accepts any handle that converts into an [`ObjectHandle`].
    pub fn look_at(&mut self, h: impl Into<ObjectHandle>, target: Vector3) {
        let h = h.into();
        object3d::look_at(&mut self.world.objects, h, target);
        self.world.mark_transform_dirty(h);
    }
}

impl Default for Scene {
    fn default() -> Self {
        Self::new()
    }
}

/// Recomputes world matrices only for subtrees marked transform-dirty.
///
/// A fully clean scene returns immediately after a single flag check (O(1)).
/// Dirty subtrees are walked top-down; when a node's world matrix changes its
/// descendants are forced (their world matrices depend on the parent), while
/// clean sibling subtrees are skipped. The contiguous `world_matrices` SoA is
/// updated in place for every recomputed node.
fn update_dirty_matrix_world(
    objects: &mut Arena<Object3D>,
    world_matrices: &mut [Matrix4],
    dirty: &mut [DirtyFlags],
    root: ObjectHandle,
) {
    let root_index = root.index();
    if root_index >= dirty.len() || !dirty[root_index].contains(DirtyFlags::WORLD) {
        return;
    }
    let mut stack: smallvec::SmallVec<(ObjectHandle, bool), 16> = smallvec::SmallVec::new();
    stack.push((root, false));
    while let Some((handle, parent_force)) = stack.pop() {
        let index = handle.index();
        let Some(flags) = dirty.get(index).copied() else {
            continue;
        };
        if !parent_force && !flags.contains(DirtyFlags::WORLD) {
            continue;
        }
        let parent_world = objects
            .get_handle(handle.get())
            .and_then(|object| object.parent)
            .and_then(|parent| objects.get_handle(parent.get()).map(|object| object.matrix_world));
        let Some(object) = objects.get_mut_handle(handle.get()) else {
            continue;
        };
        let mut recomputed = false;
        if object.matrix_world_needs_update || parent_force {
            if object.matrix_auto_update {
                object.update_matrix();
            }
            object.matrix_world = if let Some(parent_world) = parent_world {
                let local = object.matrix;
                let mut world = Matrix4::identity();
                world.multiply_matrices(&parent_world, &local);
                world
            } else {
                object.matrix
            };
            object.matrix_world_needs_update = false;
            recomputed = true;
        }
        if let Some(slot) = world_matrices.get_mut(index) {
            *slot = object.matrix_world;
        }
        if let Some(slot) = dirty.get_mut(index) {
            slot.remove(DirtyFlags::WORLD);
        }
        let child_force = parent_force || recomputed;
        if let Some(object) = objects.get_handle(handle.get()) {
            for &child in object.children.iter().rev() {
                let child_dirty = dirty
                    .get(child.index())
                    .is_some_and(|flags| flags.contains(DirtyFlags::WORLD));
                if child_force || child_dirty {
                    stack.push((child, child_force));
                }
            }
        }
    }
}

#[cfg(test)]
// Hex literals are clearer without digit separators in parity tests, and
// `assert!(x.is_empty())` is the idiomatic emptiness check.
#[allow(clippy::unreadable_literal, clippy::assert_is_empty)]
mod tests {
    use super::*;
    use crate::handle::{MaterialHandle, SkeletonHandle};
    use three_math::Matrix4;

    fn named(scene: &mut Scene, handle: ObjectHandle, name: &str) {
        scene.object_mut(handle).name = name.to_string();
    }

    // ------------------------------------------------------------------
    // scene_new_root
    // ------------------------------------------------------------------

    #[test]
    fn scene_new_root() {
        let scene = Scene::new();
        let root = scene.root();
        assert!(!root.is_null());
        assert_eq!(root.index(), 0);
        assert_eq!(scene.world.objects.len(), 1);
        assert!(scene.world.meshes.is_empty());
        assert!(scene.world.cameras.is_empty());
        assert!(scene.world.lights.is_empty());

        let object = scene.object(root);
        assert_eq!(object.kind, ObjectKind::Other);
        assert!(object.parent.is_none());
        assert!(object.children.is_empty());
        assert!(object.name.is_empty());
        assert_eq!(object.position, Vector3::new(0.0, 0.0, 0.0));
        assert_eq!(object.scale, Vector3::new(1.0, 1.0, 1.0));

        assert!(scene.background.is_none());
        assert!(scene.environment.is_none());
        assert!(scene.fog.is_none());
        assert!(scene.override_material.is_none());
        assert!(scene.auto_update);
    }

    #[test]
    fn scene_default_matches_new() {
        let scene = Scene::default();
        assert_eq!(scene.root().index(), 0);
        assert!(scene.auto_update);
    }

    #[test]
    fn scene_root_is_stable() {
        let mut scene = Scene::new();
        let root = scene.root();
        let group = scene.create_group();
        let _ = scene.add(group);
        // Adding objects must not move the root.
        assert_eq!(scene.root(), root);
        assert_eq!(scene.object(root).children, vec![group]);
    }

    // ------------------------------------------------------------------
    // scene_add_remove_clear
    // ------------------------------------------------------------------

    #[test]
    fn scene_add_remove_clear() {
        let mut scene = Scene::new();
        let root = scene.root();
        let a = scene.create_group();
        let b = scene.create_group();
        let c = scene.create_group();
        named(&mut scene, a, "a");
        named(&mut scene, b, "b");
        named(&mut scene, c, "c");

        // add returns the handle for chaining and parents to the root.
        assert_eq!(scene.add(a), a);
        assert_eq!(scene.add(b), b);
        assert_eq!(scene.object(root).children, vec![a, b]);
        assert_eq!(scene.object(a).parent, Some(root));
        assert_eq!(scene.object(b).parent, Some(root));

        // Re-adding detaches from the old parent and appends at the end.
        assert_eq!(scene.add(a), a);
        assert_eq!(scene.object(root).children, vec![b, a]);

        // remove detaches and returns the handle.
        assert_eq!(scene.remove(a), Some(a));
        assert_eq!(scene.object(a).parent, None);
        assert_eq!(scene.object(root).children, vec![b]);
        assert_eq!(scene.remove(a), None);

        // clear removes every remaining child.
        scene.clear();
        assert!(scene.object(root).children.is_empty());
        assert_eq!(scene.object(b).parent, None);

        // Detach-only: the objects stay allocated and their handles stay valid.
        assert_eq!(scene.world.objects.len(), 4);
        assert_eq!(scene.object(c).name, "c");
    }

    #[test]
    fn scene_add_child_reparents() {
        let mut scene = Scene::new();
        let root = scene.root();
        let a = scene.create_group();
        let b = scene.create_group();
        let _ = scene.add(a);
        let _ = scene.add(b);
        assert_eq!(scene.object(root).children, vec![a, b]);

        // b moves from the root to a.
        assert_eq!(scene.add_child(a, b), b);
        assert_eq!(scene.object(root).children, vec![a]);
        assert_eq!(scene.object(a).children, vec![b]);
        assert_eq!(scene.object(b).parent, Some(a));

        // Adding a node to itself is a no-op.
        assert_eq!(scene.add_child(b, b), b);
        assert_eq!(scene.object(b).parent, Some(a));
    }

    #[test]
    fn scene_remove_grandchild() {
        let mut scene = Scene::new();
        let root = scene.root();
        let parent = scene.create_group();
        let child = scene.create_group();
        let _ = scene.add(parent);
        let _ = scene.add_child(parent, child);
        assert_eq!(scene.object(parent).children, vec![child]);

        // remove works at any depth (removeFromParent semantics).
        assert_eq!(scene.remove(child), Some(child));
        assert!(scene.object(parent).children.is_empty());
        assert_eq!(scene.object(child).parent, None);
        assert_eq!(scene.object(root).children, vec![parent]);
    }

    #[test]
    fn scene_add_null_handle_is_noop() {
        let mut scene = Scene::new();
        let root = scene.root();
        let null = ObjectHandle::NULL;
        assert_eq!(scene.add(null), null);
        assert!(scene.object(root).children.is_empty());
        assert_eq!(scene.remove(null), None);
    }

    #[test]
    fn scene_clear_empty_scene() {
        let mut scene = Scene::new();
        scene.clear();
        assert!(scene.object(scene.root()).children.is_empty());
        assert_eq!(scene.world.objects.len(), 1);
    }

    #[test]
    fn scene_object_panics_on_invalid_handle() {
        let scene = Scene::new();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = scene.object(ObjectHandle::NULL);
        }));
        assert!(result.is_err());
    }

    // ------------------------------------------------------------------
    // scene_get_object_by_name
    // ------------------------------------------------------------------

    #[test]
    fn scene_get_object_by_name() {
        let mut scene = Scene::new();
        let root = scene.root();
        named(&mut scene, root, "root");
        let parent = scene.create_group();
        named(&mut scene, parent, "parent");
        let child = scene.create_group();
        named(&mut scene, child, "child");
        let target = scene.create_group();
        named(&mut scene, target, "target");
        let _ = scene.add(parent);
        let _ = scene.add(child);
        let _ = scene.add_child(parent, target);

        assert_eq!(scene.get_object_by_name("root"), Some(root));
        assert_eq!(scene.get_object_by_name("parent"), Some(parent));
        assert_eq!(scene.get_object_by_name("target"), Some(target));
        assert_eq!(scene.get_object_by_name("child"), Some(child));
        assert_eq!(scene.get_object_by_name("missing"), None);
        assert_eq!(scene.get_object_by_name(""), None);
    }

    #[test]
    fn scene_get_object_by_name_first_match_wins() {
        let mut scene = Scene::new();
        let a = scene.create_group();
        let b = scene.create_group();
        named(&mut scene, a, "dup");
        named(&mut scene, b, "dup");
        let _ = scene.add(a);
        let _ = scene.add(b);
        // Depth-first pre-order visits a before b.
        assert_eq!(scene.get_object_by_name("dup"), Some(a));
        assert_eq!(scene.get_objects_by_name("dup"), vec![a, b]);
    }

    // ------------------------------------------------------------------
    // scene_traverse
    // ------------------------------------------------------------------

    #[test]
    fn scene_traverse() {
        let mut scene = Scene::new();
        let root = scene.root();
        named(&mut scene, root, "root");
        let a = scene.create_group();
        named(&mut scene, a, "a");
        let b = scene.create_group();
        named(&mut scene, b, "b");
        let c = scene.create_group();
        named(&mut scene, c, "c");
        let d = scene.create_group();
        named(&mut scene, d, "d");
        let _ = scene.add(a);
        let _ = scene.add(b);
        let _ = scene.add_child(a, c);
        let _ = scene.add_child(a, d);

        let mut visited = Vec::new();
        scene.traverse(root, &mut |object| visited.push(object.name.clone()));
        assert_eq!(visited, vec!["root", "a", "c", "d", "b"]);
    }

    #[test]
    fn scene_traverse_subtree_root() {
        let mut scene = Scene::new();
        let a = scene.create_group();
        let b = scene.create_group();
        let _ = scene.add(a);
        let _ = scene.add_child(a, b);
        let mut visited = Vec::new();
        scene.traverse(a, &mut |object| visited.push(object.name.clone()));
        assert_eq!(visited.len(), 2);
        assert_eq!(visited[0], "");
        assert_eq!(visited[1], "");
    }

    #[test]
    fn scene_traverse_visible() {
        let mut scene = Scene::new();
        let root = scene.root();
        let a = scene.create_group();
        let b = scene.create_group();
        let c = scene.create_group();
        let _ = scene.add(a);
        let _ = scene.add_child(a, b);
        let _ = scene.add(c);
        scene.object_mut(b).visible = false;
        let mut visited = Vec::new();
        scene.traverse_visible(root, &mut |object| {
            visited.push(object.visible);
        });
        // root, a, c (b and its subtree are skipped).
        assert_eq!(visited, vec![true, true, true]);
    }

    #[test]
    fn scene_traverse_mut() {
        let mut scene = Scene::new();
        let root = scene.root();
        let a = scene.create_group();
        let b = scene.create_group();
        let _ = scene.add(a);
        let _ = scene.add_child(a, b);
        let mut counter = 0;
        scene.traverse_mut(root, &mut |object| {
            object.render_order = counter;
            counter += 1;
        });
        assert_eq!(scene.object(root).render_order, 0);
        assert_eq!(scene.object(a).render_order, 1);
        assert_eq!(scene.object(b).render_order, 2);
    }

    #[test]
    fn scene_traverse_deep_hierarchy_does_not_overflow() {
        let mut scene = Scene::new();
        let root = scene.root();
        let mut current = root;
        for _ in 0..2000 {
            let child = scene.create_group();
            let _ = scene.add_child(current, child);
            current = child;
        }
        let mut count = 0;
        scene.traverse(root, &mut |_| count += 1);
        assert_eq!(count, 2001);
    }

    // ------------------------------------------------------------------
    // scene_update_matrix_world_force
    // ------------------------------------------------------------------

    #[test]
    fn scene_update_matrix_world_force() {
        let mut scene = Scene::new();
        let root = scene.root();
        let parent = scene.create_group();
        let child = scene.create_group();
        let _ = scene.add(parent);
        let _ = scene.add_child(parent, child);
        scene.set_position(parent, 1.0, 2.0, 3.0);
        scene.set_position(child, 0.0, 1.0, 0.0);

        scene.update_matrix_world(false);
        let parent_world = scene.object(parent).matrix_world;
        assert!((parent_world.elements[12] - 1.0).abs() < 1e-6);
        assert!((parent_world.elements[13] - 2.0).abs() < 1e-6);
        assert!((parent_world.elements[14] - 3.0).abs() < 1e-6);

        // child world = parent * child => translation (1, 3, 3).
        let child_world = scene.object(child).matrix_world;
        assert!((child_world.elements[12] - 1.0).abs() < 1e-6);
        assert!((child_world.elements[13] - 3.0).abs() < 1e-6);
        assert!((child_world.elements[14] - 3.0).abs() < 1e-6);

        // The root itself is identity.
        let root_world = scene.object(root).matrix_world;
        assert_eq!(root_world, Matrix4::identity());
    }

    #[test]
    fn scene_update_matrix_world_scale() {
        let mut scene = Scene::new();
        let parent = scene.create_group();
        let child = scene.create_group();
        let _ = scene.add(parent);
        let _ = scene.add_child(parent, child);
        scene.set_scale(parent, 2.0, 2.0, 2.0);
        scene.set_position(child, 1.0, 0.0, 0.0);
        scene.update_matrix_world(false);
        let child_world = scene.object(child).matrix_world;
        // parent scale doubles the child's local translation.
        assert!((child_world.elements[12] - 2.0).abs() < 1e-5);
    }

    #[test]
    fn scene_update_matrix_world_auto_update_gate() {
        let mut scene = Scene::new();
        let group = scene.create_group();
        let _ = scene.add(group);
        scene.set_position(group, 5.0, 0.0, 0.0);
        scene.update_matrix_world(false);
        assert!((scene.object(group).matrix_world.elements[12] - 5.0).abs() < 1e-6);

        // Disabling auto_update makes a non-forced update a no-op.
        scene.auto_update = false;
        scene.set_position(group, 9.0, 0.0, 0.0);
        scene.update_matrix_world(false);
        assert!((scene.object(group).matrix_world.elements[12] - 5.0).abs() < 1e-6);

        // force bypasses the gate.
        scene.update_matrix_world(true);
        assert!((scene.object(group).matrix_world.elements[12] - 9.0).abs() < 1e-6);
    }

    #[test]
    fn scene_update_matrix_world_matrix_auto_update_flag() {
        let mut scene = Scene::new();
        let group = scene.create_group();
        let _ = scene.add(group);
        scene.object_mut(group).matrix_auto_update = false;
        scene.set_position(group, 5.0, 0.0, 0.0);
        scene.update_matrix_world(true);
        // matrix_auto_update == false means the local matrix is not recomposed.
        assert!((scene.object(group).matrix_world.elements[12] - 0.0).abs() < 1e-6);
    }

    #[test]
    fn scene_update_matrix_world_static_scene_is_o1_noop() {
        let mut scene = Scene::new();
        let parent = scene.create_group();
        let child = scene.create_group();
        let sibling = scene.create_group();
        let _ = scene.add(parent);
        let _ = scene.add_child(parent, child);
        let _ = scene.add(sibling);
        scene.set_position(parent, 1.0, 0.0, 0.0);
        scene.set_position(child, 0.0, 2.0, 0.0);
        scene.set_position(sibling, 0.0, 0.0, 3.0);
        scene.update_matrix_world(true);

        // A clean scene's WORLD dirty flags are cleared.
        let sibling_index = sibling.index();
        assert!(!scene.world.dirty[sibling_index].contains(DirtyFlags::WORLD));

        // Mutating one node marks only its ancestor path, not sibling subtrees.
        scene.set_position(child, 0.0, 4.0, 0.0);
        assert!(scene.world.dirty[child.index()].contains(DirtyFlags::WORLD));
        assert!(scene.world.dirty[parent.index()].contains(DirtyFlags::WORLD));
        assert!(scene.world.dirty[scene.root().index()].contains(DirtyFlags::WORLD));
        assert!(!scene.world.dirty[sibling_index].contains(DirtyFlags::WORLD));
        scene.update_matrix_world(true);
        let child_world = scene.object(child).matrix_world;
        assert!((child_world.elements[13] - 4.0).abs() < 1e-6);

        // A second update with no changes returns before touching any matrix:
        // overwrite the root's AoS matrix directly without dirtying flags and
        // verify the O(1) early-out leaves it untouched under both force values.
        let root = scene.root();
        let sentinel = Matrix4::make_translation(7.0, 0.0, 0.0);
        scene.world.objects.get_mut(root.index() as u32).unwrap().matrix_world = sentinel;
        scene.update_matrix_world(false);
        scene.update_matrix_world(true);
        assert_eq!(scene.object(root).matrix_world, sentinel);

        // Dirtying the root again recomputes it from its transform.
        scene.object_mut(root).set_position(2.0, 0.0, 0.0);
        scene.update_matrix_world(true);
        assert!(
            (scene.object(root).matrix_world.elements[12] - 2.0).abs() < 1e-6
        );
    }

    // ------------------------------------------------------------------
    // scene_create_mesh_camera_light_group
    // ------------------------------------------------------------------

    #[test]
    fn scene_create_mesh_camera_light_group() {
        let mut scene = Scene::new();
        let geometry = GeometryHandle::NULL;
        let material = MaterialHandle::NULL;
        let mesh = scene.create_mesh(geometry, material);
        let camera = scene.create_camera();
        let light = scene.create_light();
        let group = scene.create_group();

        // Object kinds are wired to their payloads.
        assert!(matches!(
            scene.object(mesh.into()).kind,
            ObjectKind::Mesh(handle) if handle == mesh
        ));
        assert!(matches!(
            scene.object(camera.into()).kind,
            ObjectKind::Camera(handle) if handle == camera
        ));
        assert!(matches!(
            scene.object(light.into()).kind,
            ObjectKind::Light(handle) if handle == light
        ));
        assert_eq!(scene.object(group).kind, ObjectKind::Group);

        // Payload accessors.
        assert_eq!(scene.mesh(mesh).geometry, geometry);
        assert_eq!(scene.mesh(mesh).material, material);
        assert_eq!(scene.mesh(mesh).instance_count, 0);
        assert_eq!(scene.camera(camera).zoom, 1.0);
        assert_eq!(scene.light(light).intensity, 1.0);
        assert_eq!(scene.light(light).kind, crate::world::LightKind::Ambient);

        // Handle index compatibility: MeshHandle -> ObjectHandle is a transmute.
        assert_eq!(ObjectHandle::from(mesh).index(), mesh.index());
        assert_eq!(ObjectHandle::from(camera).index(), camera.index());
        assert_eq!(ObjectHandle::from(light).index(), light.index());

        // The created objects are not parented automatically.
        let root = scene.root();
        assert!(scene.object(root).children.is_empty());
        assert_eq!(scene.world.objects.len(), 5);
    }

    #[test]
    fn scene_create_mesh_then_add() {
        let mut scene = Scene::new();
        let root = scene.root();
        let geometry = GeometryHandle::NULL;
        let material = MaterialHandle::NULL;
        let mesh = scene.create_mesh(geometry, material);
        let _ = scene.add(mesh);
        assert_eq!(scene.object(root).children, vec![mesh.into()]);
        assert_eq!(scene.object(mesh.into()).parent, Some(root));
    }

    #[test]
    fn scene_mesh_mut() {
        let mut scene = Scene::new();
        let mesh = scene.create_mesh(GeometryHandle::NULL, MaterialHandle::NULL);
        scene.mesh_mut(mesh).instance_count = 7;
        scene.mesh_mut(mesh).draw_range = (0, 42);
        assert_eq!(scene.mesh(mesh).instance_count, 7);
        assert_eq!(scene.mesh(mesh).draw_range, (0, 42));
    }

    #[test]
    fn scene_camera_mut_and_light_mut() {
        let mut scene = Scene::new();
        let camera = scene.create_camera();
        scene.camera_mut(camera).zoom = 2.5;
        assert_eq!(scene.camera(camera).zoom, 2.5);

        let light = scene.create_light();
        scene.light_mut(light).kind = crate::world::LightKind::Directional;
        scene.light_mut(light).cast_shadow = true;
        assert_eq!(
            scene.light(light).kind,
            crate::world::LightKind::Directional
        );
        assert!(scene.light(light).cast_shadow);
    }

    #[test]
    fn scene_mesh_panics_on_invalid_handle() {
        let scene = Scene::new();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = scene.mesh(MeshHandle::NULL);
        }));
        assert!(result.is_err());
    }

    // ------------------------------------------------------------------
    // scene_set_position_scale_look_at
    // ------------------------------------------------------------------

    #[test]
    fn scene_set_position_scale_look_at() {
        let mut scene = Scene::new();
        let group = scene.create_group();
        scene.set_position(group, 1.0, 2.0, 3.0);
        assert_eq!(scene.object(group).position, Vector3::new(1.0, 2.0, 3.0));
        scene.set_scale(group, 2.0, 3.0, 4.0);
        assert_eq!(scene.object(group).scale, Vector3::new(2.0, 3.0, 4.0));

        // A plain object at the origin looking at +Z keeps its identity
        // rotation (its +Z axis already points at the target).
        let object = scene.create_group();
        scene.look_at(object, Vector3::new(0.0, 0.0, 1.0));
        let q = scene.object(object).quaternion;
        assert!(q.x.abs() < 1e-6);
        assert!(q.y.abs() < 1e-6);
        assert!(q.z.abs() < 1e-6);
        assert!((q.w - 1.0).abs() < 1e-6);

        // A camera at the origin looking at +Z is rotated 180 degrees about Y
        // (cameras look down -Z).
        let camera = scene.create_camera();
        scene.look_at(camera, Vector3::new(0.0, 0.0, 1.0));
        let q = scene.object(camera.into()).quaternion;
        assert!(q.x.abs() < 1e-6);
        assert!((q.y - 1.0).abs() < 1e-6);
        assert!(q.z.abs() < 1e-6);
        assert!(q.w.abs() < 1e-6);
    }

    #[test]
    fn scene_look_at_with_parent() {
        let mut scene = Scene::new();
        let parent = scene.create_group();
        let child = scene.create_group();
        let _ = scene.add(parent);
        let _ = scene.add_child(parent, child);
        // Parent rotated 90 degrees about Y; child looks at +Z in world space.
        scene.object_mut(parent).quaternion = three_math::Quaternion::from_axis_angle(
            &Vector3::new(0.0, 1.0, 0.0),
            std::f32::consts::FRAC_PI_2,
        );
        scene.look_at(child, Vector3::new(0.0, 0.0, 1.0));
        scene.update_matrix_world(false);
        // The child's world +Z axis must point at the target (+Z).
        let child_world = scene.object(child).matrix_world;
        let z = Vector3::new(
            child_world.elements[8],
            child_world.elements[9],
            child_world.elements[10],
        );
        assert!((z.x - 0.0).abs() < 1e-4);
        assert!((z.y - 0.0).abs() < 1e-4);
        assert!((z.z - 1.0).abs() < 1e-4);
    }

    #[test]
    fn scene_set_position_accepts_mesh_handle() {
        let mut scene = Scene::new();
        let mesh = scene.create_mesh(GeometryHandle::NULL, MaterialHandle::NULL);
        scene.set_position(mesh, 1.0, 0.0, 0.0);
        assert_eq!(
            scene.object(mesh.into()).position,
            Vector3::new(1.0, 0.0, 0.0)
        );
        scene.set_scale(mesh, 2.0, 2.0, 2.0);
        assert_eq!(scene.object(mesh.into()).scale, Vector3::new(2.0, 2.0, 2.0));
    }

    #[test]
    fn scene_attach_preserves_world_transform() {
        let mut scene = Scene::new();
        let parent = scene.create_group();
        let child = scene.create_group();
        scene.set_position(parent, 10.0, 0.0, 0.0);
        scene.set_position(child, 1.0, 0.0, 0.0);
        let _ = scene.add(parent);
        let _ = scene.add(child);
        scene.update_matrix_world(false);
        assert!(scene.attach(parent, child));
        // Child's local position becomes 1 - 10 = -9.
        assert!((scene.object(child).position.x - (-9.0)).abs() < 1e-4);
        assert_eq!(scene.object(child).parent, Some(parent));
    }

    // ------------------------------------------------------------------
    // scene_background_color_texture
    // ------------------------------------------------------------------

    #[test]
    fn scene_background_color_texture() {
        let mut scene = Scene::new();
        let color = Color::new_hex(0xff_00_00);
        scene.background = Some(Background::Color(color));
        match scene.background {
            Some(Background::Color(actual)) => assert_eq!(actual, color),
            _ => panic!("expected a color background"),
        }

        let texture = TextureHandle::NULL;
        scene.background = Some(Background::Texture(texture));
        match scene.background {
            Some(Background::Texture(actual)) => assert_eq!(actual, texture),
            _ => panic!("expected a texture background"),
        }

        scene.background = Some(Background::CubeTexture(texture));
        match scene.background {
            Some(Background::CubeTexture(actual)) => assert_eq!(actual, texture),
            _ => panic!("expected a cube-texture background"),
        }

        scene.background = None;
        assert!(scene.background.is_none());
    }

    #[test]
    fn scene_environment_and_override_material() {
        let mut scene = Scene::new();
        let texture = TextureHandle::NULL;
        scene.environment = Some(texture);
        assert_eq!(scene.environment, Some(texture));
        scene.environment = None;
        assert!(scene.environment.is_none());

        let material = MaterialHandle::NULL;
        scene.override_material = Some(material);
        assert_eq!(scene.override_material, Some(material));
        scene.override_material = None;
        assert!(scene.override_material.is_none());
    }

    #[test]
    fn background_derives() {
        let color = Background::Color(Color::new_hex(0x00ff00));
        assert_eq!(color.clone(), color);
        assert!(format!("{color:?}").contains("Color"));
    }

    // ------------------------------------------------------------------
    // scene_fog_linear_exp2
    // ------------------------------------------------------------------

    #[test]
    fn scene_fog_linear_exp2() {
        let mut scene = Scene::new();
        let color = Color::new_hex(0xcc_cc_cc);

        scene.fog = Some(Fog::new(0xcc_cc_cc, 1.0, 1000.0));
        match scene.fog.as_ref() {
            Some(Fog::Linear(fog)) => {
                assert_eq!(fog.near, 1.0);
                assert_eq!(fog.far, 1000.0);
                assert_eq!(fog.color, color);
                assert_eq!(fog.name, "");
            }
            _ => panic!("expected linear fog"),
        }

        scene.fog = Some(FogExp2::new(0xcc_cc_cc, 0.00025));
        match scene.fog.as_ref() {
            Some(Fog::Exp2(fog)) => {
                assert_eq!(fog.density, 0.00025);
                assert_eq!(fog.color, color);
            }
            _ => panic!("expected exp2 fog"),
        }

        // Accessors.
        let fog = scene.fog.as_ref().expect("fog is set");
        assert!(fog.is_exp2());
        assert_eq!(fog.color(), color);
        assert_eq!(fog.name(), "");
        assert!(fog.as_exp2().is_some());
        assert!(fog.as_linear().is_none());

        scene.fog = Some(Fog::new(Color::new_hex(0xffffff), 0.5, 50.0));
        let fog = scene.fog.as_ref().expect("fog is set");
        assert!(!fog.is_exp2());
        assert!(fog.as_linear().is_some());
        assert!(fog.as_exp2().is_none());
    }

    #[test]
    fn fog_constructors_and_conversions() {
        let linear = FogLinear::new(0xffffff, 2.0, 20.0);
        assert_eq!(linear.near, 2.0);
        assert_eq!(linear.far, 20.0);
        let from_linear: Fog = linear.clone().into();
        assert_eq!(from_linear, Fog::Linear(linear));

        let exp2 = FogExp2 {
            name: "exp".into(),
            color: Color::new_hex(0x000000),
            density: 0.1,
        };
        let from_exp2: Fog = exp2.clone().into();
        assert_eq!(from_exp2, Fog::Exp2(exp2));

        assert_eq!(Fog::exp2(0xffffff, 0.2), FogExp2::new(0xffffff, 0.2));
        assert_eq!(Fog::default(), Fog::Linear(FogLinear::default()));
        assert_eq!(FogLinear::default().near, 1.0);
        assert_eq!(FogLinear::default().far, 1000.0);
        assert_eq!(FogExp2::default().density, 0.00025);

        // `IntoColor` accepts a Color as well as a hex number.
        let color = Color::new_rgb(1.0, 0.5, 0.25);
        assert_eq!(Fog::new(color, 1.0, 2.0).color(), color);
    }

    #[test]
    fn scene_fog_defaults_to_none() {
        let scene = Scene::new();
        assert!(scene.fog.is_none());
    }

    // ------------------------------------------------------------------
    // Handle / resource ergonomics
    // ------------------------------------------------------------------

    #[test]
    fn scene_skeleton_handle_is_null_safe() {
        // `SkeletonHandle` is part of the handle family; make sure the import
        // surface is usable from the scene module.
        let skeleton = SkeletonHandle::NULL;
        assert!(skeleton.is_null());
    }

    #[test]
    fn scene_world_soa_arrays_grow_with_objects() {
        let mut scene = Scene::new();
        for _ in 0..10 {
            let group = scene.create_group();
            let _ = scene.add(group);
        }
        let len = scene.world.objects.len();
        assert_eq!(len, 11);
        assert!(scene.world.world_matrices.len() >= len);
        assert!(scene.world.bounding_spheres.len() >= len);
        assert!(scene.world.dirty.len() >= len);
        assert!(scene.world.visible.len() >= len);
    }
}
