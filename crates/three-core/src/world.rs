//! SoA world storage: arenas, dirty flags, type-erased resources and hot arrays.
//!
//! [`World`] owns every arena of the scene graph:
//!
//! * `objects: Arena<Object3D>` — the AoS object graph (traversal is
//!   pointer-chasing by nature).
//! * `meshes`, `cameras`, `lights` — the typed payloads referenced by
//!   [`ObjectKind`](crate::ObjectKind) handles.
//! * `geometries`, `materials`, `textures` — type-erased
//!   `Arena<Box<dyn Resource>>` stores. `three-core` cannot depend on
//!   `three-geometries` / `three-materials` (that would create a dependency
//!   cycle), so resources are stored behind the [`Resource`] trait and
//!   downcast on access.
//!
//! In addition, `World` owns the renderer's contiguous SoA hot arrays, indexed
//! directly by `ObjectHandle::index()`:
//!
//! * `world_matrices: Vec<Matrix4>`
//! * `bounding_spheres: Vec<Sphere>`
//! * `dirty: Vec<DirtyFlags>`
//! * `visible: Vec<bool>`
//!
//! The arrays are grown whenever the object arena grows, so every dense index
//! is always addressable. No `Rc<RefCell<T>>` and no `Arc<Mutex<T>>` anywhere:
//! mutation is always explicit through `&mut World`.
//!
//! ```ignore
//! let mut world = World::new();
//! let mesh = world.insert_mesh(Mesh::default());
//! let object = world.insert_object(Object3D::default());
//! world.mark_dirty(object, DirtyFlags::WORLD);
//! assert!(world.world_matrix(object).is_some());
//! ```

use std::any::Any;
use std::fmt;
use std::ops::{
    BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not, Sub, SubAssign,
};

use hashbrown::{HashMap, HashSet};
use three_math::{Color, Matrix4, Quaternion, Sphere, Vector3};

use crate::camera::Camera;
use crate::handle::{
    Arena, CameraHandle, GeometryHandle, LightHandle, MaterialHandle, MeshHandle, ObjectHandle,
    SkeletonHandle, TextureHandle,
};
use crate::object3d::{Object3D, ObjectKind};

/// A type-erased resource stored in one of the `World` resource arenas.
///
/// The blanket implementation means *any* `'static + Send + Sync` type is a
/// `Resource`; typed access is recovered with [`Any::downcast_ref`] /
/// [`Any::downcast_mut`] through [`World::geometry`], [`World::material`] and
/// [`World::texture`].
///
/// # Downcasting pitfall
///
/// Because the blanket impl also covers `Box<dyn Resource>`, calling
/// `boxed.as_any()` on a `&Box<dyn Resource>` returns a `&dyn Any` pointing at
/// the *box*, not at the inner value. Always deref to `&dyn Resource` first
/// (`boxed.as_ref().as_any()`), which is what the typed `World` accessors do.
pub trait Resource: Send + Sync {
    /// Returns the concrete value as a `&dyn Any`.
    fn as_any(&self) -> &dyn Any;

    /// Returns the concrete value as a `&mut dyn Any`.
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

impl<T: 'static + Send + Sync> Resource for T {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Per-object dirty flags, mirroring the renderer's incremental update needs.
///
/// This is a hand-rolled, `bitflags`-shaped bitset because `bitflags` is not a
/// dependency of `three-core`. The API matches `bitflags` 2.x for the common
/// operations (`empty`, `all`, `bits`, `from_bits`, `contains`, `intersects`,
/// `insert`, `remove`, `toggle`, and the `BitOr` / `BitAnd` / `Sub` / `Not`
/// operators).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default, Debug)]
#[repr(transparent)]
pub struct DirtyFlags {
    bits: u8,
}

impl DirtyFlags {
    /// No flags set.
    pub const NONE: DirtyFlags = DirtyFlags { bits: 0 };
    /// The local transform changed; recompute `matrix`.
    pub const LOCAL: DirtyFlags = DirtyFlags { bits: 1 << 0 };
    /// An ancestor changed; recompute `matrix_world`.
    pub const WORLD: DirtyFlags = DirtyFlags { bits: 1 << 1 };
    /// The geometry changed; recompute the bounding sphere.
    pub const BOUNDS: DirtyFlags = DirtyFlags { bits: 1 << 2 };
    /// Visibility or layers changed.
    pub const VISIBILITY: DirtyFlags = DirtyFlags { bits: 1 << 3 };
    /// Every flag set.
    pub const ALL: DirtyFlags = DirtyFlags { bits: 0b1111 };

    /// Returns an empty set of flags.
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        DirtyFlags::NONE
    }

    /// Returns the set of every flag.
    #[inline]
    #[must_use]
    pub const fn all() -> Self {
        DirtyFlags::ALL
    }

    /// Returns the raw bits.
    #[inline]
    #[must_use]
    pub const fn bits(self) -> u8 {
        self.bits
    }

    /// Builds flags from raw bits, returning `None` if unknown bits are set.
    #[inline]
    #[must_use]
    pub const fn from_bits(bits: u8) -> Option<Self> {
        if bits & !DirtyFlags::ALL.bits == 0 {
            Some(DirtyFlags { bits })
        } else {
            None
        }
    }

    /// Builds flags from raw bits, discarding unknown bits.
    #[inline]
    #[must_use]
    pub const fn from_bits_truncate(bits: u8) -> Self {
        DirtyFlags {
            bits: bits & DirtyFlags::ALL.bits,
        }
    }

    /// Builds flags from raw bits without masking.
    #[inline]
    #[must_use]
    pub const fn from_bits_retain(bits: u8) -> Self {
        DirtyFlags { bits }
    }

    /// Returns `true` if no flags are set.
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.bits == 0
    }

    /// Returns `true` if every flag is set.
    #[inline]
    #[must_use]
    pub const fn is_all(self) -> bool {
        self.bits == DirtyFlags::ALL.bits
    }

    /// Returns `true` if any flag in `other` is also set in `self`.
    #[inline]
    #[must_use]
    pub const fn intersects(self, other: DirtyFlags) -> bool {
        (self.bits & other.bits) != 0
    }

    /// Returns `true` if every flag in `other` is set in `self`.
    #[inline]
    #[must_use]
    pub const fn contains(self, other: DirtyFlags) -> bool {
        (self.bits & other.bits) == other.bits
    }

    /// Adds the flags in `other`.
    #[inline]
    pub fn insert(&mut self, other: DirtyFlags) {
        self.bits |= other.bits;
    }

    /// Removes the flags in `other`.
    #[inline]
    pub fn remove(&mut self, other: DirtyFlags) {
        self.bits &= !other.bits;
    }

    /// Toggles the flags in `other`.
    #[inline]
    pub fn toggle(&mut self, other: DirtyFlags) {
        self.bits ^= other.bits;
    }

    /// Sets the flags in `other` to `value`.
    #[inline]
    pub fn set(&mut self, other: DirtyFlags, value: bool) {
        if value {
            self.insert(other);
        } else {
            self.remove(other);
        }
    }

    /// Returns the union of `self` and `other`.
    #[inline]
    #[must_use]
    pub const fn union(self, other: DirtyFlags) -> Self {
        DirtyFlags {
            bits: self.bits | other.bits,
        }
    }

    /// Returns the intersection of `self` and `other`.
    #[inline]
    #[must_use]
    pub const fn intersection(self, other: DirtyFlags) -> Self {
        DirtyFlags {
            bits: self.bits & other.bits,
        }
    }

    /// Returns the flags in `self` that are not in `other`.
    #[inline]
    #[must_use]
    pub const fn difference(self, other: DirtyFlags) -> Self {
        DirtyFlags {
            bits: self.bits & !other.bits,
        }
    }

    /// Returns the flags set in exactly one of `self` and `other`.
    #[inline]
    #[must_use]
    pub const fn symmetric_difference(self, other: DirtyFlags) -> Self {
        DirtyFlags {
            bits: self.bits ^ other.bits,
        }
    }

    /// Returns the complement of `self` within [`DirtyFlags::ALL`].
    #[inline]
    #[must_use]
    pub const fn complement(self) -> Self {
        DirtyFlags {
            bits: !self.bits & DirtyFlags::ALL.bits,
        }
    }
}

impl BitOr for DirtyFlags {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self {
        self.union(rhs)
    }
}

impl BitOrAssign for DirtyFlags {
    fn bitor_assign(&mut self, rhs: Self) {
        self.insert(rhs);
    }
}

impl BitAnd for DirtyFlags {
    type Output = Self;

    fn bitand(self, rhs: Self) -> Self {
        self.intersection(rhs)
    }
}

impl BitAndAssign for DirtyFlags {
    fn bitand_assign(&mut self, rhs: Self) {
        self.bits &= rhs.bits;
    }
}

impl Sub for DirtyFlags {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        self.difference(rhs)
    }
}

impl SubAssign for DirtyFlags {
    fn sub_assign(&mut self, rhs: Self) {
        self.remove(rhs);
    }
}

impl BitXor for DirtyFlags {
    type Output = Self;

    fn bitxor(self, rhs: Self) -> Self {
        self.symmetric_difference(rhs)
    }
}

impl BitXorAssign for DirtyFlags {
    fn bitxor_assign(&mut self, rhs: Self) {
        self.toggle(rhs);
    }
}

impl Not for DirtyFlags {
    type Output = Self;

    fn not(self) -> Self {
        self.complement()
    }
}

impl From<DirtyFlags> for u8 {
    fn from(flags: DirtyFlags) -> Self {
        flags.bits
    }
}

/// The kind of a [`Light`], tagging which light node the renderer builds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LightKind {
    /// An ambient light.
    #[default]
    Ambient,
    /// A hemisphere light.
    Hemisphere,
    /// A directional light (optionally cascading).
    Directional,
    /// A point light.
    Point,
    /// A spotlight.
    Spot,
    /// A rectangular area light.
    RectArea,
    /// A spherical-harmonics light probe.
    LightProbe,
}

/// Serialisable shadow configuration shared by every light type.
///
/// The layout is `#[repr(C)]` so it can be uploaded to the GPU as a uniform.
/// Defaults match Three.js `DirectionalLightShadow`: a 512x512 map, a
/// left/right/top/bottom of +/-5, near 0.5 and far 500.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadowConfig {
    /// Shadow map resolution in pixels.
    pub map_size: [u32; 2],
    /// Depth bias applied to the shadow lookup.
    pub bias: f32,
    /// Normal offset applied to the shadow lookup.
    pub normal_bias: f32,
    /// PCF blur radius.
    pub radius: f32,
    /// Number of PCF blur samples.
    pub blur_samples: u32,
    /// Shadow camera near plane.
    pub camera_near: f32,
    /// Shadow camera far plane.
    pub camera_far: f32,
    /// Shadow camera left plane.
    pub camera_left: f32,
    /// Shadow camera right plane.
    pub camera_right: f32,
    /// Shadow camera top plane.
    pub camera_top: f32,
    /// Shadow camera bottom plane.
    pub camera_bottom: f32,
}

impl Default for ShadowConfig {
    fn default() -> Self {
        Self {
            map_size: [512, 512],
            bias: 0.0,
            normal_bias: 0.0,
            radius: 1.0,
            blur_samples: 8,
            camera_near: 0.5,
            camera_far: 500.0,
            camera_left: -5.0,
            camera_right: 5.0,
            camera_top: 5.0,
            camera_bottom: -5.0,
        }
    }
}

/// The renderable payload of a mesh object.
///
/// A `Mesh` is stored in [`World::meshes`] and referenced from an
/// `Object3D` whose [`ObjectKind`](crate::ObjectKind) is
/// `ObjectKind::Mesh(handle)`. Geometry and material are handles into the
/// type-erased resource arenas, so a mesh can be built before its geometry is
/// inserted.
#[derive(Clone, Debug, PartialEq)]
pub struct Mesh {
    /// Handle to the geometry resource.
    pub geometry: GeometryHandle,
    /// Handle to the material resource.
    pub material: MaterialHandle,
    /// Morph target weights, typically in `[0, 1]`.
    pub morph_target_influences: Vec<f32>,
    /// Morph target name to attribute index.
    pub morph_target_dictionary: HashMap<String, u32>,
    /// Optional skeleton for skinned meshes.
    pub skeleton: Option<SkeletonHandle>,
    /// Bind matrix for skinning.
    pub bind_matrix: Matrix4,
    /// Inverse bind matrix for skinning.
    pub bind_matrix_inverse: Matrix4,
    /// `(start, count)` draw range; `count == u32::MAX` means "draw all".
    pub draw_range: (u32, u32),
    /// Instance count; `0` means the mesh is not instanced.
    pub instance_count: u32,
}

impl Mesh {
    /// Creates a mesh with null geometry/material handles and identity bind
    /// matrices.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl Default for Mesh {
    fn default() -> Self {
        Self {
            geometry: GeometryHandle::NULL,
            material: MaterialHandle::NULL,
            morph_target_influences: Vec::new(),
            morph_target_dictionary: HashMap::new(),
            skeleton: None,
            bind_matrix: Matrix4::identity(),
            bind_matrix_inverse: Matrix4::identity(),
            draw_range: (0, u32::MAX),
            instance_count: 0,
        }
    }
}

/// The renderable payload of a light object.
///
/// A `Light` is stored in [`World::lights`] and referenced from an `Object3D`
/// whose [`ObjectKind`](crate::ObjectKind) is `ObjectKind::Light(handle)`.
#[derive(Clone, Debug, PartialEq)]
pub struct Light {
    /// The light kind, selecting the renderer's light node.
    pub kind: LightKind,
    /// Light color.
    pub color: Color,
    /// Light intensity (Three.js default is `1`).
    pub intensity: f32,
    /// Whether the light casts shadows.
    pub cast_shadow: bool,
    /// Optional shadow configuration.
    pub shadow: Option<ShadowConfig>,
}

impl Light {
    /// Creates a white ambient light with intensity `1` and no shadows.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl Default for Light {
    fn default() -> Self {
        Self {
            kind: LightKind::Ambient,
            color: Color {
                r: 1.0,
                g: 1.0,
                b: 1.0,
            },
            intensity: 1.0,
            cast_shadow: false,
            shadow: None,
        }
    }
}

/// The kind of resource associated with an object, used when cascading a
/// removal through the arenas.
enum AssociatedKind {
    None,
    Mesh(MeshHandle),
    Camera(CameraHandle),
    Light(LightHandle),
}

/// The structure-of-arrays scene storage.
///
/// See the [module documentation](self) for the arena layout. All mutation is
/// explicit through `&mut self`; there are no interior-mutable reference
/// counted cells anywhere in the scene graph.
pub struct World {
    /// The AoS object graph.
    pub objects: Arena<Object3D>,
    /// Mesh payloads.
    pub meshes: Arena<Mesh>,
    /// Camera payloads.
    pub cameras: Arena<Camera>,
    /// Light payloads.
    pub lights: Arena<Light>,
    /// Type-erased geometry resources.
    pub geometries: Arena<Box<dyn Resource>>,
    /// Type-erased material resources.
    pub materials: Arena<Box<dyn Resource>>,
    /// Type-erased texture resources.
    pub textures: Arena<Box<dyn Resource>>,

    /// World matrices, indexed by `ObjectHandle::index()`.
    pub world_matrices: Vec<Matrix4>,
    /// Bounding spheres, indexed by `ObjectHandle::index()`.
    pub bounding_spheres: Vec<Sphere>,
    /// Dirty flags, indexed by `ObjectHandle::index()`.
    pub dirty: Vec<DirtyFlags>,
    /// Visibility, indexed by `ObjectHandle::index()`.
    pub visible: Vec<bool>,
}

impl World {
    /// Creates an empty world with no objects and empty SoA arrays.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self {
            objects: Arena::new(),
            meshes: Arena::new(),
            cameras: Arena::new(),
            lights: Arena::new(),
            geometries: Arena::new(),
            materials: Arena::new(),
            textures: Arena::new(),
            world_matrices: Vec::new(),
            bounding_spheres: Vec::new(),
            dirty: Vec::new(),
            visible: Vec::new(),
        }
    }

    // ------------------------------------------------------------------
    // Insertion
    // ------------------------------------------------------------------

    /// Inserts an object into the object arena, growing the SoA hot arrays and
    /// seeding them from the object's current transform and visibility.
    #[must_use]
    pub fn insert_object(&mut self, mut object: Object3D) -> ObjectHandle {
        let matrix_world = object.matrix_world;
        let visible = object.visible;
        // A fresh default node matches the Object3D.js defaults (clean flag).
        // If the caller pre-configured a non-default transform before insertion,
        // mark it so the first Scene transform pass recomputes its matrices.
        if object.position != Vector3::ZERO
            || object.quaternion != Quaternion::identity()
            || object.scale != Vector3::ONE
        {
            object.matrix_world_needs_update = true;
        }
        let handle = ObjectHandle::from_handle(self.objects.insert_handle(object));
        self.ensure_soa();
        let index = handle.index();
        self.world_matrices[index] = matrix_world;
        self.bounding_spheres[index] = empty_sphere();
        self.dirty[index] = DirtyFlags::LOCAL | DirtyFlags::WORLD | DirtyFlags::BOUNDS;
        self.visible[index] = visible;
        handle
    }

    /// Inserts a mesh payload and returns its handle.
    #[must_use]
    pub fn insert_mesh(&mut self, mesh: Mesh) -> MeshHandle {
        MeshHandle::from_handle(self.meshes.insert_handle(mesh))
    }

    /// Inserts a camera payload and returns its handle.
    #[must_use]
    pub fn insert_camera(&mut self, camera: Camera) -> CameraHandle {
        CameraHandle::from_handle(self.cameras.insert_handle(camera))
    }

    /// Inserts a light payload and returns its handle.
    #[must_use]
    pub fn insert_light(&mut self, light: Light) -> LightHandle {
        LightHandle::from_handle(self.lights.insert_handle(light))
    }

    /// Inserts a geometry resource of any `'static + Send + Sync` type.
    #[must_use]
    pub fn insert_geometry<G: 'static + Send + Sync>(&mut self, geometry: G) -> GeometryHandle {
        let boxed: Box<dyn Resource> = Box::new(geometry);
        GeometryHandle::from_handle(self.geometries.insert_handle(boxed))
    }

    /// Inserts a material resource of any `'static + Send + Sync` type.
    #[must_use]
    pub fn insert_material<M: 'static + Send + Sync>(&mut self, material: M) -> MaterialHandle {
        let boxed: Box<dyn Resource> = Box::new(material);
        MaterialHandle::from_handle(self.materials.insert_handle(boxed))
    }

    /// Inserts a texture resource of any `'static + Send + Sync` type.
    #[must_use]
    pub fn insert_texture<T: 'static + Send + Sync>(&mut self, texture: T) -> TextureHandle {
        let boxed: Box<dyn Resource> = Box::new(texture);
        TextureHandle::from_handle(self.textures.insert_handle(boxed))
    }

    // ------------------------------------------------------------------
    // Object / payload access
    // ------------------------------------------------------------------

    /// Returns the object addressed by `handle`, if it is live.
    #[inline]
    #[must_use]
    pub fn object(&self, handle: ObjectHandle) -> Option<&Object3D> {
        self.objects.get_handle(handle.get())
    }

    /// Returns an exclusive reference to the object addressed by `handle`.
    #[inline]
    #[must_use]
    pub fn object_mut(&mut self, handle: ObjectHandle) -> Option<&mut Object3D> {
        if !self.objects.contains_handle(handle.get()) {
            return None;
        }
        self.mark_transform_dirty(handle);
        self.objects.get_mut_handle(handle.get())
    }

    /// Marks `handle` and its ancestor chain as transform-dirty so the next
    /// [`Scene::update_matrix_world`](crate::Scene::update_matrix_world) visits
    /// only the affected subtree. O(1) for clean scenes; the ancestor walk
    /// stops at the first already-dirty ancestor.
    pub(crate) fn mark_transform_dirty(&mut self, handle: ObjectHandle) {
        let Some(index) = self.dirty.get_mut(handle.index()) else {
            return;
        };
        index.insert(DirtyFlags::WORLD);
        if let Some(object) = self.objects.get_mut_handle(handle.get()) {
            object.matrix_world_needs_update = true;
        }
        let mut current = self
            .objects
            .get_handle(handle.get())
            .and_then(|object| object.parent);
        while let Some(ancestor) = current {
            let Some(slot) = self.dirty.get_mut(ancestor.index()) else {
                break;
            };
            if slot.contains(DirtyFlags::WORLD) {
                break;
            }
            slot.insert(DirtyFlags::WORLD);
            current = self
                .objects
                .get_handle(ancestor.get())
                .and_then(|object| object.parent);
        }
    }

    /// Returns the mesh payload addressed by `handle`, if it is live.
    #[inline]
    #[must_use]
    pub fn mesh(&self, handle: MeshHandle) -> Option<&Mesh> {
        self.meshes.get_handle(handle.get())
    }

    /// Returns an exclusive reference to the mesh payload addressed by `handle`.
    #[inline]
    #[must_use]
    pub fn mesh_mut(&mut self, handle: MeshHandle) -> Option<&mut Mesh> {
        self.meshes.get_mut_handle(handle.get())
    }

    /// Returns the camera payload addressed by `handle`, if it is live.
    #[inline]
    #[must_use]
    pub fn camera(&self, handle: CameraHandle) -> Option<&Camera> {
        self.cameras.get_handle(handle.get())
    }

    /// Returns an exclusive reference to the camera payload addressed by `handle`.
    #[inline]
    #[must_use]
    pub fn camera_mut(&mut self, handle: CameraHandle) -> Option<&mut Camera> {
        self.cameras.get_mut_handle(handle.get())
    }

    /// Returns the light payload addressed by `handle`, if it is live.
    #[inline]
    #[must_use]
    pub fn light(&self, handle: LightHandle) -> Option<&Light> {
        self.lights.get_handle(handle.get())
    }

    /// Returns an exclusive reference to the light payload addressed by `handle`.
    #[inline]
    #[must_use]
    pub fn light_mut(&mut self, handle: LightHandle) -> Option<&mut Light> {
        self.lights.get_mut_handle(handle.get())
    }

    // ------------------------------------------------------------------
    // Type-erased resource access (downcast)
    // ------------------------------------------------------------------

    /// Returns the geometry resource addressed by `handle`, downcast to `G`.
    ///
    /// Returns `None` if the handle is stale or the concrete type is not `G`.
    ///
    /// # Note
    ///
    /// The [`Resource`] blanket impl also covers `Box<dyn Resource>`, so callers
    /// must deref to `&dyn Resource` (via `Box::as_ref`) before downcasting;
    /// these accessors do that for you.
    #[inline]
    #[must_use]
    pub fn geometry<G: 'static>(&self, handle: GeometryHandle) -> Option<&G> {
        self.geometries
            .get_handle(handle.get())
            .and_then(|resource| resource.as_ref().as_any().downcast_ref::<G>())
    }

    /// Returns an exclusive reference to the geometry resource addressed by
    /// `handle`, downcast to `G`.
    #[inline]
    #[must_use]
    pub fn geometry_mut<G: 'static>(&mut self, handle: GeometryHandle) -> Option<&mut G> {
        self.geometries
            .get_mut_handle(handle.get())
            .and_then(|resource| resource.as_mut().as_any_mut().downcast_mut::<G>())
    }

    /// Returns the material resource addressed by `handle`, downcast to `M`.
    #[inline]
    #[must_use]
    pub fn material<M: 'static>(&self, handle: MaterialHandle) -> Option<&M> {
        self.materials
            .get_handle(handle.get())
            .and_then(|resource| resource.as_ref().as_any().downcast_ref::<M>())
    }

    /// Returns an exclusive reference to the material resource addressed by
    /// `handle`, downcast to `M`.
    #[inline]
    #[must_use]
    pub fn material_mut<M: 'static>(&mut self, handle: MaterialHandle) -> Option<&mut M> {
        self.materials
            .get_mut_handle(handle.get())
            .and_then(|resource| resource.as_mut().as_any_mut().downcast_mut::<M>())
    }

    /// Returns the texture resource addressed by `handle`, downcast to `T`.
    #[inline]
    #[must_use]
    pub fn texture<T: 'static>(&self, handle: TextureHandle) -> Option<&T> {
        self.textures
            .get_handle(handle.get())
            .and_then(|resource| resource.as_ref().as_any().downcast_ref::<T>())
    }

    /// Returns an exclusive reference to the texture resource addressed by
    /// `handle`, downcast to `T`.
    #[inline]
    #[must_use]
    pub fn texture_mut<T: 'static>(&mut self, handle: TextureHandle) -> Option<&mut T> {
        self.textures
            .get_mut_handle(handle.get())
            .and_then(|resource| resource.as_mut().as_any_mut().downcast_mut::<T>())
    }

    // ------------------------------------------------------------------
    // Removal
    // ------------------------------------------------------------------

    /// Removes an object and its entire subtree, plus any mesh / camera / light
    /// payload associated with the removed objects.
    ///
    /// The object is detached from its parent's child list. The SoA hot-array
    /// entries for every removed dense index are reset so a stale index can
    /// never be rendered. The root object is returned.
    pub fn remove_object(&mut self, handle: ObjectHandle) -> Option<Object3D> {
        if !self.objects.contains_handle(handle.get()) {
            return None;
        }

        // Detach from the parent (which may itself be part of the subtree).
        let parent = self
            .objects
            .get_handle(handle.get())
            .and_then(|object| object.parent);
        if let Some(parent) = parent
            && let Some(parent_object) = self.objects.get_mut_handle(parent.get())
        {
            parent_object.children.retain(|child| *child != handle);
        }

        // Collect the subtree with an explicit stack: deep hierarchies must not
        // overflow the call stack.
        let mut stack = vec![handle];
        let mut visited: HashSet<ObjectHandle> = HashSet::new();
        let mut to_remove = Vec::new();
        while let Some(current) = stack.pop() {
            if !visited.insert(current) {
                continue;
            }
            if !self.objects.contains_handle(current.get()) {
                continue;
            }
            to_remove.push(current);
            if let Some(object) = self.objects.get_handle(current.get()) {
                stack.extend(object.children.iter().copied());
            }
        }

        let mut removed_root = None;
        for current in to_remove {
            match self.associated_kind(current) {
                AssociatedKind::Mesh(mesh) => {
                    let _ = self.remove_mesh(mesh);
                }
                AssociatedKind::Camera(camera) => {
                    let _ = self.remove_camera(camera);
                }
                AssociatedKind::Light(light) => {
                    let _ = self.remove_light(light);
                }
                AssociatedKind::None => {}
            }
            let index = current.index();
            if index < self.world_matrices.len() {
                self.world_matrices[index] = Matrix4::identity();
                self.bounding_spheres[index] = empty_sphere();
                self.dirty[index] = DirtyFlags::NONE;
                self.visible[index] = false;
            }
            let removed = self.objects.remove_handle(current.get());
            if current == handle {
                removed_root = removed;
            }
        }
        removed_root
    }

    /// Removes a mesh payload, returning it if it was live.
    #[must_use]
    pub fn remove_mesh(&mut self, handle: MeshHandle) -> Option<Mesh> {
        self.meshes.remove_handle(handle.get())
    }

    /// Removes a camera payload, returning it if it was live.
    #[must_use]
    pub fn remove_camera(&mut self, handle: CameraHandle) -> Option<Camera> {
        self.cameras.remove_handle(handle.get())
    }

    /// Removes a light payload, returning it if it was live.
    #[must_use]
    pub fn remove_light(&mut self, handle: LightHandle) -> Option<Light> {
        self.lights.remove_handle(handle.get())
    }

    /// Removes a geometry resource, returning the type-erased box if it was live.
    #[must_use]
    pub fn remove_geometry(&mut self, handle: GeometryHandle) -> Option<Box<dyn Resource>> {
        self.geometries.remove_handle(handle.get())
    }

    /// Removes a material resource, returning the type-erased box if it was live.
    #[must_use]
    pub fn remove_material(&mut self, handle: MaterialHandle) -> Option<Box<dyn Resource>> {
        self.materials.remove_handle(handle.get())
    }

    /// Removes a texture resource, returning the type-erased box if it was live.
    #[must_use]
    pub fn remove_texture(&mut self, handle: TextureHandle) -> Option<Box<dyn Resource>> {
        self.textures.remove_handle(handle.get())
    }

    // ------------------------------------------------------------------
    // SoA hot-array access
    // ------------------------------------------------------------------

    /// Returns the world matrix of a live object.
    #[inline]
    #[must_use]
    pub fn world_matrix(&self, handle: ObjectHandle) -> Option<&Matrix4> {
        if !self.objects.contains_handle(handle.get()) {
            return None;
        }
        self.world_matrices.get(handle.index())
    }

    /// Returns an exclusive reference to the world matrix of a live object.
    #[inline]
    #[must_use]
    pub fn world_matrix_mut(&mut self, handle: ObjectHandle) -> Option<&mut Matrix4> {
        if !self.objects.contains_handle(handle.get()) {
            return None;
        }
        self.world_matrices.get_mut(handle.index())
    }

    /// Returns the bounding sphere of a live object.
    #[inline]
    #[must_use]
    pub fn bounding_sphere(&self, handle: ObjectHandle) -> Option<&Sphere> {
        if !self.objects.contains_handle(handle.get()) {
            return None;
        }
        self.bounding_spheres.get(handle.index())
    }

    /// Returns an exclusive reference to the bounding sphere of a live object.
    #[inline]
    #[must_use]
    pub fn bounding_sphere_mut(&mut self, handle: ObjectHandle) -> Option<&mut Sphere> {
        if !self.objects.contains_handle(handle.get()) {
            return None;
        }
        self.bounding_spheres.get_mut(handle.index())
    }

    /// Returns the dirty flags of a live object.
    #[inline]
    #[must_use]
    pub fn dirty_flags(&self, handle: ObjectHandle) -> Option<DirtyFlags> {
        if !self.objects.contains_handle(handle.get()) {
            return None;
        }
        self.dirty.get(handle.index()).copied()
    }

    /// Returns the visibility of a live object.
    #[inline]
    #[must_use]
    pub fn is_visible(&self, handle: ObjectHandle) -> Option<bool> {
        if !self.objects.contains_handle(handle.get()) {
            return None;
        }
        self.visible.get(handle.index()).copied()
    }

    /// Sets the visibility of a live object, returning `false` if it is stale.
    pub fn set_visible(&mut self, handle: ObjectHandle, visible: bool) -> bool {
        if !self.objects.contains_handle(handle.get()) {
            return false;
        }
        let Some(slot) = self.visible.get_mut(handle.index()) else {
            return false;
        };
        *slot = visible;
        true
    }

    /// Marks a live object dirty with `flags`, returning `false` if it is stale.
    pub fn mark_dirty(&mut self, handle: ObjectHandle, flags: DirtyFlags) -> bool {
        if !self.objects.contains_handle(handle.get()) {
            return false;
        }
        let Some(slot) = self.dirty.get_mut(handle.index()) else {
            return false;
        };
        slot.insert(flags);
        true
    }

    /// Clears `flags` from a live object's dirty set, returning `false` if the
    /// object is stale.
    pub fn clear_dirty(&mut self, handle: ObjectHandle, flags: DirtyFlags) -> bool {
        if !self.objects.contains_handle(handle.get()) {
            return false;
        }
        let Some(slot) = self.dirty.get_mut(handle.index()) else {
            return false;
        };
        slot.remove(flags);
        true
    }

    /// Grows every SoA hot array to the object arena's dense slot count.
    ///
    /// Call this after mutating [`World::objects`] directly (for example with
    /// `world.objects.insert(...)`) so that every dense index stays
    /// addressable.
    pub fn ensure_soa(&mut self) {
        let slots = self.objects.slots_len();
        if self.world_matrices.len() < slots {
            self.world_matrices.resize(slots, Matrix4::identity());
        }
        if self.bounding_spheres.len() < slots {
            self.bounding_spheres.resize(slots, empty_sphere());
        }
        if self.dirty.len() < slots {
            self.dirty.resize(slots, DirtyFlags::NONE);
        }
        if self.visible.len() < slots {
            self.visible.resize(slots, false);
        }
    }

    /// Returns the length every SoA hot array must have.
    #[inline]
    #[must_use]
    pub fn soa_len(&self) -> usize {
        self.objects.slots_len()
    }

    // ------------------------------------------------------------------
    // Bookkeeping
    // ------------------------------------------------------------------

    /// Returns the number of live objects.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.objects.len()
    }

    /// Returns `true` if no objects are live.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.objects.is_empty()
    }

    /// Drops every object, payload and resource, and clears the SoA arrays.
    pub fn clear(&mut self) {
        self.objects.clear();
        self.meshes.clear();
        self.cameras.clear();
        self.lights.clear();
        self.geometries.clear();
        self.materials.clear();
        self.textures.clear();
        self.world_matrices.clear();
        self.bounding_spheres.clear();
        self.dirty.clear();
        self.visible.clear();
    }

    /// Returns the payload kind associated with an object, if any.
    fn associated_kind(&self, handle: ObjectHandle) -> AssociatedKind {
        match self
            .objects
            .get_handle(handle.get())
            .map(|object| &object.kind)
        {
            Some(ObjectKind::Mesh(mesh)) => AssociatedKind::Mesh(*mesh),
            Some(ObjectKind::Camera(camera)) => AssociatedKind::Camera(*camera),
            Some(ObjectKind::Light(light)) => AssociatedKind::Light(*light),
            _ => AssociatedKind::None,
        }
    }
}

impl Default for World {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for World {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("World")
            .field("objects", &self.objects)
            .field("meshes", &self.meshes)
            .field("cameras", &self.cameras)
            .field("lights", &self.lights)
            .field("geometries", &self.geometries)
            .field("materials", &self.materials)
            .field("textures", &self.textures)
            .field("world_matrices", &self.world_matrices.len())
            .field("bounding_spheres", &self.bounding_spheres.len())
            .field("dirty", &self.dirty.len())
            .field("visible", &self.visible.len())
            .finish()
    }
}

/// The zero-radius sphere used to seed and reset bounding-sphere slots.
fn empty_sphere() -> Sphere {
    Sphere {
        center: Vector3::ZERO,
        radius: 0.0,
    }
}

#[cfg(test)]
mod tests {
    // Boolean emptiness checks are intentional in these tests: they read more
    // naturally than comparing against an empty slice and the values are small.
    #![allow(
        clippy::assert_is_empty,
        reason = "boolean emptiness checks are intentional in tests"
    )]
    // `Object3D` has a private `events` field, so it cannot be built with
    // struct-update syntax from this module; field assignment is the only way.
    #![allow(
        clippy::field_reassign_with_default,
        reason = "Object3D has a private field"
    )]

    use super::*;
    use crate::handle::Handle;

    /// A concrete geometry type used to exercise the type-erased resource
    /// downcast.
    #[derive(Debug, Clone, PartialEq)]
    struct TestGeometry {
        vertices: u32,
    }

    /// A concrete material type.
    #[derive(Debug, Clone, PartialEq)]
    struct TestMaterial {
        name: String,
    }

    /// A concrete texture type.
    #[derive(Debug, Clone, PartialEq)]
    struct TestTexture {
        size: u32,
    }

    #[test]
    fn dirty_flags_bitwise() {
        assert_eq!(DirtyFlags::NONE.bits(), 0);
        assert_eq!(DirtyFlags::LOCAL.bits(), 1);
        assert_eq!(DirtyFlags::WORLD.bits(), 2);
        assert_eq!(DirtyFlags::BOUNDS.bits(), 4);
        assert_eq!(DirtyFlags::VISIBILITY.bits(), 8);
        assert_eq!(DirtyFlags::ALL.bits(), 0b1111);
        assert_eq!(DirtyFlags::default(), DirtyFlags::NONE);

        let combined = DirtyFlags::LOCAL | DirtyFlags::WORLD;
        assert_eq!(combined.bits(), 0b11);
        assert!(combined.contains(DirtyFlags::LOCAL));
        assert!(combined.contains(DirtyFlags::WORLD));
        assert!(!combined.contains(DirtyFlags::BOUNDS));
        assert!(combined.intersects(DirtyFlags::WORLD));
        assert!(!DirtyFlags::LOCAL.intersects(DirtyFlags::WORLD));

        let mut flags = DirtyFlags::empty();
        assert!(flags.is_empty());
        flags.insert(DirtyFlags::BOUNDS);
        assert_eq!(flags, DirtyFlags::BOUNDS);
        flags.insert(DirtyFlags::VISIBILITY);
        assert_eq!(flags, DirtyFlags::BOUNDS | DirtyFlags::VISIBILITY);
        flags.remove(DirtyFlags::BOUNDS);
        assert_eq!(flags, DirtyFlags::VISIBILITY);
        flags.toggle(DirtyFlags::VISIBILITY);
        assert!(flags.is_empty());
        flags.set(DirtyFlags::LOCAL, true);
        assert!(flags.contains(DirtyFlags::LOCAL));
        flags.set(DirtyFlags::LOCAL, false);
        assert!(flags.is_empty());

        assert!(DirtyFlags::all().is_all());
        assert!(!DirtyFlags::LOCAL.is_all());
        assert_eq!(DirtyFlags::from_bits(0b1111), Some(DirtyFlags::all()));
        assert_eq!(DirtyFlags::from_bits(0b10000), None);
        assert_eq!(DirtyFlags::from_bits_truncate(0b10000).bits(), 0);
        assert_eq!(DirtyFlags::from_bits_retain(0b10000).bits(), 0b10000);

        assert_eq!(
            DirtyFlags::all() - DirtyFlags::LOCAL,
            DirtyFlags::WORLD | DirtyFlags::BOUNDS | DirtyFlags::VISIBILITY
        );
        assert_eq!(!DirtyFlags::LOCAL, DirtyFlags::all() - DirtyFlags::LOCAL);
        assert_eq!(
            DirtyFlags::LOCAL ^ DirtyFlags::WORLD,
            DirtyFlags::LOCAL | DirtyFlags::WORLD
        );
        assert_eq!(DirtyFlags::LOCAL & DirtyFlags::WORLD, DirtyFlags::NONE);
        assert_eq!(u8::from(DirtyFlags::WORLD), 2);

        let mut assign = DirtyFlags::NONE;
        assign |= DirtyFlags::LOCAL;
        assign &= DirtyFlags::LOCAL | DirtyFlags::BOUNDS;
        assign ^= DirtyFlags::BOUNDS;
        assign -= DirtyFlags::LOCAL;
        assign -= DirtyFlags::BOUNDS;
        assert!(assign.is_empty());

        assert_eq!(
            DirtyFlags::LOCAL.union(DirtyFlags::WORLD),
            DirtyFlags::LOCAL | DirtyFlags::WORLD
        );
        assert_eq!(
            DirtyFlags::LOCAL.intersection(DirtyFlags::WORLD),
            DirtyFlags::NONE
        );
        assert_eq!(
            DirtyFlags::LOCAL.difference(DirtyFlags::WORLD),
            DirtyFlags::LOCAL
        );
        assert_eq!(
            DirtyFlags::LOCAL.symmetric_difference(DirtyFlags::LOCAL),
            DirtyFlags::NONE
        );
        assert_eq!(
            DirtyFlags::LOCAL.complement(),
            DirtyFlags::all() - DirtyFlags::LOCAL
        );
    }

    #[test]
    fn world_is_send_sync() {
        // The scene graph must be shareable across rayon workers: no
        // Rc<RefCell<T>> and no Arc<Mutex<T>> anywhere.
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<World>();
        assert_send_sync::<Arena<Object3D>>();
        assert_send_sync::<Arena<Mesh>>();
        assert_send_sync::<Arena<Camera>>();
        assert_send_sync::<Arena<Light>>();
        assert_send_sync::<Arena<Box<dyn Resource>>>();
        assert_send_sync::<DirtyFlags>();
        assert_send_sync::<Handle>();
        assert_send_sync::<ObjectHandle>();
        assert_send_sync::<Mesh>();
        assert_send_sync::<Light>();
        assert_send_sync::<ShadowConfig>();
    }

    #[test]
    fn world_new_empty() {
        let world = World::new();
        assert!(world.is_empty());
        assert_eq!(world.len(), 0);
        assert!(world.world_matrices.is_empty());
        assert!(world.bounding_spheres.is_empty());
        assert!(world.dirty.is_empty());
        assert!(world.visible.is_empty());
        assert_eq!(world.soa_len(), 0);
        let debug = format!("{world:?}");
        assert!(debug.contains("World"));
        assert!(debug.contains("objects"));
    }

    #[test]
    fn world_soa_arrays_len_match() {
        let mut world = World::new();
        for _ in 0..5 {
            let _ = world.insert_object(Object3D::default());
        }
        assert_eq!(world.objects.len(), 5);
        assert_eq!(world.world_matrices.len(), 5);
        assert_eq!(world.bounding_spheres.len(), 5);
        assert_eq!(world.dirty.len(), 5);
        assert_eq!(world.visible.len(), 5);
        assert_eq!(world.soa_len(), 5);

        // Removing an object does not shrink the SoA arrays: dense indices are
        // recycled, so the arrays stay addressable.
        let third = ObjectHandle::from_handle(Handle::new(2, 0));
        let _ = world.remove_object(third);
        assert_eq!(world.objects.len(), 4);
        assert_eq!(world.world_matrices.len(), 5);
        assert_eq!(world.bounding_spheres.len(), 5);
        assert_eq!(world.dirty.len(), 5);
        assert_eq!(world.visible.len(), 5);

        // The recycled dense index is reused, keeping the SoA length stable.
        let reused = world.insert_object(Object3D::default());
        assert_eq!(reused.index(), 2);
        assert_eq!(world.objects.len(), 5);
        assert_eq!(world.world_matrices.len(), 5);
        assert_eq!(world.bounding_spheres.len(), 5);
        assert_eq!(world.dirty.len(), 5);
        assert_eq!(world.visible.len(), 5);
    }

    #[test]
    fn world_insert_object_seeds_soa() {
        let mut world = World::new();
        let mut object = Object3D::default();
        object.visible = false;
        let handle = world.insert_object(object);

        assert_eq!(world.len(), 1);
        assert_eq!(world.world_matrix(handle), Some(&Matrix4::identity()));
        assert_eq!(
            world.bounding_sphere(handle),
            Some(&Sphere {
                center: Vector3::ZERO,
                radius: 0.0
            })
        );
        assert_eq!(
            world.dirty_flags(handle),
            Some(DirtyFlags::LOCAL | DirtyFlags::WORLD | DirtyFlags::BOUNDS)
        );
        assert_eq!(world.is_visible(handle), Some(false));

        // SoA mutation is visible through the accessors.
        assert!(world.set_visible(handle, true));
        assert_eq!(world.is_visible(handle), Some(true));
        assert!(world.mark_dirty(handle, DirtyFlags::BOUNDS));
        assert!(world.clear_dirty(handle, DirtyFlags::BOUNDS));
        assert_eq!(
            world.dirty_flags(handle),
            Some(DirtyFlags::LOCAL | DirtyFlags::WORLD)
        );
        assert!(!world.mark_dirty(Handle::NULL.into(), DirtyFlags::BOUNDS));
    }

    #[test]
    fn world_insert_geometry_typed() {
        let mut world = World::new();
        let geometry = world.insert_geometry(TestGeometry { vertices: 3 });
        let material = world.insert_material(TestMaterial {
            name: "mat".to_string(),
        });
        let texture = world.insert_texture(TestTexture { size: 4 });

        assert!(!geometry.is_null());
        assert!(!material.is_null());
        assert!(!texture.is_null());
        assert_eq!(geometry.index(), 0);
        assert_eq!(material.index(), 0);
        assert_eq!(texture.index(), 0);
        assert_eq!(world.geometries.len(), 1);
        assert_eq!(world.materials.len(), 1);
        assert_eq!(world.textures.len(), 1);

        assert_eq!(
            world.geometry::<TestGeometry>(geometry),
            Some(&TestGeometry { vertices: 3 })
        );
        assert_eq!(
            world.material::<TestMaterial>(material),
            Some(&TestMaterial {
                name: "mat".to_string()
            })
        );
        assert_eq!(
            world.texture::<TestTexture>(texture),
            Some(&TestTexture { size: 4 })
        );
        // A wrong type never downcasts.
        assert!(world.geometry::<TestMaterial>(geometry).is_none());
        assert!(world.material::<TestGeometry>(material).is_none());
        assert!(world.texture::<TestGeometry>(texture).is_none());
        // Null handles are dead.
        assert!(
            world
                .geometry::<TestGeometry>(GeometryHandle::NULL)
                .is_none()
        );
    }

    #[test]
    fn world_geometry_downcast() {
        let mut world = World::new();
        let geometry = world.insert_geometry(TestGeometry { vertices: 1 });

        // Mutable downcast writes through to the arena.
        {
            let mutable = world
                .geometry_mut::<TestGeometry>(geometry)
                .expect("geometry downcast");
            mutable.vertices = 42;
        }
        assert_eq!(
            world.geometry::<TestGeometry>(geometry),
            Some(&TestGeometry { vertices: 42 })
        );

        // The type-erased box exposes `as_any` / `as_any_mut`.
        let any = world
            .geometries
            .get_handle(geometry.get())
            .expect("live geometry")
            .as_ref()
            .as_any();
        assert!(any.is::<TestGeometry>());
        assert!(!any.is::<TestMaterial>());
        {
            let any_mut = world
                .geometries
                .get_mut_handle(geometry.get())
                .expect("live geometry")
                .as_mut()
                .as_any_mut();
            let downcast = any_mut.downcast_mut::<TestGeometry>().expect("downcast");
            downcast.vertices = 7;
        }
        assert_eq!(
            world.geometry::<TestGeometry>(geometry),
            Some(&TestGeometry { vertices: 7 })
        );

        // Removing the resource invalidates the handle.
        let removed = world.remove_geometry(geometry);
        assert!(removed.is_some());
        assert!(world.geometry::<TestGeometry>(geometry).is_none());
        assert!(world.geometry_mut::<TestGeometry>(geometry).is_none());
    }

    #[test]
    fn world_remove_object_cascades() {
        let mut world = World::new();

        // Parent group.
        let mut parent = Object3D::default();
        parent.name = "parent".to_string();
        let parent_handle = world.insert_object(parent);

        // Child object carrying a mesh payload.
        let mut child = Object3D::default();
        child.name = "child".to_string();
        child.parent = Some(parent_handle);
        let child_handle = world.insert_object(child);

        let mesh_handle = world.insert_mesh(Mesh::default());
        world.object_mut(child_handle).expect("child object").kind = ObjectKind::Mesh(mesh_handle);
        world
            .object_mut(parent_handle)
            .expect("parent object")
            .children
            .push(child_handle);

        assert_eq!(world.objects.len(), 2);
        assert_eq!(world.meshes.len(), 1);
        assert_eq!(
            world.object(child_handle).expect("child").parent,
            Some(parent_handle)
        );

        // Removing the parent removes the whole subtree and the associated mesh.
        let removed = world.remove_object(parent_handle);
        assert!(removed.is_some());
        assert_eq!(removed.expect("root").name, "parent");
        assert_eq!(world.objects.len(), 0);
        assert_eq!(world.meshes.len(), 0);
        assert!(world.object(child_handle).is_none());
        assert!(world.mesh(mesh_handle).is_none());
        assert!(world.object(parent_handle).is_none());

        // SoA entries are reset, not left dangling.
        let child_index = child_handle.index();
        assert!(!world.visible[child_index]);
        assert_eq!(world.dirty[child_index], DirtyFlags::NONE);
        assert_eq!(world.world_matrices[child_index], Matrix4::identity());
        assert_eq!(
            world.bounding_spheres[child_index].radius.to_bits(),
            0.0_f32.to_bits()
        );

        // Removing a stale handle is a no-op.
        assert!(world.remove_object(parent_handle).is_none());
    }

    #[test]
    fn world_remove_object_detaches_from_parent() {
        let mut world = World::new();
        let parent_handle = world.insert_object(Object3D::default());
        let mut child = Object3D::default();
        child.parent = Some(parent_handle);
        let child_handle = world.insert_object(child);
        world
            .object_mut(parent_handle)
            .expect("parent")
            .children
            .push(child_handle);

        let removed = world.remove_object(child_handle);
        assert!(removed.is_some());
        assert_eq!(world.objects.len(), 1);
        let parent = world.object(parent_handle).expect("parent survives");
        assert!(parent.children.is_empty());
    }

    #[test]
    fn world_payload_accessors() {
        let mut world = World::new();
        let mesh_handle = world.insert_mesh(Mesh {
            geometry: GeometryHandle::from_handle(Handle::new(0, 0)),
            material: MaterialHandle::from_handle(Handle::new(0, 0)),
            ..Mesh::default()
        });
        let camera_handle = world.insert_camera(Camera::default());
        let light_handle = world.insert_light(Light {
            kind: LightKind::Point,
            color: Color {
                r: 1.0,
                g: 0.5,
                b: 0.0,
            },
            intensity: 2.5,
            cast_shadow: true,
            shadow: Some(ShadowConfig::default()),
        });

        assert_eq!(world.mesh(mesh_handle).expect("mesh").geometry.index(), 0);
        assert!(world.camera(camera_handle).is_some());
        let light = world.light(light_handle).expect("light");
        assert_eq!(light.kind, LightKind::Point);
        assert!((light.intensity - 2.5).abs() < f32::EPSILON);
        assert!(light.cast_shadow);
        assert_eq!(light.shadow, Some(ShadowConfig::default()));

        // Mutable accessors.
        world.mesh_mut(mesh_handle).expect("mesh").instance_count = 4;
        assert_eq!(world.mesh(mesh_handle).expect("mesh").instance_count, 4);
        world.light_mut(light_handle).expect("light").intensity = 3.0;
        assert!((world.light(light_handle).expect("light").intensity - 3.0).abs() < f32::EPSILON);

        // Removal by handle.
        assert!(world.remove_mesh(mesh_handle).is_some());
        assert!(world.remove_camera(camera_handle).is_some());
        assert!(world.remove_light(light_handle).is_some());
        assert!(world.mesh(mesh_handle).is_none());
        assert!(world.camera(camera_handle).is_none());
        assert!(world.light(light_handle).is_none());
    }

    #[test]
    fn world_clear() {
        let mut world = World::new();
        let object = world.insert_object(Object3D::default());
        let _ = world.insert_mesh(Mesh::default());
        let _ = world.insert_geometry(TestGeometry { vertices: 1 });
        assert_eq!(world.len(), 1);

        world.clear();
        assert!(world.is_empty());
        assert!(world.world_matrices.is_empty());
        assert!(world.bounding_spheres.is_empty());
        assert!(world.dirty.is_empty());
        assert!(world.visible.is_empty());
        assert!(world.object(object).is_none());
        assert!(world.geometries.is_empty());
    }

    #[test]
    fn world_ensure_soa_after_direct_insertion() {
        let mut world = World::new();
        // Bypass `insert_object` to simulate direct arena mutation.
        let raw = world.objects.insert(Object3D::default());
        assert!(world.world_matrices.is_empty());
        world.ensure_soa();
        assert_eq!(world.world_matrices.len(), 1);
        assert_eq!(world.bounding_spheres.len(), 1);
        assert_eq!(world.dirty.len(), 1);
        assert_eq!(world.visible.len(), 1);
        let handle = ObjectHandle::from_handle(Handle::new(raw, 0));
        assert!(world.world_matrix(handle).is_some());
    }

    #[test]
    fn world_light_and_shadow_defaults() {
        let light = Light::default();
        assert_eq!(light.kind, LightKind::Ambient);
        assert_eq!(
            light.color,
            Color {
                r: 1.0,
                g: 1.0,
                b: 1.0
            }
        );
        assert!((light.intensity - 1.0).abs() < f32::EPSILON);
        assert!(!light.cast_shadow);
        assert_eq!(light.shadow, None);
        assert_eq!(Light::new(), Light::default());

        let shadow = ShadowConfig::default();
        assert_eq!(shadow.map_size, [512, 512]);
        assert!((shadow.bias - 0.0).abs() < f32::EPSILON);
        assert!((shadow.normal_bias - 0.0).abs() < f32::EPSILON);
        assert!((shadow.radius - 1.0).abs() < f32::EPSILON);
        assert_eq!(shadow.blur_samples, 8);
        assert!((shadow.camera_near - 0.5).abs() < f32::EPSILON);
        assert!((shadow.camera_far - 500.0).abs() < f32::EPSILON);
        assert!((shadow.camera_left - -5.0).abs() < f32::EPSILON);
        assert!((shadow.camera_right - 5.0).abs() < f32::EPSILON);
        assert!((shadow.camera_top - 5.0).abs() < f32::EPSILON);
        assert!((shadow.camera_bottom - -5.0).abs() < f32::EPSILON);
    }

    #[test]
    fn world_mesh_defaults() {
        let mesh = Mesh::default();
        assert!(mesh.geometry.is_null());
        assert!(mesh.material.is_null());
        assert!(mesh.morph_target_influences.is_empty());
        assert!(mesh.morph_target_dictionary.is_empty());
        assert_eq!(mesh.skeleton, None);
        assert_eq!(mesh.bind_matrix, Matrix4::identity());
        assert_eq!(mesh.bind_matrix_inverse, Matrix4::identity());
        assert_eq!(mesh.draw_range, (0, u32::MAX));
        assert_eq!(mesh.instance_count, 0);
        assert_eq!(Mesh::new(), Mesh::default());
    }
}
