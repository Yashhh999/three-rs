//! Raycasting: [`Raycaster`], [`Intersection`] and the pluggable geometry hook.
//!
//! This module is a 1:1 Rust port of Three.js r188's `src/core/Raycaster.js`,
//! adapted to the arena-backed scene graph:
//!
//! * Three.js identifies objects by reference and calls `object.raycast()`;
//!   `three-rs` identifies objects by [`ObjectHandle`] and dispatches on
//!   [`ObjectKind`].
//! * Three.js reads `geometry.boundingSphere`; `three-rs` reads the SoA hot
//!   array [`World::bounding_spheres`], indexed by `ObjectHandle::index()`.
//! * Three.js sorts the result with `a.distance - b.distance`; `three-rs` uses
//!   a stable `sort_by` with `partial_cmp` (NaN distances compare equal).
//!
//! # Broad-phase raycast
//!
//! [`Raycaster::intersect_object`] performs the **broad phase**: it tests the
//! ray against each mesh's world-space bounding sphere and reports the sphere
//! surface hit. This is what the integration tests exercise and is enough for
//! picking, occlusion queries and LOD selection. Triangle-level intersection
//! is available separately through [`raycast_mesh_triangles`] and the
//! [`GeometryRaycast`] trait, which any geometry type can implement.
//!
//! # Layers, near and far
//!
//! An object is only tested when `object.layers.test(raycaster.layers)`.
//! Hits closer than [`Raycaster::near`] or farther than [`Raycaster::far`]
//! are discarded. Both are checked against the distance from the *original*
//! ray origin, exactly like `checkIntersection` in upstream `Mesh.js`.
//!
//! ```rust
//! use three_core::prelude::*;
//! use three_math::{Sphere, Vector3};
//!
//! let mut scene = Scene::new();
//! let geometry = scene.world.insert_geometry(());
//! let material = scene.world.insert_material(());
//! let mesh = scene.create_mesh(geometry, material);
//! let object: ObjectHandle = mesh.into();
//! let _ = scene.add(object);
//!
//! // Give the mesh a unit bounding sphere at the origin.
//! scene.world.bounding_spheres[object.index()] = Sphere {
//!     center: Vector3::ZERO,
//!     radius: 1.0,
//! };
//!
//! let mut raycaster = Raycaster::new();
//! let _ = raycaster.set(Vector3::new(0.0, 0.0, 5.0), Vector3::new(0.0, 0.0, -1.0));
//! let hits = raycaster.intersect_object(&scene, object, true);
//! assert_eq!(hits.len(), 1);
//! assert!((hits[0].distance - 4.0).abs() < 1e-4);
//! ```

use std::any::{Any, TypeId};
use std::cmp::Ordering;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Mutex, OnceLock};

use three_math::triangle::{get_barycoord, get_normal};
use three_math::{Matrix4, Ray, Vector2, Vector3};

use crate::camera::{Camera, CameraKind};
use crate::handle::{CameraHandle, GeometryHandle, MeshHandle, ObjectHandle};
use crate::layers::Layers;
use crate::object3d::{Object3D, ObjectKind};
use crate::scene::Scene;
use crate::world::{Mesh, World};

/// Parameters that configure raycasting, mirroring Three.js `raycaster.params`.
///
/// ```js
/// {
///   Mesh: {},
///   Line: { threshold: 1 },
///   LOD: {},
///   Points: { threshold: 1 },
///   Sprite: {}
/// }
/// ```
///
/// `threshold` is the precision of the raycaster when intersecting objects, in
/// world units. The empty parameter sets are placeholders for future
/// object-specific options, exactly like the upstream empty objects.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RaycasterParams {
    /// Mesh raycasting parameters (currently empty).
    pub mesh: MeshRaycastParams,
    /// Line raycasting parameters.
    pub line: LineRaycastParams,
    /// LOD raycasting parameters (currently empty).
    pub lod: LodRaycastParams,
    /// Points raycasting parameters.
    pub points: PointsRaycastParams,
    /// Sprite raycasting parameters (currently empty).
    pub sprite: SpriteRaycastParams,
}

impl Default for RaycasterParams {
    fn default() -> Self {
        Self {
            mesh: MeshRaycastParams,
            line: LineRaycastParams { threshold: 1.0 },
            lod: LodRaycastParams,
            points: PointsRaycastParams { threshold: 1.0 },
            sprite: SpriteRaycastParams,
        }
    }
}

/// Mesh raycasting parameters. Mirrors the upstream empty `Mesh: {}` object.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeshRaycastParams;

/// Line raycasting parameters. Mirrors the upstream `Line: { threshold: 1 }`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineRaycastParams {
    /// Precision of the line intersection test, in world units.
    pub threshold: f32,
}

impl Default for LineRaycastParams {
    fn default() -> Self {
        Self { threshold: 1.0 }
    }
}

/// LOD raycasting parameters. Mirrors the upstream empty `LOD: {}` object.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LodRaycastParams;

/// Points raycasting parameters. Mirrors the upstream `Points: { threshold: 1 }`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointsRaycastParams {
    /// Precision of the point intersection test, in world units.
    pub threshold: f32,
}

impl Default for PointsRaycastParams {
    fn default() -> Self {
        Self { threshold: 1.0 }
    }
}

/// Sprite raycasting parameters. Mirrors the upstream empty `Sprite: {}` object.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpriteRaycastParams;

/// The face that was intersected.
///
/// Mirrors the upstream `face` object `{ a, b, c, normal, materialIndex }`.
/// `a` / `b` / `c` are vertex indices (for indexed geometry) or the first
/// vertex index of the triangle (for non-indexed geometry). `normal` is the
/// geometric face normal in **local** space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Face {
    /// Index of the first vertex.
    pub a: u32,
    /// Index of the second vertex.
    pub b: u32,
    /// Index of the third vertex.
    pub c: u32,
    /// Geometric face normal, in local space.
    pub normal: Vector3,
    /// Material group index (0 for single-material meshes).
    pub material_index: u32,
}

/// A single raycast intersection.
///
/// Mirrors Three.js `Raycaster~Intersection`. Nullable upstream fields
/// (`distanceToRay`, `normal`, `face`, `uv`, `instanceId`) are modelled as
/// `Option`s.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Intersection {
    /// Distance from the ray's origin to the intersection point.
    pub distance: f32,
    /// Distance of the intersection to the nearest point on the ray.
    ///
    /// Only point-cloud style objects provide this; `None` for meshes.
    pub distance_to_ray: Option<f32>,
    /// Intersection point, in world coordinates.
    pub point: Vector3,
    /// Interpolated normal at the intersection point, in the local space of
    /// the intersected geometry. Flipped so it faces against the ray.
    pub normal: Option<Vector3>,
    /// The face that was intersected, or `None` for faceless objects.
    pub face: Option<Face>,
    /// The object that was intersected.
    pub object: ObjectHandle,
    /// U,V coordinates at the intersection point.
    pub uv: Option<Vector2>,
    /// Index of the instance hit on an `InstancedMesh`.
    pub instance_id: Option<u32>,
}

/// Errors produced by [`Raycaster::set_from_camera`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum RaycasterError {
    /// The camera handle does not address a live camera payload.
    #[error("Raycaster: camera handle is not a live camera")]
    MissingCamera,
    /// The camera kind is not supported by raycasting.
    ///
    /// Upstream `Raycaster.setFromCamera` throws for anything other than a
    /// perspective or orthographic camera.
    #[error("Raycaster: unsupported camera type")]
    UnsupportedCamera,
}

/// Which faces of a triangle are intersected.
///
/// Mirrors Three.js `Material.side` for the purpose of raycasting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RaycastSide {
    /// Only front faces are intersected (backface culling enabled).
    #[default]
    Front,
    /// Only back faces are intersected.
    Back,
    /// Both faces are intersected (no culling).
    Double,
}

/// A triangle group, mirroring Three.js `BufferGeometry.groups`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GeometryGroup {
    /// First index (or vertex) of the group.
    pub start: u32,
    /// Number of indices (or vertices) in the group.
    pub count: u32,
    /// Material index used for the group's faces.
    pub material_index: u32,
}

/// A triangle hit reported by a [`BoundsTree`].
///
/// Mirrors the closest-hit result of a BVH traversal: the source triangle
/// index, its three vertex indices, the ray parameter `t` (in the local space
/// of the ray that was traversed) and the barycentric coordinates of the hit
/// point within the triangle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoundsTreeHit {
    /// Index of the hit triangle in the geometry's triangle order.
    pub triangle: u32,
    /// The triangle's three vertex indices in the source geometry.
    pub vertices: [u32; 3],
    /// Ray parameter of the hit, in the local space of the traversed ray.
    pub t: f32,
    /// Barycentric coordinates of the hit point within the triangle.
    pub barycentric: Vector3,
}

/// A type-erased bounds tree that accelerates triangle raycasting.
///
/// `three-core` stores geometries type-erased and must not depend on
/// `three-geometries`, so an acceleration structure is accessed through this
/// object-safe trait. Implement it for your BVH (see `three-geometries::Bvh`)
/// and expose it from [`GeometryRaycast::bounds_tree`].
///
/// `ray_t` is the valid `t` range of `ray`; on success the implementation
/// should shrink `ray_t.end` to the hit parameter so callers can chain
/// queries.
pub trait BoundsTree: Send + Sync {
    /// Intersects `ray` with the tree, returning the closest triangle hit.
    ///
    /// `side` selects which faces are intersected (mirroring
    /// [`RaycastSide`]). Returns `None` when the ray misses the tree or every
    /// candidate triangle.
    fn intersect(
        &self,
        ray: &Ray,
        ray_t: &mut Range<f32>,
        side: RaycastSide,
    ) -> Option<BoundsTreeHit>;
}

/// A geometry that supports triangle-level raycasting.
///
/// Implement this trait for your geometry type (for example
/// `BufferGeometry` in `three-geometries`) and pass it to
/// [`raycast_mesh_triangles`] to get watertight triangle intersections with
/// interpolated UVs and normals. The trait only exposes raw vertex/index data,
/// so `three-core` never needs to name a concrete geometry type.
///
/// The default implementations make the optional accessors (normals, UVs,
/// index buffer, groups, bounds tree) genuinely optional: a geometry that only
/// provides positions still raycasts, it just produces no `uv` / `normal` on
/// the resulting [`Intersection`].
pub trait GeometryRaycast: Send + Sync {
    /// Number of vertices in the geometry.
    fn vertex_count(&self) -> u32;

    /// Position of vertex `index`, or `None` if out of range.
    fn position(&self, index: u32) -> Option<Vector3>;

    /// Normal of vertex `index`, or `None` if the geometry has no normals.
    fn normal(&self, index: u32) -> Option<Vector3> {
        let _ = index;
        None
    }

    /// UV of vertex `index`, or `None` if the geometry has no UVs.
    fn uv(&self, index: u32) -> Option<Vector2> {
        let _ = index;
        None
    }

    /// The `i`-th index, or `None` if the geometry is non-indexed.
    fn index(&self, i: u32) -> Option<u32> {
        let _ = i;
        None
    }

    /// Number of indices. Zero for non-indexed geometry.
    fn index_count(&self) -> u32 {
        0
    }

    /// Number of indices (or vertices, when non-indexed) consumed by a draw
    /// call — the WebGL `drawElements` / `drawArrays` count.
    fn draw_count(&self) -> u32 {
        let ic = self.index_count();
        if ic > 0 { ic } else { self.vertex_count() }
    }

    /// Local-space bounding sphere, if it has been computed.
    fn bounding_sphere(&self) -> Option<three_math::Sphere> {
        None
    }

    /// Local-space bounding box, if it has been computed.
    fn bounding_box(&self) -> Option<three_math::Box3> {
        None
    }

    /// Number of draw groups (multi-material meshes). Zero for single-material.
    fn group_count(&self) -> u32 {
        0
    }

    /// The `i`-th draw group, or `None` when `i >= group_count()`.
    fn group(&self, i: u32) -> Option<GeometryGroup> {
        let _ = i;
        None
    }

    /// The bounds tree, if one has been built for this geometry.
    ///
    /// When present, [`Raycaster::intersect_object`] uses it to answer
    /// triangle-accurate queries instead of the bounding-sphere broad phase.
    fn bounds_tree(&self) -> Option<&dyn BoundsTree> {
        None
    }
}

/// A raycaster for mouse picking and other intersection tests.
///
/// ```rust
/// use three_core::prelude::*;
/// use three_math::Vector3;
///
/// let mut raycaster = Raycaster::new();
/// let _ = raycaster.set(Vector3::new(0.0, 0.0, 5.0), Vector3::new(0.0, 0.0, -1.0));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Raycaster {
    /// The ray used for raycasting.
    pub ray: Ray,
    /// All results returned are further away than `near`. Cannot be negative.
    pub near: f32,
    /// All results returned are closer than `far`. Cannot be lower than `near`.
    pub far: f32,
    /// The camera used when raycasting view-dependent objects such as
    /// billboards. Set by [`Raycaster::set_from_camera`].
    pub camera: Option<CameraHandle>,
    /// Allows selectively ignoring objects that do not share a layer.
    pub layers: Layers,
    /// Object-specific raycasting parameters.
    pub params: RaycasterParams,
    /// Which faces of a triangle are intersected by the triangle-accurate
    /// (BVH) path. Mirrors Three.js `Material.side`; defaults to
    /// [`RaycastSide::Front`].
    ///
    /// The bounding-sphere broad phase is not face-aware, so this field only
    /// affects geometries that expose a [`GeometryRaycast::bounds_tree`].
    pub side: RaycastSide,
}

impl Raycaster {
    /// Creates a new raycaster with an identity ray.
    ///
    /// The ray origin is `(0, 0, 0)` and the direction is `(0, 0, -1)`
    /// (Three.js's default `Ray`). `near` is `0` and `far` is `Infinity`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            // Constructed from the public fields so the raycaster does not
            // depend on a particular `Ray` constructor signature.
            ray: Ray {
                origin: Vector3::ZERO,
                direction: Vector3::NEG_UNIT_Z,
            },
            near: 0.0,
            far: f32::INFINITY,
            camera: None,
            layers: Layers::new(),
            params: RaycasterParams::default(),
            side: RaycastSide::Front,
        }
    }

    /// Creates a raycaster from an origin and a (normalized) direction.
    ///
    /// `near` is `0` and `far` is `Infinity`.
    #[must_use]
    pub fn with_ray(origin: Vector3, direction: Vector3) -> Self {
        Self {
            ray: Ray { origin, direction },
            ..Self::new()
        }
    }

    /// Updates the ray with a new origin and direction by copying the values.
    ///
    /// The direction is assumed to be normalized for accurate distance
    /// calculations. Returns a mutable reference for chaining.
    pub fn set(&mut self, origin: Vector3, direction: Vector3) -> &mut Self {
        self.ray.origin = origin;
        self.ray.direction = direction;
        self
    }

    /// Uses the given NDC coordinates and camera to compute a new origin and
    /// direction for the internal ray.
    ///
    /// `coords` are normalized device coordinates: X and Y should be between
    /// `-1` and `1`. The camera's world matrix is read from `scene.world`
    /// (the camera object's `matrix_world`). On success,
    /// [`Raycaster::camera`] is set to `camera`.
    ///
    /// Returns [`RaycasterError::MissingCamera`] if the handle is stale and
    /// [`RaycasterError::UnsupportedCamera`] for camera kinds other than
    /// perspective / orthographic.
    pub fn set_from_camera(
        &mut self,
        coords: &Vector2,
        scene: &Scene,
        camera: CameraHandle,
    ) -> Result<&mut Self, RaycasterError> {
        let camera_data = scene
            .world
            .camera(camera)
            .ok_or(RaycasterError::MissingCamera)?;
        let camera_object: ObjectHandle = camera.into();
        // Read the arena's `matrix_world` (the authoritative value written by
        // `Scene::update_matrix_world`), not the SoA hot array.
        let camera_world = scene
            .world
            .object(camera_object)
            .map(|object| object.matrix_world)
            .ok_or(RaycasterError::MissingCamera)?;
        let result = self.set_from_camera_data(coords, camera_data, &camera_world, None)?;
        result.camera = Some(camera);
        Ok(result)
    }

    /// Like [`Raycaster::set_from_camera`], but takes the camera payload and
    /// its world matrix directly.
    ///
    /// Use this when you already have the `Camera` and its `matrix_world`
    /// (for example when raycasting from a render loop that caches them).
    /// [`Raycaster::camera`] is set to `camera_handle`.
    pub fn set_from_camera_data(
        &mut self,
        coords: &Vector2,
        camera: &Camera,
        camera_world: &Matrix4,
        camera_handle: Option<CameraHandle>,
    ) -> Result<&mut Self, RaycasterError> {
        let is_perspective = matches!(&camera.kind, CameraKind::Perspective { .. });
        let is_orthographic = matches!(&camera.kind, CameraKind::Orthographic { .. });
        if !is_perspective && !is_orthographic {
            return Err(RaycasterError::UnsupportedCamera);
        }

        // Delegate to the 1:1 port of the upstream math so the perspective and
        // orthographic branches stay bit-for-bit identical to Three.js.
        self.ray = self.ray.set_from_camera(
            coords,
            is_perspective,
            &camera.projection_matrix,
            &camera.projection_matrix_inverse,
            camera_world,
        );
        self.camera = camera_handle;
        Ok(self)
    }

    /// Uses the given WebXR controller world matrix to compute a new origin
    /// and direction for the internal ray.
    ///
    /// The ray's origin and direction are copied from the controller's world
    /// matrix: the origin is the matrix position and the direction is the
    /// matrix's `-Z` axis. Returns a mutable reference for chaining.
    pub fn set_from_xr_controller(&mut self, matrix_world: &Matrix4) -> &mut Self {
        self.ray.origin = self.ray.origin.set_from_matrix_position(matrix_world);
        let direction = Vector3::new(0.0, 0.0, -1.0).transform_direction(matrix_world);
        self.ray.direction = direction;
        self
    }

    /// Checks all intersections between the ray and `object` and its
    /// descendants. Intersections are returned sorted by distance, closest
    /// first.
    ///
    /// `recursive` controls whether descendants are checked. The result is a
    /// new `Vec`; use [`Raycaster::intersect_object_into`] to append to an
    /// existing buffer.
    #[must_use]
    pub fn intersect_object(
        &self,
        scene: &Scene,
        object: ObjectHandle,
        recursive: bool,
    ) -> Vec<Intersection> {
        self.intersect_object_world(&scene.world, object, recursive)
    }

    /// Like [`Raycaster::intersect_object`], but operates on a bare
    /// [`World`] instead of a [`Scene`].
    #[must_use]
    pub fn intersect_object_world(
        &self,
        world: &World,
        object: ObjectHandle,
        recursive: bool,
    ) -> Vec<Intersection> {
        let mut intersects = Vec::new();
        self.intersect_object_into_world(world, object, recursive, &mut intersects);
        intersects
    }

    /// Checks all intersections between the ray and `objects` and their
    /// descendants. Intersections are returned sorted by distance, closest
    /// first.
    #[must_use]
    pub fn intersect_objects(
        &self,
        scene: &Scene,
        objects: &[ObjectHandle],
        recursive: bool,
    ) -> Vec<Intersection> {
        self.intersect_objects_world(&scene.world, objects, recursive)
    }

    /// Like [`Raycaster::intersect_objects`], but operates on a bare
    /// [`World`].
    #[must_use]
    pub fn intersect_objects_world(
        &self,
        world: &World,
        objects: &[ObjectHandle],
        recursive: bool,
    ) -> Vec<Intersection> {
        let mut intersects = Vec::new();
        self.intersect_objects_into_world(world, objects, recursive, &mut intersects);
        intersects
    }

    /// Appends the intersections of `object` and its descendants to
    /// `intersects`, then sorts the whole buffer by distance.
    pub fn intersect_object_into(
        &self,
        scene: &Scene,
        object: ObjectHandle,
        recursive: bool,
        intersects: &mut Vec<Intersection>,
    ) {
        self.intersect_object_into_world(&scene.world, object, recursive, intersects);
    }

    /// Appends the intersections of `object` and its descendants to
    /// `intersects` (bare [`World`] variant), then sorts by distance.
    pub fn intersect_object_into_world(
        &self,
        world: &World,
        object: ObjectHandle,
        recursive: bool,
        intersects: &mut Vec<Intersection>,
    ) {
        intersect_world(world, object, self, intersects, recursive);
        sort_intersections(intersects);
    }

    /// Appends the intersections of `objects` and their descendants to
    /// `intersects`, then sorts the whole buffer by distance.
    pub fn intersect_objects_into(
        &self,
        scene: &Scene,
        objects: &[ObjectHandle],
        recursive: bool,
        intersects: &mut Vec<Intersection>,
    ) {
        self.intersect_objects_into_world(&scene.world, objects, recursive, intersects);
    }

    /// Appends the intersections of `objects` and their descendants to
    /// `intersects` (bare [`World`] variant), then sorts by distance.
    pub fn intersect_objects_into_world(
        &self,
        world: &World,
        objects: &[ObjectHandle],
        recursive: bool,
        intersects: &mut Vec<Intersection>,
    ) {
        for &object in objects {
            intersect_world(world, object, self, intersects, recursive);
        }
        sort_intersections(intersects);
    }
}

impl Default for Raycaster {
    fn default() -> Self {
        Self::new()
    }
}

/// A type-erased downcast from `&dyn Any` to `&dyn GeometryRaycast`.
type RaycastEraser = fn(&dyn Any) -> Option<&dyn GeometryRaycast>;

/// The registry of concrete geometry types that implement [`GeometryRaycast`].
///
/// `three-core` stores geometries type-erased (`Arena<Box<dyn Resource>>`) and
/// must not depend on `three-geometries`, so recovering a `&dyn GeometryRaycast`
/// from a resource handle needs a `TypeId`-keyed downcast function. Concrete
/// geometry crates register their type once with [`register_raycast_type`];
/// the raycaster then resolves handles without naming the concrete type.
fn raycast_erasers() -> &'static Mutex<HashMap<TypeId, RaycastEraser>> {
    static ERASERS: OnceLock<Mutex<HashMap<TypeId, RaycastEraser>>> = OnceLock::new();
    ERASERS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Erases the concrete type `T` of `any` into a [`GeometryRaycast`] trait
/// object, returning `None` when the type does not match.
fn erase_raycast<T: GeometryRaycast + 'static>(any: &dyn Any) -> Option<&dyn GeometryRaycast> {
    let value = any.downcast_ref::<T>()?;
    Some(value)
}

/// Registers the concrete geometry type `T` as raycastable.
///
/// `three-core` stores geometries type-erased, so a `TypeId`-keyed downcast
/// function is the only way to recover a `&dyn GeometryRaycast` from a resource
/// handle without a dependency on `three-geometries`. Call this once before
/// raycasting geometry of type `T` through [`Raycaster`]; `three-geometries`
/// does it automatically from `BufferGeometry::compute_bounds_tree`.
/// Registering an already-registered type is a no-op.
pub fn register_raycast_type<T: GeometryRaycast + 'static>() {
    let Ok(mut erasers) = raycast_erasers().lock() else {
        return;
    };
    erasers
        .entry(TypeId::of::<T>())
        .or_insert(erase_raycast::<T>);
}

impl World {
    /// Returns the geometry resource addressed by `handle` as a
    /// [`GeometryRaycast`] trait object.
    ///
    /// The concrete type must have been registered with
    /// [`register_raycast_type`] (three-geometries does this when a bounds
    /// tree is built). Returns `None` for stale handles, unregistered types
    /// and poisoned locks.
    #[must_use]
    pub fn geometry_raycast(&self, handle: GeometryHandle) -> Option<&dyn GeometryRaycast> {
        let resource = self.geometries.get_handle(handle.get())?;
        let any = resource.as_ref().as_any();
        let eraser = {
            let erasers = raycast_erasers().lock().ok()?;
            erasers.get(&any.type_id()).copied()?
        };
        eraser(any)
    }
}

/// Sorts intersections by distance, closest first.
///
/// Mirrors upstream `ascSort(a, b) { return a.distance - b.distance; }`. Rust's
/// `sort_by` is stable, like JavaScript's `Array.prototype.sort`.
fn sort_intersections(intersects: &mut [Intersection]) {
    intersects.sort_by(|a, b| {
        a.distance
            .partial_cmp(&b.distance)
            .unwrap_or(Ordering::Equal)
    });
}

/// Recursive intersection helper, mirroring upstream `intersect()`.
///
/// Returns `false` when propagation to children should stop (the upstream
/// `object.raycast()` returning `false`). The default object kinds never stop
/// propagation.
fn intersect_world(
    world: &World,
    object: ObjectHandle,
    raycaster: &Raycaster,
    intersects: &mut Vec<Intersection>,
    recursive: bool,
) {
    let Some(obj) = world.object(object) else {
        return;
    };

    let mut propagate = true;
    if obj.layers.test(&raycaster.layers) {
        propagate = raycast_object(world, object, obj, raycaster, intersects);
    }

    if propagate && recursive {
        for &child in &obj.children {
            intersect_world(world, child, raycaster, intersects, true);
        }
    }
}

/// Dispatches the intersection test on the object kind.
///
/// Returns `false` to stop propagation to children.
fn raycast_object(
    world: &World,
    object: ObjectHandle,
    obj: &Object3D,
    raycaster: &Raycaster,
    intersects: &mut Vec<Intersection>,
) -> bool {
    match &obj.kind {
        ObjectKind::Mesh(mesh_handle) => {
            raycast_mesh(world, object, *mesh_handle, obj, raycaster, intersects)
        }
        _ => true,
    }
}

/// Dispatches a mesh intersection: BVH-accelerated when the geometry exposes a
/// bounds tree, otherwise the bounding-sphere broad phase.
///
/// The BVH covers every triangle, so it can answer the query directly only
/// when the draw range is the full range. Partial draw ranges fall back to the
/// brute-force path, which honours `draw_range` and groups exactly.
///
/// Returns `true` so that traversal continues into children.
fn raycast_mesh(
    world: &World,
    object: ObjectHandle,
    mesh_handle: MeshHandle,
    obj: &Object3D,
    raycaster: &Raycaster,
    intersects: &mut Vec<Intersection>,
) -> bool {
    let Some(mesh) = world.mesh(mesh_handle) else {
        return true;
    };
    let Some(geometry) = world.geometry_raycast(mesh.geometry) else {
        return raycast_mesh_broad_phase(world, object, mesh_handle, obj, raycaster, intersects);
    };

    if geometry.bounds_tree().is_some() {
        let total = geometry.draw_count();
        let (draw_start, draw_count) = mesh.draw_range;
        let full_range = draw_start == 0
            && (draw_count == u32::MAX || draw_start.saturating_add(draw_count) >= total);
        if full_range {
            return raycast_mesh_with_bvh(
                raycaster,
                object,
                &obj.matrix_world,
                geometry,
                intersects,
            );
        }
        return raycast_mesh_triangles(
            raycaster,
            mesh,
            object,
            &obj.matrix_world,
            geometry,
            raycaster.side,
            intersects,
        );
    }

    raycast_mesh_broad_phase(world, object, mesh_handle, obj, raycaster, intersects)
}

/// BVH-accelerated mesh intersection.
///
/// Transforms the ray into the mesh's local space, queries the bounds tree for
/// the closest triangle, then converts the hit back to world space and fills in
/// the interpolated normal / UV exactly like [`raycast_mesh_triangles`].
///
/// Returns `true` so that traversal continues into children.
fn raycast_mesh_with_bvh(
    raycaster: &Raycaster,
    object: ObjectHandle,
    matrix_world: &Matrix4,
    geometry: &dyn GeometryRaycast,
    intersects: &mut Vec<Intersection>,
) -> bool {
    let Some(tree) = geometry.bounds_tree() else {
        return true;
    };

    // Transform the ray into the mesh's local space.
    let mut inverse = *matrix_world;
    inverse.invert();
    let local_ray = raycaster.ray.apply_matrix4(&inverse);

    let mut t_range = 0.0..f32::INFINITY;
    let Some(hit) = tree.intersect(&local_ray, &mut t_range, raycaster.side) else {
        return true;
    };

    // `push_triangle_intersection` converts the hit back to world space and
    // applies the near / far range.
    let local_point = local_ray.at(hit.t);
    let material_index = material_index_for_triangle(geometry, hit.triangle);
    push_triangle_intersection(
        raycaster,
        &local_ray,
        matrix_world,
        geometry,
        object,
        hit.vertices[0],
        hit.vertices[1],
        hit.vertices[2],
        material_index,
        local_point,
        Some(hit.barycentric),
        intersects,
    );
    true
}

/// Returns the material index of the draw group containing `triangle`.
fn material_index_for_triangle(geometry: &dyn GeometryRaycast, triangle: u32) -> u32 {
    let index = triangle.saturating_mul(3);
    for i in 0..geometry.group_count() {
        let Some(group) = geometry.group(i) else {
            continue;
        };
        let start = group.start;
        let end = start.saturating_add(group.count);
        if index >= start && index < end {
            return group.material_index;
        }
    }
    0
}

/// Pushes a triangle intersection onto `intersects`.
///
/// `local_hit` is the hit point in local space and `barycoord` its barycentric
/// coordinates with respect to `(a, b, c)`. The world-space distance is
/// measured from the original ray origin, and the [`Raycaster::near`] /
/// [`Raycaster::far`] range is applied.
#[allow(clippy::too_many_arguments)]
fn push_triangle_intersection(
    raycaster: &Raycaster,
    local_ray: &Ray,
    matrix_world: &Matrix4,
    geometry: &dyn GeometryRaycast,
    object: ObjectHandle,
    a: u32,
    b: u32,
    c: u32,
    material_index: u32,
    local_hit: Vector3,
    barycoord: Option<Vector3>,
    intersects: &mut Vec<Intersection>,
) {
    let (Some(pa), Some(pb), Some(pc)) = (
        geometry.position(a),
        geometry.position(b),
        geometry.position(c),
    ) else {
        return;
    };

    let world_point = local_hit.apply_matrix4(matrix_world);
    let distance = raycaster.ray.origin.distance_to(&world_point);
    if distance < raycaster.near || distance > raycaster.far {
        return;
    }

    let uv = barycoord.and_then(|bary| {
        let (uva, uvb, uvc) = (geometry.uv(a), geometry.uv(b), geometry.uv(c));
        match (uva, uvb, uvc) {
            (Some(uva), Some(uvb), Some(uvc)) => Some(interpolate_vec2(uva, uvb, uvc, bary)),
            _ => None,
        }
    });

    let normal = barycoord.and_then(|bary| {
        let (na, nb, nc) = (geometry.normal(a), geometry.normal(b), geometry.normal(c));
        match (na, nb, nc) {
            (Some(na), Some(nb), Some(nc)) => {
                let mut normal = interpolate_vec3(na, nb, nc, bary);
                // Flip the normal so it faces against the ray direction.
                if normal.dot(&local_ray.direction) > 0.0 {
                    normal = normal.negate();
                }
                Some(normal)
            }
            _ => None,
        }
    });

    let face = Face {
        a,
        b,
        c,
        normal: get_normal(&pa, &pb, &pc),
        material_index,
    };

    intersects.push(Intersection {
        distance,
        distance_to_ray: None,
        point: world_point,
        normal,
        face: Some(face),
        object,
        uv,
        instance_id: None,
    });
}

/// Broad-phase mesh intersection: tests the ray against the mesh's
/// world-space bounding sphere.
///
/// The local-space sphere is read from [`World::bounding_spheres`] (indexed by
/// `ObjectHandle::index()`), transformed by the object's `matrix_world`, and
/// intersected with the ray. The reported distance is measured from the
/// original ray origin, and the [`Raycaster::near`] / [`Raycaster::far`]
/// range is applied. Returns `true` so that traversal continues into
/// children.
fn raycast_mesh_broad_phase(
    world: &World,
    object: ObjectHandle,
    mesh_handle: MeshHandle,
    obj: &Object3D,
    raycaster: &Raycaster,
    intersects: &mut Vec<Intersection>,
) -> bool {
    // A mesh payload must exist for the object to be raycastable.
    if world.mesh(mesh_handle).is_none() {
        return true;
    }

    let index = object.index();
    let Some(sphere) = world.bounding_spheres.get(index).copied() else {
        return true;
    };

    // Transform the bounding sphere to world space.
    let mut world_sphere = sphere;
    world_sphere.center = world_sphere.center.apply_matrix4(&obj.matrix_world);
    world_sphere.radius *= max_scale_on_axis(&obj.matrix_world);

    let Some(point) = ray_sphere_intersection(&raycaster.ray, &world_sphere) else {
        return true;
    };

    let distance = raycaster.ray.origin.distance_to(&point);
    if distance < raycaster.near || distance > raycaster.far {
        return true;
    }

    intersects.push(Intersection {
        distance,
        distance_to_ray: None,
        point,
        normal: None,
        face: None,
        object,
        uv: None,
        instance_id: None,
    });
    true
}

/// Intersects a ray with a sphere, returning the hit point.
///
/// Mirrors `Ray.intersectSphere`: returns the entrance point when the ray
/// starts outside the sphere and the exit point when it starts inside. Returns
/// `None` when the ray misses or the sphere is empty (negative radius).
fn ray_sphere_intersection(ray: &Ray, sphere: &three_math::Sphere) -> Option<Vector3> {
    ray.intersect_sphere(sphere)
}

/// Returns the maximum scale on any axis of `m`.
///
/// Mirrors `Matrix4.getMaxScaleOnAxis`.
fn max_scale_on_axis(m: &Matrix4) -> f32 {
    let e = &m.elements;
    let scale_x = (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]).sqrt();
    let scale_y = (e[4] * e[4] + e[5] * e[5] + e[6] * e[6]).sqrt();
    let scale_z = (e[8] * e[8] + e[9] * e[9] + e[10] * e[10]).sqrt();
    scale_x.max(scale_y).max(scale_z)
}

/// Raycasts a mesh's triangles against the raycaster.
///
/// This is the full upstream `Mesh.raycast` algorithm: a broad-phase bounding
/// sphere test, a local-space bounding box test, then watertight triangle
/// intersection with interpolated UVs and normals. The geometry is provided as
/// a [`GeometryRaycast`] trait object so `three-core` never names a concrete
/// geometry type.
///
/// `side` selects which faces are intersected (mirroring `Material.side`).
/// `mesh.draw_range` and the geometry's draw groups are honored. Hits are
/// appended to `intersects` unsorted; the caller is responsible for sorting
/// (see [`Raycaster::intersect_object`]).
///
/// Returns `true` so that traversal continues into children.
#[allow(clippy::too_many_arguments)]
pub fn raycast_mesh_triangles(
    raycaster: &Raycaster,
    mesh: &Mesh,
    object: ObjectHandle,
    matrix_world: &Matrix4,
    geometry: &dyn GeometryRaycast,
    side: RaycastSide,
    intersects: &mut Vec<Intersection>,
) -> bool {
    // Broad phase: world-space bounding sphere.
    if let Some(sphere) = geometry.bounding_sphere() {
        let mut world_sphere = sphere;
        let _ = world_sphere.apply_matrix4(matrix_world);
        if raycaster.ray.intersect_sphere(&world_sphere).is_none() {
            return true;
        }
    }

    // Transform the ray into the mesh's local space.
    let mut inverse = *matrix_world;
    inverse.invert();
    let local_ray = raycaster.ray.apply_matrix4(&inverse);

    // Local-space bounding box.
    if let Some(bounding_box) = geometry.bounding_box() {
        if !local_ray.intersects_box(&bounding_box) {
            return true;
        }
    }

    let index_count = geometry.index_count();
    let total = geometry.draw_count();
    let (draw_start, draw_count) = mesh.draw_range;
    let draw_end = if draw_count == u32::MAX {
        total
    } else {
        draw_start.saturating_add(draw_count).min(total)
    };
    let draw_start = draw_start.min(total);

    let group_count = geometry.group_count();
    if group_count == 0 {
        process_triangle_range(
            raycaster,
            &local_ray,
            matrix_world,
            geometry,
            side,
            object,
            0,
            draw_start,
            draw_end,
            index_count > 0,
            intersects,
        );
    } else {
        for i in 0..group_count {
            let Some(group) = geometry.group(i) else {
                continue;
            };
            let start = group.start.max(draw_start).min(total);
            let end = group
                .start
                .saturating_add(group.count)
                .min(draw_end)
                .min(total);
            if start >= end {
                continue;
            }
            process_triangle_range(
                raycaster,
                &local_ray,
                matrix_world,
                geometry,
                side,
                object,
                group.material_index,
                start,
                end,
                index_count > 0,
                intersects,
            );
        }
    }

    true
}

/// Processes every triangle in `[start, end)` of a geometry range.
#[allow(clippy::too_many_arguments)]
fn process_triangle_range(
    raycaster: &Raycaster,
    local_ray: &Ray,
    matrix_world: &Matrix4,
    geometry: &dyn GeometryRaycast,
    side: RaycastSide,
    object: ObjectHandle,
    material_index: u32,
    start: u32,
    end: u32,
    indexed: bool,
    intersects: &mut Vec<Intersection>,
) {
    let mut i = start;
    while i + 2 < end {
        let (a, b, c) = if indexed {
            match (
                geometry.index(i),
                geometry.index(i + 1),
                geometry.index(i + 2),
            ) {
                (Some(a), Some(b), Some(c)) => (a, b, c),
                _ => break,
            }
        } else {
            (i, i + 1, i + 2)
        };

        intersect_triangle_indices(
            raycaster,
            local_ray,
            matrix_world,
            geometry,
            side,
            object,
            material_index,
            a,
            b,
            c,
            intersects,
        );
        i += 3;
    }
}

/// Intersects a single triangle (addressed by three vertex indices) and pushes
/// the hit onto `intersects`.
#[allow(clippy::too_many_arguments)]
fn intersect_triangle_indices(
    raycaster: &Raycaster,
    local_ray: &Ray,
    matrix_world: &Matrix4,
    geometry: &dyn GeometryRaycast,
    side: RaycastSide,
    object: ObjectHandle,
    material_index: u32,
    a: u32,
    b: u32,
    c: u32,
    intersects: &mut Vec<Intersection>,
) {
    let (Some(pa), Some(pb), Some(pc)) = (
        geometry.position(a),
        geometry.position(b),
        geometry.position(c),
    ) else {
        return;
    };

    // Winding order and backface culling, mirroring `checkIntersection`.
    let (ta, tb, tc, backface_culling) = match side {
        RaycastSide::Front => (pa, pb, pc, true),
        RaycastSide::Back => (pc, pb, pa, true),
        RaycastSide::Double => (pa, pb, pc, false),
    };

    let Some(local_hit) = local_ray.intersect_triangle(&ta, &tb, &tc, backface_culling) else {
        return;
    };

    // Barycentric coordinates in local space (affine-invariant, so the same
    // weights interpolate world-space attributes).
    let barycoord = get_barycoord(&local_hit, &pa, &pb, &pc);

    push_triangle_intersection(
        raycaster,
        local_ray,
        matrix_world,
        geometry,
        object,
        a,
        b,
        c,
        material_index,
        local_hit,
        barycoord,
        intersects,
    );
}

/// Interpolates a `Vector2` attribute with barycentric weights.
fn interpolate_vec2(a: Vector2, b: Vector2, c: Vector2, bary: Vector3) -> Vector2 {
    Vector2::new(
        a.x * bary.x + b.x * bary.y + c.x * bary.z,
        a.y * bary.x + b.y * bary.y + c.y * bary.z,
    )
}

/// Interpolates a `Vector3` attribute with barycentric weights.
fn interpolate_vec3(a: Vector3, b: Vector3, c: Vector3, bary: Vector3) -> Vector3 {
    Vector3::new(
        a.x * bary.x + b.x * bary.y + c.x * bary.z,
        a.y * bary.x + b.y * bary.y + c.y * bary.z,
        a.z * bary.x + b.z * bary.y + c.z * bary.z,
    )
}

#[cfg(test)]
mod tests {
    // Builder-style `set` / `update` / `add` return `&mut Self` or a handle and
    // are routinely discarded in tests.
    #![allow(unused_results)]
    // Emptiness assertions are the clearest way to express these checks; the
    // lint is about failure diagnostics, not correctness.
    #![allow(clippy::assert_is_empty)]

    use super::*;
    use three_math::{Box3, Sphere};

    /// A tiny scene builder used by several tests.
    struct TestScene {
        scene: Scene,
    }

    impl TestScene {
        fn new() -> Self {
            Self {
                scene: Scene::new(),
            }
        }

        /// Adds a mesh object with the given local bounding sphere.
        fn add_mesh(&mut self, name: &str, sphere: Sphere) -> ObjectHandle {
            let geometry = self.scene.world.insert_geometry(());
            let material = self.scene.world.insert_material(());
            let mesh = self.scene.create_mesh(geometry, material);
            let object: ObjectHandle = mesh.into();
            self.scene.add(object);
            self.scene.object_mut(object).name = name.to_string();
            self.scene.world.bounding_spheres[object.index()] = sphere;
            object
        }

        /// Adds a plain group object.
        fn add_group(&mut self, name: &str) -> ObjectHandle {
            let group = self.scene.create_group();
            self.scene.add(group);
            self.scene.object_mut(group).name = name.to_string();
            group
        }

        /// Adds a mesh object with a typed geometry resource and a local
        /// bounding sphere.
        fn add_mesh_with_geometry<G: 'static + Send + Sync>(
            &mut self,
            name: &str,
            geometry: G,
            sphere: Sphere,
        ) -> ObjectHandle {
            let geometry = self.scene.world.insert_geometry(geometry);
            let material = self.scene.world.insert_material(());
            let mesh = self.scene.create_mesh(geometry, material);
            let object: ObjectHandle = mesh.into();
            self.scene.add(object);
            self.scene.object_mut(object).name = name.to_string();
            self.scene.world.bounding_spheres[object.index()] = sphere;
            object
        }
    }

    fn unit_sphere(center: [f32; 3], radius: f32) -> Sphere {
        Sphere {
            center: Vector3::new(center[0], center[1], center[2]),
            radius,
        }
    }

    #[test]
    fn raycaster_default_values() {
        let raycaster = Raycaster::new();
        assert_eq!(raycaster.ray.origin, Vector3::ZERO);
        assert_eq!(raycaster.ray.direction, Vector3::NEG_UNIT_Z);
        assert_eq!(raycaster.near, 0.0);
        assert_eq!(raycaster.far, f32::INFINITY);
        assert_eq!(raycaster.camera, None);
        assert_eq!(raycaster.layers, Layers::new());
        assert_eq!(raycaster.params, RaycasterParams::default());
        assert_eq!(raycaster, Raycaster::default());
    }

    #[test]
    fn raycaster_params_defaults() {
        let params = RaycasterParams::default();
        assert_eq!(params.line.threshold, 1.0);
        assert_eq!(params.points.threshold, 1.0);
        assert_eq!(params, RaycasterParams::default());
        assert_eq!(LineRaycastParams::default().threshold, 1.0);
        assert_eq!(PointsRaycastParams::default().threshold, 1.0);
    }

    #[test]
    fn raycaster_set() {
        let mut raycaster = Raycaster::new();
        let origin = Vector3::new(1.0, 2.0, 3.0);
        let direction = Vector3::new(0.0, 1.0, 0.0);
        let result = raycaster.set(origin, direction);
        assert_eq!(result.ray.origin, origin);
        assert_eq!(result.ray.direction, direction);
    }

    #[test]
    fn raycaster_with_ray() {
        let raycaster =
            Raycaster::with_ray(Vector3::new(1.0, 2.0, 3.0), Vector3::new(0.0, 0.0, -1.0));
        assert_eq!(raycaster.ray.origin, Vector3::new(1.0, 2.0, 3.0));
        assert_eq!(raycaster.ray.direction, Vector3::NEG_UNIT_Z);
        assert_eq!(raycaster.near, 0.0);
        assert_eq!(raycaster.far, f32::INFINITY);
    }

    /// Analytic inverse of `Matrix4::make_perspective`, derived from the
    /// Three.js layout so the test does not depend on `Matrix4::invert`.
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
        m.elements = [
            x, 0.0, 0.0, 0.0, //
            0.0, y, 0.0, 0.0, //
            0.0, 0.0, 0.0, d, //
            a, b, -1.0, c, //
        ];
        m
    }

    /// Analytic inverse of `Matrix4::make_orthographic`.
    fn orthographic_inverse(
        left: f32,
        right: f32,
        top: f32,
        bottom: f32,
        near: f32,
        far: f32,
    ) -> Matrix4 {
        let x = 2.0 / (right - left);
        let y = 2.0 / (top - bottom);
        let z = -2.0 / (far - near);
        let tx = -(right + left) / (right - left);
        let ty = -(top + bottom) / (top - bottom);
        let tz = -(far + near) / (far - near);
        let mut m = Matrix4::identity();
        m.elements = [
            1.0 / x,
            0.0,
            0.0,
            0.0, //
            0.0,
            1.0 / y,
            0.0,
            0.0, //
            0.0,
            0.0,
            1.0 / z,
            0.0, //
            -tx / x,
            -ty / y,
            -tz / z,
            1.0, //
        ];
        m
    }

    #[test]
    fn raycaster_set_from_camera() {
        let mut scene = Scene::new();
        let camera = scene.create_camera();
        let camera_object: ObjectHandle = camera.into();
        let _ = scene.add(camera_object);

        // Place the camera at (0, 0, 5) looking down -Z.
        scene.object_mut(camera_object).position = Vector3::new(0.0, 0.0, 5.0);
        scene.update_matrix_world(true);

        // Build a perspective projection matrix (fov 90, aspect 1, near 0.1, far 100).
        let near = 0.1f32;
        let far = 100.0f32;
        let fov = std::f32::consts::FRAC_PI_2;
        let top = near * (fov / 2.0).tan();
        let height = 2.0 * top;
        let width = height;
        let left = -0.5 * width;
        let right = 0.5 * width;
        let bottom = -0.5 * height;
        let projection = Matrix4::make_perspective(left, right, top, bottom, near, far);
        let projection_inverse = perspective_inverse(left, right, top, bottom, near, far);

        {
            let cam = scene
                .world
                .cameras
                .get_mut(camera.index() as u32)
                .expect("camera payload");
            cam.kind = CameraKind::Perspective { fov, aspect: 1.0 };
            cam.near = near;
            cam.far = far;
            cam.projection_matrix = projection;
            cam.projection_matrix_inverse = projection_inverse;
        }

        let mut raycaster = Raycaster::new();
        let coords = Vector2::new(0.0, 0.0);
        let result = raycaster
            .set_from_camera(&coords, &scene, camera)
            .expect("perspective camera must be supported");
        assert_eq!(result.camera, Some(camera));
        assert_eq!(raycaster.camera, Some(camera));
        assert_eq!(raycaster.ray.origin, Vector3::new(0.0, 0.0, 5.0));
        // The unprojected direction must point into the scene.
        assert!(
            raycaster.ray.direction.z < 0.0,
            "direction = {:?}",
            raycaster.ray.direction
        );
        assert!((raycaster.ray.direction.length() - 1.0).abs() < 1e-4);

        // A ray through the center of the screen must point straight down -Z.
        assert!(raycaster.ray.direction.x.abs() < 1e-4);
        assert!(raycaster.ray.direction.y.abs() < 1e-4);
    }

    #[test]
    fn raycaster_set_from_camera_orthographic() {
        let mut scene = Scene::new();
        let camera = scene.create_camera();
        let camera_object: ObjectHandle = camera.into();
        let _ = scene.add(camera_object);
        scene.object_mut(camera_object).position = Vector3::new(0.0, 0.0, 5.0);
        scene.update_matrix_world(true);

        let (left, right, top, bottom, near, far) =
            (-1.0f32, 1.0f32, 1.0f32, -1.0f32, 0.1f32, 100.0f32);
        let projection = Matrix4::make_orthographic(left, right, top, bottom, near, far);
        let projection_inverse = orthographic_inverse(left, right, top, bottom, near, far);

        {
            let cam = scene
                .world
                .cameras
                .get_mut(camera.index() as u32)
                .expect("camera payload");
            cam.kind = CameraKind::Orthographic {
                left,
                right,
                top,
                bottom,
            };
            cam.projection_matrix = projection;
            cam.projection_matrix_inverse = projection_inverse;
        }

        let mut raycaster = Raycaster::new();
        let coords = Vector2::new(0.0, 0.0);
        raycaster
            .set_from_camera(&coords, &scene, camera)
            .expect("orthographic camera must be supported");
        assert_eq!(raycaster.camera, Some(camera));
        // Orthographic rays are parallel to -Z.
        assert_eq!(raycaster.ray.direction, Vector3::NEG_UNIT_Z);
        // The origin lies on the camera plane (z = 5 for an identity rotation).
        assert!((raycaster.ray.origin.z - 5.0).abs() < 1e-4);
        assert!(raycaster.ray.origin.x.abs() < 1e-4);
        assert!(raycaster.ray.origin.y.abs() < 1e-4);
    }

    #[test]
    fn raycaster_set_from_camera_unsupported() {
        let mut scene = Scene::new();
        let camera = scene.create_camera();
        {
            let cam = scene
                .world
                .cameras
                .get_mut(camera.index() as u32)
                .expect("camera payload");
            cam.kind = CameraKind::Array;
        }
        let mut raycaster = Raycaster::new();
        let coords = Vector2::new(0.0, 0.0);
        assert_eq!(
            raycaster.set_from_camera(&coords, &scene, camera),
            Err(RaycasterError::UnsupportedCamera)
        );
    }

    #[test]
    fn raycaster_set_from_camera_missing() {
        let scene = Scene::new();
        let mut raycaster = Raycaster::new();
        let coords = Vector2::new(0.0, 0.0);
        // A null camera handle is never live.
        assert_eq!(
            raycaster.set_from_camera(&coords, &scene, CameraHandle::NULL),
            Err(RaycasterError::MissingCamera)
        );
        // A stale (out-of-range) handle is also missing.
        let stale = CameraHandle::from_handle(crate::handle::Handle::new(999, 0));
        assert_eq!(
            raycaster.set_from_camera(&coords, &scene, stale),
            Err(RaycasterError::MissingCamera)
        );
    }

    #[test]
    fn raycaster_set_from_camera_data() {
        let mut camera = Camera::new_with_kind(CameraKind::Perspective {
            fov: 1.0,
            aspect: 1.0,
        });
        camera.projection_matrix = Matrix4::identity();
        camera.projection_matrix_inverse = Matrix4::identity();
        let camera_world = Matrix4::make_translation(0.0, 0.0, 5.0);

        let mut raycaster = Raycaster::new();
        let coords = Vector2::new(0.0, 0.0);
        let handle = CameraHandle::from_handle(crate::handle::Handle::new(0, 0));
        raycaster
            .set_from_camera_data(&coords, &camera, &camera_world, Some(handle))
            .expect("perspective camera must be supported");
        assert_eq!(raycaster.camera, Some(handle));
        assert_eq!(raycaster.ray.origin, Vector3::new(0.0, 0.0, 5.0));
    }

    #[test]
    fn raycaster_set_from_xr_controller() {
        let mut raycaster = Raycaster::new();
        let matrix_world = Matrix4::make_translation(1.0, 2.0, 3.0);
        raycaster.set_from_xr_controller(&matrix_world);
        assert_eq!(raycaster.ray.origin, Vector3::new(1.0, 2.0, 3.0));
        assert_eq!(raycaster.ray.direction, Vector3::NEG_UNIT_Z);
    }

    #[test]
    fn raycaster_intersect_object_recursive() {
        let mut ts = TestScene::new();
        // Parent group with a child mesh.
        let parent = ts.add_group("parent");
        let child = ts.add_mesh("child", unit_sphere([0.0, 0.0, 0.0], 1.0));
        ts.scene.add_child(parent, child);

        let mut raycaster = Raycaster::new();
        raycaster.set(Vector3::new(0.0, 0.0, 5.0), Vector3::NEG_UNIT_Z);

        // Recursive: the child is found through the parent.
        let hits = raycaster.intersect_object(&ts.scene, parent, true);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].object, child);

        // Non-recursive: the parent itself has no geometry.
        let hits = raycaster.intersect_object(&ts.scene, parent, false);
        assert!(hits.is_empty());

        // Non-recursive on the child still finds it.
        let hits = raycaster.intersect_object(&ts.scene, child, false);
        assert_eq!(hits.len(), 1);
    }

    #[test]
    fn raycaster_intersect_objects() {
        let mut ts = TestScene::new();
        let a = ts.add_mesh("a", unit_sphere([-2.0, 0.0, 0.0], 1.0));
        let b = ts.add_mesh("b", unit_sphere([2.0, 0.0, 0.0], 1.0));
        let c = ts.add_mesh("c", unit_sphere([0.0, 0.0, 0.0], 1.0));

        let mut raycaster = Raycaster::new();
        raycaster.set(Vector3::new(0.0, 0.0, 5.0), Vector3::NEG_UNIT_Z);

        // Only `c` is on the ray (which travels along -Z at x=y=0); `a` and
        // `b` are offset by 2 units on the x axis.
        let hits = raycaster.intersect_objects(&ts.scene, &[a, b, c], true);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].object, c);

        // An empty object list produces no hits.
        assert!(raycaster.intersect_objects(&ts.scene, &[], true).is_empty());

        // Duplicated handles produce duplicated hits (upstream behaviour).
        let hits = raycaster.intersect_objects(&ts.scene, &[c, c], true);
        assert_eq!(hits.len(), 2);
    }

    #[test]
    fn raycaster_near_far() {
        let mut ts = TestScene::new();
        let mesh = ts.add_mesh("mesh", unit_sphere([0.0, 0.0, 0.0], 1.0));

        let mut raycaster = Raycaster::new();
        raycaster.set(Vector3::new(0.0, 0.0, 5.0), Vector3::NEG_UNIT_Z);

        // Default near=0, far=Infinity: hit at distance 4.
        let hits = raycaster.intersect_object(&ts.scene, mesh, true);
        assert_eq!(hits.len(), 1);
        assert!((hits[0].distance - 4.0).abs() < 1e-4);

        // near beyond the hit: no intersection.
        raycaster.near = 5.0;
        assert!(raycaster.intersect_object(&ts.scene, mesh, true).is_empty());

        // far before the hit: no intersection.
        raycaster.near = 0.0;
        raycaster.far = 3.0;
        assert!(raycaster.intersect_object(&ts.scene, mesh, true).is_empty());

        // A range that contains the hit.
        raycaster.near = 3.0;
        raycaster.far = 5.0;
        let hits = raycaster.intersect_object(&ts.scene, mesh, true);
        assert_eq!(hits.len(), 1);
        assert!((hits[0].distance - 4.0).abs() < 1e-4);

        // far == near == distance: inclusive bounds.
        raycaster.near = 4.0;
        raycaster.far = 4.0;
        let hits = raycaster.intersect_object(&ts.scene, mesh, true);
        assert_eq!(hits.len(), 1);
    }

    #[test]
    fn raycaster_layers_test() {
        let mut ts = TestScene::new();
        let default_layer = ts.add_mesh("default", unit_sphere([0.0, 0.0, 0.0], 1.0));
        let layer_one = ts.add_mesh("layer_one", unit_sphere([0.0, 0.0, 0.0], 2.0));
        // `Object3D::new` defaults to `Layers::ALL`; pin both meshes down.
        ts.scene.object_mut(default_layer).layers.set(0);
        ts.scene.object_mut(layer_one).layers.set(1);

        let mut raycaster = Raycaster::new();
        raycaster.set(Vector3::new(0.0, 0.0, 5.0), Vector3::NEG_UNIT_Z);

        // Default raycaster layers = layer 0: only the default-layer mesh.
        let hits = raycaster.intersect_object(&ts.scene, default_layer, true);
        assert_eq!(hits.len(), 1);
        let hits = raycaster.intersect_object(&ts.scene, layer_one, true);
        assert!(hits.is_empty());

        // Raycaster on layer 1: only the layer-one mesh.
        raycaster.layers.set(1);
        assert!(
            raycaster
                .intersect_object(&ts.scene, default_layer, true)
                .is_empty()
        );
        let hits = raycaster.intersect_object(&ts.scene, layer_one, true);
        assert_eq!(hits.len(), 1);

        // A mesh on both layers is hit by either raycaster.
        ts.scene.object_mut(default_layer).layers.enable(1);
        raycaster.layers.set(1);
        let hits = raycaster.intersect_object(&ts.scene, default_layer, true);
        assert_eq!(hits.len(), 1);

        // Recursive traversal respects the layers of every node.
        let parent = ts.add_group("parent");
        ts.scene.object_mut(parent).layers.set(1);
        ts.scene.add_child(parent, layer_one);
        raycaster.layers.set(0);
        assert!(
            raycaster
                .intersect_object(&ts.scene, parent, true)
                .is_empty()
        );
    }

    #[test]
    fn intersection_sort_by_distance() {
        let mut ts = TestScene::new();
        // Three spheres along the same ray, at z = 0, -1 and -2. From the ray
        // origin (0, 0, 5) the hit distances are 4, 5 and 6.
        let near = ts.add_mesh("near", unit_sphere([0.0, 0.0, 0.0], 1.0));
        let mid = ts.add_mesh("mid", unit_sphere([0.0, 0.0, -1.0], 1.0));
        let far = ts.add_mesh("far", unit_sphere([0.0, 0.0, -2.0], 1.0));

        let mut raycaster = Raycaster::new();
        raycaster.set(Vector3::new(0.0, 0.0, 5.0), Vector3::NEG_UNIT_Z);

        // Insert in reverse order: the result must still be sorted.
        let hits = raycaster.intersect_objects(&ts.scene, &[far, mid, near], true);
        assert_eq!(hits.len(), 3);
        assert_eq!(hits[0].object, near);
        assert_eq!(hits[1].object, mid);
        assert_eq!(hits[2].object, far);
        assert!((hits[0].distance - 4.0).abs() < 1e-4);
        assert!((hits[1].distance - 5.0).abs() < 1e-4);
        assert!((hits[2].distance - 6.0).abs() < 1e-4);

        // The _into variants sort the whole buffer, including pre-existing hits.
        let mut buffer = Vec::new();
        buffer.push(Intersection {
            distance: 100.0,
            distance_to_ray: None,
            point: Vector3::ZERO,
            normal: None,
            face: None,
            object: far,
            uv: None,
            instance_id: None,
        });
        raycaster.intersect_object_into(&ts.scene, near, true, &mut buffer);
        assert_eq!(buffer.len(), 2);
        assert!((buffer[0].distance - 4.0).abs() < 1e-4);
        assert_eq!(buffer[1].distance, 100.0);
    }

    #[test]
    fn raycaster_miss_and_behind() {
        let mut ts = TestScene::new();
        let mesh = ts.add_mesh("mesh", unit_sphere([0.0, 0.0, 0.0], 1.0));

        let mut raycaster = Raycaster::new();
        // Pointing away from the sphere.
        raycaster.set(Vector3::new(0.0, 0.0, 5.0), Vector3::UNIT_Z);
        assert!(raycaster.intersect_object(&ts.scene, mesh, true).is_empty());

        // Origin inside the sphere: the exit point is reported.
        raycaster.set(Vector3::new(0.0, 0.0, 0.0), Vector3::NEG_UNIT_Z);
        let hits = raycaster.intersect_object(&ts.scene, mesh, true);
        assert_eq!(hits.len(), 1);
        assert!((hits[0].distance - 1.0).abs() < 1e-4);
        assert!((hits[0].point.z + 1.0).abs() < 1e-4);

        // A zero-radius sphere only hits when the ray passes through the center.
        ts.scene.world.bounding_spheres[mesh.index()] = unit_sphere([0.0, 0.0, 0.0], 0.0);
        raycaster.set(Vector3::new(0.0, 0.0, 5.0), Vector3::NEG_UNIT_Z);
        let hits = raycaster.intersect_object(&ts.scene, mesh, true);
        assert_eq!(hits.len(), 1);
        raycaster.set(Vector3::new(1.0, 0.0, 5.0), Vector3::NEG_UNIT_Z);
        assert!(raycaster.intersect_object(&ts.scene, mesh, true).is_empty());
    }

    #[test]
    fn raycaster_world_transforms_sphere() {
        let mut ts = TestScene::new();
        let mesh = ts.add_mesh("mesh", unit_sphere([0.0, 0.0, 0.0], 1.0));
        // Move the mesh to (10, 0, 0).
        ts.scene.object_mut(mesh).position = Vector3::new(10.0, 0.0, 0.0);
        ts.scene.update_matrix_world(true);

        let mut raycaster = Raycaster::new();
        // A ray at x=0 misses the moved sphere.
        raycaster.set(Vector3::new(0.0, 0.0, 5.0), Vector3::NEG_UNIT_Z);
        assert!(raycaster.intersect_object(&ts.scene, mesh, true).is_empty());

        // A ray at x=10 hits it.
        raycaster.set(Vector3::new(10.0, 0.0, 5.0), Vector3::NEG_UNIT_Z);
        let hits = raycaster.intersect_object(&ts.scene, mesh, true);
        assert_eq!(hits.len(), 1);
        assert!((hits[0].point.x - 10.0).abs() < 1e-4);
        assert!((hits[0].distance - 4.0).abs() < 1e-4);
    }

    #[test]
    fn raycaster_stale_handle_is_ignored() {
        let ts = TestScene::new();
        let mut raycaster = Raycaster::new();
        raycaster.set(Vector3::ZERO, Vector3::NEG_UNIT_Z);
        let stale = ObjectHandle::from_handle(crate::handle::Handle::new(999, 0));
        assert!(
            raycaster
                .intersect_object(&ts.scene, stale, true)
                .is_empty()
        );
    }

    #[test]
    fn raycaster_into_variants() {
        let mut ts = TestScene::new();
        let a = ts.add_mesh("a", unit_sphere([0.0, 0.0, 0.0], 1.0));
        let b = ts.add_mesh("b", unit_sphere([0.0, 0.0, -2.0], 1.0));

        let mut raycaster = Raycaster::new();
        raycaster.set(Vector3::new(0.0, 0.0, 5.0), Vector3::NEG_UNIT_Z);

        let mut buffer = Vec::new();
        raycaster.intersect_objects_into(&ts.scene, &[a, b], true, &mut buffer);
        assert_eq!(buffer.len(), 2);
        // `a` (z = 0, distance 4) sorts before `b` (z = -2, distance 6).
        assert_eq!(buffer[0].object, a);
        assert_eq!(buffer[1].object, b);

        // World variants produce identical results.
        let world_hits = raycaster.intersect_objects_world(&ts.scene.world, &[a, b], true);
        assert_eq!(world_hits, buffer);
        let world_hits = raycaster.intersect_object_world(&ts.scene.world, a, true);
        assert_eq!(world_hits.len(), 1);
        let mut single = Vec::new();
        raycaster.intersect_object_into_world(&ts.scene.world, a, true, &mut single);
        assert_eq!(single, world_hits);
    }

    #[test]
    fn intersection_fields_roundtrip() {
        let mut ts = TestScene::new();
        let mesh = ts.add_mesh("mesh", unit_sphere([0.0, 0.0, 0.0], 1.0));
        let mut raycaster = Raycaster::new();
        raycaster.set(Vector3::new(0.0, 0.0, 5.0), Vector3::NEG_UNIT_Z);
        let hits = raycaster.intersect_object(&ts.scene, mesh, true);
        assert_eq!(hits.len(), 1);
        let hit = hits[0];
        assert_eq!(hit.object, mesh);
        assert_eq!(hit.distance_to_ray, None);
        assert_eq!(hit.normal, None);
        assert_eq!(hit.face, None);
        assert_eq!(hit.uv, None);
        assert_eq!(hit.instance_id, None);
        assert!((hit.point.z - 1.0).abs() < 1e-4);

        // Intersection is Copy + PartialEq.
        let copy = hit;
        assert_eq!(copy, hit);
    }

    #[test]
    fn face_and_group_types() {
        let face = Face {
            a: 0,
            b: 1,
            c: 2,
            normal: Vector3::UNIT_Z,
            material_index: 3,
        };
        assert_eq!(face.a, 0);
        assert_eq!(face.material_index, 3);
        let copy = face;
        assert_eq!(copy, face);

        let group = GeometryGroup {
            start: 0,
            count: 6,
            material_index: 1,
        };
        assert_eq!(group.count, 6);

        assert_eq!(RaycastSide::default(), RaycastSide::Front);
        assert_ne!(RaycastSide::Back, RaycastSide::Double);
    }

    #[test]
    fn geometry_raycast_defaults() {
        // A geometry that only implements `vertex_count` + `position`.
        struct PointCloud {
            points: Vec<Vector3>,
        }
        impl GeometryRaycast for PointCloud {
            fn vertex_count(&self) -> u32 {
                self.points.len() as u32
            }
            fn position(&self, index: u32) -> Option<Vector3> {
                self.points.get(index as usize).copied()
            }
        }

        let cloud = PointCloud {
            points: vec![Vector3::ZERO, Vector3::UNIT_X],
        };
        assert_eq!(cloud.vertex_count(), 2);
        assert_eq!(cloud.position(1), Some(Vector3::UNIT_X));
        assert_eq!(cloud.position(2), None);
        assert_eq!(cloud.normal(0), None);
        assert_eq!(cloud.uv(0), None);
        assert_eq!(cloud.index(0), None);
        assert_eq!(cloud.index_count(), 0);
        assert_eq!(cloud.bounding_sphere(), None);
        assert_eq!(cloud.bounding_box(), None);
        assert_eq!(cloud.group_count(), 0);
        assert_eq!(cloud.group(0), None);
        assert!(cloud.bounds_tree().is_none());
    }

    #[test]
    fn box3_and_sphere_helpers_compile() {
        // Smoke test: the helpers used by the raycaster are reachable.
        let sphere = Sphere {
            center: Vector3::ZERO,
            radius: 1.0,
        };
        let box3 = Box3 {
            min: Vector3::new(-1.0, -1.0, -1.0),
            max: Vector3::new(1.0, 1.0, 1.0),
        };
        assert!(sphere.contains_point(&Vector3::ZERO));
        assert!(box3.contains_point(&Vector3::ZERO));
    }

    // ------------------------------------------------------------------
    // Triangle-level raycasting
    // ------------------------------------------------------------------

    /// A non-indexed triangle soup geometry used by the triangle tests.
    struct SoupGeometry {
        positions: Vec<Vector3>,
        normals: Option<Vec<Vector3>>,
        uvs: Option<Vec<Vector2>>,
        bounding_sphere: Option<Sphere>,
        bounding_box: Option<Box3>,
    }

    impl SoupGeometry {
        fn single_triangle() -> Self {
            // A unit triangle in the z = 0 plane, front face towards +Z.
            Self {
                positions: vec![
                    Vector3::new(-1.0, -1.0, 0.0),
                    Vector3::new(1.0, -1.0, 0.0),
                    Vector3::new(0.0, 1.0, 0.0),
                ],
                normals: Some(vec![Vector3::UNIT_Z, Vector3::UNIT_Z, Vector3::UNIT_Z]),
                uvs: Some(vec![
                    Vector2::new(0.0, 0.0),
                    Vector2::new(1.0, 0.0),
                    Vector2::new(0.5, 1.0),
                ]),
                bounding_sphere: Some(Sphere {
                    center: Vector3::ZERO,
                    radius: 2.0,
                }),
                bounding_box: Some(Box3 {
                    min: Vector3::new(-1.0, -1.0, 0.0),
                    max: Vector3::new(1.0, 1.0, 0.0),
                }),
            }
        }
    }

    impl GeometryRaycast for SoupGeometry {
        fn vertex_count(&self) -> u32 {
            self.positions.len() as u32
        }
        fn position(&self, index: u32) -> Option<Vector3> {
            self.positions.get(index as usize).copied()
        }
        fn normal(&self, index: u32) -> Option<Vector3> {
            self.normals
                .as_ref()
                .and_then(|normals| normals.get(index as usize).copied())
        }
        fn uv(&self, index: u32) -> Option<Vector2> {
            self.uvs
                .as_ref()
                .and_then(|uvs| uvs.get(index as usize).copied())
        }
        fn bounding_sphere(&self) -> Option<Sphere> {
            self.bounding_sphere
        }
        fn bounding_box(&self) -> Option<Box3> {
            self.bounding_box
        }
    }

    /// An indexed geometry: two triangles sharing an edge.
    struct IndexedGeometry {
        positions: Vec<Vector3>,
        indices: Vec<u32>,
    }

    impl GeometryRaycast for IndexedGeometry {
        fn vertex_count(&self) -> u32 {
            self.positions.len() as u32
        }
        fn position(&self, index: u32) -> Option<Vector3> {
            self.positions.get(index as usize).copied()
        }
        fn index(&self, i: u32) -> Option<u32> {
            self.indices.get(i as usize).copied()
        }
        fn index_count(&self) -> u32 {
            self.indices.len() as u32
        }
    }

    fn mesh_for(geometry_handle: GeometryHandle) -> Mesh {
        Mesh {
            geometry: geometry_handle,
            material: crate::handle::MaterialHandle::NULL,
            ..Mesh::default()
        }
    }

    #[test]
    fn raycast_mesh_triangles_hits_triangle() {
        let geometry = SoupGeometry::single_triangle();
        let mesh = mesh_for(GeometryHandle::NULL);
        let object = ObjectHandle::from_handle(crate::handle::Handle::new(0, 0));
        let matrix_world = Matrix4::identity();

        let mut raycaster = Raycaster::new();
        // From (0, 0, 5) towards -Z: hits the triangle at (0, 0, 0).
        raycaster.set(Vector3::new(0.0, 0.0, 5.0), Vector3::NEG_UNIT_Z);

        let mut intersects = Vec::new();
        let propagate = raycast_mesh_triangles(
            &raycaster,
            &mesh,
            object,
            &matrix_world,
            &geometry,
            RaycastSide::Front,
            &mut intersects,
        );
        assert!(propagate);
        assert_eq!(intersects.len(), 1);
        let hit = intersects[0];
        assert_eq!(hit.object, object);
        assert!(
            (hit.distance - 5.0).abs() < 1e-4,
            "distance = {}",
            hit.distance
        );
        assert!((hit.point.z - 0.0).abs() < 1e-4);
        assert!(hit.face.is_some());
        let face = hit.face.unwrap();
        assert_eq!((face.a, face.b, face.c), (0, 1, 2));
        assert!((face.normal.z - 1.0).abs() < 1e-4);
        // The interpolated normal faces against the ray direction (-Z), so it
        // points towards +Z and is *not* flipped.
        let normal = hit.normal.expect("normal");
        assert!(normal.z > 0.0, "normal = {normal:?}");
        // Barycentric UV interpolation: bary = (0.25, 0.25, 0.5) at (0, 0, 0).
        let uv = hit.uv.expect("uv");
        assert!((uv.x - 0.5).abs() < 1e-3, "uv = {uv:?}");
        assert!((uv.y - 0.5).abs() < 1e-3, "uv = {uv:?}");
    }

    #[test]
    fn raycast_mesh_triangles_miss() {
        let geometry = SoupGeometry::single_triangle();
        let mesh = mesh_for(GeometryHandle::NULL);
        let object = ObjectHandle::from_handle(crate::handle::Handle::new(0, 0));
        let matrix_world = Matrix4::identity();

        let mut raycaster = Raycaster::new();
        // A ray offset in x misses the triangle.
        raycaster.set(Vector3::new(5.0, 0.0, 5.0), Vector3::NEG_UNIT_Z);
        let mut intersects = Vec::new();
        raycast_mesh_triangles(
            &raycaster,
            &mesh,
            object,
            &matrix_world,
            &geometry,
            RaycastSide::Front,
            &mut intersects,
        );
        assert!(intersects.is_empty());

        // A ray from behind the triangle misses with front-face culling.
        raycaster.set(Vector3::new(0.0, 0.0, -5.0), Vector3::UNIT_Z);
        raycast_mesh_triangles(
            &raycaster,
            &mesh,
            object,
            &matrix_world,
            &geometry,
            RaycastSide::Front,
            &mut intersects,
        );
        assert!(intersects.is_empty());
    }

    #[test]
    fn raycast_mesh_triangles_side_modes() {
        let geometry = SoupGeometry::single_triangle();
        let mesh = mesh_for(GeometryHandle::NULL);
        let object = ObjectHandle::from_handle(crate::handle::Handle::new(0, 0));
        let matrix_world = Matrix4::identity();

        let mut raycaster = Raycaster::new();
        // From behind the triangle, looking towards +Z.
        raycaster.set(Vector3::new(0.0, 0.0, -5.0), Vector3::UNIT_Z);

        let mut front = Vec::new();
        raycast_mesh_triangles(
            &raycaster,
            &mesh,
            object,
            &matrix_world,
            &geometry,
            RaycastSide::Front,
            &mut front,
        );
        assert!(front.is_empty(), "front side must cull the back face");

        let mut back = Vec::new();
        raycast_mesh_triangles(
            &raycaster,
            &mesh,
            object,
            &matrix_world,
            &geometry,
            RaycastSide::Back,
            &mut back,
        );
        assert_eq!(back.len(), 1, "back side must hit the back face");

        let mut double = Vec::new();
        raycast_mesh_triangles(
            &raycaster,
            &mesh,
            object,
            &matrix_world,
            &geometry,
            RaycastSide::Double,
            &mut double,
        );
        assert_eq!(double.len(), 1, "double side must hit both faces");
    }

    #[test]
    fn raycast_mesh_triangles_indexed() {
        // Two triangles forming a quad in the z = 0 plane.
        let geometry = IndexedGeometry {
            positions: vec![
                Vector3::new(-1.0, -1.0, 0.0),
                Vector3::new(1.0, -1.0, 0.0),
                Vector3::new(1.0, 1.0, 0.0),
                Vector3::new(-1.0, 1.0, 0.0),
            ],
            indices: vec![0, 1, 2, 0, 2, 3],
        };
        let mesh = mesh_for(GeometryHandle::NULL);
        let object = ObjectHandle::from_handle(crate::handle::Handle::new(0, 0));
        let matrix_world = Matrix4::identity();

        let mut raycaster = Raycaster::new();
        raycaster.set(Vector3::new(0.0, 0.0, 5.0), Vector3::NEG_UNIT_Z);
        let mut intersects = Vec::new();
        raycast_mesh_triangles(
            &raycaster,
            &mesh,
            object,
            &matrix_world,
            &geometry,
            RaycastSide::Double,
            &mut intersects,
        );
        // The ray passes through the shared diagonal: both triangles report a
        // coincident hit (documented upstream behaviour).
        assert_eq!(intersects.len(), 2);
        assert!((intersects[0].distance - 5.0).abs() < 1e-4);
        assert!((intersects[1].distance - 5.0).abs() < 1e-4);
    }

    #[test]
    fn raycast_mesh_triangles_world_transform() {
        let geometry = SoupGeometry::single_triangle();
        let mesh = mesh_for(GeometryHandle::NULL);
        let object = ObjectHandle::from_handle(crate::handle::Handle::new(0, 0));
        // Move the triangle to (10, 0, 0).
        let matrix_world = Matrix4::make_translation(10.0, 0.0, 0.0);

        let mut raycaster = Raycaster::new();
        raycaster.set(Vector3::new(10.0, 0.0, 5.0), Vector3::NEG_UNIT_Z);
        let mut intersects = Vec::new();
        raycast_mesh_triangles(
            &raycaster,
            &mesh,
            object,
            &matrix_world,
            &geometry,
            RaycastSide::Front,
            &mut intersects,
        );
        assert_eq!(intersects.len(), 1);
        assert!((intersects[0].point.x - 10.0).abs() < 1e-4);
        assert!((intersects[0].distance - 5.0).abs() < 1e-4);
    }

    #[test]
    fn raycast_mesh_triangles_near_far() {
        let geometry = SoupGeometry::single_triangle();
        let mesh = mesh_for(GeometryHandle::NULL);
        let object = ObjectHandle::from_handle(crate::handle::Handle::new(0, 0));
        let matrix_world = Matrix4::identity();

        let mut raycaster = Raycaster::new();
        raycaster.set(Vector3::new(0.0, 0.0, 5.0), Vector3::NEG_UNIT_Z);

        // far before the hit.
        raycaster.far = 4.0;
        let mut intersects = Vec::new();
        raycast_mesh_triangles(
            &raycaster,
            &mesh,
            object,
            &matrix_world,
            &geometry,
            RaycastSide::Front,
            &mut intersects,
        );
        assert!(intersects.is_empty());

        // near beyond the hit.
        raycaster.far = f32::INFINITY;
        raycaster.near = 6.0;
        raycast_mesh_triangles(
            &raycaster,
            &mesh,
            object,
            &matrix_world,
            &geometry,
            RaycastSide::Front,
            &mut intersects,
        );
        assert!(intersects.is_empty());

        // A range that contains the hit.
        raycaster.near = 4.0;
        raycaster.far = 6.0;
        raycast_mesh_triangles(
            &raycaster,
            &mesh,
            object,
            &matrix_world,
            &geometry,
            RaycastSide::Front,
            &mut intersects,
        );
        assert_eq!(intersects.len(), 1);
    }

    #[test]
    fn raycast_mesh_triangles_draw_range() {
        // Two triangles: the first at z = 0, the second at z = -10.
        let geometry = SoupGeometry {
            positions: vec![
                Vector3::new(-1.0, -1.0, 0.0),
                Vector3::new(1.0, -1.0, 0.0),
                Vector3::new(0.0, 1.0, 0.0),
                Vector3::new(-1.0, -1.0, -10.0),
                Vector3::new(1.0, -1.0, -10.0),
                Vector3::new(0.0, 1.0, -10.0),
            ],
            normals: None,
            uvs: None,
            bounding_sphere: None,
            bounding_box: None,
        };
        let mut mesh = mesh_for(GeometryHandle::NULL);
        mesh.draw_range = (0, 3); // only the first triangle
        let object = ObjectHandle::from_handle(crate::handle::Handle::new(0, 0));
        let matrix_world = Matrix4::identity();

        let mut raycaster = Raycaster::new();
        raycaster.set(Vector3::new(0.0, 0.0, 5.0), Vector3::NEG_UNIT_Z);
        let mut intersects = Vec::new();
        raycast_mesh_triangles(
            &raycaster,
            &mesh,
            object,
            &matrix_world,
            &geometry,
            RaycastSide::Double,
            &mut intersects,
        );
        assert_eq!(intersects.len(), 1);
        assert!((intersects[0].distance - 5.0).abs() < 1e-4);
    }

    // ------------------------------------------------------------------
    // BVH-accelerated raycasting
    // ------------------------------------------------------------------

    /// A brute-force [`BoundsTree`] over a triangle soup.
    struct BvhTestTree {
        triangles: Vec<([Vector3; 3], [u32; 3])>,
    }

    impl BoundsTree for BvhTestTree {
        fn intersect(
            &self,
            ray: &Ray,
            ray_t: &mut Range<f32>,
            side: RaycastSide,
        ) -> Option<BoundsTreeHit> {
            let mut best: Option<BoundsTreeHit> = None;
            let mut best_t = ray_t.end;
            for (triangle, (positions, vertices)) in self.triangles.iter().enumerate() {
                let (a, b, c) = (positions[0], positions[1], positions[2]);
                let (ta, tb, tc, cull) = match side {
                    RaycastSide::Front => (a, b, c, true),
                    RaycastSide::Back => (c, b, a, true),
                    RaycastSide::Double => (a, b, c, false),
                };
                let Some(point) = ray.intersect_triangle(&ta, &tb, &tc, cull) else {
                    continue;
                };
                let t =
                    (point - ray.origin).dot(&ray.direction) / ray.direction.dot(&ray.direction);
                if t < ray_t.start || t > best_t {
                    continue;
                }
                let Some(barycentric) = get_barycoord(&point, &a, &b, &c) else {
                    continue;
                };
                best_t = t;
                best = Some(BoundsTreeHit {
                    triangle: triangle as u32,
                    vertices: *vertices,
                    t,
                    barycentric,
                });
            }
            if best.is_some() {
                ray_t.end = best_t;
            }
            best
        }
    }

    /// A triangle-soup geometry with a brute-force [`BoundsTree`], used to
    /// exercise the BVH-accelerated `Raycaster` path without depending on
    /// `three-geometries`.
    struct BvhTestGeometry {
        vertices: Vec<Vector3>,
        normals: Vec<Vector3>,
        uvs: Vec<Vector2>,
        /// Flat vertex-index buffer (3 per triangle).
        indices: Vec<u32>,
        groups: Vec<GeometryGroup>,
        tree: BvhTestTree,
    }

    impl BvhTestGeometry {
        /// A CCW quad in the `z = 0` plane with normals and UVs.
        fn quad() -> Self {
            let vertices = vec![
                Vector3::new(0.0, 0.0, 0.0),
                Vector3::new(1.0, 0.0, 0.0),
                Vector3::new(1.0, 1.0, 0.0),
                Vector3::new(0.0, 1.0, 0.0),
            ];
            let normals = vec![Vector3::UNIT_Z; 4];
            let uvs = vec![
                Vector2::new(0.0, 0.0),
                Vector2::new(1.0, 0.0),
                Vector2::new(1.0, 1.0),
                Vector2::new(0.0, 1.0),
            ];
            let indices = vec![0, 1, 2, 0, 2, 3];
            let triangles = indices
                .chunks_exact(3)
                .map(|tri| {
                    (
                        [
                            vertices[tri[0] as usize],
                            vertices[tri[1] as usize],
                            vertices[tri[2] as usize],
                        ],
                        [tri[0], tri[1], tri[2]],
                    )
                })
                .collect::<Vec<_>>();
            Self {
                vertices,
                normals,
                uvs,
                indices,
                groups: Vec::new(),
                tree: BvhTestTree { triangles },
            }
        }
    }

    impl GeometryRaycast for BvhTestGeometry {
        fn vertex_count(&self) -> u32 {
            self.vertices.len() as u32
        }
        fn position(&self, index: u32) -> Option<Vector3> {
            self.vertices.get(index as usize).copied()
        }
        fn normal(&self, index: u32) -> Option<Vector3> {
            self.normals.get(index as usize).copied()
        }
        fn uv(&self, index: u32) -> Option<Vector2> {
            self.uvs.get(index as usize).copied()
        }
        fn index(&self, i: u32) -> Option<u32> {
            self.indices.get(i as usize).copied()
        }
        fn index_count(&self) -> u32 {
            self.indices.len() as u32
        }
        fn bounding_sphere(&self) -> Option<Sphere> {
            Some(Sphere {
                center: Vector3::new(0.5, 0.5, 0.0),
                radius: 1.0,
            })
        }
        fn bounding_box(&self) -> Option<Box3> {
            Some(Box3 {
                min: Vector3::ZERO,
                max: Vector3::new(1.0, 1.0, 0.0),
            })
        }
        fn group_count(&self) -> u32 {
            self.groups.len() as u32
        }
        fn group(&self, i: u32) -> Option<GeometryGroup> {
            self.groups.get(i as usize).copied()
        }
        fn bounds_tree(&self) -> Option<&dyn BoundsTree> {
            Some(&self.tree)
        }
    }

    /// Builds a scene with a single quad mesh accelerated by a bounds tree.
    fn bvh_quad_scene() -> (TestScene, ObjectHandle) {
        register_raycast_type::<BvhTestGeometry>();
        let mut ts = TestScene::new();
        let mesh = ts.add_mesh_with_geometry(
            "mesh",
            BvhTestGeometry::quad(),
            unit_sphere([0.5, 0.5, 0.0], 2.0),
        );
        (ts, mesh)
    }

    #[test]
    fn raycaster_uses_bounds_tree() {
        let (ts, mesh) = bvh_quad_scene();

        let mut raycaster = Raycaster::new();
        raycaster.set(Vector3::new(0.5, 0.25, 5.0), Vector3::NEG_UNIT_Z);
        let hits = raycaster.intersect_object(&ts.scene, mesh, true);
        assert_eq!(hits.len(), 1);
        let hit = hits[0];
        assert_eq!(hit.object, mesh);
        // Triangle-accurate: the hit is at z = 0 (distance 5), not on the
        // bounding sphere (which would be at z = 2, distance 3).
        assert!((hit.distance - 5.0).abs() < 1e-4, "distance = {}", hit.distance);
        assert!(hit.point.z.abs() < 1e-4);
        let face = hit.face.expect("face");
        assert_eq!((face.a, face.b, face.c), (0, 1, 2));
        assert!((face.normal.z - 1.0).abs() < 1e-4);
        let normal = hit.normal.expect("normal");
        assert!(normal.z > 0.0, "normal = {normal:?}");
        let uv = hit.uv.expect("uv");
        assert!((uv.x - 0.5).abs() < 1e-3, "uv = {uv:?}");
        assert!((uv.y - 0.25).abs() < 1e-3, "uv = {uv:?}");
    }

    #[test]
    fn raycaster_bounds_tree_miss() {
        let (ts, mesh) = bvh_quad_scene();
        let mut raycaster = Raycaster::new();
        raycaster.set(Vector3::new(5.0, 5.0, 5.0), Vector3::NEG_UNIT_Z);
        assert!(
            raycaster
                .intersect_object(&ts.scene, mesh, true)
                .is_empty()
        );
    }

    #[test]
    fn raycaster_bounds_tree_side() {
        let (ts, mesh) = bvh_quad_scene();
        let mut raycaster = Raycaster::new();
        // From behind the quad, looking towards +Z.
        raycaster.set(Vector3::new(0.5, 0.25, -5.0), Vector3::UNIT_Z);

        // Default side is Front: back faces are culled.
        assert!(
            raycaster
                .intersect_object(&ts.scene, mesh, true)
                .is_empty()
        );

        raycaster.side = RaycastSide::Double;
        let hits = raycaster.intersect_object(&ts.scene, mesh, true);
        assert_eq!(hits.len(), 1);
        assert!((hits[0].distance - 5.0).abs() < 1e-4);
    }

    #[test]
    fn raycaster_bounds_tree_world_transform() {
        let (mut ts, mesh) = bvh_quad_scene();
        ts.scene.object_mut(mesh).position = Vector3::new(10.0, 0.0, 0.0);
        ts.scene.update_matrix_world(true);

        let mut raycaster = Raycaster::new();
        raycaster.set(Vector3::new(10.5, 0.25, 5.0), Vector3::NEG_UNIT_Z);
        let hits = raycaster.intersect_object(&ts.scene, mesh, true);
        assert_eq!(hits.len(), 1);
        assert!((hits[0].point.x - 10.5).abs() < 1e-4);
        assert!((hits[0].distance - 5.0).abs() < 1e-4);

        // A ray at the un-translated position misses.
        raycaster.set(Vector3::new(0.5, 0.25, 5.0), Vector3::NEG_UNIT_Z);
        assert!(
            raycaster
                .intersect_object(&ts.scene, mesh, true)
                .is_empty()
        );
    }

    #[test]
    fn raycaster_bounds_tree_near_far() {
        let (ts, mesh) = bvh_quad_scene();
        let mut raycaster = Raycaster::new();
        raycaster.set(Vector3::new(0.5, 0.25, 5.0), Vector3::NEG_UNIT_Z);

        // far before the hit.
        raycaster.far = 4.0;
        assert!(
            raycaster
                .intersect_object(&ts.scene, mesh, true)
                .is_empty()
        );

        // near beyond the hit.
        raycaster.far = f32::INFINITY;
        raycaster.near = 6.0;
        assert!(
            raycaster
                .intersect_object(&ts.scene, mesh, true)
                .is_empty()
        );

        // A range that contains the hit.
        raycaster.near = 4.0;
        raycaster.far = 6.0;
        let hits = raycaster.intersect_object(&ts.scene, mesh, true);
        assert_eq!(hits.len(), 1);
        assert!((hits[0].distance - 5.0).abs() < 1e-4);
    }

    #[test]
    fn raycaster_bounds_tree_groups() {
        register_raycast_type::<BvhTestGeometry>();
        let mut ts = TestScene::new();
        let mut geometry = BvhTestGeometry::quad();
        geometry.groups = vec![
            GeometryGroup {
                start: 0,
                count: 3,
                material_index: 7,
            },
            GeometryGroup {
                start: 3,
                count: 3,
                material_index: 9,
            },
        ];
        let mesh = ts.add_mesh_with_geometry(
            "mesh",
            geometry,
            unit_sphere([0.5, 0.5, 0.0], 2.0),
        );

        let mut raycaster = Raycaster::new();
        // Hits the first triangle (indices 0..3) -> material 7.
        raycaster.set(Vector3::new(0.5, 0.25, 5.0), Vector3::NEG_UNIT_Z);
        let hits = raycaster.intersect_object(&ts.scene, mesh, true);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].face.expect("face").material_index, 7);

        // Hits the second triangle (indices 3..6) -> material 9.
        raycaster.set(Vector3::new(0.25, 0.5, 5.0), Vector3::NEG_UNIT_Z);
        let hits = raycaster.intersect_object(&ts.scene, mesh, true);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].face.expect("face").material_index, 9);
    }

    #[test]
    fn raycaster_falls_back_without_bounds_tree() {
        register_raycast_type::<SoupGeometry>();
        let mut ts = TestScene::new();
        let mesh = ts.add_mesh_with_geometry(
            "mesh",
            SoupGeometry::single_triangle(),
            unit_sphere([0.0, 0.0, 0.0], 2.0),
        );

        let mut raycaster = Raycaster::new();
        raycaster.set(Vector3::new(0.0, 0.0, 5.0), Vector3::NEG_UNIT_Z);
        let hits = raycaster.intersect_object(&ts.scene, mesh, true);
        // Broad phase: the hit is on the bounding sphere (z = 2, distance 3),
        // not the triangle (z = 0, distance 5).
        assert_eq!(hits.len(), 1);
        assert!((hits[0].distance - 3.0).abs() < 1e-4);
        assert!(hits[0].face.is_none());
    }
}
