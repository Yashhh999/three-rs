//! Renderable object types — `SkinnedMesh`, `InstancedMesh`, `Points`, `Line`,
//! `Sprite`, `LOD` and `BatchedMesh`, ported 1:1 from Three.js r188
//! `src/objects/`.
//!
//! # Arena-based design
//!
//! Three.js models every one of these as a subclass of `Object3D` or `Mesh`.
//! In `three-rs` the scene graph is an arena of [`Object3D`] nodes and the
//! renderable payloads live in side arenas (`World::meshes`, ...), so the
//! classes split into two shapes:
//!
//! * **Mesh-derived** — [`SkinnedMesh`], [`InstancedMesh`] and [`BatchedMesh`]
//!   wrap a [`Mesh`] payload (the frozen contract: "`SkinnedMesh` is `Mesh` +
//!   `skeleton: SkeletonHandle`, ..."). The wrapped payload is what gets
//!   inserted into `World::meshes`; the wrapper carries the subclass data
//!   (skin indices/weights, instance matrices, ...).
//! * **Object3D-derived** — [`Points`], [`Line`], [`Sprite`] and [`LOD`] are
//!   *data sidecars*: they hold the geometry / material handles, morph-target
//!   state and (for `LOD`) the level list. The transform, hierarchy and
//!   visibility live on the paired [`Object3D`] node in `World::objects`,
//!   exactly like `Mesh` + `Object3D`. [`Bone`](crate::Bone) is the exception:
//!   a bone adds no payload beyond the `isBone` flag, so it wraps an
//!   `Object3D` directly (see [`crate::bone`]).
//!
//! # Dependency note
//!
//! `three-animation` cannot depend on `three-geometries` (the workspace
//! dependency graph is acyclic), so geometry attribute data required on the
//! CPU (skin indices / weights, positions for bounding volumes) is stored
//! directly on the wrapper or passed as slices. Loaders extract it from the
//! `BufferGeometry` when building the object.
//!
//! # Skinning
//!
//! [`SkinnedMesh::apply_bone_transform`] is the CPU port of
//! `SkinnedMesh.applyBoneTransform`: it transforms a vertex by the skinned
//! bone matrices (`bindMatrix`, per-bone `boneInverse * boneWorld`,
//! `bindMatrixInverse`) using the per-vertex `skinIndex` / `skinWeight`
//! attributes. The GPU path reads [`Skeleton::bone_matrices`](crate::Skeleton::bone_matrices)
//! instead.
//!
//! ```
//! use three_animation::{InstancedMesh, SkinnedMesh};
//! use three_core::Mesh;
//!
//! let skinned = SkinnedMesh::new();
//! assert!(skinned.is_skinned_mesh);
//!
//! let instanced = InstancedMesh::new(4);
//! assert_eq!(instanced.count, 4);
//! assert_eq!(instanced.instance_matrix.len(), 4 * 16);
//! let _ = Mesh::new();
//! ```

// 1:1 JavaScript parity requires exact floating-point comparisons
// (`weight !== 0`, `scale !== Infinity`, `distance === level.distance`),
// which clippy::float_cmp would otherwise flag.
#![allow(clippy::float_cmp)]
// JavaScript-parity mutators and this crate's chaining setters return
// `&mut Self`; discarding the result is the intended statement-style usage.
#![allow(unused_results)]

use std::collections::HashMap;

use three_core::{
    Arena, GeometryHandle, MaterialHandle, Mesh, Object3D, ObjectHandle, SkeletonHandle, World,
    object3d,
};
use three_math::{Box3, Color, Matrix4, Sphere, Vector2, Vector3, Vector4};

use crate::{Skeleton, SkeletonStore};

// ---------------------------------------------------------------------------
// BindMode
// ---------------------------------------------------------------------------

/// The bind mode of a [`SkinnedMesh`], mirroring the upstream constants
/// `AttachedBindMode` (`"attached"`) and `DetachedBindMode` (`"detached"`).
///
/// * `Attached` — the skinned mesh shares the same world space as the
///   skeleton (the default). `bindMatrixInverse` is recomputed from
///   `matrixWorld` every frame.
/// * `Detached` — useful when sharing a skeleton across multiple skinned
///   meshes. `bindMatrixInverse` is the inverse of the fixed `bindMatrix`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum BindMode {
    /// The skinned mesh shares the same world space as the skeleton.
    #[default]
    Attached,
    /// The skeleton is shared; the bind matrix is fixed.
    Detached,
}

impl BindMode {
    /// Returns the upstream string constant (`"attached"` / `"detached"`).
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Attached => "attached",
            Self::Detached => "detached",
        }
    }
}

impl std::fmt::Display for BindMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for BindMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "attached" => Ok(Self::Attached),
            "detached" => Ok(Self::Detached),
            other => Err(format!("unknown bind mode: {other}")),
        }
    }
}

// ---------------------------------------------------------------------------
// SkinnedMesh
// ---------------------------------------------------------------------------

/// A mesh that has a [`Skeleton`] used to animate its vertices
/// (upstream `SkinnedMesh extends Mesh`).
///
/// The wrapped [`Mesh`] payload carries the geometry / material handles, the
/// morph-target state, the `skeleton: Option<SkeletonHandle>` handle and the
/// bind matrices. This wrapper adds the skinning-specific data:
///
/// * `skin_indices` / `skin_weights` — the per-vertex `skinIndex` /
///   `skinWeight` attributes (4 components each), extracted from the geometry
///   by the loader.
/// * `bind_mode` — attached (default) or detached.
/// * `bounding_box` / `bounding_sphere` — lazily computed skinned bounds.
///
/// ```
/// use three_animation::SkinnedMesh;
///
/// let mesh = SkinnedMesh::new();
/// assert!(mesh.is_skinned_mesh);
/// assert_eq!(mesh.bind_mode, three_animation::BindMode::Attached);
/// assert!(mesh.mesh.skeleton.is_none());
/// ```
#[derive(Debug, Clone)]
pub struct SkinnedMesh {
    /// The underlying [`Mesh`] payload (insert into `World::meshes`).
    pub mesh: Mesh,
    /// Type-testing flag (upstream `isSkinnedMesh`). Always `true`.
    pub is_skinned_mesh: bool,
    /// Bind mode (default [`BindMode::Attached`]).
    pub bind_mode: BindMode,
    /// Skinned bounding box, computed by
    /// [`SkinnedMesh::compute_bounding_box`].
    pub bounding_box: Option<Box3>,
    /// Skinned bounding sphere, computed by
    /// [`SkinnedMesh::compute_bounding_sphere`].
    pub bounding_sphere: Option<Sphere>,
    /// Per-vertex skin indices (geometry `skinIndex`, 4 components). Bone
    /// indices are stored as float components, mirroring the upstream
    /// `Vector4` read; they must be non-negative integers.
    pub skin_indices: Vec<Vector4>,
    /// Per-vertex skin weights (geometry `skinWeight`, 4 components).
    pub skin_weights: Vec<Vector4>,
}

impl SkinnedMesh {
    /// Constructs an empty skinned mesh with an identity bind matrix.
    #[must_use]
    pub fn new() -> Self {
        Self {
            mesh: Mesh::new(),
            is_skinned_mesh: true,
            bind_mode: BindMode::Attached,
            bounding_box: None,
            bounding_sphere: None,
            skin_indices: Vec::new(),
            skin_weights: Vec::new(),
        }
    }

    /// Constructs a skinned mesh wrapping `mesh`.
    #[must_use]
    pub fn with_mesh(mesh: Mesh) -> Self {
        Self {
            mesh,
            is_skinned_mesh: true,
            bind_mode: BindMode::Attached,
            bounding_box: None,
            bounding_sphere: None,
            skin_indices: Vec::new(),
            skin_weights: Vec::new(),
        }
    }

    /// Returns the bound skeleton, if any.
    #[must_use]
    pub fn skeleton<'a>(&'a self, store: &'a SkeletonStore) -> Option<&'a Skeleton> {
        self.mesh.skeleton.and_then(|handle| store.get(handle))
    }

    /// Binds `skeleton` to the mesh, setting `bind_matrix` and
    /// `bind_matrix_inverse`.
    ///
    /// Upstream `bind(skeleton, bindMatrix)`:
    ///
    /// * When `bind_matrix` is `Some`, it is copied into `bind_matrix` and
    ///   inverted into `bind_matrix_inverse`.
    /// * When `bind_matrix` is `None`, the mesh's world matrix is updated
    ///   (`updateMatrixWorld(true)`), the skeleton's inverse bind matrices are
    ///   recomputed ([`Skeleton::calculate_inverses`]) and the mesh's world
    ///   matrix becomes the bind matrix.
    ///
    /// `object` is the [`ObjectHandle`] of the mesh's scene-graph node (used
    /// only in the `None` case); `world` and `store` provide the arena and the
    /// skeleton storage.
    pub fn bind(
        &mut self,
        object: ObjectHandle,
        skeleton: SkeletonHandle,
        bind_matrix: Option<&Matrix4>,
        world: &mut World,
        store: &mut SkeletonStore,
    ) {
        self.mesh.skeleton = Some(skeleton);

        let bind_matrix = if let Some(matrix) = bind_matrix {
            *matrix
        } else {
            // this.updateMatrixWorld(true)
            object3d::update_matrix_world(&mut world.objects, object, true);
            // this.skeleton.calculateInverses()
            if let Some(skel) = store.get_mut(skeleton) {
                skel.calculate_inverses(world);
            }
            world
                .object(object)
                .map_or_else(Matrix4::identity, |object| object.matrix_world)
        };

        self.mesh.bind_matrix.copy(&bind_matrix);
        self.mesh.bind_matrix_inverse.copy(&bind_matrix);
        self.mesh.bind_matrix_inverse.invert();
    }

    /// Sets the skinned mesh in the rest pose (upstream `pose()`).
    ///
    /// Delegates to [`Skeleton::pose`]. A no-op when no skeleton is bound.
    pub fn pose(&self, world: &mut World, store: &mut SkeletonStore) {
        if let Some(handle) = self.mesh.skeleton {
            if let Some(skeleton) = store.get_mut(handle) {
                skeleton.pose(world);
            }
        }
    }

    /// Updates the mesh's world matrix and the bind-matrix inverse.
    ///
    /// Upstream `updateMatrixWorld(force)`:
    ///
    /// 1. `super.updateMatrixWorld(force)` — recompute the node's world matrix
    ///    (and descendants).
    /// 2. `Attached` — `bindMatrixInverse = matrixWorld.invert()`.
    /// 3. `Detached` — `bindMatrixInverse = bindMatrix.invert()`.
    pub fn update_matrix_world(&mut self, object: ObjectHandle, force: bool, world: &mut World) {
        object3d::update_matrix_world(&mut world.objects, object, force);
        match self.bind_mode {
            BindMode::Attached => {
                if let Some(node) = world.object(object) {
                    let matrix_world = node.matrix_world;
                    self.mesh.bind_matrix_inverse.copy(&matrix_world);
                    self.mesh.bind_matrix_inverse.invert();
                }
            }
            BindMode::Detached => {
                let bind_matrix = self.mesh.bind_matrix;
                self.mesh.bind_matrix_inverse.copy(&bind_matrix);
                self.mesh.bind_matrix_inverse.invert();
            }
        }
    }

    /// Applies the bone transform for vertex `index` to `target` **in place**.
    ///
    /// Upstream `applyBoneTransform(index, target)` for a `Vector3` target
    /// (positions). The homogeneous coordinate is implicitly `1`:
    ///
    /// 1. Read `skinIndex` / `skinWeight` at `index`.
    /// 2. `base = (target.x, target.y, target.z, 1) * bindMatrix`.
    /// 3. For each of the 4 influences with non-zero weight:
    ///    `v = base * boneInverses[boneIndex] * bones[boneIndex].matrixWorld`,
    ///    accumulate `target += v.xyz * weight`.
    /// 4. `target = target * bindMatrixInverse` (with the upstream
    ///    `Vector3.applyMatrix4` perspective divide).
    ///
    /// Returns `target` for chaining. A missing skeleton, skin attribute or
    /// bone contributes zero (defensive; upstream would throw).
    pub fn apply_bone_transform<'a>(
        &self,
        index: u32,
        target: &'a mut Vector3,
        world: &World,
        store: &SkeletonStore,
    ) -> &'a mut Vector3 {
        let Some(skeleton) = self.mesh.skeleton.and_then(|handle| store.get(handle)) else {
            return target;
        };

        let skin_index = self
            .skin_indices
            .get(index as usize)
            .copied()
            .unwrap_or(Vector4::ZERO);
        let skin_weight = self
            .skin_weights
            .get(index as usize)
            .copied()
            .unwrap_or(Vector4::ZERO);

        // _baseVector.set(target.x, target.y, target.z, 1)
        let mut base = Vector4::new(target.x, target.y, target.z, 1.0);
        // _baseVector.applyMatrix4(this.bindMatrix)
        base = base.apply_matrix4(&self.mesh.bind_matrix);

        // target.set(0, 0, 0); accumulate the weighted bone transforms.
        let mut accumulated = Vector4::ZERO;
        for i in 0..4 {
            let weight = skin_weight.get_component(i);
            if weight != 0.0 {
                let bone_index = skin_index.get_component(i) as u32 as usize;
                let mut vector = base;
                if let Some(inverse) = skeleton.bone_inverses.get(bone_index) {
                    vector = vector.apply_matrix4(inverse);
                }
                if let Some(bone) = skeleton
                    .bones
                    .get(bone_index)
                    .and_then(|bone| world.object(*bone))
                {
                    vector = vector.apply_matrix4(&bone.matrix_world);
                }
                accumulated = accumulated.add_scaled_vector(&vector, weight);
            }
        }

        // target.applyMatrix4(this.bindMatrixInverse) — Vector3 perspective divide.
        let mut result = Vector3::new(accumulated.x, accumulated.y, accumulated.z);
        result = result.apply_matrix4_perspective(&self.mesh.bind_matrix_inverse);
        *target = result;
        target
    }

    /// Applies the bone transform for vertex `index` to `target` **in place**.
    ///
    /// Upstream `applyBoneTransform(index, target)` for a `Vector4` target
    /// (normals / tangents use `w = 0`, generic attributes keep their `w`):
    ///
    /// 1. `base = target` (including its `w`); `target` is zeroed.
    /// 2. `base *= bindMatrix`; accumulate the weighted bone transforms into
    ///    `target` (a full `Vector4` sum).
    /// 3. `target.w = base.w` (preserve the homogeneous coordinate).
    /// 4. `target *= bindMatrixInverse` (a `Vector4` transform, no divide).
    pub fn apply_bone_transform_vec4<'a>(
        &self,
        index: u32,
        target: &'a mut Vector4,
        world: &World,
        store: &SkeletonStore,
    ) -> &'a mut Vector4 {
        let Some(skeleton) = self.mesh.skeleton.and_then(|handle| store.get(handle)) else {
            return target;
        };

        let skin_index = self
            .skin_indices
            .get(index as usize)
            .copied()
            .unwrap_or(Vector4::ZERO);
        let skin_weight = self
            .skin_weights
            .get(index as usize)
            .copied()
            .unwrap_or(Vector4::ZERO);

        // _baseVector.copy(target); target.set(0, 0, 0, 0)
        let mut base = *target;
        base = base.apply_matrix4(&self.mesh.bind_matrix);

        // Accumulate the weighted bone transforms into a zeroed vector.
        let mut accumulated = Vector4::ZERO;
        for i in 0..4 {
            let weight = skin_weight.get_component(i);
            if weight != 0.0 {
                let bone_index = skin_index.get_component(i) as u32 as usize;
                let mut vector = base;
                if let Some(inverse) = skeleton.bone_inverses.get(bone_index) {
                    vector = vector.apply_matrix4(inverse);
                }
                if let Some(bone) = skeleton
                    .bones
                    .get(bone_index)
                    .and_then(|bone| world.object(*bone))
                {
                    vector = vector.apply_matrix4(&bone.matrix_world);
                }
                accumulated = accumulated.add_scaled_vector(&vector, weight);
            }
        }

        // ensure the homogenous coordinate remains unchanged
        accumulated.w = base.w;
        let transformed = accumulated.apply_matrix4(&self.mesh.bind_matrix_inverse);
        *target = transformed;
        target
    }

    /// Normalizes the skin weights (upstream `normalizeSkinWeights`).
    ///
    /// For every vertex the weight vector is scaled by
    /// `1 / manhattanLength`; a zero-length weight vector is replaced with
    /// `(1, 0, 0, 0)` (upstream `scale !== Infinity` guard).
    pub fn normalize_skin_weights(&mut self) {
        for weight in &mut self.skin_weights {
            let scale = 1.0 / weight.manhattan_length();
            // Upstream: `if (scale !== Infinity) multiplyScalar(scale) else
            // set(1, 0, 0, 0)`. Inverted to avoid a `!=` comparison.
            if scale == f32::INFINITY {
                *weight = Vector4::new(1.0, 0.0, 0.0, 0.0);
            } else {
                let normalized = (*weight).multiply_scalar(scale);
                *weight = normalized;
            }
        }
    }

    /// Computes the skinned bounding sphere from the base `positions`.
    ///
    /// Each base position is transformed by [`SkinnedMesh::apply_bone_transform`]
    /// and expanded into the sphere (upstream `computeBoundingSphere`).
    pub fn compute_bounding_sphere(
        &mut self,
        positions: &[Vector3],
        world: &World,
        store: &SkeletonStore,
    ) {
        let mut sphere = Sphere::new(Vector3::ZERO, 0.0);
        sphere.make_empty();
        for (index, position) in positions.iter().enumerate() {
            let mut vertex = *position;
            self.apply_bone_transform(index as u32, &mut vertex, world, store);
            sphere.expand_by_point(&vertex);
        }
        self.bounding_sphere = Some(sphere);
    }

    /// Computes the skinned bounding box from the base `positions`.
    ///
    /// Each base position is transformed by [`SkinnedMesh::apply_bone_transform`]
    /// and expanded into the box (upstream `computeBoundingBox`).
    pub fn compute_bounding_box(
        &mut self,
        positions: &[Vector3],
        world: &World,
        store: &SkeletonStore,
    ) {
        let mut box_ = Box3::new(Vector3::ZERO, Vector3::ZERO);
        box_.make_empty();
        for (index, position) in positions.iter().enumerate() {
            let mut vertex = *position;
            self.apply_bone_transform(index as u32, &mut vertex, world, store);
            box_.expand_by_point(&vertex);
        }
        self.bounding_box = Some(box_);
    }
}

impl Default for SkinnedMesh {
    /// The upstream default skinned mesh: [`SkinnedMesh::new`].
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// InstancedMesh
// ---------------------------------------------------------------------------

/// A mesh rendered `count` times with per-instance transforms
/// (upstream `InstancedMesh extends Mesh`).
///
/// `instance_matrix` is a flat column-major buffer of `count * 16` `f32`s
/// (one [`Matrix4`] per instance), mirroring the upstream
/// `InstancedBufferAttribute(Float32Array(count * 16), 16)`. The wrapped
/// [`Mesh`] payload's `instance_count` is kept in sync with [`count`](Self::count).
///
/// ```
/// use three_animation::InstancedMesh;
/// use three_math::Matrix4;
///
/// let mut mesh = InstancedMesh::new(2);
/// let translation = Matrix4::make_translation(1.0, 2.0, 3.0);
/// mesh.set_matrix_at(0, &translation);
/// let mut out = Matrix4::identity();
/// mesh.get_matrix_at(0, &mut out);
/// assert_eq!(out, translation);
/// ```
#[derive(Debug, Clone)]
pub struct InstancedMesh {
    /// The underlying [`Mesh`] payload (insert into `World::meshes`).
    pub mesh: Mesh,
    /// Type-testing flag (upstream `isInstancedMesh`). Always `true`.
    pub is_instanced_mesh: bool,
    /// Per-instance local transforms, flat column-major `count * 16` floats.
    pub instance_matrix: Vec<f32>,
    /// Per-instance colors (RGB triplets), `None` until the first
    /// [`InstancedMesh::set_color_at`] (upstream `instanceColor = null`).
    pub instance_color: Option<Vec<f32>>,
    /// The number of instances to render. Can be lowered at runtime but must
    /// not exceed the count passed to the constructor.
    pub count: u32,
    /// Instanced bounding box (upstream `boundingBox`).
    pub bounding_box: Option<Box3>,
    /// Instanced bounding sphere (upstream `boundingSphere`).
    pub bounding_sphere: Option<Sphere>,
}

impl InstancedMesh {
    /// Constructs an instanced mesh with `count` identity instance matrices.
    ///
    /// Mirrors the upstream constructor, which calls
    /// `setMatrixAt(i, identity)` for every instance.
    #[must_use]
    pub fn new(count: u32) -> Self {
        let mut mesh = Mesh::new();
        mesh.instance_count = count;

        let identity = Matrix4::identity();
        let mut instance_matrix = vec![0.0; count as usize * 16];
        for (i, chunk) in instance_matrix.chunks_exact_mut(16).enumerate() {
            let _ = i;
            chunk.copy_from_slice(&identity.elements);
        }

        Self {
            mesh,
            is_instanced_mesh: true,
            instance_matrix,
            instance_color: None,
            count,
            bounding_box: None,
            bounding_sphere: None,
        }
    }

    /// Constructs an instanced mesh wrapping `mesh` with `count` identity
    /// instance matrices.
    #[must_use]
    pub fn with_mesh(mesh: Mesh, count: u32) -> Self {
        let mut instanced = Self::new(count);
        instanced.mesh = mesh;
        instanced.mesh.instance_count = count;
        instanced
    }

    /// Sets the local transformation matrix of instance `index`
    /// (upstream `setMatrixAt`).
    ///
    /// Writes `matrix` into `instance_matrix` at `index * 16`. Out-of-range
    /// indices are ignored (the upstream typed-array write is a silent no-op).
    /// Set `needs_update` on the GPU buffer after modifying all matrices.
    pub fn set_matrix_at(&mut self, index: u32, matrix: &Matrix4) -> &mut Self {
        let offset = index as usize * 16;
        if let Some(slice) = self.instance_matrix.get_mut(offset..offset + 16) {
            slice.copy_from_slice(&matrix.elements);
        }
        self
    }

    /// Reads the local transformation matrix of instance `index`
    /// (upstream `getMatrixAt`) into `matrix`.
    pub fn get_matrix_at<'a>(&self, index: u32, matrix: &'a mut Matrix4) -> &'a mut Matrix4 {
        let offset = index as usize * 16;
        if let Some(slice) = self.instance_matrix.get(offset..offset + 16) {
            *matrix = Matrix4::from_array(slice);
        }
        matrix
    }

    /// Sets the color of instance `index` (upstream `setColorAt`).
    ///
    /// Lazily allocates `instance_color` (filled with `1.0`, i.e. white) on
    /// the first call. Out-of-range indices are ignored.
    pub fn set_color_at(&mut self, index: u32, color: &Color) -> &mut Self {
        if self.instance_color.is_none() {
            self.instance_color = Some(vec![1.0; self.count as usize * 3]);
        }
        if let Some(colors) = &mut self.instance_color {
            let offset = index as usize * 3;
            if let Some(slice) = colors.get_mut(offset..offset + 3) {
                slice[0] = color.r;
                slice[1] = color.g;
                slice[2] = color.b;
            }
        }
        self
    }

    /// Reads the color of instance `index` (upstream `getColorAt`) into
    /// `color`. Returns white when `instance_color` is `None`.
    pub fn get_color_at<'a>(&self, index: u32, color: &'a mut Color) -> &'a mut Color {
        match &self.instance_color {
            None => *color = Color::new_rgb(1.0, 1.0, 1.0),
            Some(colors) => {
                let offset = index as usize * 3;
                if let Some(slice) = colors.get(offset..offset + 3) {
                    color.set_rgb(slice[0], slice[1], slice[2]);
                }
            }
        }
        color
    }

    /// Computes the instanced bounding box (upstream `computeBoundingBox`).
    ///
    /// `geometry_box` is the geometry's local-space bounding box; it is
    /// transformed by every instance matrix and unioned. The geometry box is
    /// passed in because `three-animation` cannot read `three-geometries`.
    pub fn compute_bounding_box(&mut self, geometry_box: &Box3) {
        let mut bounding = Box3::new(Vector3::ZERO, Vector3::ZERO);
        bounding.make_empty();
        let mut instance = Matrix4::identity();
        for i in 0..self.count as usize {
            self.get_matrix_at(i as u32, &mut instance);
            let mut transformed = *geometry_box;
            transformed.apply_matrix4(&instance);
            bounding.union(&transformed);
        }
        self.bounding_box = Some(bounding);
    }

    /// Computes the instanced bounding sphere (upstream `computeBoundingSphere`).
    ///
    /// `geometry_sphere` is the geometry's local-space bounding sphere; it is
    /// transformed by every instance matrix and unioned.
    pub fn compute_bounding_sphere(&mut self, geometry_sphere: &Sphere) {
        let mut bounding = Sphere::new(Vector3::ZERO, 0.0);
        bounding.make_empty();
        let mut instance = Matrix4::identity();
        for i in 0..self.count as usize {
            self.get_matrix_at(i as u32, &mut instance);
            let mut transformed = *geometry_sphere;
            transformed.apply_matrix4(&instance);
            bounding.union(&transformed);
        }
        self.bounding_sphere = Some(bounding);
    }
}

impl Default for InstancedMesh {
    /// A single-instance instanced mesh: [`InstancedMesh::new(1)`].
    fn default() -> Self {
        Self::new(1)
    }
}

// ---------------------------------------------------------------------------
// Points
// ---------------------------------------------------------------------------

/// A point cloud (upstream `Points extends Object3D`).
///
/// Data sidecar: pair it with an `Object3D` node for transform / hierarchy /
/// visibility (see the [module documentation](self)).
#[derive(Debug, Clone)]
pub struct Points {
    /// Type-testing flag (upstream `isPoints`). Always `true`.
    pub is_points: bool,
    /// Handle to the points geometry resource.
    pub geometry: GeometryHandle,
    /// Handle to the points material resource.
    pub material: MaterialHandle,
    /// Morph target weights (typically `[0, 1]`), empty when the geometry has
    /// no morph targets.
    pub morph_target_influences: Vec<f32>,
    /// Morph target name to attribute index.
    pub morph_target_dictionary: HashMap<String, u32>,
}

impl Points {
    /// Constructs an empty point cloud.
    #[must_use]
    pub fn new() -> Self {
        Self {
            is_points: true,
            geometry: GeometryHandle::NULL,
            material: MaterialHandle::NULL,
            morph_target_influences: Vec::new(),
            morph_target_dictionary: HashMap::new(),
        }
    }

    /// Constructs a point cloud with the given geometry / material handles.
    #[must_use]
    pub fn with_geometry_and_material(geometry: GeometryHandle, material: MaterialHandle) -> Self {
        Self {
            is_points: true,
            geometry,
            material,
            morph_target_influences: Vec::new(),
            morph_target_dictionary: HashMap::new(),
        }
    }

    /// Initialises the morph-target state from the geometry's morph attribute
    /// names (upstream `Points.updateMorphTargets`).
    pub fn update_morph_targets(&mut self, names: &[String]) {
        let (influences, dictionary) = crate::morph_targets::update_morph_targets(names);
        self.morph_target_influences = influences;
        self.morph_target_dictionary = dictionary;
    }
}

impl Default for Points {
    /// The upstream default point cloud: [`Points::new`].
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Line
// ---------------------------------------------------------------------------

/// A continuous line (upstream `Line extends Object3D`).
///
/// Data sidecar: pair it with an `Object3D` node. [`Line::is_line_segments`]
/// and [`Line::is_line_loop`] flag the `LineSegments` / `LineLoop` subclasses
/// (upstream `isLineSegments` / `isLineLoop`).
#[derive(Debug, Clone)]
pub struct Line {
    /// Type-testing flag (upstream `isLine`). Always `true`.
    pub is_line: bool,
    /// Upstream `isLineSegments` (the `LineSegments` subclass).
    pub is_line_segments: bool,
    /// Upstream `isLineLoop` (the `LineLoop` subclass).
    pub is_line_loop: bool,
    /// Handle to the line geometry resource.
    pub geometry: GeometryHandle,
    /// Handle to the line material resource.
    pub material: MaterialHandle,
    /// Morph target weights (typically `[0, 1]`).
    pub morph_target_influences: Vec<f32>,
    /// Morph target name to attribute index.
    pub morph_target_dictionary: HashMap<String, u32>,
}

impl Line {
    /// Constructs an empty continuous line.
    #[must_use]
    pub fn new() -> Self {
        Self {
            is_line: true,
            is_line_segments: false,
            is_line_loop: false,
            geometry: GeometryHandle::NULL,
            material: MaterialHandle::NULL,
            morph_target_influences: Vec::new(),
            morph_target_dictionary: HashMap::new(),
        }
    }

    /// Constructs a line with the given geometry / material handles.
    #[must_use]
    pub fn with_geometry_and_material(geometry: GeometryHandle, material: MaterialHandle) -> Self {
        Self {
            is_line: true,
            is_line_segments: false,
            is_line_loop: false,
            geometry,
            material,
            morph_target_influences: Vec::new(),
            morph_target_dictionary: HashMap::new(),
        }
    }

    /// Constructs a `LineSegments` (upstream `isLineSegments = true`).
    #[must_use]
    pub fn segments() -> Self {
        Self {
            is_line_segments: true,
            ..Self::new()
        }
    }

    /// Constructs a `LineLoop` (upstream `isLineLoop = true`).
    #[must_use]
    pub fn loop_() -> Self {
        Self {
            is_line_segments: true,
            is_line_loop: true,
            ..Self::new()
        }
    }

    /// Initialises the morph-target state (upstream `Line.updateMorphTargets`).
    pub fn update_morph_targets(&mut self, names: &[String]) {
        let (influences, dictionary) = crate::morph_targets::update_morph_targets(names);
        self.morph_target_influences = influences;
        self.morph_target_dictionary = dictionary;
    }

    /// Computes the cumulative line distances for dashed lines (upstream
    /// `Line.computeLineDistances`).
    ///
    /// `positions` is the non-indexed geometry position attribute. Returns the
    /// `lineDistance` attribute values: `distances[0] = 0` and
    /// `distances[i] = distances[i - 1] + |p[i] - p[i - 1]|`. The caller writes
    /// the result to the geometry's `lineDistance` attribute (this crate
    /// cannot mutate `three-geometries` resources).
    #[must_use]
    pub fn compute_line_distances(positions: &[Vector3]) -> Vec<f32> {
        let mut distances = Vec::with_capacity(positions.len());
        if positions.is_empty() {
            return distances;
        }
        distances.push(0.0);
        for i in 1..positions.len() {
            let previous = distances[i - 1];
            let segment = positions[i - 1].distance_to(&positions[i]);
            distances.push(previous + segment);
        }
        distances
    }
}

impl Default for Line {
    /// The upstream default line: [`Line::new`].
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Sprite
// ---------------------------------------------------------------------------

/// A camera-facing quad (upstream `Sprite extends Object3D`).
///
/// Data sidecar: pair it with an `Object3D` node. Upstream shares a single
/// module-level quad geometry between all sprites; this port stores a
/// `geometry` handle instead (set it to a quad geometry, or leave it null and
/// let the renderer supply its built-in sprite quad).
#[derive(Debug, Clone)]
pub struct Sprite {
    /// Type-testing flag (upstream `isSprite`). Always `true`.
    pub is_sprite: bool,
    /// Handle to the sprite geometry resource (shared quad upstream).
    pub geometry: GeometryHandle,
    /// Handle to the sprite material resource.
    pub material: MaterialHandle,
    /// The anchor point and rotation centre. `(0.5, 0.5)` is the midpoint,
    /// `(0, 0)` the lower-left corner (upstream `center`).
    pub center: Vector2,
    /// The number of instances of this sprite (WebGPU only). Default `1`.
    pub count: u32,
}

impl Sprite {
    /// Constructs an empty sprite with the default centre `(0.5, 0.5)`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            is_sprite: true,
            geometry: GeometryHandle::NULL,
            material: MaterialHandle::NULL,
            center: Vector2::new(0.5, 0.5),
            count: 1,
        }
    }

    /// Constructs a sprite with the given material handle.
    #[must_use]
    pub fn with_material(material: MaterialHandle) -> Self {
        Self {
            material,
            ..Self::new()
        }
    }

    /// Constructs a sprite with the given geometry / material handles.
    #[must_use]
    pub fn with_geometry_and_material(geometry: GeometryHandle, material: MaterialHandle) -> Self {
        Self {
            geometry,
            material,
            ..Self::new()
        }
    }
}

impl Default for Sprite {
    /// The upstream default sprite: [`Sprite::new`].
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// LOD
// ---------------------------------------------------------------------------

/// One level of detail: an object shown at a certain distance and greater.
#[derive(Debug, Clone, PartialEq)]
pub struct LodLevel {
    /// The object displayed at this level.
    pub object: ObjectHandle,
    /// The distance at which this level starts being displayed (absolute).
    pub distance: f32,
    /// Threshold used to avoid flickering at LOD boundaries, as a fraction of
    /// `distance`. With [`LOD::transition`], the crossfade band width.
    pub hysteresis: f32,
}

/// A basic level-of-detail mechanism (upstream `LOD extends Object3D`).
///
/// Data sidecar: the LOD node's transform / hierarchy live on a paired
/// `Object3D`; the level objects are its children. [`LOD::update`] and
/// [`LOD::add_level`] take the object arena so they can read / write the level
/// objects' visibility and parent the level objects.
#[derive(Debug, Clone)]
pub struct LOD {
    /// Type-testing flag (upstream `isLOD`). Always `true`.
    pub is_lod: bool,
    /// The LOD levels, sorted by ascending distance.
    pub levels: Vec<LodLevel>,
    /// Whether the renderer updates the LOD automatically per frame.
    pub auto_update: bool,
    /// Whether adjacent levels crossfade instead of switching at once.
    pub transition: bool,
    /// The current LOD index (upstream private `_currentLevel`).
    current_level: u32,
    /// The crossfade progress in `[0, 1]` (upstream private
    /// `_transitionProgress`).
    transition_progress: f32,
}

impl LOD {
    /// Constructs an empty LOD.
    #[must_use]
    pub fn new() -> Self {
        Self {
            is_lod: true,
            levels: Vec::new(),
            auto_update: true,
            transition: false,
            current_level: 0,
            transition_progress: 0.0,
        }
    }

    /// Adds a level displaying `object` at `distance` and greater
    /// (upstream `addLevel`).
    ///
    /// `distance` is abs'd and the level is inserted in ascending-distance
    /// order. The object is also parented to `lod` (upstream `this.add(object)`).
    pub fn add_level(
        &mut self,
        arena: &mut Arena<Object3D>,
        lod: ObjectHandle,
        object: ObjectHandle,
        distance: f32,
        hysteresis: f32,
    ) -> &mut Self {
        let distance = distance.abs();
        let level = LodLevel {
            object,
            distance,
            hysteresis,
        };
        let position = self
            .levels
            .iter()
            .position(|existing| distance < existing.distance)
            .unwrap_or(self.levels.len());
        self.levels.insert(position, level);
        let _ = object3d::add(arena, lod, object);
        self
    }

    /// Removes the level whose distance equals `distance` (upstream
    /// `removeLevel`). Returns `true` when a level was removed.
    ///
    /// The removed object is also detached from `lod`.
    #[allow(clippy::float_cmp)]
    pub fn remove_level(
        &mut self,
        arena: &mut Arena<Object3D>,
        lod: ObjectHandle,
        distance: f32,
    ) -> bool {
        if let Some(index) = self
            .levels
            .iter()
            .position(|level| level.distance == distance)
        {
            let removed = self.levels.remove(index);
            let _ = object3d::remove(arena, lod, removed.object);
            true
        } else {
            false
        }
    }

    /// Returns the currently active LOD level index (upstream
    /// `getCurrentLevel`).
    #[must_use]
    pub fn get_current_level(&self) -> u32 {
        self.current_level
    }

    /// Returns the crossfade progress in `[0, 1]` (upstream
    /// `getTransitionProgress`).
    #[must_use]
    pub fn get_transition_progress(&self) -> f32 {
        self.transition_progress
    }

    /// Returns the number of levels.
    #[must_use]
    pub fn len(&self) -> usize {
        self.levels.len()
    }

    /// Returns `true` if there are no levels.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.levels.is_empty()
    }

    /// Returns the object active at `distance` (upstream
    /// `getObjectForDistance`): the last level whose distance (reduced by
    /// `distance * hysteresis` when its object is visible and transitions are
    /// off) is `<= distance`, or the first level. `None` when there are no
    /// levels.
    #[must_use]
    pub fn get_object_for_distance(
        &self,
        arena: &Arena<Object3D>,
        distance: f32,
    ) -> Option<ObjectHandle> {
        if self.levels.is_empty() {
            return None;
        }
        let mut i = 1;
        while i < self.levels.len() {
            let mut level_distance = self.levels[i].distance;
            let visible = self.level_visible(arena, i);
            if visible && !self.transition {
                level_distance -= level_distance * self.levels[i].hysteresis;
            }
            if distance < level_distance {
                break;
            }
            i += 1;
        }
        Some(self.levels[i - 1].object)
    }

    /// Updates the LOD for the given camera (upstream `update(camera)`).
    ///
    /// `camera_matrix_world` / `camera_zoom` are the camera's world matrix and
    /// zoom; `lod_matrix_world` is the LOD node's world matrix. The distance
    /// is `|cameraPos - lodPos| / zoom`. Visibility of the level objects is
    /// written through `arena`.
    pub fn update(
        &mut self,
        arena: &mut Arena<Object3D>,
        lod_matrix_world: &Matrix4,
        camera_matrix_world: &Matrix4,
        camera_zoom: f32,
    ) -> &mut Self {
        let levels_len = self.levels.len();
        if levels_len > 1 {
            let camera_position = camera_matrix_world.extract_position();
            let lod_position = lod_matrix_world.extract_position();
            let distance = camera_position.distance_to(&lod_position) / camera_zoom;

            self.set_level_visible(arena, 0, true);

            let mut i = 1;
            while i < levels_len {
                let mut level_distance = self.levels[i].distance;
                let visible = self.level_visible(arena, i);
                if visible && !self.transition {
                    level_distance -= level_distance * self.levels[i].hysteresis;
                }
                if distance >= level_distance {
                    self.set_level_visible(arena, i - 1, false);
                    self.set_level_visible(arena, i, true);
                } else {
                    break;
                }
                i += 1;
            }

            self.current_level = (i - 1) as u32;
            self.transition_progress = 0.0;

            // With transitions, the next level fades in over its hysteresis band.
            if self.transition && i < levels_len && self.levels[i].hysteresis > 0.0 {
                let end = self.levels[i].distance;
                let start = end * (1.0 - self.levels[i].hysteresis.min(1.0));
                if distance > start {
                    self.set_level_visible(arena, i, true);
                    self.transition_progress = (distance - start) / (end - start);
                    i += 1;
                }
            }

            while i < levels_len {
                self.set_level_visible(arena, i, false);
                i += 1;
            }
        }
        self
    }

    /// Reads the visibility of level `i`'s object from the arena.
    fn level_visible(&self, arena: &Arena<Object3D>, i: usize) -> bool {
        arena
            .get_handle(self.levels[i].object.get())
            .is_some_and(|object| object.visible)
    }

    /// Writes the visibility of level `i`'s object into the arena.
    fn set_level_visible(&self, arena: &mut Arena<Object3D>, i: usize, visible: bool) {
        if let Some(object) = arena.get_mut_handle(self.levels[i].object.get()) {
            object.visible = visible;
        }
    }
}

impl Default for LOD {
    /// The upstream default LOD: [`LOD::new`].
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// BatchedMesh
// ---------------------------------------------------------------------------

/// A mesh that batches multiple geometries and instances into one draw call
/// (upstream `BatchedMesh extends Mesh`).
///
/// This is a focused port of the per-instance data model: matrices, colors,
/// visibility and geometry ids. The upstream multi-draw-indirect texture
/// machinery (`_indirectTexture`, `_matricesTexture`, geometry vertex/index
/// reservation and `optimize`) is out of scope for `three-animation` and is
/// handled by the renderer / loaders.
///
/// Per-instance arrays are sized `max_instance_count`; [`BatchedMesh::count`]
/// tracks the active instances (upstream `addInstance` / `deleteInstance`).
#[derive(Debug, Clone)]
pub struct BatchedMesh {
    /// The underlying [`Mesh`] payload (insert into `World::meshes`).
    pub mesh: Mesh,
    /// Type-testing flag (upstream `isBatchedMesh`). Always `true`.
    pub is_batched_mesh: bool,
    /// Maximum number of instances (upstream `maxInstanceCount`).
    pub max_instance_count: u32,
    /// Maximum number of vertices (upstream `maxVertexCount`).
    pub max_vertex_count: u32,
    /// Maximum number of indices (upstream `maxIndexCount`).
    pub max_index_count: u32,
    /// Active instance count (upstream `addInstance` increments it).
    pub count: u32,
    /// Per-instance local transforms, flat column-major
    /// `max_instance_count * 16` floats.
    pub instance_matrix: Vec<f32>,
    /// Per-instance colors (RGB), `None` until the first
    /// [`BatchedMesh::set_color_at`].
    pub instance_color: Option<Vec<f32>>,
    /// Per-instance visibility flags.
    pub instance_visible: Vec<bool>,
    /// Per-instance geometry id (which geometry the instance draws).
    pub instance_geometry_id: Vec<u32>,
}

impl BatchedMesh {
    /// Constructs a batched mesh with the given capacities.
    ///
    /// `material` is the shared material handle stored in the wrapped
    /// [`Mesh`] payload. All instances start identity, visible, with geometry
    /// id `0`.
    #[must_use]
    pub fn new(
        max_instance_count: u32,
        max_vertex_count: u32,
        max_index_count: u32,
        material: MaterialHandle,
    ) -> Self {
        let mut mesh = Mesh::new();
        mesh.material = material;
        mesh.instance_count = max_instance_count;

        let identity = Matrix4::identity();
        let mut instance_matrix = vec![0.0; max_instance_count as usize * 16];
        for chunk in instance_matrix.chunks_exact_mut(16) {
            chunk.copy_from_slice(&identity.elements);
        }

        Self {
            mesh,
            is_batched_mesh: true,
            max_instance_count,
            max_vertex_count,
            max_index_count,
            count: 0,
            instance_matrix,
            instance_color: None,
            instance_visible: vec![true; max_instance_count as usize],
            instance_geometry_id: vec![0; max_instance_count as usize],
        }
    }

    /// Sets the local transformation matrix of instance `index`
    /// (upstream `setMatrixAt`). Out-of-range indices are ignored.
    pub fn set_matrix_at(&mut self, index: u32, matrix: &Matrix4) -> &mut Self {
        let offset = index as usize * 16;
        if let Some(slice) = self.instance_matrix.get_mut(offset..offset + 16) {
            slice.copy_from_slice(&matrix.elements);
        }
        self
    }

    /// Reads the local transformation matrix of instance `index`
    /// (upstream `getMatrixAt`) into `matrix`.
    pub fn get_matrix_at<'a>(&self, index: u32, matrix: &'a mut Matrix4) -> &'a mut Matrix4 {
        let offset = index as usize * 16;
        if let Some(slice) = self.instance_matrix.get(offset..offset + 16) {
            *matrix = Matrix4::from_array(slice);
        }
        matrix
    }

    /// Sets the color of instance `index` (upstream `setColorAt`).
    /// Lazily allocates `instance_color` (white) on the first call.
    pub fn set_color_at(&mut self, index: u32, color: &Color) -> &mut Self {
        if self.instance_color.is_none() {
            self.instance_color = Some(vec![1.0; self.max_instance_count as usize * 3]);
        }
        if let Some(colors) = &mut self.instance_color {
            let offset = index as usize * 3;
            if let Some(slice) = colors.get_mut(offset..offset + 3) {
                slice[0] = color.r;
                slice[1] = color.g;
                slice[2] = color.b;
            }
        }
        self
    }

    /// Reads the color of instance `index` (upstream `getColorAt`) into
    /// `color`. Returns white when `instance_color` is `None`.
    pub fn get_color_at<'a>(&self, index: u32, color: &'a mut Color) -> &'a mut Color {
        match &self.instance_color {
            None => *color = Color::new_rgb(1.0, 1.0, 1.0),
            Some(colors) => {
                let offset = index as usize * 3;
                if let Some(slice) = colors.get(offset..offset + 3) {
                    color.set_rgb(slice[0], slice[1], slice[2]);
                }
            }
        }
        color
    }

    /// Sets the visibility of instance `index` (upstream `setVisibleAt`).
    /// Out-of-range indices are ignored.
    pub fn set_visible_at(&mut self, index: u32, visible: bool) -> &mut Self {
        if let Some(slot) = self.instance_visible.get_mut(index as usize) {
            *slot = visible;
        }
        self
    }

    /// Reads the visibility of instance `index` (upstream `getVisibleAt`).
    /// Returns `false` for out-of-range indices.
    #[must_use]
    pub fn get_visible_at(&self, index: u32) -> bool {
        self.instance_visible
            .get(index as usize)
            .copied()
            .unwrap_or(false)
    }

    /// Sets the geometry id of instance `index` (upstream `setGeometryIdAt`).
    /// Out-of-range indices are ignored.
    pub fn set_geometry_id_at(&mut self, index: u32, geometry_id: u32) -> &mut Self {
        if let Some(slot) = self.instance_geometry_id.get_mut(index as usize) {
            *slot = geometry_id;
        }
        self
    }

    /// Reads the geometry id of instance `index` (upstream `getGeometryIdAt`).
    /// Returns `0` for out-of-range indices.
    #[must_use]
    pub fn get_geometry_id_at(&self, index: u32) -> u32 {
        self.instance_geometry_id
            .get(index as usize)
            .copied()
            .unwrap_or(0)
    }

    /// Reserves a new instance slot (upstream `addInstance`).
    ///
    /// Returns the new instance id, or `None` when the maximum instance count
    /// is reached. The new instance starts identity, visible, geometry id `0`.
    pub fn add_instance(&mut self) -> Option<u32> {
        if self.count >= self.max_instance_count {
            return None;
        }
        let id = self.count;
        self.count += 1;
        Some(id)
    }

    /// Deletes an instance (upstream `deleteInstance`), swapping the last
    /// active instance into the freed slot. Returns `true` when the instance
    /// existed.
    ///
    /// The per-instance data of the swapped instance is moved with it.
    pub fn delete_instance(&mut self, instance_id: u32) -> bool {
        if instance_id >= self.count {
            return false;
        }
        let last = self.count - 1;
        if instance_id != last {
            // Move matrix.
            let src = last as usize * 16;
            let dst = instance_id as usize * 16;
            self.instance_matrix.copy_within(src..src + 16, dst);
            // Move color.
            if let Some(colors) = &mut self.instance_color {
                let src = last as usize * 3;
                let dst = instance_id as usize * 3;
                colors.copy_within(src..src + 3, dst);
            }
            // Move visibility / geometry id.
            self.instance_visible[instance_id as usize] = self.instance_visible[last as usize];
            self.instance_geometry_id[instance_id as usize] =
                self.instance_geometry_id[last as usize];
        }
        self.count -= 1;
        true
    }
}

impl Default for BatchedMesh {
    /// A batched mesh with zero capacities and a null material.
    fn default() -> Self {
        Self::new(0, 0, 0, MaterialHandle::NULL)
    }
}

#[cfg(test)]
mod tests {
    // `assert!(x.is_empty())` is the idiomatic test assertion; clippy's
    // preferred `assert_eq!(x, [])` is less readable here.
    #![allow(clippy::assert_is_empty)]

    use super::*;
    use three_core::{Mesh as CoreMesh, ObjectKind};
    use three_math::{Matrix4, Vector3};

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-6
    }

    fn matrix_approx(a: Matrix4, b: Matrix4) -> bool {
        a.elements
            .iter()
            .zip(b.elements.iter())
            .all(|(x, y)| approx(*x, *y))
    }

    // -----------------------------------------------------------------
    // BindMode
    // -----------------------------------------------------------------

    #[test]
    fn bind_mode_strings() {
        assert_eq!(BindMode::Attached.as_str(), "attached");
        assert_eq!(BindMode::Detached.as_str(), "detached");
        assert_eq!(BindMode::Attached.to_string(), "attached");
        assert_eq!("detached".parse::<BindMode>(), Ok(BindMode::Detached));
        assert!("nope".parse::<BindMode>().is_err());
        assert_eq!(BindMode::default(), BindMode::Attached);
    }

    // -----------------------------------------------------------------
    // SkinnedMesh
    // -----------------------------------------------------------------

    /// Builds a world + skeleton + skinned mesh for skinning tests.
    ///
    /// One bone at the origin with an identity inverse; the skinned mesh has a
    /// single vertex fully weighted to bone 0 and is bound with identity bind
    /// matrices.
    fn skinning_fixture() -> (
        World,
        SkeletonStore,
        SkeletonHandle,
        ObjectHandle,
        SkinnedMesh,
    ) {
        let mut world = World::new();
        let mut bone = Object3D::with_kind(ObjectKind::Bone);
        bone.position = Vector3::new(0.0, 0.0, 0.0);
        bone.update_matrix();
        bone.matrix_world = bone.matrix;
        let bone_handle = world.insert_object(bone);

        let mut skeleton = Skeleton::new(vec![bone_handle]);
        skeleton.init(&world);
        let mut store = SkeletonStore::new();
        let skeleton_handle = store.insert(skeleton);

        let object = world.insert_object(Object3D::new());

        let mut mesh = SkinnedMesh::new();
        mesh.skin_indices = vec![Vector4::new(0.0, 0.0, 0.0, 0.0)];
        mesh.skin_weights = vec![Vector4::new(1.0, 0.0, 0.0, 0.0)];
        mesh.bind(
            object,
            skeleton_handle,
            Some(&Matrix4::identity()),
            &mut world,
            &mut store,
        );

        (world, store, skeleton_handle, object, mesh)
    }

    #[test]
    fn skinned_mesh_new_defaults() {
        let mesh = SkinnedMesh::new();
        assert!(mesh.is_skinned_mesh);
        assert_eq!(mesh.bind_mode, BindMode::Attached);
        assert!(mesh.bounding_box.is_none());
        assert!(mesh.bounding_sphere.is_none());
        assert!(mesh.skin_indices.is_empty());
        assert!(mesh.skin_weights.is_empty());
        assert!(mesh.mesh.skeleton.is_none());
        assert!(mesh.mesh.bind_matrix.equals(&Matrix4::identity()));
    }

    #[test]
    fn skinned_mesh_bind() {
        // bind() sets bind_matrix and bind_matrix_inverse = invert(bind_matrix).
        let (mut world, mut store, skeleton_handle, object, mut mesh) = skinning_fixture();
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
    fn skinned_mesh_bind_without_matrix_uses_world_matrix() {
        // bind(None) updates the world matrix, recomputes inverses and uses
        // matrixWorld as the bind matrix.
        let (mut world, mut store, skeleton_handle, object, mut mesh) = skinning_fixture();
        {
            let node = world.object_mut(object).expect("object");
            node.position = Vector3::new(4.0, 5.0, 6.0);
            node.update_matrix();
        }
        mesh.bind(object, skeleton_handle, None, &mut world, &mut store);

        let expected = Matrix4::make_translation(4.0, 5.0, 6.0);
        assert!(matrix_approx(mesh.mesh.bind_matrix, expected));
        let mut expected_inverse = expected;
        expected_inverse.invert();
        assert!(matrix_approx(
            mesh.mesh.bind_matrix_inverse,
            expected_inverse
        ));
    }

    #[test]
    fn skinned_mesh_pose() {
        // pose() delegates to skeleton.pose().
        let (mut world, mut store, skeleton_handle, _object, mesh) = skinning_fixture();
        // Move the bone away from the bind pose.
        {
            let skel = store.get(skeleton_handle).expect("skeleton");
            let bone_handle = skel.bones[0];
            let node = world.object_mut(bone_handle).expect("bone");
            node.position = Vector3::new(9.0, 0.0, 0.0);
            node.update_matrix();
            node.matrix_world = node.matrix;
        }
        mesh.pose(&mut world, &mut store);
        // The bone is restored to the bind pose (origin).
        let skel = store.get(skeleton_handle).expect("skeleton");
        let bone_handle = skel.bones[0];
        let node = world.object(bone_handle).expect("bone");
        assert!(approx(node.position.x, 0.0));
    }

    #[test]
    fn skinned_mesh_apply_bone_transform() {
        // Identity skeleton + identity bind matrices => vertex unchanged.
        let (world, store, _skeleton_handle, _object, mesh) = skinning_fixture();
        let mut vertex = Vector3::new(1.0, 2.0, 3.0);
        mesh.apply_bone_transform(0, &mut vertex, &world, &store);
        assert!(matrix_approx(Matrix4::identity(), Matrix4::identity()));
        assert!(approx(vertex.x, 1.0) && approx(vertex.y, 2.0) && approx(vertex.z, 3.0));
    }

    #[test]
    fn skinned_mesh_apply_bone_transform_translates() {
        // Bind at the origin (boneInverse = identity), then translate the bone
        // by (10, 0, 0): a fully-weighted vertex moves by (10, 0, 0).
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
        assert!(approx(vertex.y, 0.0));
        assert!(approx(vertex.z, 0.0));
    }

    #[test]
    fn skinned_mesh_apply_bone_transform_blends_weights() {
        // Bind both bones at the origin, then translate bone 1 by (10, 0, 0).
        // A vertex weighted 0.5 / 0.5 lands halfway (x = 5).
        let mut world = World::new();
        let mut bone0 = Object3D::with_kind(ObjectKind::Bone);
        bone0.update_matrix();
        bone0.matrix_world = bone0.matrix;
        let bone0_handle = world.insert_object(bone0);

        let mut bone1 = Object3D::with_kind(ObjectKind::Bone);
        bone1.update_matrix();
        bone1.matrix_world = bone1.matrix;
        let bone1_handle = world.insert_object(bone1);

        let mut skeleton = Skeleton::new(vec![bone0_handle, bone1_handle]);
        skeleton.init(&world);
        let mut store = SkeletonStore::new();
        let skeleton_handle = store.insert(skeleton);

        // Move bone 1 *after* binding.
        {
            let node = world.object_mut(bone1_handle).expect("bone");
            node.position = Vector3::new(10.0, 0.0, 0.0);
            node.update_matrix();
            node.matrix_world = node.matrix;
        }

        let mut mesh = SkinnedMesh::new();
        mesh.mesh.skeleton = Some(skeleton_handle);
        mesh.skin_indices = vec![Vector4::new(0.0, 1.0, 0.0, 0.0)];
        mesh.skin_weights = vec![Vector4::new(0.5, 0.5, 0.0, 0.0)];

        let mut vertex = Vector3::new(0.0, 0.0, 0.0);
        mesh.apply_bone_transform(0, &mut vertex, &world, &store);
        assert!(approx(vertex.x, 5.0));
    }

    #[test]
    fn skinned_mesh_apply_bone_transform_vec4() {
        // The Vector4 variant preserves w and applies no perspective divide.
        let (world, store, _skeleton_handle, _object, mesh) = skinning_fixture();
        let mut target = Vector4::new(1.0, 2.0, 3.0, 0.0);
        mesh.apply_bone_transform_vec4(0, &mut target, &world, &store);
        assert!(approx(target.x, 1.0));
        assert!(approx(target.y, 2.0));
        assert!(approx(target.z, 3.0));
        assert!(approx(target.w, 0.0));
    }

    #[test]
    fn skinned_mesh_apply_bone_transform_missing_skeleton_is_noop() {
        let mesh = SkinnedMesh::new();
        let world = World::new();
        let store = SkeletonStore::new();
        let mut vertex = Vector3::new(1.0, 2.0, 3.0);
        mesh.apply_bone_transform(0, &mut vertex, &world, &store);
        assert!(approx(vertex.x, 1.0) && approx(vertex.y, 2.0) && approx(vertex.z, 3.0));
    }

    #[test]
    fn skinned_mesh_apply_bone_transform_out_of_range_vertex() {
        // Missing skin attributes => zero weights => vertex collapses to origin
        // before the (identity) bind matrices, i.e. the origin.
        let (world, store, _skeleton_handle, _object, mesh) = skinning_fixture();
        let mut vertex = Vector3::new(1.0, 2.0, 3.0);
        mesh.apply_bone_transform(99, &mut vertex, &world, &store);
        assert!(approx(vertex.x, 0.0) && approx(vertex.y, 0.0) && approx(vertex.z, 0.0));
    }

    #[test]
    fn skinned_mesh_normalize_skin_weights() {
        let mut mesh = SkinnedMesh::new();
        mesh.skin_weights = vec![
            Vector4::new(1.0, 1.0, 0.0, 0.0), // manhattan 2 -> 0.5, 0.5
            Vector4::new(0.0, 0.0, 0.0, 0.0), // zero -> (1, 0, 0, 0)
        ];
        mesh.normalize_skin_weights();
        let w0 = mesh.skin_weights[0];
        assert!(approx(w0.x, 0.5) && approx(w0.y, 0.5));
        let w1 = mesh.skin_weights[1];
        assert_eq!(w1, Vector4::new(1.0, 0.0, 0.0, 0.0));
    }

    #[test]
    fn skinned_mesh_update_matrix_world_attached() {
        // Attached: bindMatrixInverse = invert(matrixWorld).
        let (mut world, _store, _skeleton_handle, object, mut mesh) = skinning_fixture();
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
    }

    #[test]
    fn skinned_mesh_update_matrix_world_detached() {
        // Detached: bindMatrixInverse = invert(bindMatrix), independent of the
        // world matrix.
        let (mut world, _store, _skeleton_handle, object, mut mesh) = skinning_fixture();
        let bind = Matrix4::make_translation(3.0, 0.0, 0.0);
        mesh.bind_mode = BindMode::Detached;
        mesh.mesh.bind_matrix.copy(&bind);
        {
            let node = world.object_mut(object).expect("object");
            node.position = Vector3::new(100.0, 0.0, 0.0);
            node.update_matrix();
        }
        mesh.update_matrix_world(object, true, &mut world);

        let mut expected = bind;
        expected.invert();
        assert!(matrix_approx(mesh.mesh.bind_matrix_inverse, expected));
    }

    #[test]
    fn skinned_mesh_compute_bounding_sphere() {
        let (world, store, _skeleton_handle, _object, mut mesh) = skinning_fixture();
        // Two vertices, both fully weighted to bone 0 (identity skinning).
        mesh.skin_indices = vec![
            Vector4::new(0.0, 0.0, 0.0, 0.0),
            Vector4::new(0.0, 0.0, 0.0, 0.0),
        ];
        mesh.skin_weights = vec![
            Vector4::new(1.0, 0.0, 0.0, 0.0),
            Vector4::new(1.0, 0.0, 0.0, 0.0),
        ];
        let positions = vec![Vector3::new(1.0, 0.0, 0.0), Vector3::new(-1.0, 0.0, 0.0)];
        mesh.compute_bounding_sphere(&positions, &world, &store);
        let sphere = mesh.bounding_sphere.expect("sphere");
        assert!(approx(sphere.radius, 1.0));
        assert!(approx(sphere.center.x, 0.0));
    }

    #[test]
    fn skinned_mesh_compute_bounding_box() {
        let (world, store, _skeleton_handle, _object, mut mesh) = skinning_fixture();
        // Two vertices, both fully weighted to bone 0 (identity skinning).
        mesh.skin_indices = vec![
            Vector4::new(0.0, 0.0, 0.0, 0.0),
            Vector4::new(0.0, 0.0, 0.0, 0.0),
        ];
        mesh.skin_weights = vec![
            Vector4::new(1.0, 0.0, 0.0, 0.0),
            Vector4::new(1.0, 0.0, 0.0, 0.0),
        ];
        let positions = vec![Vector3::new(1.0, 2.0, 3.0), Vector3::new(-1.0, -2.0, -3.0)];
        mesh.compute_bounding_box(&positions, &world, &store);
        let box_ = mesh.bounding_box.expect("box");
        assert!(approx(box_.min.x, -1.0) && approx(box_.max.x, 1.0));
        assert!(approx(box_.min.y, -2.0) && approx(box_.max.y, 2.0));
    }

    // -----------------------------------------------------------------
    // InstancedMesh
    // -----------------------------------------------------------------

    #[test]
    fn instanced_mesh_count() {
        let mesh = InstancedMesh::new(7);
        assert!(mesh.is_instanced_mesh);
        assert_eq!(mesh.count, 7);
        assert_eq!(mesh.instance_matrix.len(), 7 * 16);
        assert!(mesh.instance_color.is_none());
        // The wrapped payload stays in sync.
        assert_eq!(mesh.mesh.instance_count, 7);
        // Every instance starts as the identity matrix.
        for i in 0..7 {
            let offset = i * 16;
            assert_eq!(
                &mesh.instance_matrix[offset..offset + 16],
                &Matrix4::identity().elements
            );
        }
    }

    #[test]
    fn instanced_mesh_set_matrix_at() {
        // set_matrix_at writes into instance_matrix at index * 16.
        let mut mesh = InstancedMesh::new(3);
        let translation = Matrix4::make_translation(1.0, 2.0, 3.0);
        // Chaining: set_matrix_at returns &mut Self.
        mesh.set_matrix_at(1, &translation)
            .set_matrix_at(2, &translation);

        let offset = 16;
        assert_eq!(
            &mesh.instance_matrix[offset..offset + 16],
            &translation.elements
        );
        // Instance 0 is untouched (identity).
        assert_eq!(&mesh.instance_matrix[0..16], &Matrix4::identity().elements);

        // get_matrix_at round-trips.
        let mut out = Matrix4::identity();
        mesh.get_matrix_at(1, &mut out);
        assert_eq!(out, translation);
    }

    #[test]
    fn instanced_mesh_set_matrix_at_out_of_range_is_noop() {
        let mut mesh = InstancedMesh::new(1);
        let before = mesh.instance_matrix.clone();
        mesh.set_matrix_at(5, &Matrix4::make_translation(9.0, 9.0, 9.0));
        assert_eq!(mesh.instance_matrix, before);
        let mut out = Matrix4::identity();
        mesh.get_matrix_at(5, &mut out);
        assert_eq!(out, Matrix4::identity());
    }

    #[test]
    fn instanced_mesh_set_color_at() {
        let mut mesh = InstancedMesh::new(2);
        assert!(mesh.instance_color.is_none());
        let color = Color::new_rgb(0.25, 0.5, 0.75);
        mesh.set_color_at(0, &color);
        let colors = mesh.instance_color.as_ref().expect("instance color");
        assert_eq!(colors.len(), 6);
        assert_eq!(&colors[0..3], &[0.25, 0.5, 0.75]);
        // The other instance is white (the lazy fill).
        assert_eq!(&colors[3..6], &[1.0, 1.0, 1.0]);

        let mut out = Color::new_rgb(0.0, 0.0, 0.0);
        mesh.get_color_at(0, &mut out);
        assert_eq!(out, color);
    }

    #[test]
    fn instanced_mesh_get_color_at_without_colors_is_white() {
        let mesh = InstancedMesh::new(1);
        let mut out = Color::new_rgb(0.0, 0.0, 0.0);
        mesh.get_color_at(0, &mut out);
        assert_eq!(out, Color::new_rgb(1.0, 1.0, 1.0));
    }

    #[test]
    fn instanced_mesh_compute_bounding_sphere() {
        let mut mesh = InstancedMesh::new(2);
        // Two instances at x = 0 and x = 10, geometry sphere radius 1.
        mesh.set_matrix_at(0, &Matrix4::identity());
        mesh.set_matrix_at(1, &Matrix4::make_translation(10.0, 0.0, 0.0));
        let geometry_sphere = Sphere::new(Vector3::ZERO, 1.0);
        mesh.compute_bounding_sphere(&geometry_sphere);
        let sphere = mesh.bounding_sphere.expect("sphere");
        assert!(approx(sphere.center.x, 5.0));
        assert!(approx(sphere.radius, 6.0));
    }

    #[test]
    fn instanced_mesh_default() {
        let mesh = InstancedMesh::default();
        assert_eq!(mesh.count, 1);
    }

    // -----------------------------------------------------------------
    // Points / Line / Sprite
    // -----------------------------------------------------------------

    #[test]
    fn points_defaults_and_morph_targets() {
        let mut points = Points::new();
        assert!(points.is_points);
        assert!(points.geometry.is_null());
        assert!(points.material.is_null());
        points.update_morph_targets(&["a".to_string(), "b".to_string()]);
        assert_eq!(points.morph_target_influences, vec![0.0, 0.0]);
        assert_eq!(points.morph_target_dictionary.get("a"), Some(&0));
        assert_eq!(points.morph_target_dictionary.get("b"), Some(&1));
    }

    #[test]
    fn line_defaults_and_subclasses() {
        let line = Line::new();
        assert!(line.is_line);
        assert!(!line.is_line_segments);
        assert!(!line.is_line_loop);

        let segments = Line::segments();
        assert!(segments.is_line_segments);
        assert!(!segments.is_line_loop);

        let loop_ = Line::loop_();
        assert!(loop_.is_line_segments);
        assert!(loop_.is_line_loop);
    }

    #[test]
    fn line_compute_line_distances() {
        // Cumulative distances along a polyline.
        let positions = vec![
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(3.0, 0.0, 0.0),
            Vector3::new(3.0, 4.0, 0.0),
        ];
        let distances = Line::compute_line_distances(&positions);
        assert_eq!(distances.len(), 3);
        assert!(approx(distances[0], 0.0));
        assert!(approx(distances[1], 3.0));
        assert!(approx(distances[2], 7.0));

        assert!(Line::compute_line_distances(&[]).is_empty());
        let single = Line::compute_line_distances(&[Vector3::new(1.0, 1.0, 1.0)]);
        assert_eq!(single, vec![0.0]);
    }

    #[test]
    fn sprite_defaults() {
        let sprite = Sprite::new();
        assert!(sprite.is_sprite);
        assert_eq!(sprite.center, Vector2::new(0.5, 0.5));
        assert_eq!(sprite.count, 1);
        assert!(sprite.geometry.is_null());

        let sprite = Sprite::with_material(MaterialHandle::NULL);
        assert_eq!(sprite.center, Vector2::new(0.5, 0.5));
    }

    // -----------------------------------------------------------------
    // LOD
    // -----------------------------------------------------------------

    fn lod_fixture() -> (World, ObjectHandle, LOD) {
        let mut world = World::new();
        let lod_node = world.insert_object(Object3D::new());
        let lod = LOD::new();
        (world, lod_node, lod)
    }

    #[test]
    fn lod_add_level_sorts_by_distance() {
        let (mut world, lod_node, mut lod) = lod_fixture();
        let a = world.insert_object(Object3D::new());
        let b = world.insert_object(Object3D::new());
        let c = world.insert_object(Object3D::new());
        lod.add_level(&mut world.objects, lod_node, a, 100.0, 0.0);
        lod.add_level(&mut world.objects, lod_node, b, 0.0, 0.0);
        lod.add_level(&mut world.objects, lod_node, c, 50.0, 0.0);

        assert_eq!(lod.len(), 3);
        assert_eq!(lod.levels[0].object, b);
        assert_eq!(lod.levels[1].object, c);
        assert_eq!(lod.levels[2].object, a);
        // Levels are parented to the LOD node.
        let node = world.object(lod_node).expect("lod");
        assert_eq!(node.children.len(), 3);
    }

    #[test]
    fn lod_add_level_abs_distance() {
        let (mut world, lod_node, mut lod) = lod_fixture();
        let a = world.insert_object(Object3D::new());
        lod.add_level(&mut world.objects, lod_node, a, -50.0, 0.0);
        assert!(approx(lod.levels[0].distance, 50.0));
    }

    #[test]
    fn lod_remove_level() {
        let (mut world, lod_node, mut lod) = lod_fixture();
        let a = world.insert_object(Object3D::new());
        lod.add_level(&mut world.objects, lod_node, a, 10.0, 0.0);
        assert!(lod.remove_level(&mut world.objects, lod_node, 10.0));
        assert!(lod.is_empty());
        assert!(!lod.remove_level(&mut world.objects, lod_node, 10.0));
        let node = world.object(lod_node).expect("lod");
        assert!(node.children.is_empty());
    }

    #[test]
    fn lod_get_object_for_distance() {
        let (mut world, lod_node, mut lod) = lod_fixture();
        let near = world.insert_object(Object3D::new());
        let far = world.insert_object(Object3D::new());
        lod.add_level(&mut world.objects, lod_node, near, 0.0, 0.0);
        lod.add_level(&mut world.objects, lod_node, far, 100.0, 0.0);

        assert_eq!(
            lod.get_object_for_distance(&world.objects, 50.0),
            Some(near)
        );
        assert_eq!(
            lod.get_object_for_distance(&world.objects, 100.0),
            Some(far)
        );
        assert_eq!(
            lod.get_object_for_distance(&world.objects, 150.0),
            Some(far)
        );
    }

    #[test]
    fn lod_get_object_for_distance_empty() {
        let world = World::new();
        let lod = LOD::new();
        assert_eq!(lod.get_object_for_distance(&world.objects, 10.0), None);
    }

    #[test]
    fn lod_update_switches_levels() {
        let (mut world, lod_node, mut lod) = lod_fixture();
        let near = world.insert_object(Object3D::new());
        let far = world.insert_object(Object3D::new());
        lod.add_level(&mut world.objects, lod_node, near, 0.0, 0.0);
        lod.add_level(&mut world.objects, lod_node, far, 100.0, 0.0);

        // Camera at distance 50 -> near level.
        let camera = Matrix4::make_translation(50.0, 0.0, 0.0);
        lod.update(&mut world.objects, &Matrix4::identity(), &camera, 1.0);
        assert_eq!(lod.get_current_level(), 0);
        assert!(world.object(near).expect("near").visible);
        assert!(!world.object(far).expect("far").visible);

        // Camera at distance 150 -> far level.
        let camera = Matrix4::make_translation(150.0, 0.0, 0.0);
        lod.update(&mut world.objects, &Matrix4::identity(), &camera, 1.0);
        assert_eq!(lod.get_current_level(), 1);
        assert!(!world.object(near).expect("near").visible);
        assert!(world.object(far).expect("far").visible);
    }

    #[test]
    fn lod_update_divides_by_zoom() {
        let (mut world, lod_node, mut lod) = lod_fixture();
        let near = world.insert_object(Object3D::new());
        let far = world.insert_object(Object3D::new());
        lod.add_level(&mut world.objects, lod_node, near, 0.0, 0.0);
        lod.add_level(&mut world.objects, lod_node, far, 100.0, 0.0);

        // Camera at x = 200 with zoom 2 -> distance 100 -> far level.
        let camera = Matrix4::make_translation(200.0, 0.0, 0.0);
        lod.update(&mut world.objects, &Matrix4::identity(), &camera, 2.0);
        assert_eq!(lod.get_current_level(), 1);
    }

    #[test]
    fn lod_update_hysteresis() {
        let (mut world, lod_node, mut lod) = lod_fixture();
        let near = world.insert_object(Object3D::new());
        let far = world.insert_object(Object3D::new());
        // far has hysteresis 0.5: effective distance 100 * (1 - 0.5) = 50.
        lod.add_level(&mut world.objects, lod_node, near, 0.0, 0.0);
        lod.add_level(&mut world.objects, lod_node, far, 100.0, 0.5);

        let camera = Matrix4::make_translation(60.0, 0.0, 0.0);
        lod.update(&mut world.objects, &Matrix4::identity(), &camera, 1.0);
        // 60 >= 50 -> far.
        assert_eq!(lod.get_current_level(), 1);
    }

    #[test]
    fn lod_update_transition_progress() {
        let (mut world, lod_node, mut lod) = lod_fixture();
        let near = world.insert_object(Object3D::new());
        let far = world.insert_object(Object3D::new());
        lod.transition = true;
        lod.add_level(&mut world.objects, lod_node, near, 0.0, 0.0);
        lod.add_level(&mut world.objects, lod_node, far, 100.0, 0.5);

        // Distance 75: start = 100 * (1 - 0.5) = 50, end = 100 -> progress 0.5.
        let camera = Matrix4::make_translation(75.0, 0.0, 0.0);
        lod.update(&mut world.objects, &Matrix4::identity(), &camera, 1.0);
        assert!(approx(lod.get_transition_progress(), 0.5));
    }

    #[test]
    fn lod_update_single_level_is_noop() {
        let (mut world, lod_node, mut lod) = lod_fixture();
        let only = world.insert_object(Object3D::new());
        lod.add_level(&mut world.objects, lod_node, only, 0.0, 0.0);
        let camera = Matrix4::make_translation(1000.0, 0.0, 0.0);
        lod.update(&mut world.objects, &Matrix4::identity(), &camera, 1.0);
        assert_eq!(lod.get_current_level(), 0);
        assert!(world.object(only).expect("only").visible);
    }

    #[test]
    fn lod_default_and_flags() {
        let lod = LOD::default();
        assert!(lod.is_lod);
        assert!(lod.auto_update);
        assert!(!lod.transition);
        assert!(lod.is_empty());
        assert_eq!(lod.get_current_level(), 0);
        assert!(approx(lod.get_transition_progress(), 0.0));
    }

    // -----------------------------------------------------------------
    // BatchedMesh
    // -----------------------------------------------------------------

    #[test]
    fn batched_mesh_new() {
        let mesh = BatchedMesh::new(4, 100, 200, MaterialHandle::NULL);
        assert!(mesh.is_batched_mesh);
        assert_eq!(mesh.max_instance_count, 4);
        assert_eq!(mesh.max_vertex_count, 100);
        assert_eq!(mesh.max_index_count, 200);
        assert_eq!(mesh.count, 0);
        assert_eq!(mesh.instance_matrix.len(), 4 * 16);
        assert_eq!(mesh.instance_visible, vec![true; 4]);
        assert_eq!(mesh.instance_geometry_id, vec![0; 4]);
        assert_eq!(mesh.mesh.instance_count, 4);
    }

    #[test]
    fn batched_mesh_set_get_matrix_at() {
        let mut mesh = BatchedMesh::new(2, 10, 20, MaterialHandle::NULL);
        let m = Matrix4::make_translation(1.0, 2.0, 3.0);
        mesh.set_matrix_at(1, &m);
        let mut out = Matrix4::identity();
        mesh.get_matrix_at(1, &mut out);
        assert_eq!(out, m);
    }

    #[test]
    fn batched_mesh_color_and_visibility() {
        let mut mesh = BatchedMesh::new(2, 10, 20, MaterialHandle::NULL);
        let color = Color::new_rgb(0.1, 0.2, 0.3);
        mesh.set_color_at(0, &color);
        let mut out = Color::new_rgb(0.0, 0.0, 0.0);
        mesh.get_color_at(0, &mut out);
        assert_eq!(out, color);

        mesh.set_visible_at(0, false);
        assert!(!mesh.get_visible_at(0));
        assert!(mesh.get_visible_at(1));
        assert!(!mesh.get_visible_at(99));

        mesh.set_geometry_id_at(1, 7);
        assert_eq!(mesh.get_geometry_id_at(1), 7);
        assert_eq!(mesh.get_geometry_id_at(99), 0);
    }

    #[test]
    fn batched_mesh_add_delete_instance() {
        let mut mesh = BatchedMesh::new(3, 10, 20, MaterialHandle::NULL);
        assert_eq!(mesh.add_instance(), Some(0));
        assert_eq!(mesh.add_instance(), Some(1));
        assert_eq!(mesh.add_instance(), Some(2));
        assert_eq!(mesh.add_instance(), None); // capacity reached
        assert_eq!(mesh.count, 3);

        // Delete the middle instance: the last swaps into its slot.
        let m2 = Matrix4::make_translation(2.0, 0.0, 0.0);
        mesh.set_matrix_at(2, &m2);
        assert!(mesh.delete_instance(1));
        assert_eq!(mesh.count, 2);
        let mut out = Matrix4::identity();
        mesh.get_matrix_at(1, &mut out);
        assert_eq!(out, m2);
        assert!(!mesh.delete_instance(5));
    }

    #[test]
    fn batched_mesh_default() {
        let mesh = BatchedMesh::default();
        assert_eq!(mesh.max_instance_count, 0);
        assert_eq!(mesh.count, 0);
    }

    // -----------------------------------------------------------------
    // Misc
    // -----------------------------------------------------------------

    #[test]
    fn skinned_mesh_with_mesh_and_default() {
        let payload = CoreMesh::new();
        let mesh = SkinnedMesh::with_mesh(payload);
        assert!(mesh.is_skinned_mesh);
        let default = SkinnedMesh::default();
        assert!(default.is_skinned_mesh);
    }

    #[test]
    fn instanced_mesh_with_mesh() {
        let payload = CoreMesh::new();
        let mesh = InstancedMesh::with_mesh(payload, 3);
        assert_eq!(mesh.count, 3);
        assert_eq!(mesh.mesh.instance_count, 3);
    }
}
