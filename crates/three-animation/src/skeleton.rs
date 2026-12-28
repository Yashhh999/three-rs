//! `Skeleton` — the armature of a skinned mesh, 1:1 with Three.js r188
//! [`src/objects/Skeleton.js`](https://github.com/mrdoob/three.js/blob/dev/src/objects/Skeleton.js).
//!
//! # Design
//!
//! A [`Skeleton`] is an ordered list of bone [`ObjectHandle`]s plus two parallel
//! `Matrix4` arrays:
//!
//! * `bone_inverses` — the inverse bind matrices, computed once from the bones'
//!   world matrices at bind time ([`Skeleton::calculate_inverses`]).
//! * `bone_matrices` — the per-frame offset matrices
//!   `boneWorld * boneInverse`, flattened for the vertex shader
//!   ([`Skeleton::update`]).
//!
//! Because the scene graph lives in a [`World`] arena, the bone world matrices
//! are read from (and written to) `World::objects` by passing the world to
//! [`Skeleton::init`], [`Skeleton::update`] and [`Skeleton::pose`]. This is the
//! arena-based equivalent of the JavaScript `bone.matrixWorld` property access.
//!
//! # Bone textures
//!
//! Upstream packs `bone_matrices` into a `DataTexture` (`computeBoneTexture`)
//! for the vertex shader. `three-animation` exposes the layout math
//! ([`Skeleton::bone_texture_size`]) and the flattened data
//! ([`Skeleton::bone_matrices_flat`]); the actual `DataTexture` is created by
//! `three-materials` / `three-wgpu`, which own the texture types.
//!
//! # Storage
//!
//! [`SkeletonHandle`]s address skeletons stored in a [`SkeletonStore`] (an
//! arena). The store is owned by the application (or a future `World`
//! extension); `three-core` cannot depend on `three-animation`, so the skeleton
//! arena lives here.
//!
//! ```
//! use three_animation::{Skeleton, SkeletonStore};
//! use three_core::{Object3D, World};
//! use three_math::Matrix4;
//!
//! let mut world = World::new();
//! let bone = world.insert_object(Object3D::new());
//! let mut skeleton = Skeleton::new(vec![bone]);
//! skeleton.init(&world);              // computes bone_inverses
//! skeleton.update(&world);            // fills bone_matrices
//! assert_eq!(skeleton.bone_matrices[0], Matrix4::identity());
//!
//! let mut store = SkeletonStore::new();
//! let handle = store.insert(skeleton);
//! assert!(store.get(handle).is_some());
//! ```

// JavaScript-parity mutators (`Matrix4::invert`, `Sphere::make_empty`, ...) and
// this crate's chaining setters return `&mut Self`; discarding the result is
// the intended statement-style usage. The workspace `unused_results` lint is
// meant for accidentally-ignored `Result`s, which this module does not produce.
#![allow(unused_results)]

use three_core::{Arena, ObjectHandle, ObjectKind, SkeletonHandle, World};
use three_math::Matrix4;
use uuid::Uuid;

/// A skeleton: an ordered list of bones plus their inverse bind matrices and
/// per-frame bone offset matrices.
///
/// See the [module documentation](self) for the arena-based design.
#[derive(Clone, Debug, PartialEq)]
pub struct Skeleton {
    /// Unique identifier (upstream `uuid`, a v4 [`uuid::Uuid`]).
    pub uuid: Uuid,
    /// The bones of the skeleton, in hierarchical order. Each handle addresses
    /// an `Object3D` with [`ObjectKind::Bone`] in `World::objects`.
    pub bones: Vec<ObjectHandle>,
    /// Inverse bind matrices, one per bone. Computed by
    /// [`Skeleton::calculate_inverses`] from the bones' world matrices.
    pub bone_inverses: Vec<Matrix4>,
    /// Per-frame bone offset matrices (`boneWorld * boneInverse`), one per
    /// bone. Filled by [`Skeleton::update`]; the vertex shader reads these
    /// (upstream `boneMatrices`).
    pub bone_matrices: Vec<Matrix4>,
}

impl Skeleton {
    /// Constructs a skeleton from `bones` with no inverse bind matrices.
    ///
    /// The returned skeleton has empty `bone_inverses` and `bone_matrices`;
    /// call [`Skeleton::init`] (which the JavaScript constructor does
    /// automatically) to allocate `bone_matrices` and compute
    /// `bone_inverses` from the current bone world matrices.
    ///
    /// ```
    /// use three_animation::Skeleton;
    /// let skeleton = Skeleton::new(Vec::new());
    /// assert!(skeleton.bones.is_empty());
    /// assert!(skeleton.bone_inverses.is_empty());
    /// ```
    #[must_use]
    pub fn new(bones: Vec<ObjectHandle>) -> Self {
        Self {
            uuid: Uuid::new_v4(),
            bones,
            bone_inverses: Vec::new(),
            bone_matrices: Vec::new(),
        }
    }

    /// Constructs a skeleton from `bones` and pre-computed `bone_inverses`.
    ///
    /// Mirrors `new Skeleton(bones, boneInverses)`. Call
    /// [`Skeleton::init`] to allocate `bone_matrices` and validate the
    /// inverse count.
    #[must_use]
    pub fn with_bone_inverses(bones: Vec<ObjectHandle>, bone_inverses: Vec<Matrix4>) -> Self {
        Self {
            uuid: Uuid::new_v4(),
            bones,
            bone_inverses,
            bone_matrices: Vec::new(),
        }
    }

    /// Initialises the skeleton: allocates `bone_matrices` and computes the
    /// inverse bind matrices when they are missing.
    ///
    /// This is the exact upstream `init()` behaviour:
    ///
    /// 1. `bone_matrices` is allocated with `bones.len()` zero matrices
    ///    (upstream `new Float32Array(bones.length * 16)`).
    /// 2. When `bone_inverses` is empty, [`Skeleton::calculate_inverses`] is
    ///    called.
    /// 3. When `bone_inverses.len() != bones.len()`, upstream warns and
    ///    resets every inverse to the identity matrix. (This port resets
    ///    silently; there is no `log` dependency.)
    ///
    /// The JavaScript constructor calls `init()` automatically; in the arena
    /// design the world is required, so it is an explicit step.
    pub fn init(&mut self, world: &World) {
        // Upstream: this.boneMatrices = new Float32Array(bones.length * 16).
        self.bone_matrices = vec![zero_matrix(); self.bones.len()];

        if self.bone_inverses.is_empty() {
            self.calculate_inverses(world);
        } else if self.bones.len() != self.bone_inverses.len() {
            // Upstream warns: "Number of inverse bone matrices does not match
            // amount of bones." and resets to identity matrices.
            self.bone_inverses = vec![Matrix4::identity(); self.bones.len()];
        }
    }

    /// Computes the inverse bind matrices from the current bone world matrices.
    ///
    /// Resets [`Skeleton::bone_inverses`] and fills it with
    /// `bone.matrixWorld.invert()` for every bone. A bone handle that is not
    /// live in `world` yields an identity inverse (upstream leaves
    /// `new Matrix4()` untouched when the bone is falsy).
    ///
    /// Make sure the bone world matrices are up to date first, e.g. via
    /// `Scene::update_matrix_world`.
    pub fn calculate_inverses(&mut self, world: &World) {
        self.bone_inverses.clear();
        for &bone in &self.bones {
            let mut inverse = Matrix4::identity();
            if let Some(object) = world.object(bone) {
                inverse.copy(&object.matrix_world);
                inverse.invert();
            }
            self.bone_inverses.push(inverse);
        }
    }

    /// Resets the skeleton to the base (bind) pose.
    ///
    /// Upstream `pose()`:
    ///
    /// 1. Every bone's `matrix_world` is restored to
    ///    `bone_inverses[i].invert()` (the bind-time world matrix).
    /// 2. Every bone's local `matrix` is recomputed as
    ///    `parentWorld.invert() * matrixWorld` when the parent is a bone, or
    ///    `matrixWorld` otherwise, and decomposed back into
    ///    `position` / `quaternion` / `scale`.
    pub fn pose(&mut self, world: &mut World) {
        // Pass 1: recover the bind-time world matrices.
        for i in 0..self.bones.len() {
            let bone = self.bones[i];
            let Some(inverse) = self.bone_inverses.get(i).copied() else {
                continue;
            };
            let Some(object) = world.object_mut(bone) else {
                continue;
            };
            object.matrix_world.copy(&inverse);
            object.matrix_world.invert();
        }

        // Pass 2: compute the local matrices, positions, rotations and scales.
        for &bone in &self.bones {
            // Upstream: if (bone.parent && bone.parent.isBone) { ... }
            // Read the parent's world matrix *before* the mutable borrow below.
            let parent_world = world
                .object(bone)
                .and_then(|object| object.parent)
                .and_then(|parent| {
                    let is_bone = world
                        .object(parent)
                        .is_some_and(|parent_object| parent_object.kind == ObjectKind::Bone);
                    if is_bone {
                        world
                            .object(parent)
                            .map(|parent_object| parent_object.matrix_world)
                    } else {
                        None
                    }
                });

            let Some(object) = world.object_mut(bone) else {
                continue;
            };
            let matrix_world = object.matrix_world;
            if let Some(parent_world) = parent_world {
                object.matrix.copy(&parent_world);
                object.matrix.invert();
                object.matrix.multiply(&matrix_world);
            } else {
                object.matrix.copy(&matrix_world);
            }

            let matrix = object.matrix;
            matrix.decompose(
                &mut object.position,
                &mut object.quaternion,
                &mut object.scale,
            );
        }
    }

    /// Updates `bone_matrices` from the current bone world matrices and the
    /// inverse bind matrices.
    ///
    /// Upstream `update()`: for every bone,
    /// `boneMatrices[i] = bones[i].matrixWorld * boneInverses[i]` (the offset
    /// between the current and the original transform). A bone handle that is
    /// not live in `world` contributes the identity matrix (upstream
    /// `_identityMatrix`).
    ///
    /// Called automatically by the renderer once per frame. If
    /// [`Skeleton::init`] has not run, `bone_matrices` is allocated first and
    /// missing inverses are treated as identity.
    pub fn update(&mut self, world: &World) {
        if self.bone_matrices.len() != self.bones.len() {
            self.bone_matrices = vec![zero_matrix(); self.bones.len()];
        }

        for i in 0..self.bones.len() {
            let bone = self.bones[i];
            // Upstream: bones[i] ? bones[i].matrixWorld : _identityMatrix.
            let matrix_world = world
                .object(bone)
                .map_or_else(Matrix4::identity, |object| object.matrix_world);
            let bone_inverse = self
                .bone_inverses
                .get(i)
                .copied()
                .unwrap_or_else(Matrix4::identity);

            let mut offset = Matrix4::identity();
            offset.multiply_matrices(&matrix_world, &bone_inverse);
            self.bone_matrices[i] = offset;
        }
    }

    /// Returns the bone list (upstream `skeleton.bones`).
    #[must_use]
    pub fn get_bone_list(&self) -> &[ObjectHandle] {
        &self.bones
    }

    /// Returns the number of bones.
    #[must_use]
    pub fn len(&self) -> usize {
        self.bones.len()
    }

    /// Returns `true` if the skeleton has no bones.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bones.is_empty()
    }

    /// Searches the bone list and returns the first bone with a matching
    /// `name` (upstream `getBoneByName`).
    ///
    /// Returns `None` when no bone matches or the bone is not live in `world`.
    #[must_use]
    pub fn get_bone_by_name(&self, world: &World, name: &str) -> Option<ObjectHandle> {
        self.bones.iter().copied().find(|bone| {
            world
                .object(*bone)
                .is_some_and(|object| object.name == name)
        })
    }

    /// Returns the bone offset matrices (`boneWorld * boneInverse`).
    #[must_use]
    pub fn bone_matrices(&self) -> &[Matrix4] {
        &self.bone_matrices
    }

    /// Returns the inverse bind matrices.
    #[must_use]
    pub fn bone_inverses(&self) -> &[Matrix4] {
        &self.bone_inverses
    }

    /// Computes the bone-texture dimension, mirroring upstream
    /// `computeBoneTexture`:
    ///
    /// ```text
    /// size = ceil(sqrt(bones.length * 4) / 4) * 4, clamped to a minimum of 4
    /// ```
    ///
    /// One matrix needs 4 RGBA pixels, so an `size x size` texture holds
    /// `size * size / 4` bones (4 px per bone).
    #[must_use]
    pub fn bone_texture_size(&self) -> usize {
        let size = ((self.bones.len() * 4) as f64).sqrt();
        let size = (size / 4.0).ceil() * 4.0;
        let size = size.max(4.0);
        size as usize
    }

    /// Flattens `bone_matrices` into a column-major `f32` buffer, ready for a
    /// `DataTexture` upload (upstream `boneMatrices` after `computeBoneTexture`).
    ///
    /// The buffer holds `bones.len() * 16` values; the bone-texture layout
    /// pads it to `bone_texture_size()^2 * 4`.
    #[must_use]
    pub fn bone_matrices_flat(&self) -> Vec<f32> {
        let mut flat = Vec::with_capacity(self.bone_matrices.len() * 16);
        for matrix in &self.bone_matrices {
            flat.extend_from_slice(&matrix.elements);
        }
        flat
    }

    /// Frees GPU-related resources.
    ///
    /// Upstream disposes `boneTexture` / `previousBoneTexture`. This port
    /// stores no textures (see the module docs), so this is a no-op kept for
    /// API parity.
    pub fn dispose(&mut self) {}
}

impl Default for Skeleton {
    /// An empty skeleton (no bones, no inverses).
    fn default() -> Self {
        Self::new(Vec::new())
    }
}

/// Owns the skeletons of a scene, addressed by [`SkeletonHandle`].
///
/// `three-core` cannot depend on `three-animation` (the dependency graph is
/// acyclic), so the skeleton arena lives here. A `SkinnedMesh` references its
/// skeleton by handle; the renderer reads the bone matrices through this store.
///
/// ```
/// use three_animation::{Skeleton, SkeletonStore};
///
/// let mut store = SkeletonStore::new();
/// let handle = store.insert(Skeleton::new(Vec::new()));
/// assert_eq!(store.len(), 1);
/// assert!(store.get(handle).is_some());
/// ```
#[derive(Default)]
pub struct SkeletonStore {
    skeletons: Arena<Skeleton>,
}

impl SkeletonStore {
    /// Creates an empty skeleton store.
    #[must_use]
    pub fn new() -> Self {
        Self {
            skeletons: Arena::new(),
        }
    }

    /// Creates an empty skeleton store with room for at least `capacity`
    /// skeletons.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            skeletons: Arena::with_capacity(capacity),
        }
    }

    /// Inserts `skeleton` and returns its [`SkeletonHandle`].
    #[must_use]
    pub fn insert(&mut self, skeleton: Skeleton) -> SkeletonHandle {
        SkeletonHandle::from_handle(self.skeletons.insert_handle(skeleton))
    }

    /// Returns the skeleton addressed by `handle`, if it is live.
    #[must_use]
    pub fn get(&self, handle: SkeletonHandle) -> Option<&Skeleton> {
        self.skeletons.get_handle(handle.get())
    }

    /// Returns an exclusive reference to the skeleton addressed by `handle`,
    /// if it is live.
    #[must_use]
    pub fn get_mut(&mut self, handle: SkeletonHandle) -> Option<&mut Skeleton> {
        self.skeletons.get_mut_handle(handle.get())
    }

    /// Removes the skeleton addressed by `handle`, returning it if live.
    #[must_use]
    pub fn remove(&mut self, handle: SkeletonHandle) -> Option<Skeleton> {
        self.skeletons.remove_handle(handle.get())
    }

    /// Returns `true` if `handle` addresses a live skeleton.
    #[must_use]
    pub fn contains(&self, handle: SkeletonHandle) -> bool {
        self.skeletons.contains_handle(handle.get())
    }

    /// Returns the number of live skeletons.
    #[must_use]
    pub fn len(&self) -> usize {
        self.skeletons.len()
    }

    /// Returns `true` if no skeletons are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.skeletons.is_empty()
    }

    /// Iterates over live `(handle, skeleton)` pairs in dense-index order.
    ///
    /// The returned handles carry the current generation of each slot, so they
    /// stay valid even after index recycling.
    pub fn iter(&self) -> impl Iterator<Item = (SkeletonHandle, &Skeleton)> {
        self.skeletons.iter().map(|(index, skeleton)| {
            let generation = self.skeletons.generation(index).unwrap_or(0);
            (
                SkeletonHandle::from_handle(three_core::Handle::new(index, generation)),
                skeleton,
            )
        })
    }
}

impl std::fmt::Debug for SkeletonStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SkeletonStore")
            .field("len", &self.skeletons.len())
            .finish()
    }
}

/// A zero matrix, matching the `Float32Array` zero-initialisation upstream
/// uses for `boneMatrices`.
fn zero_matrix() -> Matrix4 {
    let mut matrix = Matrix4::identity();
    matrix.zero();
    matrix
}

#[cfg(test)]
mod tests {
    // `assert!(x.is_empty())` is the idiomatic test assertion; clippy's
    // preferred `assert_eq!(x, [])` is less readable here.
    #![allow(clippy::assert_is_empty)]

    use super::*;
    use three_core::Object3D;
    use three_math::{Matrix4, Vector3};

    /// Builds a world with a root and `count` bone nodes (no parent links).
    fn world_with_bones(count: usize) -> (World, Vec<ObjectHandle>) {
        let mut world = World::new();
        let mut bones = Vec::with_capacity(count);
        for _ in 0..count {
            bones.push(world.insert_object(Object3D::with_kind(ObjectKind::Bone)));
        }
        (world, bones)
    }

    fn approx_eq(a: Matrix4, b: Matrix4) -> bool {
        a.elements
            .iter()
            .zip(b.elements.iter())
            .all(|(x, y)| (x - y).abs() < 1e-6)
    }

    #[test]
    fn skeleton_init_calculate_inverses() {
        // init() with empty bone_inverses calls calculate_inverses(), which
        // fills bone_inverses with invert(bone.matrixWorld).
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
        let expected = Matrix4::make_translation(2.0, 0.0, 0.0);
        let mut expected_inverse = expected;
        expected_inverse.invert();
        assert!(approx_eq(skeleton.bone_inverses[0], expected_inverse));
        // bone_matrices allocated with zeros.
        assert_eq!(skeleton.bone_matrices.len(), 1);
        assert!(approx_eq(skeleton.bone_matrices[0], zero_matrix()));
    }

    #[test]
    fn skeleton_init_with_mismatched_inverses_resets_to_identity() {
        // Upstream warns and resets boneInverses to identity matrices when the
        // counts disagree.
        let (world, bones) = world_with_bones(2);
        let mut skeleton = Skeleton::with_bone_inverses(bones, vec![Matrix4::identity()]);
        skeleton.init(&world);
        assert_eq!(skeleton.bone_inverses.len(), 2);
        assert!(approx_eq(skeleton.bone_inverses[0], Matrix4::identity()));
        assert!(approx_eq(skeleton.bone_inverses[1], Matrix4::identity()));
    }

    #[test]
    fn skeleton_init_with_matching_inverses_keeps_them() {
        let (world, bones) = world_with_bones(1);
        let custom = Matrix4::make_translation(5.0, 0.0, 0.0);
        let mut skeleton = Skeleton::with_bone_inverses(bones, vec![custom]);
        skeleton.init(&world);
        assert!(approx_eq(skeleton.bone_inverses[0], custom));
    }

    #[test]
    fn skeleton_update() {
        // update() fills bone_matrices[i] = boneWorld * boneInverse.
        let mut world = World::new();
        let mut bone = Object3D::with_kind(ObjectKind::Bone);
        bone.position = Vector3::new(3.0, 0.0, 0.0);
        bone.update_matrix();
        bone.matrix_world = bone.matrix;
        let handle = world.insert_object(bone);

        let mut skeleton = Skeleton::new(vec![handle]);
        skeleton.init(&world);
        skeleton.update(&world);

        // boneWorld * invert(boneWorld) == identity.
        assert!(approx_eq(skeleton.bone_matrices[0], Matrix4::identity()));

        // Move the bone: boneWorld = T(3) * T(2) = T(5); inverse is T(-3),
        // so the offset is T(2).
        let object = world.object_mut(handle).expect("bone");
        object.position = Vector3::new(5.0, 0.0, 0.0);
        object.update_matrix();
        object.matrix_world = object.matrix;
        skeleton.update(&world);

        let expected = Matrix4::make_translation(2.0, 0.0, 0.0);
        assert!(approx_eq(skeleton.bone_matrices[0], expected));
    }

    #[test]
    fn skeleton_update_missing_bone_uses_identity() {
        // A dead bone handle contributes the identity world matrix upstream.
        let (world, bones) = world_with_bones(1);
        let mut skeleton = Skeleton::new(bones);
        skeleton.init(&world);
        // Remove the bone from the world by clearing the arena slot.
        let mut world = world;
        let index = skeleton.bones[0].get().index;
        let _ = world.objects.remove(index);
        skeleton.update(&world);
        assert!(approx_eq(skeleton.bone_matrices[0], Matrix4::identity()));
    }

    #[test]
    fn skeleton_pose() {
        // pose() restores bind-time world matrices and recomputes locals.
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

        // Deform: move both bones away from the bind pose.
        {
            let object = world.object_mut(root_handle).expect("root");
            object.position = Vector3::new(10.0, 0.0, 0.0);
            object.update_matrix();
            object.matrix_world = object.matrix;
        }
        {
            let object = world.object_mut(child_handle).expect("child");
            object.position = Vector3::new(0.0, 20.0, 0.0);
            object.update_matrix();
            object.matrix_world = object.matrix;
        }

        skeleton.pose(&mut world);

        // World matrices are restored to the bind pose.
        let root_world = world.object(root_handle).expect("root").matrix_world;
        assert!(approx_eq(
            root_world,
            Matrix4::make_translation(1.0, 0.0, 0.0)
        ));
        let child_world = world.object(child_handle).expect("child").matrix_world;
        let mut expected_child = Matrix4::make_translation(1.0, 0.0, 0.0);
        expected_child.multiply(&Matrix4::make_translation(0.0, 2.0, 0.0));
        assert!(approx_eq(child_world, expected_child));

        // Local transforms are recovered: child.position == (0, 2, 0).
        let child = world.object(child_handle).expect("child");
        assert!((child.position.y - 2.0).abs() < 1e-5);
        assert!((child.position.x - 0.0).abs() < 1e-5);
    }

    #[test]
    fn skeleton_pose_root_bone_uses_own_world_matrix() {
        // A bone whose parent is not a bone copies matrixWorld as its local
        // matrix (upstream else branch).
        let mut world = World::new();
        let mut bone = Object3D::with_kind(ObjectKind::Bone);
        bone.position = Vector3::new(4.0, 5.0, 6.0);
        bone.update_matrix();
        bone.matrix_world = bone.matrix;
        let handle = world.insert_object(bone);

        let mut skeleton = Skeleton::new(vec![handle]);
        skeleton.init(&world);
        skeleton.pose(&mut world);

        let object = world.object(handle).expect("bone");
        assert!((object.position.x - 4.0).abs() < 1e-5);
        assert!((object.position.y - 5.0).abs() < 1e-5);
        assert!((object.position.z - 6.0).abs() < 1e-5);
    }

    #[test]
    fn skeleton_bone_matrices_accessor() {
        let (world, bones) = world_with_bones(3);
        let mut skeleton = Skeleton::new(bones);
        skeleton.init(&world);
        skeleton.update(&world);
        assert_eq!(skeleton.bone_matrices().len(), 3);
        assert_eq!(skeleton.bone_inverses().len(), 3);
        assert_eq!(skeleton.get_bone_list().len(), 3);
        assert_eq!(skeleton.len(), 3);
        assert!(!skeleton.is_empty());
    }

    #[test]
    fn skeleton_get_bone_by_name() {
        let mut world = World::new();
        let mut named = Object3D::with_kind(ObjectKind::Bone);
        named.name = "hand".to_string();
        let named_handle = world.insert_object(named);
        let unnamed_handle = world.insert_object(Object3D::with_kind(ObjectKind::Bone));

        let skeleton = Skeleton::new(vec![unnamed_handle, named_handle]);
        assert_eq!(
            skeleton.get_bone_by_name(&world, "hand"),
            Some(named_handle)
        );
        assert_eq!(skeleton.get_bone_by_name(&world, "missing"), None);
    }

    #[test]
    fn skeleton_clone() {
        let (world, bones) = world_with_bones(2);
        let mut skeleton = Skeleton::new(bones);
        skeleton.init(&world);
        let cloned = skeleton.clone();
        assert_eq!(cloned, skeleton);
        assert_eq!(cloned.uuid, skeleton.uuid);
        // Deep copy: mutating the clone does not affect the original.
        let mut cloned = cloned;
        cloned.bones.push(ObjectHandle::NULL);
        assert_eq!(skeleton.bones.len(), 2);
    }

    #[test]
    fn skeleton_bone_texture_size() {
        // 0 bones -> 4 (minimum); 16 bones -> 8; 64 bones -> 16.
        let skeleton = Skeleton::new(Vec::new());
        assert_eq!(skeleton.bone_texture_size(), 4);

        let bones: Vec<ObjectHandle> = (0..16).map(|_| ObjectHandle::NULL).collect();
        assert_eq!(Skeleton::new(bones).bone_texture_size(), 8);
        let bones: Vec<ObjectHandle> = (0..64).map(|_| ObjectHandle::NULL).collect();
        assert_eq!(Skeleton::new(bones).bone_texture_size(), 16);
        // 17 bones: ceil(sqrt(68) / 4) * 4 = ceil(2.06) * 4 = 12.
        let bones: Vec<ObjectHandle> = (0..17).map(|_| ObjectHandle::NULL).collect();
        assert_eq!(Skeleton::new(bones).bone_texture_size(), 12);
    }

    #[test]
    fn skeleton_bone_matrices_flat() {
        let (world, bones) = world_with_bones(2);
        let mut skeleton = Skeleton::new(bones);
        skeleton.init(&world);
        skeleton.update(&world);
        let flat = skeleton.bone_matrices_flat();
        assert_eq!(flat.len(), 32);
        // First matrix is identity (boneWorld == boneInverse^-1 == identity).
        assert_eq!(&flat[0..16], &Matrix4::identity().elements);
    }

    #[test]
    fn skeleton_dispose_is_noop() {
        let (world, bones) = world_with_bones(1);
        let mut skeleton = Skeleton::new(bones);
        skeleton.init(&world);
        skeleton.dispose();
        assert_eq!(skeleton.bones.len(), 1);
    }

    #[test]
    fn skeleton_default_and_empty() {
        let skeleton = Skeleton::default();
        assert!(skeleton.is_empty());
        assert!(skeleton.bones.is_empty());
        assert!(skeleton.bone_inverses.is_empty());
        assert!(skeleton.bone_matrices.is_empty());
        assert!(!skeleton.uuid.is_nil());
    }

    #[test]
    fn skeleton_uuid_is_uuid() {
        // Acceptance: `Skeleton::uuid` is a real `uuid::Uuid` (v4).
        let skeleton = Skeleton::new(Vec::new());
        let uuid: Uuid = skeleton.uuid;
        assert_eq!(uuid.get_version(), Some(uuid::Version::Random));
        assert!(!uuid.is_nil());
        // Canonical text form round-trips through the `uuid` parser.
        let s = uuid.to_string();
        assert_eq!(s.len(), 36);
        assert_eq!(Uuid::parse_str(&s).expect("canonical uuid"), uuid);
        // Unique per instance; `clone` (derived) preserves the uuid.
        let other = Skeleton::new(Vec::new());
        assert_ne!(uuid, other.uuid);
        assert_eq!(skeleton.clone().uuid, uuid);
    }

    #[test]
    fn skeleton_uuid_is_unique() {
        let a = Skeleton::new(Vec::new());
        let b = Skeleton::new(Vec::new());
        assert_ne!(a.uuid, b.uuid);
    }

    #[test]
    fn skeleton_store_insert_get_remove() {
        let mut store = SkeletonStore::new();
        assert!(store.is_empty());

        let (world, bones) = world_with_bones(1);
        let mut skeleton = Skeleton::new(bones);
        skeleton.init(&world);
        let handle = store.insert(skeleton);
        assert_eq!(store.len(), 1);
        assert!(store.contains(handle));
        assert!(store.get(handle).is_some());
        assert!(store.get(SkeletonHandle::NULL).is_none());

        // Generation-validated removal.
        let removed = store.remove(handle);
        assert!(removed.is_some());
        assert!(store.get(handle).is_none());
        assert!(store.is_empty());
        assert_eq!(store.remove(handle), None);
    }

    #[test]
    fn skeleton_store_get_mut_and_iter() {
        let mut store = SkeletonStore::new();
        let handle = store.insert(Skeleton::new(Vec::new()));
        {
            let skeleton = store.get_mut(handle).expect("skeleton");
            skeleton.bones.push(ObjectHandle::NULL);
        }
        assert_eq!(store.get(handle).expect("skeleton").bones.len(), 1);

        let handles: Vec<SkeletonHandle> = store.iter().map(|(h, _)| h).collect();
        assert_eq!(handles.len(), 1);
        // The iter handle addresses the same dense index.
        assert_eq!(handles[0].index(), handle.index());
    }

    #[test]
    fn skeleton_store_with_capacity_and_debug() {
        let store = SkeletonStore::with_capacity(8);
        assert!(store.is_empty());
        let debug = format!("{store:?}");
        assert!(debug.contains("SkeletonStore"));
        assert!(debug.contains("len"));
    }
}
