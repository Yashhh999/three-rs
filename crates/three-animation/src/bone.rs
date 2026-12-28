//! `Bone` — a skeleton node, 1:1 with Three.js r188 [`src/objects/Bone.js`](https://github.com/mrdoob/three.js/blob/dev/src/objects/Bone.js).
//!
//! # Design
//!
//! Upstream, `Bone extends Object3D` and only adds two members: the type-testing
//! flag `isBone = true` and `type = 'Bone'`. In `three-rs` the scene graph is an
//! arena of [`Object3D`] nodes addressed by [`ObjectHandle`]s, so a bone is an
//! `Object3D` whose [`ObjectKind`] is [`ObjectKind::Bone`]. This module provides
//! the [`Bone`] wrapper — an `Object3D` plus the `is_bone` flag — together with
//! constructors and arena-insertion helpers.
//!
//! A bone participates in a [`Skeleton`](crate::Skeleton) and is animated by an
//! [`AnimationMixer`](crate::AnimationMixer) through quaternion keyframe tracks
//! targeting `.bones[name].quaternion`.
//!
//! ```
//! use three_animation::Bone;
//! use three_core::ObjectKind;
//!
//! let bone = Bone::new();
//! assert!(bone.is_bone);
//! assert_eq!(bone.object.kind, ObjectKind::Bone);
//! ```

use three_core::{Object3D, ObjectHandle, ObjectKind, World};

/// A bone which is part of a [`Skeleton`](crate::Skeleton).
///
/// The skeleton in turn is used by the
/// [`SkinnedMesh`](crate::SkinnedMesh) to deform vertices. Wraps an
/// [`Object3D`] node (stored inline in `World::objects`) plus the upstream
/// `isBone` type-testing flag.
///
/// ```
/// use three_animation::Bone;
///
/// let root = Bone::new();
/// let child = Bone::with_name("hand");
/// assert_eq!(child.object.name, "hand");
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Bone {
    /// The underlying scene-graph node. Insert this into `World::objects`
    /// (its [`ObjectKind`] is already [`ObjectKind::Bone`]).
    pub object: Object3D,
    /// Type-testing flag, mirroring upstream `isBone`. Always `true` for a
    /// correctly constructed [`Bone`]; kept public so `bone.is_bone` reads
    /// exactly like the JavaScript property.
    pub is_bone: bool,
}

impl Bone {
    /// Constructs a new bone with the upstream default values.
    ///
    /// The wrapped [`Object3D`] has its [`ObjectKind`] set to
    /// [`ObjectKind::Bone`], an empty name, identity transform and
    /// `visible = true`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            object: Object3D::with_kind(ObjectKind::Bone),
            is_bone: true,
        }
    }

    /// Constructs a new bone with the given `name`.
    ///
    /// Mirrors `new Bone()` followed by `bone.name = name`.
    #[must_use]
    pub fn with_name(name: &str) -> Self {
        let mut bone = Self::new();
        bone.object.name = name.to_string();
        bone
    }

    /// Wraps an existing [`Object3D`] as a bone.
    ///
    /// Forces the node's [`ObjectKind`] to [`ObjectKind::Bone`] and the
    /// `is_bone` flag to `true`, so a plain `Object3D` can be promoted to a
    /// bone without losing its transform or hierarchy data.
    #[must_use]
    pub fn from_object3d(object: Object3D) -> Self {
        let mut object = object;
        object.kind = ObjectKind::Bone;
        Self {
            object,
            is_bone: true,
        }
    }

    /// Returns a shared reference to the wrapped [`Object3D`].
    #[must_use]
    pub fn object(&self) -> &Object3D {
        &self.object
    }

    /// Returns an exclusive reference to the wrapped [`Object3D`].
    #[must_use]
    pub fn object_mut(&mut self) -> &mut Object3D {
        &mut self.object
    }

    /// Consumes the bone and returns the wrapped [`Object3D`] node.
    ///
    /// The returned node keeps [`ObjectKind::Bone`], so it can be inserted
    /// directly into `World::objects`.
    #[must_use]
    pub fn into_object3d(self) -> Object3D {
        self.object
    }

    /// Inserts the bone into `world` and returns its [`ObjectHandle`].
    ///
    /// Convenience for `world.insert_object(bone.into_object3d())`.
    #[must_use]
    pub fn insert(self, world: &mut World) -> ObjectHandle {
        world.insert_object(self.object)
    }
}

impl Default for Bone {
    /// The upstream default bone: [`Bone::new`].
    fn default() -> Self {
        Self::new()
    }
}

impl From<Bone> for Object3D {
    /// Converts a bone into its underlying [`Object3D`] node.
    fn from(bone: Bone) -> Self {
        bone.object
    }
}

impl AsRef<Object3D> for Bone {
    /// Borrows the wrapped [`Object3D`].
    fn as_ref(&self) -> &Object3D {
        &self.object
    }
}

impl AsMut<Object3D> for Bone {
    /// Mutably borrows the wrapped [`Object3D`].
    fn as_mut(&mut self) -> &mut Object3D {
        &mut self.object
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use three_core::Object3D as CoreObject3D;

    #[test]
    fn bone_is_bone() {
        // Upstream: `this.isBone = true; this.type = 'Bone'`.
        let bone = Bone::new();
        assert!(bone.is_bone);
        assert_eq!(bone.object.kind, ObjectKind::Bone);
        assert_eq!(bone.object.name, "");
        assert_eq!(bone.object.position, three_math::Vector3::ZERO);
        assert_eq!(bone.object.scale, three_math::Vector3::ONE);
        assert!(bone.object.visible);
    }

    #[test]
    fn bone_with_name() {
        let bone = Bone::with_name("shoulder");
        assert_eq!(bone.object.name, "shoulder");
        assert!(bone.is_bone);
    }

    #[test]
    fn bone_from_object3d_promotes_kind() {
        let plain = CoreObject3D::with_name("plain");
        assert_eq!(plain.kind, ObjectKind::Other);
        let bone = Bone::from_object3d(plain);
        assert_eq!(bone.object.kind, ObjectKind::Bone);
        assert_eq!(bone.object.name, "plain");
        assert!(bone.is_bone);
    }

    #[test]
    fn bone_accessors_and_conversions() {
        let mut bone = Bone::with_name("elbow");
        // Accessor shapes.
        assert_eq!(bone.object().name, "elbow");
        bone.object_mut().position.x = 1.0;
        assert_eq!(bone.object.position.x, 1.0);

        // AsRef / AsMut.
        let as_obj: &CoreObject3D = bone.as_ref();
        assert_eq!(as_obj.name, "elbow");
        bone.as_mut().position.y = 2.0;
        assert_eq!(bone.object.position.y, 2.0);

        // From<Bone> for Object3D consumes.
        let object: CoreObject3D = bone.into();
        assert_eq!(object.kind, ObjectKind::Bone);
        assert_eq!(object.name, "elbow");
    }

    #[test]
    fn bone_into_object3d_and_default() {
        let bone = Bone::default();
        let object = bone.into_object3d();
        assert_eq!(object.kind, ObjectKind::Bone);
        assert!(bone_is_bone_flag(&object));
    }

    #[test]
    fn bone_insert_into_world() {
        let mut world = World::new();
        let bone = Bone::with_name("hand");
        let handle = bone.insert(&mut world);
        let stored = world.object(handle).expect("bone must be stored");
        assert_eq!(stored.kind, ObjectKind::Bone);
        assert_eq!(stored.name, "hand");
    }

    #[test]
    fn bone_clone_preserves_data() {
        let mut bone = Bone::with_name("clone");
        bone.object.position.z = 3.0;
        let cloned = bone.clone();
        assert_eq!(cloned, bone);
        assert!(cloned.is_bone);
        assert_eq!(cloned.object.name, "clone");
        assert_eq!(cloned.object.position.z, 3.0);
    }

    /// Helper: a bone's `Object3D` is recognised by its kind.
    fn bone_is_bone_flag(object: &CoreObject3D) -> bool {
        object.kind == ObjectKind::Bone
    }
}
