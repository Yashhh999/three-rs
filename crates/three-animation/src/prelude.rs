//! # three-animation prelude
//!
//! The ergonomic entry point for the [`three-animation`](crate) crate.
//!
//! Every public item from every module of the crate is re-exported here, so
//! downstream crates can write a single `use three_animation::prelude::*;`
//! instead of importing from each module individually. The re-exports are
//! glob-based so that new public items added to a module automatically appear
//! in the prelude without this file needing to be touched.
//!
//! ```
//! use three_animation::prelude::*;
//!
//! let clip = AnimationClip::new("spin");
//! let _ = clip;
//! let skeleton = Skeleton::new(Vec::new());
//! assert!(skeleton.is_empty());
//! ```
//!
//! ## Modules re-exported
//!
//! * [`animation_action`] — `AnimationAction`
//! * [`animation_clip`] — `AnimationClip`
//! * [`animation_mixer`] — `AnimationMixer`
//! * [`animation_object_group`] — `AnimationObjectGroup`
//! * [`bone`] — [`Bone`]
//! * [`interpolant`] — the interpolants
//! * [`keyframe_track`] — `KeyframeTrack` and friends
//! * [`morph_targets`] — [`MorphTarget`], [`MorphTargets`], [`MorphNormals`]
//! * [`skeleton`] — [`Skeleton`, `SkeletonStore`]
//! * [`skinned_mesh`] — [`SkinnedMesh`, `InstancedMesh`, `Points`, `Line`,
//!   `Sprite`, `LOD`, `BatchedMesh`, `BindMode`]
//! * [`world_binding`] — the scene-graph write-back seam
//!   ([`ResolvedProperty`], [`PropertyAccessor`], [`resolve_binding`],
//!   [`read_property`], [`write_property`])

// NOTE: `prelude` itself is intentionally NOT re-exported (that would be a
// self-referential glob). Every other public module is.
#![allow(
    clippy::wildcard_imports,
    reason = "a prelude is by definition a glob re-export of every module"
)]
// `AnimationAction` is surfaced by both `animation_action` and
// `animation_mixer` (the mixer owns the type, the action module re-exports
// it), so the two globs overlap. The ambiguity is harmless: both paths name
// the same type.
#![allow(ambiguous_glob_reexports)]
// Glob re-exports of modules that may be empty during early waves are
// flagged as unused imports; the crate-level `lib.rs` uses the same allow.
#[allow(unused_imports)]
pub use crate::animation_action::*;
#[allow(unused_imports)]
pub use crate::animation_clip::*;
#[allow(unused_imports)]
pub use crate::animation_mixer::*;
#[allow(unused_imports)]
pub use crate::animation_object_group::*;
#[allow(unused_imports)]
pub use crate::bone::*;
#[allow(unused_imports)]
pub use crate::interpolant::*;
#[allow(unused_imports)]
pub use crate::keyframe_track::*;
#[allow(unused_imports)]
pub use crate::morph_targets::*;
#[allow(unused_imports)]
pub use crate::skeleton::*;
#[allow(unused_imports)]
pub use crate::skinned_mesh::*;
#[allow(unused_imports)]
pub use crate::world_binding::*;

#[cfg(test)]
mod tests {
    //! The prelude must re-export every module's public items.
    #![allow(clippy::assert_is_empty)]

    use crate::prelude::*;

    #[test]
    fn anim_prelude_reexports() {
        // Every core type is reachable through the prelude glob.
        let _: Option<AnimationClip> = None;
        let _: Option<AnimationMixer> = None;
        let _: Option<AnimationAction> = None;
        let _: Option<Bone> = None;
        let _: Option<Skeleton> = None;
        let _: Option<SkeletonStore> = None;
        let _: Option<SkinnedMesh> = None;
        let _: Option<InstancedMesh> = None;
        let _: Option<Points> = None;
        let _: Option<Line> = None;
        let _: Option<Sprite> = None;
        let _: Option<LOD> = None;
        let _: Option<BatchedMesh> = None;
        let _: Option<MorphTarget> = None;
        let _: Option<MorphTargets> = None;
        let _: Option<MorphNormals> = None;
        let _: Option<BindMode> = None;
    }

    #[test]
    fn prelude_constructs_objects() {
        let skeleton = Skeleton::new(Vec::new());
        assert!(skeleton.is_empty());
        let bone = Bone::new();
        assert!(bone.is_bone);
        let mesh = SkinnedMesh::new();
        assert!(mesh.is_skinned_mesh);
        let instanced = InstancedMesh::new(1);
        assert_eq!(instanced.count, 1);
        let lod = LOD::new();
        assert!(lod.is_lod);
        let sprite = Sprite::new();
        assert!(sprite.is_sprite);
        let points = Points::new();
        assert!(points.is_points);
        let line = Line::new();
        assert!(line.is_line);
    }
}
