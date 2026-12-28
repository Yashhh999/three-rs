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
