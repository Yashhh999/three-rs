//! # three-animation
//!
//! Animation system from Three.js r188 (`src/animation/*`, `Skeleton`, `Bone`,
//! `SkinnedMesh`, morph targets).
//!
//! The mixer is allocation-free per update: `AnimationAction` instances are
//! pre-allocated, keyframe tracks are contiguous `#[repr(C)]` slices, and the
//! interpolants (`Linear`, `Cubic`, `Discrete`, `QuaternionLinear`) are
//! monomorphised over `bytemuck::Pod` value types.
//!
//! ```
//! use three_animation::{AnimationClip, AnimationMixer, NumberKeyframeTrack};
//!
//! let clip = AnimationClip::new("spin")
//!     .with_track(NumberKeyframeTrack::new(
//!         ".rotation[y]".into(),
//!         vec![0.0, 1.0],
//!         vec![0.0, std::f32::consts::TAU],
//!     ));
//! let mut mixer = AnimationMixer::new();
//! mixer.clip_action(&clip).play();
//! mixer.update(0.5);
//! ```

/// Crate version, mirroring the upstream package.json version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub mod animation_action;
pub mod animation_clip;
pub mod animation_mixer;
pub mod animation_object_group;
pub mod bone;
pub mod interpolant;
pub mod keyframe_track;
pub mod morph_targets;
pub mod prelude;
pub mod skeleton;
pub mod skinned_mesh;
pub mod world_binding;

#[allow(unused_imports)]
pub use animation_action::*;
#[allow(unused_imports)]
pub use animation_clip::*;
#[allow(unused_imports)]
pub use animation_mixer::*;
#[allow(unused_imports)]
pub use animation_object_group::*;
#[allow(unused_imports)]
pub use bone::*;
#[allow(unused_imports)]
pub use interpolant::*;
#[allow(unused_imports)]
pub use keyframe_track::*;
#[allow(unused_imports)]
pub use morph_targets::*;
#[allow(unused_imports)]
pub use skeleton::*;
#[allow(unused_imports)]
pub use skinned_mesh::*;
#[allow(unused_imports)]
pub use world_binding::*;
