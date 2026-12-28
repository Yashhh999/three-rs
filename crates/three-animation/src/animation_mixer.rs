//! `AnimationMixer`, `AnimationAction`, `PropertyMixer` and `AnimationUtils`.
//!
//! 1:1 port of Three.js r188:
//!
//! * [`src/animation/AnimationMixer.js`](https://github.com/mrdoob/three.js/blob/dev/src/animation/AnimationMixer.js)
//! * [`src/animation/AnimationAction.js`](https://github.com/mrdoob/three.js/blob/dev/src/animation/AnimationAction.js)
//! * [`src/animation/PropertyMixer.js`](https://github.com/mrdoob/three.js/blob/dev/src/animation/PropertyMixer.js)
//! * [`src/animation/AnimationUtils.js`](https://github.com/mrdoob/three.js/blob/dev/src/animation/AnimationUtils.js)
//!
//! `AnimationUtils` is co-located here because the frozen crate manifest has no
//! `animation_utils` module; the crate lead may split it out without touching
//! the public surface (everything is re-exported from the crate root).
//!
//! # Ownership model
//!
//! JavaScript objects are shared and mutable: an `AnimationAction` holds a
//! reference to its mixer, the mixer holds the action, and several actions
//! share the same `PropertyMixer` for a given `(root, track name)` pair. Rust
//! cannot express that with plain references, so the object graph is reproduced
//! with `Rc<RefCell<â€¦>>` handles:
//!
//! * [`AnimationMixer`] owns a `Rc<RefCell<MixerInner>>` and is `Clone`.
//! * [`AnimationAction`] is a cheap `Clone` handle holding
//!   `Weak<RefCell<MixerInner>>` + `Rc<RefCell<ActionState>>`. The `Weak` breaks
//!   the reference cycle, so dropping the mixer leaves existing actions inert.
//! * `PropertyMixer`s are shared through `Rc<RefCell<PropertyMixer>>`; the
//!   mixer's active/inactive regions and every action that references a binding
//!   point at the same cell.
//!
//! This is deliberately *not* the scene graph: `Object3D`/`World` remain
//! `&mut`-only. The mixer is a controller object, and the shared-cell model is
//! the only faithful translation of the upstream prototype graph. The trade-off
//! is that `AnimationMixer` is not `Send`/`Sync` (it never crosses a thread
//! boundary in the renderer) and that listener callbacks must not borrow the
//! mixer re-entrantly (event dispatch happens outside any `RefCell` borrow).
//!
//! # Integration contract
//!
//! The following items are provided by the sibling modules of this crate and
//! are used with exactly these signatures:
//!
//! ```text
//! crate::AnimationClip {
//!     pub name: String, pub duration: f32, pub tracks: Vec<KeyframeTrack>,
//!     pub uuid: String, pub blend_mode: u32,
//! }
//! impl AnimationClip { pub fn new(name: &str) -> Self;
//!                      pub fn with_track(self, KeyframeTrack) -> Self;
//!                      pub fn reset_duration(&mut self) -> f32;
//!                      pub fn optimize(&mut self); pub fn trim(&mut self); }  // + Clone
//!
//! crate::KeyframeTrack {
//!     pub fn name(&self) -> &str;
//!     pub fn value_type_name(&self) -> &str;      // "quaternion" | "number" | ...
//!     pub fn get_value_size(&self) -> usize;
//!     pub fn create_interpolant(&self) -> Box<dyn Interpolant>;
//!     pub fn times(&self) -> &[f32];  pub fn values(&self) -> &[f32];
//!     pub fn values_mut(&mut self) -> &mut [f32];
//!     pub fn set_times(&mut self, Vec<f32>); pub fn set_values(&mut self, Vec<f32>);
//!     pub fn shift(&mut self, offset: f32);
//! }   // + Clone
//!
//! crate::PropertyBinding {
//!     pub fn create(root: ObjectHandle, path: &str) -> Self;
//!     pub fn get_value(&self, buffer: &mut [f32], offset: usize);
//!     pub fn set_value(&mut self, buffer: &[f32], offset: usize);
//! }   // + Debug
//!
//! crate::Interpolant {
//!     pub fn evaluate(&mut self, time: f32) -> &[f32];
//!     pub fn settings(&self) -> &InterpolantSettings;
//!     pub fn settings_mut(&mut self) -> &mut InterpolantSettings;
//!     pub fn reset_cache(&mut self);
//! }
//! crate::InterpolantSettings { pub ending_start: u32, pub ending_end: u32 }
//! three_math::Quaternion::from_array(&[f32]) -> Quaternion  // + normalize, conjugate, to_array
//! ```
//!
//! `crate::AnimationAction` is **defined in this module** (it is listed in this
//! task's `required_contracts`): the mixer and the action are mutually
//! dependent at the private-field level, so they must live in the same module.
//! `animation_action.rs` (agent 26) should be reconciled by the crate lead.

// JS-style fluent builders (`play`, `stop`, `update`, `warp`, ...) return
// `&mut Self` and are routinely invoked for their side effects. HashMap /
// Vec mutators that return `Option<T>` are likewise called for their effect.
#![allow(
    unused_results,
    reason = "fluent JS-style builders and collection mutators are called for their side effects"
)]
// Bit-exact comparisons mirror the JavaScript `!==` / `===` operators, which
// the frozen contract requires us to reproduce (including its quirks).
#![allow(
    clippy::float_cmp,
    reason = "bit-exact comparisons mirror the JavaScript !== / === operators"
)]
// `ActionState` mirrors the JavaScript `AnimationAction` field surface.
#![allow(
    clippy::struct_excessive_bools,
    reason = "ActionState mirrors the JavaScript AnimationAction field surface"
)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::{Rc, Weak};

use three_core::constants::{
    AdditiveAnimationBlendMode, LoopOnce, LoopPingPong, LoopRepeat, WrapAroundEnding,
    ZeroCurvatureEnding, ZeroSlopeEnding,
};
use three_core::handle::ObjectHandle;
use three_math::Quaternion;

use crate::{AnimationClip, Interpolant, InterpolantSettings, KeyframeTrack, PropertyBinding};

/// Default FPS used by [`subclip`] and [`make_clip_additive`] when the caller
/// passes a non-positive value (mirrors the JS default `fps = 30`).
pub const DEFAULT_FPS: f32 = 30.0;

// ---------------------------------------------------------------------------
// PropertyMixer
// ---------------------------------------------------------------------------

/// A single component of a [`PropertyMixer`] buffer.
///
/// Numeric tracks (number, vector, color, quaternion) use [`MixerValue::Number`];
/// boolean and string tracks use the other two variants. The enum exists so a
/// single buffer layout can serve every track type, exactly like the JavaScript
/// `Float64Array` / `Array` union.
#[derive(Clone, Debug, PartialEq)]
pub enum MixerValue {
    /// A floating-point component.
    Number(f32),
    /// A boolean component (bool tracks).
    Boolean(bool),
    /// A string component (string tracks).
    Text(String),
}

impl MixerValue {
    /// Returns the numeric component, or `0.0` for non-numeric variants.
    #[must_use]
    pub fn as_number(&self) -> f32 {
        match self {
            Self::Number(n) => *n,
            Self::Boolean(b) => {
                if *b {
                    1.0
                } else {
                    0.0
                }
            }
            Self::Text(_) => 0.0,
        }
    }
}

/// Which mixing function a [`PropertyMixer`] uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MixKind {
    /// Component-wise linear interpolation (number, vector, color).
    Lerp,
    /// Quaternion slerp (quaternion tracks).
    Slerp,
    /// Discrete selection (string, bool tracks).
    Select,
}

/// Which identity value [`PropertyMixer::set_identity`] writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IdentityKind {
    /// Zero vector.
    Numeric,
    /// Identity quaternion `(0, 0, 0, 1)`.
    Quaternion,
    /// Copy of the original value (non-numeric tracks).
    Other,
}

/// Buffered scene graph property that allows weighted accumulation.
///
/// Port of `PropertyMixer.js`. The buffer layout is
/// `[ incoming | accu0 | accu1 | orig | addAccu | (work) ]`, where `work` only
/// exists for quaternion tracks. Interpolants write into `incoming`; `accu0` and
/// `accu1` are used frame-interleaved for the cumulative result and compared to
/// detect changes; `orig` stores the original state of the property; `addAccu`
/// accumulates additive results.
pub struct PropertyMixer {
    /// The property binding.
    pub binding: PropertyBinding,

    /// The keyframe track value size.
    pub value_size: usize,

    /// Numeric buffer, layout `[ incoming | accu0 | accu1 | orig | addAccu | work? ]`.
    pub buffer: Vec<f32>,

    /// Discrete (string/bool) buffer with the same layout. Empty for numeric tracks.
    pub discrete_buffer: Vec<MixerValue>,

    /// `true` for string and bool tracks.
    pub is_discrete: bool,

    /// Accumulated weight of the property binding.
    pub cumulative_weight: f32,

    /// Accumulated additive weight of the property binding.
    pub cumulative_weight_additive: f32,

    /// Number of active keyframe tracks currently using this property binding.
    pub use_count: u32,

    /// Number of keyframe tracks referencing this property binding.
    pub reference_count: u32,

    /// Index into the mixer's binding region, or `None` when uncached.
    pub cache_index: Option<usize>,

    /// Identity of the root object, used for cache invalidation.
    pub root_key: u64,

    /// The track name this binding was created for.
    pub path: String,

    mix_function: MixKind,
    mix_function_additive: MixKind,
    set_identity: IdentityKind,
    orig_index: usize,
    add_index: usize,
    work_index: Option<usize>,
}

impl PropertyMixer {
    /// Constructs a new property mixer.
    ///
    /// # Arguments
    ///
    /// * `binding` - The property binding to write into.
    /// * `type_name` - The keyframe track type name (`"quaternion"`, `"number"`,
    ///   `"string"`, `"bool"`, ...).
    /// * `value_size` - The keyframe track value size.
    /// * `root_key` - Identity of the root object (see [`handle_key`]).
    /// * `path` - The track name.
    #[must_use]
    pub fn new(
        binding: PropertyBinding,
        type_name: &str,
        value_size: usize,
        root_key: u64,
        path: &str,
    ) -> Self {
        let (mix_function, mix_function_additive, set_identity, is_discrete) = match type_name {
            "quaternion" => (
                MixKind::Slerp,
                MixKind::Slerp,
                IdentityKind::Quaternion,
                false,
            ),
            "string" | "bool" => (MixKind::Select, MixKind::Select, IdentityKind::Other, true),
            _ => (MixKind::Lerp, MixKind::Lerp, IdentityKind::Numeric, false),
        };

        let regions = if type_name == "quaternion" { 6 } else { 5 };
        let (buffer, discrete_buffer) = if is_discrete {
            (
                Vec::new(),
                vec![MixerValue::Number(0.0); value_size * regions],
            )
        } else {
            (vec![0.0; value_size * regions], Vec::new())
        };

        Self {
            binding,
            value_size,
            buffer,
            discrete_buffer,
            is_discrete,
            cumulative_weight: 0.0,
            cumulative_weight_additive: 0.0,
            use_count: 0,
            reference_count: 0,
            cache_index: None,
            root_key,
            path: path.to_string(),
            mix_function,
            mix_function_additive,
            set_identity,
            orig_index: 3,
            add_index: 4,
            work_index: if type_name == "quaternion" {
                Some(5)
            } else {
                None
            },
        }
    }

    /// Accumulates the `incoming` region into `accu<accu_index>`.
    ///
    /// Mirrors `PropertyMixer.accumulate`: when the cumulative weight is zero the
    /// incoming value is copied verbatim, otherwise it is mixed with weight
    /// `weight / cumulativeWeight`.
    pub fn accumulate(&mut self, accu_index: usize, weight: f32) {
        let stride = self.value_size;
        let offset = accu_index * stride + stride;

        let mut current_weight = self.cumulative_weight;
        if current_weight == 0.0 {
            // accuN := incoming * weight
            if self.is_discrete {
                for i in 0..stride {
                    self.discrete_buffer[offset + i] = self.discrete_buffer[i].clone();
                }
            } else {
                for i in 0..stride {
                    self.buffer[offset + i] = self.buffer[i];
                }
            }
            current_weight = weight;
        } else {
            // accuN := accuN + incoming * weight
            current_weight += weight;
            let mix = weight / current_weight;
            self.mix_buffer_region(offset, 0, mix, stride);
        }

        self.cumulative_weight = current_weight;
    }

    /// Accumulates `incoming` into `accu<accu_index>`.
    ///
    /// Convenience wrapper used by the mixer: the interpolant result buffer is
    /// copied into the `incoming` region first (upstream aliases the two
    /// buffers, Rust copies the at-most-16 floats).
    pub fn accumulate_from(&mut self, accu_index: usize, weight: f32, incoming: &[f32]) {
        let stride = self.value_size;
        for (i, slot) in self.buffer.iter_mut().enumerate().take(stride) {
            *slot = incoming.get(i).copied().unwrap_or(0.0);
        }
        self.accumulate(accu_index, weight);
    }

    /// Accumulates the `incoming` region into the additive accumulator.
    pub fn accumulate_additive(&mut self, weight: f32) {
        let stride = self.value_size;
        let offset = stride * self.add_index;

        if self.cumulative_weight_additive == 0.0 {
            // add = identity
            self.set_identity();
        }

        // add := add + incoming * weight
        self.mix_buffer_region_additive(offset, 0, weight, stride);
        self.cumulative_weight_additive += weight;
    }

    /// Accumulates `incoming` into the additive accumulator.
    pub fn accumulate_additive_from(&mut self, weight: f32, incoming: &[f32]) {
        let stride = self.value_size;
        for (i, slot) in self.buffer.iter_mut().enumerate().take(stride) {
            *slot = incoming.get(i).copied().unwrap_or(0.0);
        }
        self.accumulate_additive(weight);
    }

    /// Applies the state of `accu<accu_index>` to the binding when the accus differ.
    pub fn apply(&mut self, accu_index: usize) {
        let stride = self.value_size;
        let offset = accu_index * stride + stride;

        let weight = self.cumulative_weight;
        let weight_additive = self.cumulative_weight_additive;

        self.cumulative_weight = 0.0;
        self.cumulative_weight_additive = 0.0;

        if weight < 1.0 {
            // accuN := accuN + original * ( 1 - cumulativeWeight )
            let original_value_offset = stride * self.orig_index;
            self.mix_buffer_region(offset, original_value_offset, 1.0 - weight, stride);
        }

        if weight_additive > 0.0 {
            // accuN := accuN + additive accuN
            self.mix_buffer_region_additive(offset, self.add_index * stride, 1.0, stride);
        }

        for i in stride..(stride + stride) {
            let changed = if self.is_discrete {
                self.discrete_buffer[i] != self.discrete_buffer[i + stride]
            } else {
                self.buffer[i] != self.buffer[i + stride]
            };
            if changed {
                // value has changed -> update scene graph
                let Self {
                    binding, buffer, ..
                } = self;
                binding.set_value(buffer, offset);
                break;
            }
        }
    }

    /// Remembers the state of the bound property and copies it to both accus.
    pub fn save_original_state(&mut self) {
        let stride = self.value_size;
        let original_value_offset = stride * self.orig_index;

        if self.is_discrete {
            // Discrete tracks have no numeric original state to read; the
            // identity copy below is all that is required.
            for i in stride..original_value_offset {
                self.discrete_buffer[i] =
                    self.discrete_buffer[original_value_offset + (i % stride)].clone();
            }
        } else {
            let Self {
                binding, buffer, ..
            } = self;
            binding.get_value(buffer, original_value_offset);
            // accu[0..1] := orig -- initially detect changes against the original
            for i in stride..original_value_offset {
                buffer[i] = buffer[original_value_offset + (i % stride)];
            }
        }

        // Add to identity for additive
        self.set_identity();

        self.cumulative_weight = 0.0;
        self.cumulative_weight_additive = 0.0;
    }

    /// Applies the state previously taken via [`save_original_state`](Self::save_original_state).
    ///
    /// Discrete (string/bool) tracks are not written back: the binding interface
    /// is numeric. See the module documentation.
    pub fn restore_original_state(&mut self) {
        if self.is_discrete {
            return;
        }
        let original_value_offset = self.value_size * 3;
        let Self {
            binding, buffer, ..
        } = self;
        binding.set_value(buffer, original_value_offset);
    }

    /// Writes the additive identity into the `addAccu` region.
    pub fn set_identity(&mut self) {
        let stride = self.value_size;
        match self.set_identity {
            IdentityKind::Numeric => {
                let start = self.add_index * stride;
                for value in &mut self.buffer[start..(start + stride)] {
                    *value = 0.0;
                }
            }
            IdentityKind::Quaternion => {
                let start = self.add_index * stride;
                for value in &mut self.buffer[start..(start + stride)] {
                    *value = 0.0;
                }
                self.buffer[start + 3] = 1.0;
            }
            IdentityKind::Other => {
                let start = self.orig_index * stride;
                let target = self.add_index * stride;
                for i in 0..stride {
                    self.discrete_buffer[target + i] = self.discrete_buffer[start + i].clone();
                }
            }
        }
    }

    /// Mixes `src` into `dst` with the mixer's primary mix function.
    fn mix_buffer_region(&mut self, dst_offset: usize, src_offset: usize, t: f32, stride: usize) {
        match self.mix_function {
            MixKind::Lerp => mix_lerp(&mut self.buffer, dst_offset, src_offset, t, stride),
            MixKind::Slerp => slerp_flat_in_place(&mut self.buffer, dst_offset, src_offset, t),
            MixKind::Select => {
                if t >= 0.5 {
                    for i in 0..stride {
                        self.discrete_buffer[dst_offset + i] =
                            self.discrete_buffer[src_offset + i].clone();
                    }
                }
            }
        }
    }

    /// Mixes `src` into `dst` with the mixer's additive mix function.
    fn mix_buffer_region_additive(
        &mut self,
        dst_offset: usize,
        src_offset: usize,
        t: f32,
        stride: usize,
    ) {
        match self.mix_function_additive {
            MixKind::Lerp => mix_lerp_additive(&mut self.buffer, dst_offset, src_offset, t, stride),
            MixKind::Slerp => {
                let work_offset = self.work_index.unwrap_or(0) * stride;
                slerp_additive_in_place(&mut self.buffer, dst_offset, src_offset, work_offset, t);
            }
            MixKind::Select => {
                if t >= 0.5 {
                    for i in 0..stride {
                        self.discrete_buffer[dst_offset + i] =
                            self.discrete_buffer[src_offset + i].clone();
                    }
                }
            }
        }
    }
}

/// Slerps the four components at `src_offset` into the four at `dst_offset`.
fn slerp_flat_in_place(buffer: &mut [f32], dst_offset: usize, src_offset: usize, t: f32) {
    let mut a = [0.0f32; 4];
    a.copy_from_slice(&buffer[dst_offset..(dst_offset + 4)]);
    let mut b = [0.0f32; 4];
    b.copy_from_slice(&buffer[src_offset..(src_offset + 4)]);
    slerp_flat(buffer, dst_offset, &a, 0, &b, 0, t);
}

/// Additive quaternion slerp: `dst := slerp(dst, dst * src, t)`.
fn slerp_additive_in_place(
    buffer: &mut [f32],
    dst_offset: usize,
    src_offset: usize,
    work_offset: usize,
    t: f32,
) {
    let mut a = [0.0f32; 4];
    a.copy_from_slice(&buffer[dst_offset..(dst_offset + 4)]);
    let mut b = [0.0f32; 4];
    b.copy_from_slice(&buffer[src_offset..(src_offset + 4)]);
    multiply_quaternions_flat(buffer, work_offset, &a, 0, &b, 0);
    let mut work = [0.0f32; 4];
    work.copy_from_slice(&buffer[work_offset..(work_offset + 4)]);
    slerp_flat(buffer, dst_offset, &a, 0, &work, 0, t);
}

// ---------------------------------------------------------------------------
// Flat quaternion helpers (port of `Quaternion.slerpFlat` / `multiplyQuaternionsFlat`)
// ---------------------------------------------------------------------------

/// Fuzz-proof, array-based quaternion SLERP operation.
///
/// Port of `Quaternion.slerpFlat`. Writes four components to
/// `dst[dst_offset..dst_offset + 4]`.
pub fn slerp_flat(
    dst: &mut [f32],
    dst_offset: usize,
    src0: &[f32],
    src_offset0: usize,
    src1: &[f32],
    src_offset1: usize,
    t: f32,
) {
    let mut x0 = src0[src_offset0];
    let mut y0 = src0[src_offset0 + 1];
    let mut z0 = src0[src_offset0 + 2];
    let mut w0 = src0[src_offset0 + 3];

    let mut x1 = src1[src_offset1];
    let mut y1 = src1[src_offset1 + 1];
    let mut z1 = src1[src_offset1 + 2];
    let mut w1 = src1[src_offset1 + 3];

    if w0 != w1 || x0 != x1 || y0 != y1 || z0 != z1 {
        let mut dot = x0 * x1 + y0 * y1 + z0 * z1 + w0 * w1;

        if dot < 0.0 {
            x1 = -x1;
            y1 = -y1;
            z1 = -z1;
            w1 = -w1;
            dot = -dot;
        }

        let mut s = 1.0 - t;

        if dot < 0.9995 {
            // slerp
            let theta = dot.acos();
            let sin = theta.sin();

            s = ((1.0 - t) * theta).sin() / sin;
            let t = (t * theta).sin() / sin;

            x0 = x0 * s + x1 * t;
            y0 = y0 * s + y1 * t;
            z0 = z0 * s + z1 * t;
            w0 = w0 * s + w1 * t;
        } else {
            // for small angles, lerp then normalize
            x0 = x0 * s + x1 * t;
            y0 = y0 * s + y1 * t;
            z0 = z0 * s + z1 * t;
            w0 = w0 * s + w1 * t;

            let f = 1.0 / (x0 * x0 + y0 * y0 + z0 * z0 + w0 * w0).sqrt();

            x0 *= f;
            y0 *= f;
            z0 *= f;
            w0 *= f;
        }
    }

    dst[dst_offset] = x0;
    dst[dst_offset + 1] = y0;
    dst[dst_offset + 2] = z0;
    dst[dst_offset + 3] = w0;
}

/// Array-based quaternion multiplication.
///
/// Port of `Quaternion.multiplyQuaternionsFlat`. Writes four components to
/// `dst[dst_offset..dst_offset + 4]`.
pub fn multiply_quaternions_flat(
    dst: &mut [f32],
    dst_offset: usize,
    src0: &[f32],
    src_offset0: usize,
    src1: &[f32],
    src_offset1: usize,
) {
    let x0 = src0[src_offset0];
    let y0 = src0[src_offset0 + 1];
    let z0 = src0[src_offset0 + 2];
    let w0 = src0[src_offset0 + 3];

    let x1 = src1[src_offset1];
    let y1 = src1[src_offset1 + 1];
    let z1 = src1[src_offset1 + 2];
    let w1 = src1[src_offset1 + 3];

    dst[dst_offset] = x0 * w1 + w0 * x1 + y0 * z1 - z0 * y1;
    dst[dst_offset + 1] = y0 * w1 + w0 * y1 + z0 * x1 - x0 * z1;
    dst[dst_offset + 2] = z0 * w1 + w0 * z1 + x0 * y1 - y0 * x1;
    dst[dst_offset + 3] = w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1;
}

/// Component-wise linear interpolation into `dst`.
fn mix_lerp(buffer: &mut [f32], dst_offset: usize, src_offset: usize, t: f32, stride: usize) {
    let s = 1.0 - t;
    for i in 0..stride {
        let j = dst_offset + i;
        buffer[j] = buffer[j] * s + buffer[src_offset + i] * t;
    }
}

/// Component-wise linear interpolation used for additive accumulation.
fn mix_lerp_additive(
    buffer: &mut [f32],
    dst_offset: usize,
    src_offset: usize,
    t: f32,
    stride: usize,
) {
    for i in 0..stride {
        let j = dst_offset + i;
        buffer[j] += buffer[src_offset + i] * t;
    }
}

// ---------------------------------------------------------------------------
// AnimationAction
// ---------------------------------------------------------------------------

/// The kind of event emitted by an [`AnimationAction`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ActionEventKind {
    /// The action reached the end of its clip.
    Finished {
        /// Playback direction: `-1` when playing backwards, `1` otherwise.
        direction: f32,
    },
    /// The action wrapped around a loop boundary.
    Loop {
        /// Signed number of loops crossed.
        loop_delta: f32,
    },
}

/// Internal state of an [`AnimationAction`].
///
/// Kept separate from the public handle so that several handles can share one
/// state (mirroring the JavaScript object identity).
pub(crate) struct ActionState {
    /// The animation clip that holds the keyframes.
    pub clip: AnimationClip,

    /// The root object this action is performed on.
    pub root: ObjectHandle,

    /// Cached identity of [`root`](Self::root).
    pub root_key: u64,

    /// The blend mode (`NormalAnimationBlendMode` or `AdditiveAnimationBlendMode`).
    pub blend_mode: u32,

    /// Interpolants, one per track, bound by the mixer.
    pub interpolants: Vec<Box<dyn Interpolant>>,

    /// Property mixers, one per track, shared through the mixer's cache.
    pub property_bindings: Vec<Rc<RefCell<PropertyMixer>>>,

    /// Index into the mixer's action region, or `None` when uncached.
    pub cache_index: Option<usize>,

    /// Index into the clip's known-actions list, or `None` when uncached.
    pub by_clip_cache_index: Option<usize>,

    /// Interpolant used for weight fading.
    pub weight_interpolant: Option<Rc<RefCell<ControlInterpolant>>>,

    /// Interpolant used for time-scale warping.
    pub time_scale_interpolant: Option<Rc<RefCell<ControlInterpolant>>>,

    /// Time scale to restore once warping finishes.
    pub restore_time_scale: Option<f32>,

    /// The loop mode (`LoopOnce`, `LoopRepeat`, `LoopPingPong`).
    pub loop_mode: u32,

    /// Number of repetitions of the performed clip.
    pub loop_count: i32,

    /// Global mixer time when the action is to be started.
    pub start_time: Option<f32>,

    /// The local time of this action (in seconds, starting with `0`).
    pub time: f32,

    /// Scaling factor for [`time`](Self::time).
    pub time_scale: f32,

    /// Effective time scale (zero when paused).
    pub effective_time_scale: f32,

    /// The degree of influence of this action, in `[0, 1]`.
    pub weight: f32,

    /// Effective weight (zero when disabled).
    pub effective_weight: f32,

    /// Number of repetitions of the performed clip.
    pub repetitions: f32,

    /// Whether playback is paused.
    pub paused: bool,

    /// Whether the action is enabled.
    pub enabled: bool,

    /// Whether the animation is automatically paused on its last frame.
    pub clamp_when_finished: bool,

    /// Enables smooth interpolation at the start of the clip.
    pub zero_slope_at_start: bool,

    /// Enables smooth interpolation at the end of the clip.
    pub zero_slope_at_end: bool,

    /// Ending settings shared by all interpolants of this action.
    pub interpolant_settings: InterpolantSettings,

    /// Control interpolants waiting to be returned to the mixer.
    pub pending_take_back: Vec<Rc<RefCell<ControlInterpolant>>>,

    /// The owning mixer (weak, breaks the reference cycle).
    mixer: Weak<RefCell<MixerInner>>,
}

impl ActionState {
    /// Creates the action state for `clip`, allocating one interpolant per track.
    fn new(
        clip: &AnimationClip,
        blend_mode: u32,
        root: ObjectHandle,
        mixer: Weak<RefCell<MixerInner>>,
    ) -> Self {
        let mut interpolants: Vec<Box<dyn Interpolant>> = Vec::with_capacity(clip.tracks.len());
        for track in &clip.tracks {
            let mut interpolant = track.create_interpolant();
            {
                let settings = interpolant.settings_mut();
                settings.ending_start = ZeroCurvatureEnding;
                settings.ending_end = ZeroCurvatureEnding;
            }
            interpolants.push(interpolant);
        }

        Self {
            clip: clip.clone(),
            root,
            root_key: handle_key(root),
            blend_mode,
            interpolants,
            property_bindings: Vec::new(),
            cache_index: None,
            by_clip_cache_index: None,
            weight_interpolant: None,
            time_scale_interpolant: None,
            restore_time_scale: None,
            loop_mode: LoopRepeat,
            loop_count: -1,
            start_time: None,
            time: 0.0,
            time_scale: 1.0,
            effective_time_scale: 1.0,
            weight: 1.0,
            effective_weight: 1.0,
            repetitions: f32::INFINITY,
            paused: false,
            enabled: true,
            clamp_when_finished: false,
            zero_slope_at_start: true,
            zero_slope_at_end: true,
            interpolant_settings: InterpolantSettings {
                ending_start: ZeroCurvatureEnding,
                ending_end: ZeroCurvatureEnding,
            },
            pending_take_back: Vec::new(),
            mixer,
        }
    }

    /// Called by the mixer: advances time, evaluates interpolants and
    /// accumulates into the property mixers.
    ///
    /// Returns the event (if any) that should be dispatched to listeners.
    fn update(
        &mut self,
        time: f32,
        delta_time: f32,
        time_direction: f32,
        accu_index: usize,
    ) -> Option<ActionEventKind> {
        if !self.enabled {
            // call .update_weight() to update .effective_weight
            self.update_weight(time);
            return None;
        }

        let mut delta_time = delta_time;

        if let Some(start_time) = self.start_time {
            // check for scheduled start of action
            let time_running = (time - start_time) * time_direction;
            if time_running < 0.0 || time_direction == 0.0 {
                delta_time = 0.0;
            } else {
                self.start_time = None; // unschedule
                delta_time = time_direction * time_running;
            }
        }

        // apply time scale and advance time
        delta_time *= self.update_time_scale(time);
        let (clip_time, event) = self.update_time(delta_time);

        // note: update_time may disable the action resulting in an
        // effective weight of 0
        let weight = self.update_weight(time);

        if weight > 0.0 {
            let blend_mode = self.blend_mode;
            let interpolants = &mut self.interpolants;
            let bindings = &self.property_bindings;

            if blend_mode == AdditiveAnimationBlendMode {
                for (j, interpolant) in interpolants.iter_mut().enumerate() {
                    let result = interpolant.evaluate(clip_time);
                    let mut binding = bindings[j].borrow_mut();
                    binding.accumulate_additive_from(weight, result);
                }
            } else {
                for (j, interpolant) in interpolants.iter_mut().enumerate() {
                    let result = interpolant.evaluate(clip_time);
                    let mut binding = bindings[j].borrow_mut();
                    binding.accumulate_from(accu_index, weight, result);
                }
            }
        }

        event
    }

    /// Updates the effective weight, honouring an active fade.
    fn update_weight(&mut self, time: f32) -> f32 {
        let mut weight = 0.0;
        if self.enabled {
            weight = self.weight;
            if let Some(interpolant) = self.weight_interpolant.clone() {
                let interpolant_value = interpolant.borrow_mut().evaluate(time);
                weight *= interpolant_value;

                let end = interpolant.borrow().parameter_positions[1];
                if time > end {
                    self.take_back_fading();
                    if interpolant_value == 0.0 {
                        // faded out, disable
                        self.enabled = false;
                    }
                }
            }
        }

        self.effective_weight = weight;
        weight
    }

    /// Updates the effective time scale, honouring an active warp.
    fn update_time_scale(&mut self, time: f32) -> f32 {
        let mut time_scale = 0.0;
        if !self.paused {
            time_scale = self.time_scale;
            if let Some(interpolant) = self.time_scale_interpolant.clone() {
                let interpolant_value = interpolant.borrow_mut().evaluate(time);
                time_scale *= interpolant_value;

                let end = interpolant.borrow().parameter_positions[1];
                if time > end {
                    if time_scale == 0.0 {
                        // motion has halted, pause
                        self.paused = true;
                    } else {
                        if let Some(restore) = self.restore_time_scale {
                            time_scale = restore;
                        }
                        // warp done - apply final time scale
                        self.time_scale = time_scale;
                    }
                    self.take_back_warping();
                }
            }
        }

        self.effective_time_scale = time_scale;
        time_scale
    }

    /// Advances the local time according to the loop mode.
    fn update_time(&mut self, delta_time: f32) -> (f32, Option<ActionEventKind>) {
        let duration = self.clip.duration;
        let loop_mode = self.loop_mode;

        let mut time = self.time + delta_time;
        let mut loop_count = self.loop_count;

        let ping_pong = loop_mode == LoopPingPong;

        if delta_time == 0.0 {
            if loop_count == -1 {
                return (time, None);
            }
            return (
                if ping_pong && (loop_count & 1) == 1 {
                    duration - time
                } else {
                    time
                },
                None,
            );
        }

        let mut event = None;

        if loop_mode == LoopOnce {
            if loop_count == -1 {
                // just started
                self.loop_count = 0;
                self.set_endings(true, true, false);
            }

            if time >= duration {
                time = duration;
            } else if time < 0.0 {
                time = 0.0;
            } else {
                self.time = time;
                return (time, None);
            }

            if self.clamp_when_finished {
                self.paused = true;
            } else {
                self.enabled = false;
            }

            self.time = time;

            event = Some(ActionEventKind::Finished {
                direction: if delta_time < 0.0 { -1.0 } else { 1.0 },
            });
        } else {
            // repetitive Repeat or PingPong
            if loop_count == -1 {
                // just started
                if delta_time >= 0.0 {
                    loop_count = 0;
                    self.set_endings(true, self.repetitions == 0.0, ping_pong);
                } else {
                    // when looping in reverse direction, the initial transition
                    // through zero counts as a repetition, so leave loopCount at -1
                    self.set_endings(self.repetitions == 0.0, true, ping_pong);
                }
            }

            if time >= duration || time < 0.0 {
                // wrap around
                let loop_delta = (time / duration).floor(); // signed
                time -= duration * loop_delta;

                loop_count += loop_delta.abs() as i32;

                let pending = self.repetitions - loop_count as f32;

                if pending <= 0.0 {
                    // have to stop (switch state, clamp time, fire event)
                    if self.clamp_when_finished {
                        self.paused = true;
                    } else {
                        self.enabled = false;
                    }

                    time = if delta_time > 0.0 { duration } else { 0.0 };
                    self.time = time;

                    event = Some(ActionEventKind::Finished {
                        direction: if delta_time > 0.0 { 1.0 } else { -1.0 },
                    });
                } else {
                    // keep running
                    if pending == 1.0 {
                        // entering the last round
                        let at_start = delta_time < 0.0;
                        self.set_endings(at_start, !at_start, ping_pong);
                    } else {
                        self.set_endings(false, false, ping_pong);
                    }

                    self.loop_count = loop_count;
                    self.time = time;

                    event = Some(ActionEventKind::Loop { loop_delta });
                }
            } else {
                self.loop_count = loop_count;
                self.time = time;
            }

            if ping_pong && (loop_count & 1) == 1 {
                // invert time for the "pong round"
                return (duration - time, event);
            }
        }

        (time, event)
    }

    /// Updates the interpolant ending settings and invalidates their caches.
    fn set_endings(&mut self, at_start: bool, at_end: bool, ping_pong: bool) {
        let ending_start = self.interpolant_settings.ending_start;
        let ending_end = self.interpolant_settings.ending_end;

        if ping_pong {
            self.interpolant_settings.ending_start = ZeroSlopeEnding;
            self.interpolant_settings.ending_end = ZeroSlopeEnding;
        } else {
            // assuming for LoopOnce atStart == atEnd == true
            self.interpolant_settings.ending_start = if at_start {
                if self.zero_slope_at_start {
                    ZeroSlopeEnding
                } else {
                    ZeroCurvatureEnding
                }
            } else {
                WrapAroundEnding
            };

            self.interpolant_settings.ending_end = if at_end {
                if self.zero_slope_at_end {
                    ZeroSlopeEnding
                } else {
                    ZeroCurvatureEnding
                }
            } else {
                WrapAroundEnding
            };
        }

        // invalidate cache when endings change
        if self.interpolant_settings.ending_start != ending_start
            || self.interpolant_settings.ending_end != ending_end
        {
            for interpolant in &mut self.interpolants {
                let settings = interpolant.settings_mut();
                settings.ending_start = self.interpolant_settings.ending_start;
                settings.ending_end = self.interpolant_settings.ending_end;
                interpolant.reset_cache();
            }
        }
    }

    /// Returns the control interpolant used for weight fading, lending one if needed.
    fn ensure_weight_interpolant(
        &mut self,
        mixer: &Rc<RefCell<MixerInner>>,
    ) -> Rc<RefCell<ControlInterpolant>> {
        if let Some(interpolant) = self.weight_interpolant.clone() {
            return interpolant;
        }
        let interpolant = mixer.borrow_mut().lend_control_interpolant();
        self.weight_interpolant = Some(Rc::clone(&interpolant));
        interpolant
    }

    /// Returns the control interpolant used for time-scale warping, lending one if needed.
    fn ensure_time_scale_interpolant(
        &mut self,
        mixer: &Rc<RefCell<MixerInner>>,
    ) -> Rc<RefCell<ControlInterpolant>> {
        if let Some(interpolant) = self.time_scale_interpolant.clone() {
            return interpolant;
        }
        let interpolant = mixer.borrow_mut().lend_control_interpolant();
        self.time_scale_interpolant = Some(Rc::clone(&interpolant));
        interpolant
    }

    /// Marks the weight-fading interpolant for return to the mixer.
    fn take_back_fading(&mut self) {
        if let Some(interpolant) = self.weight_interpolant.take() {
            self.pending_take_back.push(interpolant);
        }
    }

    /// Marks the time-scale-warping interpolant for return to the mixer.
    fn take_back_warping(&mut self) {
        if let Some(interpolant) = self.time_scale_interpolant.take() {
            self.pending_take_back.push(interpolant);
        }
        self.restore_time_scale = None;
    }

    /// Schedules a weight fade.
    fn schedule_fading(&mut self, duration: f32, weight_now: f32, weight_then: f32) {
        let mixer = match self.mixer.upgrade() {
            Some(mixer) => mixer,
            None => return,
        };
        let now = mixer.borrow().time;
        let interpolant = self.ensure_weight_interpolant(&mixer);
        {
            let mut interpolant = interpolant.borrow_mut();
            interpolant.parameter_positions[0] = now;
            interpolant.sample_values[0] = weight_now;
            interpolant.parameter_positions[1] = now + duration;
            interpolant.sample_values[1] = weight_then;
        }
    }
}

/// A cheap, cloneable handle to an animation action.
///
/// Mirrors the JavaScript `AnimationAction` object: cloning a handle shares the
/// underlying state, so `action.play()` is visible to the mixer and to every
/// other clone.
#[derive(Clone)]
pub struct AnimationAction {
    /// The owning mixer (weak, breaks the reference cycle).
    mixer: Weak<RefCell<MixerInner>>,
    /// The shared action state.
    state: Rc<RefCell<ActionState>>,
}

impl std::fmt::Debug for AnimationAction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let state = self.state.borrow();
        f.debug_struct("AnimationAction")
            .field("name", &state.clip.name)
            .field("time", &state.time)
            .field("weight", &state.weight)
            .field("enabled", &state.enabled)
            .field("paused", &state.paused)
            .finish_non_exhaustive()
    }
}

impl AnimationAction {
    /// Creates a handle to `state` owned by `mixer`.
    fn new(mixer: Weak<RefCell<MixerInner>>, state: Rc<RefCell<ActionState>>) -> Self {
        Self { mixer, state }
    }

    /// Starts the playback of the animation.
    pub fn play(&mut self) -> &mut Self {
        if let Some(mixer) = self.mixer.upgrade() {
            let mut mixer = mixer.borrow_mut();
            mixer.activate_action(&self.state);
        }
        self
    }

    /// Stops the playback of the animation.
    pub fn stop(&mut self) -> &mut Self {
        if let Some(mixer) = self.mixer.upgrade() {
            let mut mixer = mixer.borrow_mut();
            mixer.deactivate_action(&self.state);
        }
        self.reset()
    }

    /// Resets the playback of the animation.
    pub fn reset(&mut self) -> &mut Self {
        let mixer = self.mixer.upgrade();
        let (weight_interpolant, time_scale_interpolant) = {
            let mut state = self.state.borrow_mut();
            state.paused = false;
            state.enabled = true;

            state.time = 0.0; // restart clip
            state.loop_count = -1; // forget previous loops
            state.start_time = None; // forget scheduling
            state.restore_time_scale = None;

            (
                state.weight_interpolant.take(),
                state.time_scale_interpolant.take(),
            )
        };

        if let Some(mixer) = mixer {
            let mut mixer = mixer.borrow_mut();
            if let Some(interpolant) = weight_interpolant {
                mixer.take_back_control_interpolant(&interpolant);
            }
            if let Some(interpolant) = time_scale_interpolant {
                mixer.take_back_control_interpolant(&interpolant);
            }
        }

        self
    }

    /// Returns `true` if the animation is running.
    #[must_use]
    pub fn is_running(&self) -> bool {
        {
            let state = self.state.borrow();
            if !state.enabled
                || state.paused
                || state.time_scale == 0.0
                || state.start_time.is_some()
            {
                return false;
            }
        }
        self.mixer
            .upgrade()
            .is_some_and(|mixer| mixer.borrow().is_active_action(&self.state))
    }

    /// Returns `true` when [`play`](AnimationAction::play) has been called.
    #[must_use]
    pub fn is_scheduled(&self) -> bool {
        self.mixer
            .upgrade()
            .is_some_and(|mixer| mixer.borrow().is_active_action(&self.state))
    }

    /// Defines the time when the animation should start.
    ///
    /// The time is compared against the global mixer time, so to start after a
    /// delay pass `mixer.time() + delay`.
    pub fn start_at(&mut self, time: f32) -> &mut Self {
        self.state.borrow_mut().start_time = Some(time);
        self
    }

    /// Configures the loop settings for this action.
    pub fn set_loop(&mut self, mode: u32, repetitions: f32) -> &mut Self {
        {
            let mut state = self.state.borrow_mut();
            state.loop_mode = mode;
            state.repetitions = repetitions;
        }
        self
    }

    /// Sets the effective weight of this action.
    pub fn set_effective_weight(&mut self, weight: f32) -> &mut Self {
        let interpolant = {
            let mut state = self.state.borrow_mut();
            state.weight = weight;
            // note: same logic as when updated at runtime
            state.effective_weight = if state.enabled { weight } else { 0.0 };
            state.weight_interpolant.take()
        };
        self.take_back_control_interpolant(interpolant);
        self
    }

    /// Returns the effective weight of this action.
    #[must_use]
    pub fn get_effective_weight(&self) -> f32 {
        self.state.borrow().effective_weight
    }

    /// Fades the animation in by increasing its weight from `0` to `1`.
    pub fn fade_in(&mut self, duration: f32) -> &mut Self {
        self.schedule_fading(duration, 0.0, 1.0);
        self
    }

    /// Fades the animation out by decreasing its weight from `1` to `0`.
    pub fn fade_out(&mut self, duration: f32) -> &mut Self {
        self.schedule_fading(duration, 1.0, 0.0);
        self
    }

    /// Causes this action to fade in and `fade_out_action` to fade out.
    pub fn cross_fade_from(
        &mut self,
        fade_out_action: &mut AnimationAction,
        duration: f32,
        warp: bool,
    ) -> &mut Self {
        fade_out_action.fade_out(duration);
        self.fade_in(duration);

        if warp {
            let fade_in_duration = self.state.borrow().clip.duration;
            let fade_out_duration = fade_out_action.state.borrow().clip.duration;

            let start_end_ratio = fade_out_duration / fade_in_duration;
            let end_start_ratio = fade_in_duration / fade_out_duration;

            let fade_out_time_scale = fade_out_action.state.borrow().time_scale;
            fade_out_action.state.borrow_mut().restore_time_scale = Some(fade_out_time_scale);

            let time_scale = self.state.borrow().time_scale;
            self.state.borrow_mut().restore_time_scale = Some(time_scale);

            fade_out_action.warp(1.0, start_end_ratio, duration);
            self.warp(end_start_ratio, 1.0, duration);
        }

        self
    }

    /// Causes this action to fade out and `fade_in_action` to fade in.
    pub fn cross_fade_to(
        &mut self,
        fade_in_action: &mut AnimationAction,
        duration: f32,
        warp: bool,
    ) -> &mut Self {
        fade_in_action.cross_fade_from(self, duration, warp);
        self
    }

    /// Stops any fading which is applied to this action.
    pub fn stop_fading(&mut self) -> &mut Self {
        let interpolant = self.state.borrow_mut().weight_interpolant.take();
        self.take_back_control_interpolant(interpolant);
        self
    }

    /// Sets the effective time scale of this action.
    pub fn set_effective_time_scale(&mut self, time_scale: f32) -> &mut Self {
        let interpolant = {
            let mut state = self.state.borrow_mut();
            state.time_scale = time_scale;
            state.effective_time_scale = if state.paused { 0.0 } else { time_scale };
            state.time_scale_interpolant.take()
        };
        self.take_back_control_interpolant(interpolant);
        self
    }

    /// Returns the effective time scale of this action.
    #[must_use]
    pub fn get_effective_time_scale(&self) -> f32 {
        self.state.borrow().effective_time_scale
    }

    /// Sets the duration for a single loop of this action.
    pub fn set_duration(&mut self, duration: f32) -> &mut Self {
        let clip_duration = self.state.borrow().clip.duration;
        let interpolant = {
            let mut state = self.state.borrow_mut();
            state.time_scale = clip_duration / duration;
            state.time_scale_interpolant.take()
        };
        self.take_back_control_interpolant(interpolant);
        self
    }

    /// Synchronizes this action with the passed other action.
    pub fn sync_with(&mut self, action: &AnimationAction) -> &mut Self {
        let (time, time_scale) = {
            let state = action.state.borrow();
            (state.time, state.time_scale)
        };
        let interpolant = {
            let mut state = self.state.borrow_mut();
            state.time = time;
            state.time_scale = time_scale;
            state.restore_time_scale = None;
            state.time_scale_interpolant.take()
        };
        self.take_back_control_interpolant(interpolant);
        self
    }

    /// Decelerates this animation's speed to `0` within `duration`.
    pub fn halt(&mut self, duration: f32) -> &mut Self {
        let effective_time_scale = self.state.borrow().effective_time_scale;
        self.warp(effective_time_scale, 0.0, duration)
    }

    /// Changes the playback speed within `duration`.
    pub fn warp(&mut self, start_time_scale: f32, end_time_scale: f32, duration: f32) -> &mut Self {
        let mixer = match self.mixer.upgrade() {
            Some(mixer) => mixer,
            None => return self,
        };
        let now = mixer.borrow().time;
        let time_scale = self.state.borrow().time_scale;
        let interpolant = self
            .state
            .borrow_mut()
            .ensure_time_scale_interpolant(&mixer);
        {
            let mut interpolant = interpolant.borrow_mut();
            interpolant.parameter_positions[0] = now;
            interpolant.parameter_positions[1] = now + duration;
            interpolant.sample_values[0] = start_time_scale / time_scale;
            interpolant.sample_values[1] = end_time_scale / time_scale;
        }
        self
    }

    /// Stops any scheduled warping which is applied to this action.
    pub fn stop_warping(&mut self) -> &mut Self {
        let interpolant = self.state.borrow_mut().time_scale_interpolant.take();
        self.take_back_control_interpolant(interpolant);
        self.state.borrow_mut().restore_time_scale = None;
        self
    }

    /// Returns the animation mixer of this animation action.
    #[must_use]
    pub fn get_mixer(&self) -> Option<AnimationMixer> {
        self.mixer.upgrade().map(|inner| AnimationMixer { inner })
    }

    /// Returns the animation clip of this animation action.
    #[must_use]
    pub fn get_clip(&self) -> AnimationClip {
        self.state.borrow().clip.clone()
    }

    /// Returns the root object of this animation action.
    #[must_use]
    pub fn get_root(&self) -> ObjectHandle {
        self.state.borrow().root
    }

    /// Returns the shared state (crate-internal).
    #[must_use]
    #[allow(dead_code, reason = "only used by the unit tests")]
    pub(crate) fn state(&self) -> &Rc<RefCell<ActionState>> {
        &self.state
    }

    /// Schedules a weight fade (internal).
    fn schedule_fading(&mut self, duration: f32, weight_now: f32, weight_then: f32) {
        self.state
            .borrow_mut()
            .schedule_fading(duration, weight_now, weight_then);
    }

    /// Returns a control interpolant to the mixer.
    fn take_back_control_interpolant(
        &mut self,
        interpolant: Option<Rc<RefCell<ControlInterpolant>>>,
    ) {
        if let (Some(mixer), Some(interpolant)) = (self.mixer.upgrade(), interpolant) {
            mixer
                .borrow_mut()
                .take_back_control_interpolant(&interpolant);
        }
    }

    /// Returns the `enabled` flag.
    #[must_use]
    pub fn enabled(&self) -> bool {
        self.state.borrow().enabled
    }

    /// Sets the `enabled` flag.
    pub fn set_enabled(&mut self, enabled: bool) -> &mut Self {
        self.state.borrow_mut().enabled = enabled;
        self
    }

    /// Returns the `paused` flag.
    #[must_use]
    pub fn paused(&self) -> bool {
        self.state.borrow().paused
    }

    /// Sets the `paused` flag.
    pub fn set_paused(&mut self, paused: bool) -> &mut Self {
        self.state.borrow_mut().paused = paused;
        self
    }

    /// Returns the weight.
    #[must_use]
    pub fn weight(&self) -> f32 {
        self.state.borrow().weight
    }

    /// Sets the weight.
    pub fn set_weight(&mut self, weight: f32) -> &mut Self {
        self.state.borrow_mut().weight = weight;
        self
    }

    /// Returns the local time.
    #[must_use]
    pub fn time(&self) -> f32 {
        self.state.borrow().time
    }

    /// Sets the local time.
    pub fn set_time(&mut self, time: f32) -> &mut Self {
        self.state.borrow_mut().time = time;
        self
    }

    /// Returns the time scale.
    #[must_use]
    pub fn time_scale(&self) -> f32 {
        self.state.borrow().time_scale
    }

    /// Sets the time scale.
    pub fn set_time_scale(&mut self, time_scale: f32) -> &mut Self {
        self.state.borrow_mut().time_scale = time_scale;
        self
    }

    /// Returns the loop mode.
    #[must_use]
    pub fn loop_mode(&self) -> u32 {
        self.state.borrow().loop_mode
    }

    /// Returns the number of repetitions.
    #[must_use]
    pub fn repetitions(&self) -> f32 {
        self.state.borrow().repetitions
    }

    /// Returns the `clamp_when_finished` flag.
    #[must_use]
    pub fn clamp_when_finished(&self) -> bool {
        self.state.borrow().clamp_when_finished
    }

    /// Sets the `clamp_when_finished` flag.
    pub fn set_clamp_when_finished(&mut self, clamp: bool) -> &mut Self {
        self.state.borrow_mut().clamp_when_finished = clamp;
        self
    }

    /// Returns the `zero_slope_at_start` flag.
    #[must_use]
    pub fn zero_slope_at_start(&self) -> bool {
        self.state.borrow().zero_slope_at_start
    }

    /// Sets the `zero_slope_at_start` flag.
    pub fn set_zero_slope_at_start(&mut self, value: bool) -> &mut Self {
        self.state.borrow_mut().zero_slope_at_start = value;
        self
    }

    /// Returns the `zero_slope_at_end` flag.
    #[must_use]
    pub fn zero_slope_at_end(&self) -> bool {
        self.state.borrow().zero_slope_at_end
    }

    /// Sets the `zero_slope_at_end` flag.
    pub fn set_zero_slope_at_end(&mut self, value: bool) -> &mut Self {
        self.state.borrow_mut().zero_slope_at_end = value;
        self
    }

    /// Returns `true` when both zero-slope flags are set.
    ///
    /// Convenience accessor for the contract's `zero_slerp` member.
    #[must_use]
    pub fn zero_slerp(&self) -> bool {
        let state = self.state.borrow();
        state.zero_slope_at_start && state.zero_slope_at_end
    }
}

// ---------------------------------------------------------------------------
// Control interpolants (weight / time-scale)
// ---------------------------------------------------------------------------

/// A two-keyframe linear interpolant used for weight fades and time-scale warps.
///
/// Port of the `LinearInterpolant(new Float32Array(2), new Float32Array(2), 1, â€¦)`
/// that `AnimationMixer._lendControlInterpolant` creates.
pub struct ControlInterpolant {
    /// The two parameter positions.
    pub parameter_positions: [f32; 2],
    /// The two sample values.
    pub sample_values: [f32; 2],
    /// The single-component result buffer.
    pub result_buffer: [f32; 1],
    /// Index into the mixer's control-interpolant region.
    pub cache_index: usize,
}

impl ControlInterpolant {
    /// Creates a control interpolant with zeroed data.
    #[must_use]
    pub fn new() -> Self {
        Self {
            parameter_positions: [0.0; 2],
            sample_values: [0.0; 2],
            result_buffer: [0.0; 1],
            cache_index: 0,
        }
    }

    /// Evaluates the linear interpolant at `time`.
    #[must_use]
    pub fn evaluate(&mut self, time: f32) -> f32 {
        let t0 = self.parameter_positions[0];
        let t1 = self.parameter_positions[1];
        let v0 = self.sample_values[0];
        let v1 = self.sample_values[1];

        let value = if t1 <= t0 {
            // Degenerate interval: the JS linear interpolant divides by
            // (t1 - t0) and yields NaN. Clamp to the first sample instead so
            // the mixer stays finite.
            v0
        } else if time <= t0 {
            // before start: copy the first sample
            v0
        } else if time >= t1 {
            // after end: copy the last sample (JS `copySampleValue_`)
            v1
        } else {
            let weight1 = (time - t0) / (t1 - t0);
            let weight0 = 1.0 - weight1;
            v0 * weight0 + v1 * weight1
        };

        self.result_buffer[0] = value;
        value
    }
}

impl Default for ControlInterpolant {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Events
// ---------------------------------------------------------------------------

/// The type of an [`AnimationEvent`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AnimationEventType {
    /// Emitted when an action finishes.
    Finished,
    /// Emitted when an action wraps around a loop.
    Loop,
}

/// An event dispatched by an [`AnimationMixer`].
#[derive(Clone, Debug)]
pub struct AnimationEvent {
    /// The type of the event.
    pub event_type: AnimationEventType,
    /// The action that generated the event.
    pub action: AnimationAction,
    /// For [`Finished`](AnimationEventType::Finished): the playback direction.
    pub direction: f32,
    /// For [`Loop`](AnimationEventType::Loop): the signed number of loops crossed.
    pub loop_delta: f32,
}

impl AnimationEvent {
    /// Creates a new event.
    fn new(
        kind: ActionEventKind,
        mixer: Weak<RefCell<MixerInner>>,
        state: Rc<RefCell<ActionState>>,
    ) -> Self {
        let action = AnimationAction::new(mixer, state);
        match kind {
            ActionEventKind::Finished { direction } => Self {
                event_type: AnimationEventType::Finished,
                action,
                direction,
                loop_delta: 0.0,
            },
            ActionEventKind::Loop { loop_delta } => Self {
                event_type: AnimationEventType::Loop,
                action,
                direction: 0.0,
                loop_delta,
            },
        }
    }

    /// Returns `true` for a `finished` event.
    #[must_use]
    pub fn is_finished(&self) -> bool {
        self.event_type == AnimationEventType::Finished
    }

    /// Returns `true` for a `loop` event.
    #[must_use]
    pub fn is_loop(&self) -> bool {
        self.event_type == AnimationEventType::Loop
    }
}

/// A listener callback registered on an [`AnimationMixer`].
pub type AnimationEventListener = Box<dyn FnMut(&AnimationEvent)>;

// ---------------------------------------------------------------------------
// MixerInner
// ---------------------------------------------------------------------------

/// Per-clip bookkeeping for the mixer's action cache.
struct ActionsForClip {
    /// Known actions, used as prototypes for binding reuse.
    known_actions: Vec<Rc<RefCell<ActionState>>>,
    /// Lookup by root identity.
    action_by_root: HashMap<u64, Rc<RefCell<ActionState>>>,
}

/// The mutable state behind [`AnimationMixer`].
struct MixerInner {
    root: ObjectHandle,
    time: f32,
    time_scale: f32,
    accu_index: usize,

    /// Active actions followed by inactive ones.
    actions: Vec<Rc<RefCell<ActionState>>>,
    n_active_actions: usize,
    actions_by_clip: HashMap<String, ActionsForClip>,

    /// Active bindings followed by inactive ones.
    bindings: Vec<Rc<RefCell<PropertyMixer>>>,
    n_active_bindings: usize,
    bindings_by_root_and_name: HashMap<u64, HashMap<String, Rc<RefCell<PropertyMixer>>>>,

    /// Active control interpolants followed by inactive ones.
    control_interpolants: Vec<Rc<RefCell<ControlInterpolant>>>,
    n_active_control_interpolants: usize,

    listeners: HashMap<AnimationEventType, Vec<(u64, AnimationEventListener)>>,
    next_listener_id: u64,

    /// Weak reference to the owning `Rc`, used to build event handles.
    self_weak: Weak<RefCell<MixerInner>>,
}

impl MixerInner {
    /// Creates the inner state for a mixer rooted at `root`.
    fn new(root: ObjectHandle) -> Self {
        Self {
            root,
            time: 0.0,
            time_scale: 1.0,
            accu_index: 0,
            actions: Vec::new(),
            n_active_actions: 0,
            actions_by_clip: HashMap::new(),
            bindings: Vec::new(),
            n_active_bindings: 0,
            bindings_by_root_and_name: HashMap::new(),
            control_interpolants: Vec::new(),
            n_active_control_interpolants: 0,
            listeners: HashMap::new(),
            next_listener_id: 0,
            self_weak: Weak::new(),
        }
    }

    /// Identity of the root object.
    fn root_key(&self) -> u64 {
        handle_key(self.root)
    }

    // -- action memory manager ------------------------------------------------

    /// Returns `true` when `action` is in the active region.
    fn is_active_action(&self, action: &Rc<RefCell<ActionState>>) -> bool {
        action
            .borrow()
            .cache_index
            .is_some_and(|index| index < self.n_active_actions)
    }

    /// Binds an action's tracks to property mixers, reusing cached bindings.
    fn bind_action(
        &mut self,
        action: &Rc<RefCell<ActionState>>,
        _prototype: Option<&Rc<RefCell<ActionState>>>,
    ) {
        let (root, root_key, tracks) = {
            let state = action.borrow();
            let tracks: Vec<(String, usize, String)> = state
                .clip
                .tracks
                .iter()
                .map(|track| {
                    (
                        track.name().to_string(),
                        track.get_value_size(),
                        track.value_type_name().to_string(),
                    )
                })
                .collect();
            (state.root, state.root_key, tracks)
        };

        let mut bindings = Vec::with_capacity(tracks.len());

        for (track_name, value_size, type_name) in tracks {
            let existing = self
                .bindings_by_root_and_name
                .get(&root_key)
                .and_then(|by_name| by_name.get(&track_name))
                .cloned();

            let binding = if let Some(binding) = existing {
                binding.borrow_mut().reference_count += 1;
                binding
            } else {
                let property_binding = PropertyBinding::create(root, &track_name);
                let binding = Rc::new(RefCell::new(PropertyMixer::new(
                    property_binding,
                    &type_name,
                    value_size,
                    root_key,
                    &track_name,
                )));
                binding.borrow_mut().reference_count = 1;
                self.add_inactive_binding(&binding, root_key, &track_name);
                binding
            };

            bindings.push(binding);
        }

        action.borrow_mut().property_bindings = bindings;
    }

    /// Activates an action (mirrors `_activateAction`).
    fn activate_action(&mut self, action: &Rc<RefCell<ActionState>>) {
        if self.is_active_action(action) {
            return;
        }

        if action.borrow().cache_index.is_none() {
            // this action has been forgotten by the cache, but the user appears
            // to be still using it -> rebind
            let (root_key, clip_uuid) = {
                let state = action.borrow();
                (state.root_key, state.clip.uuid.clone())
            };
            let prototype = self
                .actions_by_clip
                .get(&clip_uuid)
                .and_then(|actions| actions.known_actions.first().cloned());

            self.bind_action(action, prototype.as_ref());
            self.add_inactive_action(action, &clip_uuid, root_key);
        }

        let bindings = action.borrow().property_bindings.clone();

        // increment reference counts / sort out state
        for binding in &bindings {
            let was_zero = {
                let mut binding = binding.borrow_mut();
                let was_zero = binding.use_count == 0;
                binding.use_count += 1;
                if was_zero {
                    binding.save_original_state();
                }
                was_zero
            };
            if was_zero {
                self.lend_binding(binding);
            }
        }

        self.lend_action(action);
    }

    /// Deactivates an action (mirrors `_deactivateAction`).
    fn deactivate_action(&mut self, action: &Rc<RefCell<ActionState>>) {
        if !self.is_active_action(action) {
            return;
        }

        let bindings = action.borrow().property_bindings.clone();

        // decrement reference counts / sort out state
        for binding in &bindings {
            let now_zero = {
                let mut binding = binding.borrow_mut();
                binding.use_count = binding.use_count.saturating_sub(1);
                let now_zero = binding.use_count == 0;
                if now_zero {
                    binding.restore_original_state();
                }
                now_zero
            };
            if now_zero {
                self.take_back_binding(binding);
            }
        }

        self.take_back_action(action);
    }

    /// Adds an action to the inactive region (mirrors `_addInactiveAction`).
    fn add_inactive_action(
        &mut self,
        action: &Rc<RefCell<ActionState>>,
        clip_uuid: &str,
        root_key: u64,
    ) {
        match self.actions_by_clip.get_mut(clip_uuid) {
            None => {
                let mut action_by_root = HashMap::new();
                action_by_root.insert(root_key, Rc::clone(action));
                self.actions_by_clip.insert(
                    clip_uuid.to_string(),
                    ActionsForClip {
                        known_actions: vec![Rc::clone(action)],
                        action_by_root,
                    },
                );
                action.borrow_mut().by_clip_cache_index = Some(0);
            }
            Some(actions_for_clip) => {
                let by_clip_cache_index = actions_for_clip.known_actions.len();
                actions_for_clip.known_actions.push(Rc::clone(action));
                actions_for_clip
                    .action_by_root
                    .insert(root_key, Rc::clone(action));
                action.borrow_mut().by_clip_cache_index = Some(by_clip_cache_index);
            }
        }

        let cache_index = self.actions.len();
        action.borrow_mut().cache_index = Some(cache_index);
        self.actions.push(Rc::clone(action));
    }

    /// Removes an action from the inactive region (mirrors `_removeInactiveAction`).
    fn remove_inactive_action(&mut self, action: &Rc<RefCell<ActionState>>) {
        let cache_index = match action.borrow().cache_index {
            Some(index) => index,
            None => return,
        };

        let last_index = self.actions.len() - 1;
        let last_inactive_action = Rc::clone(&self.actions[last_index]);
        last_inactive_action.borrow_mut().cache_index = Some(cache_index);
        self.actions[cache_index] = Rc::clone(&last_inactive_action);
        self.actions.pop();

        action.borrow_mut().cache_index = None;

        let clip_uuid = action.borrow().clip.uuid.clone();
        let by_clip_cache_index = action.borrow().by_clip_cache_index;
        let root_key = action.borrow().root_key;

        let mut empty = false;
        if let Some(actions_for_clip) = self.actions_by_clip.get_mut(&clip_uuid) {
            if let Some(by_clip_cache_index) = by_clip_cache_index {
                let last_known_index = actions_for_clip.known_actions.len() - 1;
                let last_known_action =
                    Rc::clone(&actions_for_clip.known_actions[last_known_index]);
                last_known_action.borrow_mut().by_clip_cache_index = Some(by_clip_cache_index);
                actions_for_clip.known_actions[by_clip_cache_index] = last_known_action;
                actions_for_clip.known_actions.pop();
            }

            action.borrow_mut().by_clip_cache_index = None;

            actions_for_clip.action_by_root.remove(&root_key);
            empty = actions_for_clip.known_actions.is_empty();
        }

        if empty {
            self.actions_by_clip.remove(&clip_uuid);
        }

        self.remove_inactive_bindings_for_action(action);
    }

    /// Drops the bindings referenced by a removed action.
    fn remove_inactive_bindings_for_action(&mut self, action: &Rc<RefCell<ActionState>>) {
        let bindings = action.borrow().property_bindings.clone();

        for binding in &bindings {
            let (remove, cache_index) = {
                let mut binding = binding.borrow_mut();
                binding.reference_count = binding.reference_count.saturating_sub(1);
                (binding.reference_count == 0, binding.cache_index)
            };
            if remove {
                self.remove_inactive_binding(binding, cache_index);
            }
        }
    }

    /// Moves an action into the active region (mirrors `_lendAction`).
    fn lend_action(&mut self, action: &Rc<RefCell<ActionState>>) {
        let prev_index = match action.borrow().cache_index {
            Some(index) => index,
            None => return,
        };

        let last_active_index = self.n_active_actions;
        self.n_active_actions += 1;

        let first_inactive_action = Rc::clone(&self.actions[last_active_index]);

        action.borrow_mut().cache_index = Some(last_active_index);
        self.actions[last_active_index] = Rc::clone(action);

        first_inactive_action.borrow_mut().cache_index = Some(prev_index);
        self.actions[prev_index] = first_inactive_action;
    }

    /// Moves an action into the inactive region (mirrors `_takeBackAction`).
    fn take_back_action(&mut self, action: &Rc<RefCell<ActionState>>) {
        let prev_index = match action.borrow().cache_index {
            Some(index) => index,
            None => return,
        };

        let first_inactive_index = self.n_active_actions - 1;
        self.n_active_actions = first_inactive_index;

        let last_active_action = Rc::clone(&self.actions[first_inactive_index]);

        action.borrow_mut().cache_index = Some(first_inactive_index);
        self.actions[first_inactive_index] = Rc::clone(action);

        last_active_action.borrow_mut().cache_index = Some(prev_index);
        self.actions[prev_index] = last_active_action;
    }

    // -- binding memory manager ----------------------------------------------

    /// Adds a binding to the inactive region (mirrors `_addInactiveBinding`).
    fn add_inactive_binding(
        &mut self,
        binding: &Rc<RefCell<PropertyMixer>>,
        root_key: u64,
        track_name: &str,
    ) {
        let cache_index = self.bindings.len();
        binding.borrow_mut().cache_index = Some(cache_index);
        self.bindings.push(Rc::clone(binding));

        self.bindings_by_root_and_name
            .entry(root_key)
            .or_default()
            .insert(track_name.to_string(), Rc::clone(binding));
    }

    /// Removes a binding from the inactive region (mirrors `_removeInactiveBinding`).
    fn remove_inactive_binding(
        &mut self,
        binding: &Rc<RefCell<PropertyMixer>>,
        cache_index: Option<usize>,
    ) {
        let cache_index = match cache_index {
            Some(index) => index,
            None => return,
        };

        let last_index = self.bindings.len() - 1;
        let last_inactive_binding = Rc::clone(&self.bindings[last_index]);
        last_inactive_binding.borrow_mut().cache_index = Some(cache_index);
        self.bindings[cache_index] = Rc::clone(&last_inactive_binding);
        self.bindings.pop();

        let (root_key, path) = {
            let binding = binding.borrow();
            (binding.root_key, binding.path.clone())
        };

        let mut empty = false;
        if let Some(binding_by_name) = self.bindings_by_root_and_name.get_mut(&root_key) {
            binding_by_name.remove(&path);
            empty = binding_by_name.is_empty();
        }
        if empty {
            self.bindings_by_root_and_name.remove(&root_key);
        }
    }

    /// Moves a binding into the active region (mirrors `_lendBinding`).
    fn lend_binding(&mut self, binding: &Rc<RefCell<PropertyMixer>>) {
        let prev_index = match binding.borrow().cache_index {
            Some(index) => index,
            None => return,
        };

        let last_active_index = self.n_active_bindings;
        self.n_active_bindings += 1;

        let first_inactive_binding = Rc::clone(&self.bindings[last_active_index]);

        binding.borrow_mut().cache_index = Some(last_active_index);
        self.bindings[last_active_index] = Rc::clone(binding);

        first_inactive_binding.borrow_mut().cache_index = Some(prev_index);
        self.bindings[prev_index] = first_inactive_binding;
    }

    /// Moves a binding into the inactive region (mirrors `_takeBackBinding`).
    fn take_back_binding(&mut self, binding: &Rc<RefCell<PropertyMixer>>) {
        let prev_index = match binding.borrow().cache_index {
            Some(index) => index,
            None => return,
        };

        let first_inactive_index = self.n_active_bindings - 1;
        self.n_active_bindings = first_inactive_index;

        let last_active_binding = Rc::clone(&self.bindings[first_inactive_index]);

        binding.borrow_mut().cache_index = Some(first_inactive_index);
        self.bindings[first_inactive_index] = Rc::clone(binding);

        last_active_binding.borrow_mut().cache_index = Some(prev_index);
        self.bindings[prev_index] = last_active_binding;
    }

    // -- control interpolant memory manager ----------------------------------

    /// Lends a control interpolant (mirrors `_lendControlInterpolant`).
    fn lend_control_interpolant(&mut self) -> Rc<RefCell<ControlInterpolant>> {
        let last_active_index = self.n_active_control_interpolants;
        self.n_active_control_interpolants += 1;

        if self.control_interpolants.len() <= last_active_index {
            let interpolant = Rc::new(RefCell::new(ControlInterpolant::new()));
            interpolant.borrow_mut().cache_index = last_active_index;
            self.control_interpolants.push(Rc::clone(&interpolant));
            interpolant
        } else {
            Rc::clone(&self.control_interpolants[last_active_index])
        }
    }

    /// Returns a control interpolant (mirrors `_takeBackControlInterpolant`).
    fn take_back_control_interpolant(&mut self, interpolant: &Rc<RefCell<ControlInterpolant>>) {
        let prev_index = interpolant.borrow().cache_index;

        let first_inactive_index = self.n_active_control_interpolants - 1;
        self.n_active_control_interpolants = first_inactive_index;

        let last_active_interpolant = Rc::clone(&self.control_interpolants[first_inactive_index]);

        interpolant.borrow_mut().cache_index = first_inactive_index;
        self.control_interpolants[first_inactive_index] = Rc::clone(interpolant);

        last_active_interpolant.borrow_mut().cache_index = prev_index;
        self.control_interpolants[prev_index] = last_active_interpolant;
    }

    // -- public operations ----------------------------------------------------

    /// Returns an action for `clip`, creating and caching it when needed.
    fn clip_action(
        &mut self,
        clip: &AnimationClip,
        root_key: u64,
        clip_uuid: &str,
        blend_mode: u32,
    ) -> AnimationAction {
        let mut prototype: Option<Rc<RefCell<ActionState>>> = None;

        if let Some(actions_for_clip) = self.actions_by_clip.get(clip_uuid) {
            if let Some(existing_action) = actions_for_clip.action_by_root.get(&root_key) {
                let existing_blend_mode = existing_action.borrow().blend_mode;
                if existing_blend_mode == blend_mode {
                    return AnimationAction::new(
                        Weak::clone(&self.self_weak),
                        Rc::clone(existing_action),
                    );
                }
            }

            // we know the clip, so we don't have to parse all the bindings
            // again but can just copy
            prototype = actions_for_clip.known_actions.first().cloned();
        }

        let root = self.root;
        let state = Rc::new(RefCell::new(ActionState::new(
            clip,
            blend_mode,
            root,
            Weak::clone(&self.self_weak),
        )));

        // allocate all resources required to run it
        self.bind_action(&state, prototype.as_ref());

        // and make the action known to the memory manager
        self.add_inactive_action(&state, clip_uuid, root_key);

        AnimationAction::new(Weak::clone(&self.self_weak), state)
    }

    /// Returns an existing action for `clip`, if any.
    fn existing_action(&self, clip_uuid: &str, root_key: u64) -> Option<AnimationAction> {
        let actions_for_clip = self.actions_by_clip.get(clip_uuid)?;
        let state = actions_for_clip.action_by_root.get(&root_key)?;
        Some(AnimationAction::new(
            Weak::clone(&self.self_weak),
            Rc::clone(state),
        ))
    }

    /// Deactivates all previously scheduled actions on this mixer.
    fn stop_all_action(&mut self) {
        let n_actions = self.n_active_actions;
        for i in (0..n_actions).rev() {
            let action = Rc::clone(&self.actions[i]);
            self.deactivate_action(&action);
            self.reset_action(&action);
        }
    }

    /// Resets an action's playback state.
    fn reset_action(&mut self, action: &Rc<RefCell<ActionState>>) {
        let (weight_interpolant, time_scale_interpolant) = {
            let mut state = action.borrow_mut();
            state.paused = false;
            state.enabled = true;
            state.time = 0.0;
            state.loop_count = -1;
            state.start_time = None;
            state.restore_time_scale = None;
            (
                state.weight_interpolant.take(),
                state.time_scale_interpolant.take(),
            )
        };

        if let Some(interpolant) = weight_interpolant {
            self.take_back_control_interpolant(&interpolant);
        }
        if let Some(interpolant) = time_scale_interpolant {
            self.take_back_control_interpolant(&interpolant);
        }
    }

    /// Advances the global mixer time and updates the animation.
    fn update(&mut self, delta_time: f32) -> Vec<AnimationEvent> {
        let delta_time = delta_time * self.time_scale;

        self.time += delta_time;
        let time = self.time;
        let time_direction = delta_time.signum();

        self.accu_index ^= 1;
        let accu_index = self.accu_index;

        let n_actions = self.n_active_actions;
        let mut events = Vec::new();

        // run active actions
        for i in 0..n_actions {
            let action = Rc::clone(&self.actions[i]);
            let (event_kind, pending) = {
                let mut state = action.borrow_mut();
                let event_kind = state.update(time, delta_time, time_direction, accu_index);
                (event_kind, std::mem::take(&mut state.pending_take_back))
            };

            for interpolant in &pending {
                self.take_back_control_interpolant(interpolant);
            }

            if let Some(kind) = event_kind {
                events.push(AnimationEvent::new(
                    kind,
                    Weak::clone(&self.self_weak),
                    Rc::clone(&action),
                ));
            }
        }

        // update scene graph
        let n_bindings = self.n_active_bindings;
        for binding in self.bindings.iter().take(n_bindings) {
            binding.borrow_mut().apply(accu_index);
        }

        events
    }

    /// Sets the global mixer to a specific time and updates accordingly.
    fn set_time(&mut self, time: f32) -> Vec<AnimationEvent> {
        self.time = 0.0; // zero out time attribute for AnimationMixer object
        for action in &self.actions {
            let mut state = action.borrow_mut();
            state.time = 0.0; // zero out time attribute for all associated actions
            state.loop_count = -1; // reset previous loops
        }
        self.update(time)
    }

    /// Deallocates all memory resources for a clip.
    fn uncache_clip(&mut self, clip_uuid: &str) {
        let actions_to_remove: Vec<Rc<RefCell<ActionState>>> =
            match self.actions_by_clip.get(clip_uuid) {
                Some(actions_for_clip) => actions_for_clip.known_actions.clone(),
                None => return,
            };

        // note: just calling _removeInactiveAction would mess up the iteration
        // state and also require updating the state we can just throw away
        for action in &actions_to_remove {
            self.deactivate_action(action);

            let cache_index = action.borrow().cache_index;
            action.borrow_mut().cache_index = None;
            action.borrow_mut().by_clip_cache_index = None;

            if let Some(cache_index) = cache_index {
                let last_index = self.actions.len() - 1;
                let last_inactive_action = Rc::clone(&self.actions[last_index]);
                self.actions[cache_index] = Rc::clone(&last_inactive_action);
                last_inactive_action.borrow_mut().cache_index = Some(cache_index);
                self.actions.pop();
            }

            self.remove_inactive_bindings_for_action(action);
        }

        self.actions_by_clip.remove(clip_uuid);
    }

    /// Deallocates all memory resources for a root object.
    fn uncache_root(&mut self, root: ObjectHandle) {
        let root_key = handle_key(root);

        let clip_uuids: Vec<String> = self.actions_by_clip.keys().cloned().collect();
        for clip_uuid in clip_uuids {
            let action = self
                .actions_by_clip
                .get(&clip_uuid)
                .and_then(|actions| actions.action_by_root.get(&root_key).cloned());

            if let Some(action) = action {
                self.deactivate_action(&action);
                self.remove_inactive_action(&action);
            }
        }

        let bindings: Vec<Rc<RefCell<PropertyMixer>>> = self
            .bindings_by_root_and_name
            .get(&root_key)
            .map_or_default(|by_name| by_name.values().cloned().collect());

        for binding in bindings {
            binding.borrow_mut().restore_original_state();
            let cache_index = binding.borrow().cache_index;
            self.remove_inactive_binding(&binding, cache_index);
        }
    }

    /// Deallocates all memory resources for an action.
    fn uncache_action(&mut self, clip_uuid: &str) {
        let root_key = self.root_key();
        let action = self
            .actions_by_clip
            .get(clip_uuid)
            .and_then(|actions| actions.action_by_root.get(&root_key).cloned());

        if let Some(action) = action {
            self.deactivate_action(&action);
            self.remove_inactive_action(&action);
        }
    }

    /// Registers an event listener and returns its id.
    fn add_event_listener(
        &mut self,
        event_type: AnimationEventType,
        listener: AnimationEventListener,
    ) -> u64 {
        let id = self.next_listener_id;
        self.next_listener_id += 1;
        self.listeners
            .entry(event_type)
            .or_default()
            .push((id, listener));
        id
    }

    /// Removes a previously registered event listener.
    fn remove_event_listener(&mut self, event_type: AnimationEventType, id: u64) -> bool {
        let mut removed = false;
        let mut empty = false;
        if let Some(listeners) = self.listeners.get_mut(&event_type) {
            let before = listeners.len();
            listeners.retain(|(listener_id, _)| *listener_id != id);
            removed = listeners.len() != before;
            empty = listeners.is_empty();
        }
        if empty {
            self.listeners.remove(&event_type);
        }
        removed
    }

    /// Returns `true` when a listener with `id` is registered.
    fn has_event_listener(&self, event_type: AnimationEventType, id: u64) -> bool {
        self.listeners
            .get(&event_type)
            .is_some_and(|listeners| listeners.iter().any(|(listener_id, _)| *listener_id == id))
    }
}

// ---------------------------------------------------------------------------
// AnimationMixer
// ---------------------------------------------------------------------------

/// A player for animations on a particular object in the scene.
///
/// When multiple objects in the scene are animated independently, one
/// `AnimationMixer` may be used for each object.
///
/// ```
/// use three_animation::{AnimationClip, AnimationMixer, NumberKeyframeTrack};
///
/// let clip = AnimationClip::new("spin")
///     .with_track(NumberKeyframeTrack::new(
///         ".rotation[y]".into(),
///         vec![0.0, 1.0],
///         vec![0.0, std::f32::consts::TAU],
///     ));
/// let mut mixer = AnimationMixer::new();
/// mixer.clip_action(&clip).play();
/// mixer.update(0.5);
/// ```
#[derive(Clone)]
pub struct AnimationMixer {
    inner: Rc<RefCell<MixerInner>>,
}

impl Default for AnimationMixer {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for AnimationMixer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let inner = self.inner.borrow();
        f.debug_struct("AnimationMixer")
            .field("time", &inner.time)
            .field("time_scale", &inner.time_scale)
            .field("actions", &inner.actions.len())
            .field("bindings", &inner.bindings.len())
            .finish()
    }
}

impl AnimationMixer {
    /// Constructs a new animation mixer with a null root.
    ///
    /// Use [`with_root`](AnimationMixer::with_root) to bind the mixer to a
    /// scene-graph object.
    #[must_use]
    pub fn new() -> Self {
        Self::with_root(ObjectHandle::NULL)
    }

    /// Constructs a new animation mixer rooted at `root`.
    #[must_use]
    pub fn with_root(root: ObjectHandle) -> Self {
        let inner = Rc::new(RefCell::new(MixerInner::new(root)));
        inner.borrow_mut().self_weak = Rc::downgrade(&inner);
        Self { inner }
    }

    /// Returns an instance of [`AnimationAction`] for the passed clip.
    ///
    /// If an action fitting the clip and root parameters doesn't yet exist, it
    /// will be created by this method. Calling this method several times with
    /// the same clip and root parameters always returns the same action.
    #[must_use]
    pub fn clip_action(&mut self, clip: &AnimationClip) -> AnimationAction {
        let (root_key, clip_uuid, blend_mode) = {
            let inner = self.inner.borrow();
            (inner.root_key(), clip.uuid.clone(), clip.blend_mode)
        };
        let mut inner = self.inner.borrow_mut();
        inner.clip_action(clip, root_key, &clip_uuid, blend_mode)
    }

    /// Returns an existing animation action for the passed clip.
    #[must_use]
    pub fn existing_action(&self, clip: &AnimationClip) -> Option<AnimationAction> {
        let inner = self.inner.borrow();
        inner.existing_action(&clip.uuid, inner.root_key())
    }

    /// Deactivates all previously scheduled actions on this mixer.
    pub fn stop_all_action(&mut self) -> &mut Self {
        self.inner.borrow_mut().stop_all_action();
        self
    }

    /// Advances the global mixer time and updates the animation.
    ///
    /// This is usually done in the render loop by passing the delta time from a
    /// timer.
    pub fn update(&mut self, delta_time: f32) -> &mut Self {
        let events = self.inner.borrow_mut().update(delta_time);
        self.dispatch_events(events);
        self
    }

    /// Sets the global mixer to a specific time and updates the animation accordingly.
    ///
    /// The input parameter is scaled by [`time_scale`](AnimationMixer::time_scale).
    pub fn set_time(&mut self, time: f32) -> &mut Self {
        let events = self.inner.borrow_mut().set_time(time);
        self.dispatch_events(events);
        self
    }

    /// Returns this mixer's root object.
    #[must_use]
    pub fn get_root(&self) -> ObjectHandle {
        self.inner.borrow().root
    }

    /// Returns the global mixer time (in seconds).
    #[must_use]
    pub fn time(&self) -> f32 {
        self.inner.borrow().time
    }

    /// Returns the global time scale.
    #[must_use]
    pub fn time_scale(&self) -> f32 {
        self.inner.borrow().time_scale
    }

    /// Sets the global time scale.
    pub fn set_time_scale(&mut self, time_scale: f32) -> &mut Self {
        self.inner.borrow_mut().time_scale = time_scale;
        self
    }

    /// Deallocates all memory resources for a clip.
    ///
    /// Before using this method make sure to call
    /// [`stop`](AnimationAction::stop) for all related actions.
    pub fn uncache_clip(&mut self, clip: &AnimationClip) -> &mut Self {
        self.inner.borrow_mut().uncache_clip(&clip.uuid);
        self
    }

    /// Deallocates all memory resources for a root object.
    ///
    /// Before using this method make sure to call
    /// [`stop`](AnimationAction::stop) for all related actions or alternatively
    /// [`stop_all_action`](AnimationMixer::stop_all_action).
    pub fn uncache_root(&mut self, root: ObjectHandle) -> &mut Self {
        self.inner.borrow_mut().uncache_root(root);
        self
    }

    /// Deallocates all memory resources for an action.
    ///
    /// Before using this method make sure to call
    /// [`stop`](AnimationAction::stop) to deactivate the action.
    pub fn uncache_action(&mut self, clip: &AnimationClip) -> &mut Self {
        self.inner.borrow_mut().uncache_action(&clip.uuid);
        self
    }

    /// Total number of actions ever created (active + inactive).
    #[must_use]
    pub fn stats_actions_total(&self) -> usize {
        self.inner.borrow().actions.len()
    }

    /// Number of active actions.
    #[must_use]
    pub fn stats_actions_in_use(&self) -> usize {
        self.inner.borrow().n_active_actions
    }

    /// Total number of property bindings ever created.
    #[must_use]
    pub fn stats_bindings_total(&self) -> usize {
        self.inner.borrow().bindings.len()
    }

    /// Number of active property bindings.
    #[must_use]
    pub fn stats_bindings_in_use(&self) -> usize {
        self.inner.borrow().n_active_bindings
    }

    /// Total number of control interpolants ever lent.
    #[must_use]
    pub fn stats_control_interpolants_total(&self) -> usize {
        self.inner.borrow().control_interpolants.len()
    }

    /// Number of active control interpolants.
    #[must_use]
    pub fn stats_control_interpolants_in_use(&self) -> usize {
        self.inner.borrow().n_active_control_interpolants
    }

    /// Registers an event listener and returns its id.
    ///
    /// Use [`remove_event_listener`](AnimationMixer::remove_event_listener) to
    /// unregister.
    pub fn add_event_listener(
        &mut self,
        event_type: AnimationEventType,
        listener: AnimationEventListener,
    ) -> u64 {
        self.inner
            .borrow_mut()
            .add_event_listener(event_type, listener)
    }

    /// Removes a previously registered event listener.
    ///
    /// Returns `true` when a listener was removed.
    pub fn remove_event_listener(&mut self, event_type: AnimationEventType, id: u64) -> bool {
        self.inner
            .borrow_mut()
            .remove_event_listener(event_type, id)
    }

    /// Returns `true` when a listener with `id` is registered.
    #[must_use]
    pub fn has_event_listener(&self, event_type: AnimationEventType, id: u64) -> bool {
        self.inner.borrow().has_event_listener(event_type, id)
    }

    /// Removes all event listeners.
    pub fn clear_event_listeners(&mut self) {
        self.inner.borrow_mut().listeners.clear();
    }

    /// Dispatches events to the registered listeners.
    ///
    /// The listener map is taken out of the `RefCell` first so that callbacks may
    /// re-enter the mixer (mirroring JavaScript's synchronous dispatch).
    fn dispatch_events(&mut self, events: Vec<AnimationEvent>) {
        if events.is_empty() {
            return;
        }

        let mut listeners = std::mem::take(&mut self.inner.borrow_mut().listeners);

        for event in &events {
            if let Some(listeners) = listeners.get_mut(&event.event_type) {
                for (_, listener) in listeners.iter_mut() {
                    listener(event);
                }
            }
        }

        self.inner.borrow_mut().listeners = listeners;
    }
}

// ---------------------------------------------------------------------------
// AnimationUtils
// ---------------------------------------------------------------------------

/// A class with various methods to assist with animations.
///
/// Port of `AnimationUtils.js`. The associated functions mirror the upstream
/// static methods; the free functions are the upstream module-level helpers.
pub struct AnimationUtils;

impl AnimationUtils {
    /// Converts an array to a specific type.
    ///
    /// Rust slices are already typed, so this is a cloning conversion. Provided
    /// for API parity with the upstream helper.
    #[must_use]
    pub fn convert_array<T: Clone>(array: &[T]) -> Vec<T> {
        convert_array(array)
    }

    /// Returns `true` if the given object is a typed array.
    #[must_use]
    pub fn is_typed_array(object: &dyn std::any::Any) -> bool {
        is_typed_array(object)
    }

    /// Returns `true` if the given keyframe track settings hold Bezier tangent data.
    #[must_use]
    pub fn has_tangents(in_tangents: Option<&[f32]>, out_tangents: Option<&[f32]>) -> bool {
        has_tangents(in_tangents, out_tangents)
    }

    /// Returns an array by which times and values can be sorted.
    #[must_use]
    pub fn get_keyframe_order(times: &[f32]) -> Vec<usize> {
        get_keyframe_order(times)
    }

    /// Sorts the given array by the previously computed order via
    /// [`get_keyframe_order`](AnimationUtils::get_keyframe_order).
    #[must_use]
    pub fn sorted_array(values: &[f32], stride: usize, order: &[usize]) -> Vec<f32> {
        sorted_array(values, stride, order)
    }

    /// Used for parsing AOS keyframe formats.
    pub fn flatten_json<K: JsonKeyframe>(
        json_keys: &[K],
        times: &mut Vec<f32>,
        values: &mut Vec<f32>,
        value_property_name: &str,
    ) {
        flatten_json(json_keys, times, values, value_property_name);
    }

    /// Creates a new clip containing only the segment of the original clip
    /// between the given frames.
    #[must_use]
    pub fn subclip(
        source_clip: &AnimationClip,
        name: &str,
        start_frame: f32,
        end_frame: f32,
        fps: f32,
    ) -> AnimationClip {
        subclip(source_clip, name, start_frame, end_frame, fps)
    }

    /// Converts the keyframes of the given animation clip to an additive format.
    #[must_use]
    pub fn make_clip_additive<'a>(
        target_clip: &'a mut AnimationClip,
        reference_frame: f32,
        reference_clip: Option<&AnimationClip>,
        fps: f32,
    ) -> &'a mut AnimationClip {
        make_clip_additive(target_clip, reference_frame, reference_clip, fps)
    }
}

/// Converts an array to a `Vec` (Rust's typed-array conversion is a clone).
#[must_use]
pub fn convert_array<T: Clone>(array: &[T]) -> Vec<T> {
    array.to_vec()
}

/// Returns `true` if the given object is a contiguous numeric buffer.
#[must_use]
pub fn is_typed_array(object: &dyn std::any::Any) -> bool {
    object.is::<Vec<f32>>()
        || object.is::<Vec<f64>>()
        || object.is::<Vec<u8>>()
        || object.is::<Vec<u16>>()
        || object.is::<Vec<u32>>()
        || object.is::<Vec<i8>>()
        || object.is::<Vec<i16>>()
        || object.is::<Vec<i32>>()
}

/// Returns `true` if both tangent arrays are defined.
#[must_use]
pub fn has_tangents(in_tangents: Option<&[f32]>, out_tangents: Option<&[f32]>) -> bool {
    in_tangents.is_some() && out_tangents.is_some()
}

/// Returns an array by which times and values can be sorted.
#[must_use]
pub fn get_keyframe_order(times: &[f32]) -> Vec<usize> {
    let n = times.len();
    let mut result: Vec<usize> = (0..n).collect();
    result.sort_by(|&i, &j| {
        times[i]
            .partial_cmp(&times[j])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    result
}

/// Sorts the given array by the previously computed order via
/// [`get_keyframe_order`].
#[must_use]
pub fn sorted_array(values: &[f32], stride: usize, order: &[usize]) -> Vec<f32> {
    let n_values = values.len();
    let mut result = vec![0.0; n_values];

    let mut dst_offset = 0;
    for &i in order {
        let src_offset = i * stride;
        for j in 0..stride {
            if dst_offset >= n_values {
                return result;
            }
            result[dst_offset] = values.get(src_offset + j).copied().unwrap_or(0.0);
            dst_offset += 1;
        }
    }

    result
}

/// A single keyframe in an AOS (array-of-structures) keyframe format.
pub trait JsonKeyframe {
    /// The keyframe time in seconds.
    fn time(&self) -> f32;

    /// The value of the named property, if present.
    fn value(&self, property: &str) -> Option<JsonValue>;
}

/// A value extracted from an AOS keyframe.
#[derive(Clone, Debug, PartialEq)]
pub enum JsonValue {
    /// A single scalar.
    Scalar(f32),
    /// An array of components.
    Array(Vec<f32>),
}

/// Used for parsing AOS keyframe formats.
pub fn flatten_json<K: JsonKeyframe>(
    json_keys: &[K],
    times: &mut Vec<f32>,
    values: &mut Vec<f32>,
    value_property_name: &str,
) {
    let mut i = 1;
    let mut key = json_keys.first();

    while let Some(k) = key {
        if k.value(value_property_name).is_some() {
            break;
        }
        if i >= json_keys.len() {
            key = None;
        } else {
            key = json_keys.get(i);
            i += 1;
        }
    }

    let Some(first_key) = key else {
        return; // no data
    };

    let Some(value) = first_key.value(value_property_name) else {
        return; // no data
    };

    match value {
        JsonValue::Array(_) => {
            for k in json_keys {
                if let Some(JsonValue::Array(components)) = k.value(value_property_name) {
                    times.push(k.time());
                    values.extend_from_slice(&components);
                }
            }
        }
        JsonValue::Scalar(_) => {
            for k in json_keys {
                if let Some(JsonValue::Scalar(scalar)) = k.value(value_property_name) {
                    times.push(k.time());
                    values.push(scalar);
                }
            }
        }
    }
}

/// Creates a new clip, containing only the segment of the original clip
/// between the given frames.
#[must_use]
pub fn subclip(
    source_clip: &AnimationClip,
    name: &str,
    start_frame: f32,
    end_frame: f32,
    fps: f32,
) -> AnimationClip {
    let mut clip = source_clip.clone();
    clip.name = name.to_string();

    let mut tracks = Vec::new();

    for track in &clip.tracks {
        let value_size = track.get_value_size();

        let mut times = Vec::new();
        let mut values = Vec::new();

        for j in 0..track.times().len() {
            let frame = track.times()[j] * fps;

            if frame < start_frame || frame >= end_frame {
                continue;
            }

            times.push(track.times()[j]);

            for k in 0..value_size {
                values.push(track.values()[j * value_size + k]);
            }
        }

        if times.is_empty() {
            continue;
        }

        let mut new_track = track.clone();
        new_track.set_times(times);
        new_track.set_values(values);
        tracks.push(new_track);
    }

    clip.tracks = tracks;

    // find minimum .times value across all tracks in the trimmed clip
    let mut min_start_time = f32::INFINITY;

    for track in &clip.tracks {
        if let Some(&first) = track.times().first() {
            min_start_time = min_start_time.min(first);
        }
    }

    // shift all tracks such that clip begins at t=0
    for track in &mut clip.tracks {
        track.shift(-min_start_time);
    }

    clip.reset_duration();

    clip
}

/// Converts the keyframes of the given animation clip to an additive format.
///
/// `reference_clip` defaults to `target_clip` when `None`.
pub fn make_clip_additive<'a>(
    target_clip: &'a mut AnimationClip,
    reference_frame: f32,
    reference_clip: Option<&AnimationClip>,
    fps: f32,
) -> &'a mut AnimationClip {
    let fps = if fps <= 0.0 { DEFAULT_FPS } else { fps };

    if let Some(reference_clip) = reference_clip {
        make_clip_additive_impl(target_clip, &reference_clip.tracks, reference_frame, fps)
    } else {
        // self-referential: snapshot the reference tracks first
        let reference_tracks = target_clip.tracks.clone();
        make_clip_additive_impl(target_clip, &reference_tracks, reference_frame, fps)
    }
}

/// Returns `true` when the track uses the glTF cubic-spline interpolant.
///
/// Port of the `createInterpolant.isInterpolantFactoryMethodGLTFCubicSpline`
/// check. The Rust port currently always reports `false`: cubic-spline tracks
/// are identified by their interpolation mode, which is owned by the
/// `keyframe_track` module. When that lands, this helper should test for
/// `InterpolateMode::Cubic*` and the offsets below become active.
fn is_gltf_cubic_spline(_track: &KeyframeTrack) -> bool {
    false
}

/// Implementation of [`make_clip_additive`] over an explicit reference track list.
fn make_clip_additive_impl<'a>(
    target_clip: &'a mut AnimationClip,
    reference_tracks: &[KeyframeTrack],
    reference_frame: f32,
    fps: f32,
) -> &'a mut AnimationClip {
    let reference_time = reference_frame / fps;

    // Make each track's values relative to the values at the reference frame
    for reference_track in reference_tracks {
        let reference_track_type = reference_track.value_type_name().to_string();

        // Skip this track if it's non-numeric
        if reference_track_type == "bool" || reference_track_type == "string" {
            continue;
        }

        // Find the track in the target clip whose name and type matches the
        // reference track
        let target_index = target_clip.tracks.iter().position(|track| {
            track.name() == reference_track.name()
                && track.value_type_name() == reference_track_type
        });

        let Some(target_index) = target_index else {
            continue;
        };

        let mut reference_offset = 0;
        let reference_value_size = reference_track.get_value_size();

        if is_gltf_cubic_spline(reference_track) {
            reference_offset = reference_value_size / 3;
        }

        let mut target_offset = 0;
        let target_value_size = target_clip.tracks[target_index].get_value_size();

        if is_gltf_cubic_spline(&target_clip.tracks[target_index]) {
            // Cubic spline tracks store an in-tangent, the value and an
            // out-tangent per keyframe. Subtracting a constant does not change
            // the tangents of numeric tracks, but removing a rotation from
            // quaternion tracks has to rotate the tangents as well.
            target_offset = target_value_size / 3;
        }

        let last_index = reference_track.times().len().saturating_sub(1);

        // Find the value to subtract out of the track
        let mut reference_value: Vec<f32> = if reference_time <= reference_track.times()[0] {
            // Reference frame is earlier than the first keyframe, so just use
            // the first keyframe
            let start_index = reference_offset;
            let end_index = reference_value_size - reference_offset;
            reference_track.values()[start_index..end_index].to_vec()
        } else if reference_time >= reference_track.times()[last_index] {
            // Reference frame is after the last keyframe, so just use the last
            // keyframe
            let start_index = last_index * reference_value_size + reference_offset;
            let end_index = start_index + reference_value_size - reference_offset;
            reference_track.values()[start_index..end_index].to_vec()
        } else {
            // Interpolate to the reference value
            let mut interpolant = reference_track.create_interpolant();
            interpolant.evaluate(reference_time).to_vec()
        };

        // Conjugate the quaternion
        if reference_track_type == "quaternion" {
            let quaternion = Quaternion::from_array(&reference_value)
                .normalize()
                .conjugate();
            let array = quaternion.to_array();
            reference_value.copy_from_slice(&array);
        }

        // Subtract the reference value from all of the track values
        let num_times = target_clip.tracks[target_index].times().len();
        for j in 0..num_times {
            if reference_track_type == "quaternion" {
                for k in (0..target_value_size).step_by(4) {
                    let offset = j * target_value_size + k;
                    let track = &mut target_clip.tracks[target_index];
                    let values = track.values_mut();
                    let mut current = [0.0f32; 4];
                    current.copy_from_slice(&values[offset..(offset + 4)]);
                    multiply_quaternions_flat(values, offset, &reference_value, 0, &current, 0);
                }
            } else {
                let value_start = j * target_value_size + target_offset;
                let value_end = target_value_size - target_offset * 2;

                let track = &mut target_clip.tracks[target_index];
                let values = track.values_mut();
                for k in 0..value_end {
                    let index = value_start + k;
                    if let Some(value) = values.get_mut(index) {
                        *value -= reference_value.get(k).copied().unwrap_or(0.0);
                    }
                }
            }
        }
    }

    target_clip.blend_mode = AdditiveAnimationBlendMode;

    target_clip
}

/// Returns the identity of an object handle as a `u64` cache key.
#[must_use]
pub fn handle_key(handle: ObjectHandle) -> u64 {
    let raw = handle.get();
    ((raw.index as u64) << 32) | (raw.generation as u64)
}

#[cfg(test)]
mod tests {
    // Test assertions intentionally use `assert!(x.is_empty())` for readability.
    #![allow(clippy::assert_is_empty, reason = "readability of the assertions")]

    use super::*;
    use three_core::constants::NormalAnimationBlendMode;
    use three_core::handle::Handle;

    fn obj(i: u32) -> ObjectHandle {
        ObjectHandle::from_handle(Handle::new(i, 0))
    }

    /// A minimal number track used by the mixer tests.
    fn number_track(name: &str, times: Vec<f32>, values: Vec<f32>) -> KeyframeTrack {
        KeyframeTrack::Number(crate::NumberKeyframeTrack::new(
            name.to_string(),
            times,
            values,
        ))
    }

    /// A minimal quaternion track used by the mixer tests.
    fn quaternion_track(name: &str, times: Vec<f32>, values: Vec<f32>) -> KeyframeTrack {
        KeyframeTrack::Quaternion(crate::QuaternionKeyframeTrack::new(
            name.to_string(),
            times,
            values,
        ))
    }

    /// A minimal number clip used by the mixer tests.
    fn number_clip(name: &str, times: &[f32], values: &[f32]) -> AnimationClip {
        AnimationClip::new(name).with_track(number_track(
            ".position[x]",
            times.to_vec(),
            values.to_vec(),
        ))
    }

    // -----------------------------------------------------------------------
    // slerp_flat / multiply_quaternions_flat
    // -----------------------------------------------------------------------

    #[test]
    fn slerp_flat_identity_when_equal() {
        let mut dst = [0.0f32; 4];
        let src = [1.0f32, 2.0, 3.0, 4.0];
        slerp_flat(&mut dst, 0, &src, 0, &src, 0, 0.5);
        assert_eq!(dst, [1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn slerp_flat_endpoints() {
        // 90 degree rotation about Z: identity -> (0,0,sin45,cos45)
        let a = [0.0f32, 0.0, 0.0, 1.0];
        let b = [0.0f32, 0.0, 2.0f32.sqrt() / 2.0, 2.0f32.sqrt() / 2.0];

        let mut dst = [0.0f32; 4];
        slerp_flat(&mut dst, 0, &a, 0, &b, 0, 0.0);
        assert!((dst[0] - a[0]).abs() < 1e-6);
        assert!((dst[3] - a[3]).abs() < 1e-6);

        slerp_flat(&mut dst, 0, &a, 0, &b, 0, 1.0);
        assert!((dst[2] - b[2]).abs() < 1e-6);
        assert!((dst[3] - b[3]).abs() < 1e-6);
    }

    #[test]
    fn slerp_flat_midpoint_is_normalized() {
        let a = [1.0f32, 0.0, 0.0, 0.0];
        let b = [0.0f32, 1.0, 0.0, 0.0];
        let mut dst = [0.0f32; 4];
        slerp_flat(&mut dst, 0, &a, 0, &b, 0, 0.5);
        let length = (dst[0] * dst[0] + dst[1] * dst[1] + dst[2] * dst[2] + dst[3] * dst[3]).sqrt();
        assert!((length - 1.0).abs() < 1e-5, "length = {length}");
        assert!((dst[0] - dst[1]).abs() < 1e-6);
    }

    #[test]
    fn slerp_flat_antipodal_flips_sign() {
        let a = [1.0f32, 0.0, 0.0, 0.0];
        let b = [-1.0f32, 0.0, 0.0, 0.0];
        let mut dst = [0.0f32; 4];
        slerp_flat(&mut dst, 0, &a, 0, &b, 0, 0.5);
        // dot < 0 -> b is negated, so the result is close to `a`
        assert!(dst[0] > 0.99);
    }

    #[test]
    fn multiply_quaternions_flat_identity() {
        let q = [0.25f32, -0.5, 0.75, 0.3];
        let mut dst = [0.0f32; 4];
        multiply_quaternions_flat(&mut dst, 0, &q, 0, &[0.0, 0.0, 0.0, 1.0], 0);
        for i in 0..4 {
            assert!((dst[i] - q[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn multiply_quaternions_flat_matches_hard_coded_product() {
        let a = [0.1f32, 0.2, 0.3, 0.9];
        let b = [-0.4f32, 0.5, 0.6, 0.7];
        let mut dst = [0.0f32; 4];
        multiply_quaternions_flat(&mut dst, 0, &a, 0, &b, 0);

        // Hand-computed a * b (Three.js quaternion multiplication order).
        let expected = [-0.32f32, 0.41, 0.88, 0.39];
        for i in 0..4 {
            assert!((dst[i] - expected[i]).abs() < 1e-5, "component {i}");
        }
    }

    // -----------------------------------------------------------------------
    // PropertyMixer
    // -----------------------------------------------------------------------

    #[test]
    fn property_mixer_new_numeric_layout() {
        let binding = PropertyBinding::create(obj(1), ".position[x]");
        let mixer = PropertyMixer::new(binding, "number", 1, handle_key(obj(1)), ".position[x]");
        assert_eq!(mixer.value_size, 1);
        assert_eq!(mixer.buffer.len(), 5);
        assert!(!mixer.is_discrete);
        assert_eq!(mixer.cumulative_weight, 0.0);
        assert_eq!(mixer.use_count, 0);
        assert_eq!(mixer.reference_count, 0);
    }

    #[test]
    fn property_mixer_new_quaternion_layout() {
        let binding = PropertyBinding::create(obj(1), ".quaternion");
        let mixer = PropertyMixer::new(binding, "quaternion", 4, handle_key(obj(1)), ".quaternion");
        assert_eq!(mixer.buffer.len(), 4 * 6);
        assert_eq!(mixer.work_index, Some(5));
    }

    #[test]
    fn property_mixer_new_discrete_layout() {
        let binding = PropertyBinding::create(obj(1), ".visible");
        let mixer = PropertyMixer::new(binding, "bool", 1, handle_key(obj(1)), ".visible");
        assert!(mixer.is_discrete);
        assert_eq!(mixer.discrete_buffer.len(), 5);
        assert!(mixer.buffer.is_empty());
    }

    #[test]
    fn property_mixer_accumulate_first_weight_copies() {
        let binding = PropertyBinding::create(obj(1), ".position[x]");
        let mut mixer =
            PropertyMixer::new(binding, "number", 1, handle_key(obj(1)), ".position[x]");
        mixer.buffer[0] = 3.0;
        mixer.accumulate(0, 0.5);
        assert_eq!(mixer.buffer[1], 3.0);
        assert_eq!(mixer.cumulative_weight, 0.5);
    }

    #[test]
    fn property_mixer_accumulate_blends_weights() {
        let binding = PropertyBinding::create(obj(1), ".position[x]");
        let mut mixer =
            PropertyMixer::new(binding, "number", 1, handle_key(obj(1)), ".position[x]");

        mixer.buffer[0] = 10.0;
        mixer.accumulate(0, 1.0);
        assert_eq!(mixer.buffer[1], 10.0);

        mixer.buffer[0] = 20.0;
        mixer.accumulate(0, 1.0);
        // mix = 1 / 2 -> 10 * 0.5 + 20 * 0.5
        assert!((mixer.buffer[1] - 15.0).abs() < 1e-5);
        assert_eq!(mixer.cumulative_weight, 2.0);
    }

    #[test]
    fn property_mixer_apply_restores_original_when_weight_below_one() {
        let binding = PropertyBinding::create(obj(1), ".position[x]");
        let mut mixer =
            PropertyMixer::new(binding, "number", 1, handle_key(obj(1)), ".position[x]");

        // original = 7
        mixer.buffer[3] = 7.0;
        // accu0 = 10, cumulative weight 0.5
        mixer.buffer[1] = 10.0;
        mixer.cumulative_weight = 0.5;

        mixer.apply(0);
        // accu0 := accu0 * (1 - t) + orig * t with t = 1 - 0.5 = 0.5
        //          = 10 * 0.5 + 7 * 0.5 = 8.5
        assert!((mixer.buffer[1] - 8.5).abs() < 1e-5);
        assert_eq!(mixer.cumulative_weight, 0.0);
    }

    #[test]
    fn property_mixer_apply_no_change_when_accu_matches() {
        let binding = PropertyBinding::create(obj(1), ".position[x]");
        let mut mixer =
            PropertyMixer::new(binding, "number", 1, handle_key(obj(1)), ".position[x]");
        mixer.buffer[1] = 5.0;
        mixer.buffer[2] = 5.0;
        // full weight: no blending against the original state
        mixer.cumulative_weight = 1.0;
        mixer.apply(0);
        assert_eq!(mixer.buffer[1], 5.0);
    }

    #[test]
    fn property_mixer_accumulate_additive_numeric() {
        let binding = PropertyBinding::create(obj(1), ".position[x]");
        let mut mixer =
            PropertyMixer::new(binding, "number", 1, handle_key(obj(1)), ".position[x]");

        mixer.buffer[0] = 2.0;
        mixer.accumulate_additive(0.5);
        // identity is 0 -> add = 0 + 2 * 0.5 = 1
        assert!((mixer.buffer[4] - 1.0).abs() < 1e-5);
        assert_eq!(mixer.cumulative_weight_additive, 0.5);

        mixer.buffer[0] = 4.0;
        mixer.accumulate_additive(0.5);
        assert!((mixer.buffer[4] - 3.0).abs() < 1e-5);
    }

    #[test]
    fn property_mixer_accumulate_additive_quaternion_identity() {
        let binding = PropertyBinding::create(obj(1), ".quaternion");
        let mut mixer =
            PropertyMixer::new(binding, "quaternion", 4, handle_key(obj(1)), ".quaternion");
        mixer.buffer[0..4].copy_from_slice(&[0.0, 0.0, 0.0, 1.0]);
        mixer.accumulate_additive(1.0);
        // identity quaternion is (0,0,0,1)
        assert!((mixer.buffer[16] - 0.0).abs() < 1e-5);
        assert!((mixer.buffer[19] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn property_mixer_save_and_restore_original_state() {
        let binding = PropertyBinding::create(obj(1), ".position[x]");
        let mut mixer =
            PropertyMixer::new(binding, "number", 1, handle_key(obj(1)), ".position[x]");
        // `save_original_state` reads the bound property into the `orig` region
        // and then copies `orig` into both accus.
        mixer.save_original_state();
        assert_eq!(mixer.buffer[1], mixer.buffer[3]);
        assert_eq!(mixer.buffer[2], mixer.buffer[3]);
        assert_eq!(mixer.cumulative_weight, 0.0);
        assert_eq!(mixer.cumulative_weight_additive, 0.0);
    }

    #[test]
    fn property_mixer_discrete_select() {
        let binding = PropertyBinding::create(obj(1), ".visible");
        let mut mixer = PropertyMixer::new(binding, "bool", 1, handle_key(obj(1)), ".visible");
        mixer.discrete_buffer[0] = MixerValue::Boolean(true);
        mixer.accumulate(0, 1.0);
        assert_eq!(mixer.discrete_buffer[1], MixerValue::Boolean(true));
    }

    #[test]
    fn property_mixer_slerp_in_place() {
        let binding = PropertyBinding::create(obj(1), ".quaternion");
        let mut mixer =
            PropertyMixer::new(binding, "quaternion", 4, handle_key(obj(1)), ".quaternion");
        // accu0 = identity, incoming = 90deg about Z
        mixer.buffer[4..8].copy_from_slice(&[0.0, 0.0, 0.0, 1.0]);
        mixer.buffer[0..4].copy_from_slice(&[0.0, 0.0, 2.0f32.sqrt() / 2.0, 2.0f32.sqrt() / 2.0]);
        mixer.accumulate(0, 1.0);
        // cumulative weight was 0 -> copy, so accu0 == incoming
        assert!((mixer.buffer[6] - 2.0f32.sqrt() / 2.0).abs() < 1e-6);
    }

    // -----------------------------------------------------------------------
    // AnimationMixer
    // -----------------------------------------------------------------------

    #[test]
    fn mixer_new_defaults() {
        let mixer = AnimationMixer::new();
        assert_eq!(mixer.time(), 0.0);
        assert_eq!(mixer.time_scale(), 1.0);
        assert_eq!(mixer.stats_actions_total(), 0);
        assert_eq!(mixer.stats_actions_in_use(), 0);
        assert_eq!(mixer.stats_bindings_total(), 0);
        assert_eq!(mixer.stats_bindings_in_use(), 0);
        assert_eq!(mixer.stats_control_interpolants_total(), 0);
        assert_eq!(mixer.stats_control_interpolants_in_use(), 0);
        assert!(
            mixer
                .existing_action(&number_clip("a", &[0.0], &[0.0]))
                .is_none()
        );
    }

    #[test]
    fn mixer_clip_defaults_to_normal_blend_mode() {
        let clip = number_clip("walk", &[0.0, 1.0], &[0.0, 1.0]);
        assert_eq!(clip.blend_mode, NormalAnimationBlendMode);
    }

    #[test]
    fn mixer_with_root() {
        let mixer = AnimationMixer::with_root(obj(7));
        assert_eq!(mixer.get_root(), obj(7));
    }

    #[test]
    fn mixer_clip_action_caches_by_clip_uuid() {
        let mut mixer = AnimationMixer::new();
        let clip = number_clip("walk", &[0.0, 1.0], &[0.0, 1.0]);

        let a = mixer.clip_action(&clip);
        let b = mixer.clip_action(&clip);

        assert!(Rc::ptr_eq(a.state(), b.state()));
        assert_eq!(mixer.stats_actions_total(), 1);

        let existing = mixer.existing_action(&clip).expect("action");
        assert!(Rc::ptr_eq(a.state(), existing.state()));
    }

    #[test]
    fn mixer_existing_action_before_creation() {
        let mixer = AnimationMixer::new();
        let clip = number_clip("walk", &[0.0, 1.0], &[0.0, 1.0]);
        assert!(mixer.existing_action(&clip).is_none());
    }

    #[test]
    fn mixer_clip_action_distinct_clips_are_distinct() {
        let mut mixer = AnimationMixer::new();
        let a = number_clip("a", &[0.0, 1.0], &[0.0, 1.0]);
        let b = number_clip("b", &[0.0, 1.0], &[0.0, 1.0]);

        let action_a = mixer.clip_action(&a);
        let action_b = mixer.clip_action(&b);
        assert!(!Rc::ptr_eq(action_a.state(), action_b.state()));
        assert_eq!(mixer.stats_actions_total(), 2);
    }

    #[test]
    fn mixer_stop_all_action() {
        let mut mixer = AnimationMixer::new();
        let clip = number_clip("walk", &[0.0, 1.0], &[0.0, 1.0]);

        let mut action = mixer.clip_action(&clip);
        action.play();
        assert_eq!(mixer.stats_actions_in_use(), 1);
        assert!(action.is_scheduled());

        mixer.stop_all_action();
        assert_eq!(mixer.stats_actions_in_use(), 0);
        assert!(!action.is_scheduled());
        // stop() resets the action
        assert_eq!(action.time(), 0.0);
        assert!(action.enabled());
    }

    #[test]
    fn mixer_update_advances_time() {
        let mut mixer = AnimationMixer::new();
        let clip = number_clip("walk", &[0.0, 1.0], &[0.0, 1.0]);
        let mut action = mixer.clip_action(&clip);
        action.play();

        mixer.update(0.5);
        assert!((mixer.time() - 0.5).abs() < 1e-6);
        assert!((action.time() - 0.5).abs() < 1e-6);

        mixer.update(0.25);
        assert!((mixer.time() - 0.75).abs() < 1e-6);
        assert!((action.time() - 0.75).abs() < 1e-6);
    }

    #[test]
    fn mixer_update_without_actions() {
        let mut mixer = AnimationMixer::new();
        mixer.update(1.0);
        assert_eq!(mixer.time(), 1.0);
        assert_eq!(mixer.stats_actions_in_use(), 0);
    }

    #[test]
    fn mixer_time_scale() {
        let mut mixer = AnimationMixer::new();
        // a two-second clip so that one second of playback does not wrap
        let clip = number_clip("walk", &[0.0, 2.0], &[0.0, 1.0]);
        let mut action = mixer.clip_action(&clip);
        action.play();

        mixer.set_time_scale(2.0);
        mixer.update(0.5);
        assert_eq!(mixer.time(), 1.0);
        assert_eq!(action.time(), 1.0);

        // time_scale 0 pauses everything
        mixer.set_time_scale(0.0);
        mixer.update(1.0);
        assert_eq!(mixer.time(), 1.0);
        assert_eq!(action.time(), 1.0);
    }

    #[test]
    fn mixer_set_time() {
        let mut mixer = AnimationMixer::new();
        let clip = number_clip("walk", &[0.0, 1.0], &[0.0, 1.0]);
        let mut action = mixer.clip_action(&clip);
        action.play();

        mixer.update(0.5);
        assert!((action.time() - 0.5).abs() < 1e-6);

        mixer.set_time(0.25);
        assert!((mixer.time() - 0.25).abs() < 1e-6);
        assert!((action.time() - 0.25).abs() < 1e-6);
    }

    #[test]
    fn mixer_uncache_clip() {
        let mut mixer = AnimationMixer::new();
        let clip = number_clip("walk", &[0.0, 1.0], &[0.0, 1.0]);

        let mut action = mixer.clip_action(&clip);
        action.play();
        assert_eq!(mixer.stats_actions_total(), 1);

        mixer.stop_all_action();
        mixer.uncache_clip(&clip);

        assert_eq!(mixer.stats_actions_total(), 0);
        assert!(mixer.existing_action(&clip).is_none());
        assert_eq!(mixer.stats_bindings_total(), 0);
    }

    #[test]
    fn mixer_uncache_action() {
        let mut mixer = AnimationMixer::new();
        let clip = number_clip("walk", &[0.0, 1.0], &[0.0, 1.0]);

        let mut action = mixer.clip_action(&clip);
        action.play();
        mixer.stop_all_action();

        mixer.uncache_action(&clip);
        assert_eq!(mixer.stats_actions_total(), 0);
        assert!(mixer.existing_action(&clip).is_none());
    }

    #[test]
    fn mixer_uncache_root() {
        let mut mixer = AnimationMixer::with_root(obj(3));
        let clip = number_clip("walk", &[0.0, 1.0], &[0.0, 1.0]);

        let mut action = mixer.clip_action(&clip);
        action.play();
        mixer.stop_all_action();

        mixer.uncache_root(obj(3));
        assert_eq!(mixer.stats_actions_total(), 0);
        assert_eq!(mixer.stats_bindings_total(), 0);
    }

    #[test]
    fn mixer_multiple_actions_weight() {
        let mut mixer = AnimationMixer::new();
        let clip_a = number_clip("a", &[0.0, 1.0], &[0.0, 1.0]);
        let clip_b = number_clip("b", &[0.0, 1.0], &[0.0, 1.0]);

        let mut action_a = mixer.clip_action(&clip_a);
        let mut action_b = mixer.clip_action(&clip_b);

        action_a.play();
        action_b.play();

        assert_eq!(mixer.stats_actions_in_use(), 2);

        action_a.set_effective_weight(0.25);
        action_b.set_effective_weight(0.75);
        assert!((action_a.get_effective_weight() - 0.25).abs() < 1e-6);
        assert!((action_b.get_effective_weight() - 0.75).abs() < 1e-6);

        mixer.update(0.5);
        assert_eq!(mixer.stats_actions_in_use(), 2);
        assert!((action_a.time() - 0.5).abs() < 1e-6);
        assert!((action_b.time() - 0.5).abs() < 1e-6);
    }

    #[test]
    fn mixer_action_play_pause_stop_reset() {
        let mut mixer = AnimationMixer::new();
        let clip = number_clip("walk", &[0.0, 1.0], &[0.0, 1.0]);
        let mut action = mixer.clip_action(&clip);

        assert!(!action.is_running());
        action.play();
        assert!(action.is_scheduled());
        assert!(action.is_running());

        action.set_paused(true);
        assert!(!action.is_running());
        action.set_paused(false);
        assert!(action.is_running());

        action.stop();
        assert!(!action.is_scheduled());
        assert_eq!(action.time(), 0.0);
        assert!(action.enabled());
    }

    #[test]
    fn mixer_action_set_loop_once() {
        let mut mixer = AnimationMixer::new();
        let clip = number_clip("walk", &[0.0, 1.0], &[0.0, 1.0]);
        let mut action = mixer.clip_action(&clip);
        action.set_loop(LoopOnce, 1.0);
        action.play();

        mixer.update(2.0);
        // LoopOnce clamps at the duration and disables the action
        assert!((action.time() - 1.0).abs() < 1e-6);
        assert!(!action.enabled());
    }

    #[test]
    fn mixer_action_clamp_when_finished() {
        let mut mixer = AnimationMixer::new();
        let clip = number_clip("walk", &[0.0, 1.0], &[0.0, 1.0]);
        let mut action = mixer.clip_action(&clip);
        action.set_loop(LoopOnce, 1.0);
        action.set_clamp_when_finished(true);
        action.play();

        mixer.update(2.0);
        assert!((action.time() - 1.0).abs() < 1e-6);
        assert!(action.paused());
        assert!(action.enabled());
    }

    #[test]
    fn mixer_action_set_duration() {
        let mut mixer = AnimationMixer::new();
        let clip = number_clip("walk", &[0.0, 1.0], &[0.0, 1.0]);
        let mut action = mixer.clip_action(&clip);
        action.set_duration(2.0);
        assert!((action.time_scale() - 0.5).abs() < 1e-6);
    }

    #[test]
    fn mixer_action_sync_with() {
        let mut mixer = AnimationMixer::new();
        let clip_a = number_clip("a", &[0.0, 1.0], &[0.0, 1.0]);
        let clip_b = number_clip("b", &[0.0, 1.0], &[0.0, 1.0]);

        let mut action_a = mixer.clip_action(&clip_a);
        let mut action_b = mixer.clip_action(&clip_b);
        action_a.play();
        action_b.play();

        mixer.update(0.4);
        action_a.set_time_scale(2.0);
        action_b.sync_with(&action_a);
        assert!((action_b.time() - action_a.time()).abs() < 1e-6);
        assert!((action_b.time_scale() - 2.0).abs() < 1e-6);
    }

    #[test]
    fn mixer_action_fade_in_out() {
        let mut mixer = AnimationMixer::new();
        let clip = number_clip("walk", &[0.0, 1.0], &[0.0, 1.0]);
        let mut action = mixer.clip_action(&clip);
        action.play();

        action.fade_in(1.0);
        assert_eq!(mixer.stats_control_interpolants_in_use(), 1);

        mixer.update(0.5);
        assert!((action.get_effective_weight() - 0.5).abs() < 1e-4);

        mixer.update(0.6);
        assert!((action.get_effective_weight() - 1.0).abs() < 1e-4);
        // fade finished -> interpolant returned
        assert_eq!(mixer.stats_control_interpolants_in_use(), 0);

        action.fade_out(1.0);
        mixer.update(1.1);
        assert!(!action.enabled());
    }

    #[test]
    fn mixer_action_warp_and_halt() {
        let mut mixer = AnimationMixer::new();
        let clip = number_clip("walk", &[0.0, 1.0], &[0.0, 1.0]);
        let mut action = mixer.clip_action(&clip);
        action.play();

        action.warp(1.0, 0.0, 1.0);
        assert_eq!(mixer.stats_control_interpolants_in_use(), 1);
        mixer.update(1.5);
        assert!(action.paused());
        assert_eq!(mixer.stats_control_interpolants_in_use(), 0);
    }

    #[test]
    fn mixer_action_start_at() {
        let mut mixer = AnimationMixer::new();
        let clip = number_clip("walk", &[0.0, 1.0], &[0.0, 1.0]);
        let mut action = mixer.clip_action(&clip);
        action.start_at(1.0);
        action.play();

        mixer.update(0.5);
        assert_eq!(action.time(), 0.0);

        mixer.update(0.5);
        assert!((action.time() - 0.0).abs() < 1e-6);

        mixer.update(0.5);
        assert!((action.time() - 0.5).abs() < 1e-6);
    }

    #[test]
    fn mixer_action_events() {
        let mut mixer = AnimationMixer::new();
        let clip = number_clip("walk", &[0.0, 1.0], &[0.0, 1.0]);
        let mut action = mixer.clip_action(&clip);
        action.set_loop(LoopOnce, 1.0);
        action.play();

        let finished = Rc::new(RefCell::new(Vec::new()));
        let sink = Rc::clone(&finished);
        let id = mixer.add_event_listener(
            AnimationEventType::Finished,
            Box::new(move |event| {
                sink.borrow_mut().push(event.direction);
            }),
        );
        assert!(mixer.has_event_listener(AnimationEventType::Finished, id));

        mixer.update(2.0);
        assert_eq!(*finished.borrow(), vec![1.0]);

        assert!(mixer.remove_event_listener(AnimationEventType::Finished, id));
        assert!(!mixer.has_event_listener(AnimationEventType::Finished, id));
    }

    #[test]
    fn mixer_loop_event() {
        let mut mixer = AnimationMixer::new();
        let clip = number_clip("walk", &[0.0, 1.0], &[0.0, 1.0]);
        let mut action = mixer.clip_action(&clip);
        action.play();

        let loops = Rc::new(RefCell::new(Vec::new()));
        let sink = Rc::clone(&loops);
        let _listener_id = mixer.add_event_listener(
            AnimationEventType::Loop,
            Box::new(move |event| {
                sink.borrow_mut().push(event.loop_delta);
            }),
        );

        mixer.update(2.5);
        let observed = loops.borrow().clone();
        assert!(!observed.is_empty());
        assert!(observed.iter().all(|d| *d > 0.0));
    }

    #[test]
    fn mixer_action_getters() {
        let mut mixer = AnimationMixer::new();
        let clip = number_clip("walk", &[0.0, 1.0], &[0.0, 1.0]);
        let action = mixer.clip_action(&clip);

        assert_eq!(action.get_clip().name, "walk");
        assert_eq!(action.get_root(), ObjectHandle::NULL);
        assert!(action.get_mixer().is_some());
        assert_eq!(action.loop_mode(), LoopRepeat);
        assert_eq!(action.repetitions(), f32::INFINITY);
        assert!(!action.clamp_when_finished());
        assert!(action.zero_slerp());
        assert_eq!(action.weight(), 1.0);
        assert_eq!(action.time_scale(), 1.0);
        assert!(action.enabled());
        assert!(!action.paused());
    }

    #[test]
    fn mixer_action_debug() {
        let mut mixer = AnimationMixer::new();
        let clip = number_clip("walk", &[0.0, 1.0], &[0.0, 1.0]);
        let action = mixer.clip_action(&clip);
        let debug = format!("{action:?}");
        assert!(debug.contains("AnimationAction"));
        assert!(debug.contains("walk"));
    }

    #[test]
    fn mixer_debug() {
        let mixer = AnimationMixer::new();
        let debug = format!("{mixer:?}");
        assert!(debug.contains("AnimationMixer"));
    }

    #[test]
    fn mixer_clone_shares_state() {
        let mut mixer = AnimationMixer::new();
        let clip = number_clip("walk", &[0.0, 1.0], &[0.0, 1.0]);
        let mut action = mixer.clip_action(&clip);
        action.play();

        let mut clone = mixer.clone();
        clone.update(0.5);
        assert!((mixer.time() - 0.5).abs() < 1e-6);
        assert!((action.time() - 0.5).abs() < 1e-6);
    }

    #[test]
    fn mixer_default() {
        let mixer = AnimationMixer::default();
        assert_eq!(mixer.time(), 0.0);
    }

    #[test]
    fn control_interpolant_evaluate() {
        let mut interpolant = ControlInterpolant::new();
        interpolant.parameter_positions = [0.0, 1.0];
        interpolant.sample_values = [10.0, 20.0];
        assert!((interpolant.evaluate(0.0) - 10.0).abs() < 1e-6);
        assert!((interpolant.evaluate(0.5) - 15.0).abs() < 1e-6);
        assert!((interpolant.evaluate(1.0) - 20.0).abs() < 1e-6);
        assert_eq!(interpolant.result_buffer[0], 20.0);
    }

    #[test]
    fn control_interpolant_degenerate_interval() {
        let mut interpolant = ControlInterpolant::new();
        interpolant.parameter_positions = [1.0, 1.0];
        interpolant.sample_values = [10.0, 20.0];
        assert_eq!(interpolant.evaluate(1.0), 10.0);
    }

    // -----------------------------------------------------------------------
    // AnimationUtils
    // -----------------------------------------------------------------------

    #[test]
    fn animation_utils_get_keyframe_order() {
        let times = [1.0f32, 0.0, 2.0, 0.5];
        let order = get_keyframe_order(&times);
        assert_eq!(order, vec![1, 3, 0, 2]);
    }

    #[test]
    fn animation_utils_get_keyframe_order_empty() {
        assert!(get_keyframe_order(&[]).is_empty());
    }

    #[test]
    fn animation_utils_sorted_array() {
        let values = [10.0f32, 11.0, 20.0, 21.0, 30.0, 31.0];
        let order = [2, 0, 1];
        let sorted = sorted_array(&values, 2, &order);
        assert_eq!(sorted, vec![30.0, 31.0, 10.0, 11.0, 20.0, 21.0]);
    }

    #[test]
    fn animation_utils_has_tangents() {
        assert!(!has_tangents(None, None));
        assert!(!has_tangents(Some(&[0.0]), None));
        assert!(has_tangents(Some(&[0.0]), Some(&[0.0])));
    }

    #[test]
    fn animation_utils_convert_array() {
        let source = [1.0f32, 2.0, 3.0];
        let converted = convert_array(&source);
        assert_eq!(converted, vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn animation_utils_is_typed_array() {
        let values = vec![1.0f32, 2.0];
        assert!(is_typed_array(&values));
        let text = vec!["a".to_string()];
        assert!(!is_typed_array(&text));
    }

    #[test]
    fn animation_utils_subclip() {
        let clip = AnimationClip::new("source").with_track(number_track(
            ".position[x]",
            vec![0.0, 1.0, 2.0, 3.0],
            vec![0.0, 10.0, 20.0, 30.0],
        ));

        let sub = subclip(&clip, "sub", 1.0, 3.0, 1.0);
        assert_eq!(sub.name, "sub");
        assert_eq!(sub.tracks.len(), 1);
        // frames 1 and 2 are kept (endFrame is exclusive), shifted to start at 0
        assert_eq!(sub.tracks[0].times(), &[0.0, 1.0]);
        assert_eq!(sub.tracks[0].values(), &[10.0, 20.0]);
    }

    #[test]
    fn animation_utils_subclip_empty() {
        let clip = number_clip("source", &[0.0, 1.0], &[0.0, 1.0]);
        let sub = subclip(&clip, "sub", 5.0, 10.0, 1.0);
        assert!(sub.tracks.is_empty());
    }

    #[test]
    fn animation_utils_make_clip_additive_number() {
        let mut clip = AnimationClip::new("source").with_track(number_track(
            ".position[x]",
            vec![0.0, 1.0, 2.0],
            vec![10.0, 20.0, 30.0],
        ));

        let result = make_clip_additive(&mut clip, 0.0, None, 1.0);
        assert_eq!(result.blend_mode, AdditiveAnimationBlendMode);
        // reference value at frame 0 is 10 -> subtract from every keyframe
        assert_eq!(result.tracks[0].values(), &[0.0, 10.0, 20.0]);
    }

    #[test]
    fn animation_utils_make_clip_additive_reference_clip() {
        let reference = AnimationClip::new("ref").with_track(number_track(
            ".position[x]",
            vec![0.0, 1.0],
            vec![100.0, 200.0],
        ));
        let mut target = AnimationClip::new("target").with_track(number_track(
            ".position[x]",
            vec![0.0, 1.0],
            vec![10.0, 20.0],
        ));

        let result = make_clip_additive(&mut target, 0.0, Some(&reference), 1.0);
        assert_eq!(result.blend_mode, AdditiveAnimationBlendMode);
        // a single reference value (100 at frame 0) is subtracted from every keyframe
        assert_eq!(result.tracks[0].values(), &[-90.0, -80.0]);
    }

    #[test]
    fn animation_utils_make_clip_additive_interpolated_reference() {
        // reference frame 0.5 falls between keyframes -> interpolated value 15
        let mut clip = AnimationClip::new("source").with_track(number_track(
            ".position[x]",
            vec![0.0, 1.0],
            vec![10.0, 20.0],
        ));

        let result = make_clip_additive(&mut clip, 0.5, None, 1.0);
        assert_eq!(result.tracks[0].values(), &[-5.0, 5.0]);
    }

    #[test]
    fn animation_utils_make_clip_additive_non_positive_fps() {
        let mut clip = number_clip("source", &[0.0, 1.0], &[10.0, 20.0]);
        let result = make_clip_additive(&mut clip, 0.0, None, 0.0);
        assert_eq!(result.tracks[0].values(), &[0.0, 10.0]);
    }

    #[test]
    fn animation_utils_make_clip_additive_quaternion() {
        // 90 degree rotation about Z at frame 0, identity at frame 1.
        let s = 2.0f32.sqrt() / 2.0;
        let mut clip = AnimationClip::new("source").with_track(quaternion_track(
            ".quaternion",
            vec![0.0, 1.0],
            vec![0.0, 0.0, s, s, 0.0, 0.0, 0.0, 1.0],
        ));

        let result = make_clip_additive(&mut clip, 0.0, None, 1.0);
        assert_eq!(result.blend_mode, AdditiveAnimationBlendMode);
        // q * conjugate(q) == identity for the first keyframe
        let values = result.tracks[0].values();
        assert!((values[0] - 0.0).abs() < 1e-5);
        assert!((values[1] - 0.0).abs() < 1e-5);
        assert!((values[2] - 0.0).abs() < 1e-5);
        assert!((values[3] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn animation_utils_flatten_json() {
        struct Key {
            time: f32,
            value: Option<f32>,
        }
        impl JsonKeyframe for Key {
            fn time(&self) -> f32 {
                self.time
            }
            fn value(&self, _property: &str) -> Option<JsonValue> {
                self.value.map(JsonValue::Scalar)
            }
        }

        let keys = [
            Key {
                time: 0.0,
                value: None,
            },
            Key {
                time: 1.0,
                value: Some(5.0),
            },
            Key {
                time: 2.0,
                value: Some(6.0),
            },
        ];

        let mut times = Vec::new();
        let mut values = Vec::new();
        flatten_json(&keys, &mut times, &mut values, "x");
        assert_eq!(times, vec![1.0, 2.0]);
        assert_eq!(values, vec![5.0, 6.0]);
    }

    #[test]
    fn animation_utils_flatten_json_no_data() {
        struct Key {
            time: f32,
        }
        impl JsonKeyframe for Key {
            fn time(&self) -> f32 {
                self.time
            }
            fn value(&self, _property: &str) -> Option<JsonValue> {
                None
            }
        }

        let keys = [Key { time: 0.0 }, Key { time: 1.0 }];
        let mut times = Vec::new();
        let mut values = Vec::new();
        flatten_json(&keys, &mut times, &mut values, "x");
        assert!(times.is_empty());
        assert!(values.is_empty());
    }

    // -----------------------------------------------------------------------
    // handle_key
    // -----------------------------------------------------------------------

    #[test]
    fn handle_key_is_unique() {
        let a = obj(1);
        let b = obj(2);
        assert_ne!(handle_key(a), handle_key(b));
        assert_eq!(handle_key(a), handle_key(a));
    }
}
