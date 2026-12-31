//! `AnimationMixer`, `PropertyMixer` and `AnimationUtils`.
//!
//! 1:1 port of Three.js r188:
//!
//! * [`src/animation/AnimationMixer.js`](https://github.com/mrdoob/three.js/blob/dev/src/animation/AnimationMixer.js)
//! * [`src/animation/PropertyMixer.js`](https://github.com/mrdoob/three.js/blob/dev/src/animation/PropertyMixer.js)
//! * [`src/animation/AnimationUtils.js`](https://github.com/mrdoob/three.js/blob/dev/src/animation/AnimationUtils.js)
//!
//! `AnimationAction` itself lives in [`crate::animation_action`] (agent 26);
//! `AnimationUtils` is co-located here because the frozen crate manifest has no
//! `animation_utils` module. The crate lead may split it out without touching
//! the public surface (everything is re-exported from the crate root).
//!
//! # Ownership model
//!
//! The mixer **owns** its actions, bindings and control interpolants in
//! generational arenas ([`Arena`]) addressed by [`Handle`]s, matching
//! `three-core`'s scene-graph conventions. There is no `Rc<RefCell<T>>` and no
//! `Arc<Mutex<T>>`: mutation is always explicit through `&mut AnimationMixer`.
//!
//! The upstream memory manager keeps an *active region* followed by an
//! *inactive region* (`_actions`, `_bindings`, `_controlInterpolants`) and
//! swaps elements between them. In Rust the regions are `Vec<Handle>`s that are
//! permuted in parallel with the arenas, so the handles stored in the
//! `actions_by_clip` / `bindings_by_root_and_name` lookup maps stay stable
//! while the regions are reordered. Each action slot also carries its own
//! bookkeeping ([`ActionBookkeeping`]) so the region position
//! (`cache_index`) travels with the action instead of being indexed by it.
//!
//! Because every field is `Send + Sync`, [`AnimationMixer`] can be moved into
//! (or shared across) rayon parallel iterators. This is the v0.2.0 replacement
//! for the previous `Rc<RefCell<MixerInner>>` backing.
//!
//! # `clip_action` and clones
//!
//! The frozen contract is `clip_action(&mut self, clip) -> AnimationAction`.
//! Because the mixer owns the authoritative copy, the returned value is a
//! **clone** (this is the design agent 26 documents on `AnimationAction`).
//! `clip_action` activates the action eagerly, so the common
//! `mixer.clip_action(&clip).play(); mixer.update(dt);` sequence works. Use
//! [`action`](AnimationMixer::action) / [`with_action`](AnimationMixer::with_action)
//! to inspect or drive a specific action, and
//! [`stop_all_action`](AnimationMixer::stop_all_action) to deactivate everything.
//!
//! # Property write-back seam
//!
//! Upstream `PropertyBinding.getValue` / `setValue` resolve a track path against
//! the scene graph. In this crate [`crate::keyframe_track::PropertyBinding`]
//! is a parse-only handle (see its documentation), so [`PropertyMixer`] keeps
//! the bound value in [`PropertyMixer::bound_value`].
//!
//! The scene-graph write-through lives in [`crate::world_binding`]:
//! [`AnimationMixer::update_with_world`] (and
//! [`AnimationMixer::set_time_with_world`] /
//! [`AnimationMixer::write_back`]) resolve every active binding against a
//! `three_core::World` and write the accumulated value into the arena objects.
//! The original state is read from the scene graph once, when a binding is
//! first activated ([`PropertyMixer::read_original_state`]), so partial
//! weights blend from the object's current value. `AnimationMixer::update`
//! (no `World`) keeps the historical `bound_value`-only behaviour for
//! allocators that do not own a scene graph.
//!
//! # Integration contract
//!
//! ```text
//! crate::animation_action::AnimationAction   (agent 26, plain Clone struct)
//! crate::animation_action::AnimationActionEvent::{Finished, Loop}
//! crate::animation_action::LoopMode::{Once, Repeat, PingPong}
//! crate::animation_clip::AnimationClip { pub name, pub duration, pub tracks,
//!                                        pub uuid: Uuid, pub blend_mode }
//! crate::animation_clip::AnimationBlendMode::{Normal, Additive}
//! crate::keyframe_track::KeyframeTrack::{name, times, values, values_mut,
//!                                        value_size, value_type_name, shift,
//!                                        create_interpolant, subclip}
//! crate::keyframe_track::KeyframeInterpolant::{settings_mut, settings,
//!                                              reset_cache, value_size,
//!                                              is_numeric, is_boolean,
//!                                              is_string, evaluate,
//!                                              evaluate_bool, evaluate_string}
//! crate::keyframe_track::PropertyBinding::parse(&str) -> PropertyBinding
//!                                       (public `root_node: Option<ObjectHandle>` field)
//! crate::interpolant::{Ending, InterpolantSettings}
//! three_core::handle::{Arena, Handle, ObjectHandle}
//! ```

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
// `PropertyMixer` mirrors the JavaScript `PropertyMixer` field surface.
#![allow(
    clippy::struct_excessive_bools,
    reason = "PropertyMixer mirrors the JavaScript PropertyMixer field surface"
)]

use std::collections::HashMap;

use three_core::handle::{Arena, Handle, ObjectHandle};
use three_core::World;
use three_math::Quaternion;
use uuid::Uuid;

use crate::animation_action::{AnimationAction, AnimationActionEvent};
use crate::animation_clip::{AnimationBlendMode, AnimationClip};

use crate::keyframe_track::{KeyframeInterpolant, KeyframeTrack, PropertyBinding};

/// Default FPS used by [`make_clip_additive`] when the caller passes a
/// non-positive value (mirrors the JS default `fps = 30`).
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

    /// The current value of the bound property (the scene-graph write-back seam).
    ///
    /// Upstream reads/writes this through `PropertyBinding.getValue` /
    /// `setValue`. See the module documentation.
    pub bound_value: Vec<f32>,

    /// `true` when the original state has not yet been read from the scene
    /// graph.
    ///
    /// [`save_original_state`](Self::save_original_state) sets it (the
    /// activation path has no `World`); [`read_original_state`](Self::read_original_state)
    /// fills [`bound_value`](Self::bound_value) from the arena and clears it.
    pub original_state_pending: bool,

    /// `true` when [`bound_value`](Self::bound_value) changed since the last
    /// scene-graph write-back.
    ///
    /// [`apply`](Self::apply) sets it when the accumulated value differs from
    /// the previous frame; [`write_back`](Self::write_back) clears it after
    /// writing the value into the arena.
    pub value_dirty: bool,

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
            bound_value: vec![0.0; value_size],
            original_state_pending: false,
            value_dirty: false,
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

    /// Accumulates a discrete (bool/string) value into `accu<accu_index>`.
    ///
    /// The value is first written into the `incoming` region, then the regular
    /// discrete accumulation (copy on first weight, select thereafter) runs.
    pub fn accumulate_discrete_from(
        &mut self,
        accu_index: usize,
        weight: f32,
        incoming: MixerValue,
    ) {
        self.discrete_buffer[0] = incoming;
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
                // value has changed -> update the bound property
                if self.is_discrete {
                    self.bound_value = vec![0.0; stride];
                } else {
                    self.bound_value.clear();
                    self.bound_value
                        .extend_from_slice(&self.buffer[offset..(offset + stride)]);
                }
                self.value_dirty = true;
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
            for i in 0..stride {
                self.buffer[original_value_offset + i] =
                    self.bound_value.get(i).copied().unwrap_or(0.0);
            }
            // accu[0..1] := orig -- initially detect changes against the original
            for i in stride..original_value_offset {
                self.buffer[i] = self.buffer[original_value_offset + (i % stride)];
            }
        }

        // Add to identity for additive
        self.set_identity();

        self.cumulative_weight = 0.0;
        self.cumulative_weight_additive = 0.0;

        // The activation path has no `World`; the caller reads the original
        // state from the scene graph with `read_original_state`.
        self.original_state_pending = true;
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
        self.bound_value.clear();
        self.bound_value.extend_from_slice(
            &self.buffer[original_value_offset..(original_value_offset + self.value_size)],
        );
        // The restore must reach the scene graph on the next write-back.
        self.value_dirty = true;
        self.original_state_pending = false;
    }

    /// Reads the bound property from `world` into
    /// [`bound_value`](Self::bound_value) and refreshes the original state.
    ///
    /// This is the read half of the scene-graph write-back seam. It runs once
    /// when a binding is first activated (see
    /// [`AnimationMixer::update_with_world`]), so partial weights blend from
    /// the object's current value instead of zero. Returns `true` when the
    /// binding resolved.
    pub fn read_original_state(&mut self, world: &World) -> bool {
        let Some(resolved) = crate::world_binding::resolve_binding(world, &mut self.binding) else {
            self.original_state_pending = false;
            return false;
        };
        crate::world_binding::read_property(world, &resolved, &mut self.bound_value);
        self.save_original_state();
        self.original_state_pending = false;
        true
    }

    /// Writes [`bound_value`](Self::bound_value) into `world` when it changed
    /// since the last write-back.
    ///
    /// This is the write half of the scene-graph write-back seam. Returns
    /// `true` when a property was written.
    pub fn write_back(&mut self, world: &mut World) -> bool {
        if self.is_discrete {
            // Discrete (string/bool) tracks are not written by the numeric
            // seam; clear the flag so it does not stay set forever.
            self.value_dirty = false;
            return false;
        }
        if !self.value_dirty {
            return false;
        }
        self.value_dirty = false;
        let Some(resolved) = crate::world_binding::resolve_binding(world, &mut self.binding) else {
            return false;
        };
        crate::world_binding::write_property(world, &resolved, &self.bound_value);
        true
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
// Control interpolants (weight / time-scale)
// ---------------------------------------------------------------------------

/// A two-keyframe linear interpolant used for weight fades and time-scale warps.
///
/// Port of the `LinearInterpolant(new Float32Array(2), new Float32Array(2), 1, …)`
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

impl AnimationEventType {
    /// Maps an upstream action event onto its mixer event type.
    #[must_use]
    pub fn from_action_event(event: &AnimationActionEvent) -> Self {
        match event {
            AnimationActionEvent::Finished { .. } => Self::Finished,
            AnimationActionEvent::Loop { .. } => Self::Loop,
        }
    }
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
    /// Creates a new event from an upstream action event.
    #[must_use]
    pub fn from_action_event(event: AnimationActionEvent, action: AnimationAction) -> Self {
        let event_type = AnimationEventType::from_action_event(&event);
        match event {
            AnimationActionEvent::Finished { direction } => Self {
                event_type,
                action,
                direction,
                loop_delta: 0.0,
            },
            AnimationActionEvent::Loop { loop_delta } => Self {
                event_type,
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
///
/// The closure must be `Send + Sync` so that [`AnimationMixer`] itself is
/// `Send + Sync` (v0.2.0 arena design). Use a channel or an atomic counter to
/// communicate with the outside world from the callback.
pub type AnimationEventListener = Box<dyn FnMut(&AnimationEvent) + Send + Sync>;

// ---------------------------------------------------------------------------
// MixerInner: arena-backed memory manager
// ---------------------------------------------------------------------------

/// Per-action bookkeeping that `AnimationAction` does not carry.
///
/// The bookkeeping lives *inside* the action's arena slot so that the region
/// position (`cache_index`) travels with the action when the active/inactive
/// regions are swapped.
#[derive(Default)]
struct ActionBookkeeping {
    /// Position in the mixer's action region, or `None` when uncached.
    cache_index: Option<usize>,
    /// Position in the clip's known-actions list, or `None` when uncached.
    by_clip_cache_index: Option<usize>,
    /// The clip UUID this action was created for.
    clip_uuid: Uuid,
    /// Identity of the root object.
    root_key: u64,
    /// Handles into the mixer's binding arena, one per track.
    binding_handles: Vec<Handle>,
}

/// Per-clip bookkeeping for the mixer's action cache.
#[derive(Default)]
struct ActionsForClip {
    /// Known actions, used as prototypes for binding reuse.
    known_actions: Vec<Handle>,
    /// Lookup by root identity.
    action_by_root: HashMap<u64, Handle>,
}

/// A live action slot: the action itself plus its memory-manager bookkeeping.
struct ActionSlot {
    /// The authoritative action state.
    action: AnimationAction,
    /// Memory-manager bookkeeping (region position, clip/root identity, bindings).
    bookkeeping: ActionBookkeeping,
}

/// The mutable state behind [`AnimationMixer`].
///
/// Every field is `Send + Sync`, which makes the owning [`AnimationMixer`]
/// `Send + Sync` as well.
struct MixerInner {
    /// The root object the mixer is bound to.
    root: ObjectHandle,
    /// The global mixer time (in seconds).
    time: f32,
    /// The global time scale.
    time_scale: f32,
    /// Frame-interleaved accumulation index (`0` or `1`).
    accu_index: usize,

    /// Action arena. Slots are never permuted; only the region vector is.
    action_arena: Arena<ActionSlot>,
    /// Active actions followed by inactive ones (handles into `action_arena`).
    actions: Vec<Handle>,
    /// Number of active actions (the active region is `actions[..n_active_actions]`).
    n_active_actions: usize,
    /// Clip UUID -> per-clip action cache.
    actions_by_clip: HashMap<Uuid, ActionsForClip>,

    /// Binding arena. Slots are never permuted; only the region vector is.
    binding_arena: Arena<PropertyMixer>,
    /// Active bindings followed by inactive ones (handles into `binding_arena`).
    bindings: Vec<Handle>,
    /// Number of active bindings.
    n_active_bindings: usize,
    /// Root identity -> track name -> binding handle.
    bindings_by_root_and_name: HashMap<u64, HashMap<String, Handle>>,

    /// Control-interpolant arena.
    control_arena: Arena<ControlInterpolant>,
    /// Active control interpolants followed by inactive ones.
    control_interpolants: Vec<Handle>,
    /// Number of active control interpolants.
    n_active_control_interpolants: usize,

    /// Event listeners keyed by event type.
    listeners: HashMap<AnimationEventType, Vec<(u64, AnimationEventListener)>>,
    /// Monotonic listener id counter.
    next_listener_id: u64,
}

impl MixerInner {
    /// Creates the inner state for a mixer rooted at `root`.
    fn new(root: ObjectHandle) -> Self {
        Self {
            root,
            time: 0.0,
            time_scale: 1.0,
            accu_index: 0,
            action_arena: Arena::new(),
            actions: Vec::new(),
            n_active_actions: 0,
            actions_by_clip: HashMap::new(),
            binding_arena: Arena::new(),
            bindings: Vec::new(),
            n_active_bindings: 0,
            bindings_by_root_and_name: HashMap::new(),
            control_arena: Arena::new(),
            control_interpolants: Vec::new(),
            n_active_control_interpolants: 0,
            listeners: HashMap::new(),
            next_listener_id: 0,
        }
    }

    /// Identity of the root object.
    fn root_key(&self) -> u64 {
        handle_key(self.root)
    }

    /// Reads the original state of every pending binding from `world`.
    ///
    /// Runs before the first accumulation of a newly activated binding so
    /// partial weights blend from the object's current value instead of zero.
    /// Iterates the whole binding region (active followed by inactive): a
    /// binding that was restored and deactivated in the same call must still
    /// reach the scene graph.
    fn refresh_original_states(&mut self, world: &World) {
        for handle in self.bindings.iter().copied() {
            let Some(binding) = self.binding_arena.get_mut_handle(handle) else {
                continue;
            };
            if binding.original_state_pending {
                binding.read_original_state(world);
            }
        }
    }

    /// Writes every dirty binding into `world`.
    ///
    /// Iterates the whole binding region (active followed by inactive) so a
    /// binding restored by `stop_all_action` (which deactivates it) is still
    /// written back.
    fn write_back(&mut self, world: &mut World) {
        for handle in self.bindings.iter().copied() {
            let Some(binding) = self.binding_arena.get_mut_handle(handle) else {
                continue;
            };
            binding.write_back(world);
        }
    }

    // -- action memory manager ------------------------------------------------

    /// Returns `true` when the action at `handle` is in the active region.
    fn is_active_action(&self, handle: Handle) -> bool {
        self.action_arena
            .get_handle(handle)
            .is_some_and(|slot| {
                slot.bookkeeping
                    .cache_index
                    .is_some_and(|cache_index| cache_index < self.n_active_actions)
            })
    }

    /// Binds an action's tracks to property mixers, reusing cached bindings.
    ///
    /// Returns the handles of the bindings in [`MixerInner::binding_arena`].
    fn bind_action(&mut self, handle: Handle, _prototype: Option<Handle>) -> Vec<Handle> {
        let Some(slot) = self.action_arena.get_handle(handle) else {
            return Vec::new();
        };
        let root = slot.action.local_root().unwrap_or(self.root);
        let tracks: Vec<(String, usize, &'static str)> = slot
            .action
            .clip()
            .tracks
            .iter()
            .map(|track| {
                (
                    track.name().to_string(),
                    track.value_size(),
                    track.value_type_name(),
                )
            })
            .collect();

        let root_key = handle_key(root);
        let mut bindings = Vec::with_capacity(tracks.len());

        for (track_name, value_size, type_name) in tracks {
            let existing = self
                .bindings_by_root_and_name
                .get(&root_key)
                .and_then(|by_name| by_name.get(&track_name))
                .copied();

            let binding = if let Some(binding) = existing {
                if let Some(existing_binding) = self.binding_arena.get_mut_handle(binding) {
                    existing_binding.reference_count += 1;
                }
                binding
            } else {
                let mut property_binding = PropertyBinding::parse(&track_name);
                property_binding.root_node = Some(root);
                let binding = PropertyMixer::new(
                    property_binding,
                    type_name,
                    value_size,
                    root_key,
                    &track_name,
                );
                let binding_handle = self.binding_arena.insert_handle(binding);
                if let Some(new_binding) = self.binding_arena.get_mut_handle(binding_handle) {
                    new_binding.reference_count = 1;
                }
                self.add_inactive_binding(binding_handle, root_key, &track_name);
                binding_handle
            };

            bindings.push(binding);
        }

        bindings
    }

    /// Activates an action (mirrors `_activateAction`).
    fn activate_action(&mut self, handle: Handle) {
        if self.is_active_action(handle) {
            return;
        }

        let needs_rebind = self
            .action_arena
            .get_handle(handle)
            .is_some_and(|slot| slot.bookkeeping.cache_index.is_none());

        if needs_rebind {
            // this action has been forgotten by the cache, but the user appears
            // to be still using it -> rebind
            let Some((root_key, clip_uuid)) = self.action_arena.get_handle(handle).map(|slot| {
                (slot.bookkeeping.root_key, slot.bookkeeping.clip_uuid)
            }) else {
                return;
            };
            let prototype = self
                .actions_by_clip
                .get(&clip_uuid)
                .and_then(|actions| actions.known_actions.first().copied());

            let binding_handles = self.bind_action(handle, prototype);
            self.add_inactive_action(handle, clip_uuid, root_key, binding_handles);
        }

        let Some(binding_handles) = self
            .action_arena
            .get_handle(handle)
            .map(|slot| slot.bookkeeping.binding_handles.clone())
        else {
            return;
        };

        // increment reference counts / sort out state
        for binding in &binding_handles {
            let was_zero = self
                .binding_arena
                .get_mut_handle(*binding)
                .is_some_and(|binding| {
                    let was_zero = binding.use_count == 0;
                    binding.use_count += 1;
                    if was_zero {
                        binding.save_original_state();
                    }
                    was_zero
                });
            if was_zero {
                self.lend_binding(*binding);
            }
        }

        self.lend_action(handle);
        if let Some(slot) = self.action_arena.get_mut_handle(handle) {
            slot.action.set_active(true);
        }
    }

    /// Deactivates an action (mirrors `_deactivateAction`).
    fn deactivate_action(&mut self, handle: Handle) {
        if !self.is_active_action(handle) {
            return;
        }

        let Some(binding_handles) = self
            .action_arena
            .get_handle(handle)
            .map(|slot| slot.bookkeeping.binding_handles.clone())
        else {
            return;
        };

        // decrement reference counts / sort out state
        for binding in &binding_handles {
            let now_zero = self
                .binding_arena
                .get_mut_handle(*binding)
                .is_some_and(|binding| {
                    binding.use_count = binding.use_count.saturating_sub(1);
                    let now_zero = binding.use_count == 0;
                    if now_zero {
                        binding.restore_original_state();
                    }
                    now_zero
                });
            if now_zero {
                self.take_back_binding(*binding);
            }
        }

        self.take_back_action(handle);
        if let Some(slot) = self.action_arena.get_mut_handle(handle) {
            slot.action.set_active(false);
        }
    }

    /// Adds an action to the inactive region (mirrors `_addInactiveAction`).
    fn add_inactive_action(
        &mut self,
        handle: Handle,
        clip_uuid: Uuid,
        root_key: u64,
        binding_handles: Vec<Handle>,
    ) {
        let by_clip_cache_index = match self.actions_by_clip.get_mut(&clip_uuid) {
            None => {
                let mut action_by_root = HashMap::new();
                action_by_root.insert(root_key, handle);
                self.actions_by_clip.insert(
                    clip_uuid,
                    ActionsForClip {
                        known_actions: vec![handle],
                        action_by_root,
                    },
                );
                0
            }
            Some(actions_for_clip) => {
                let index = actions_for_clip.known_actions.len();
                actions_for_clip.known_actions.push(handle);
                actions_for_clip.action_by_root.insert(root_key, handle);
                index
            }
        };

        let cache_index = self.actions.len();
        self.actions.push(handle);

        if let Some(slot) = self.action_arena.get_mut_handle(handle) {
            slot.bookkeeping.by_clip_cache_index = Some(by_clip_cache_index);
            slot.bookkeeping.cache_index = Some(cache_index);
            slot.bookkeeping.clip_uuid = clip_uuid;
            slot.bookkeeping.root_key = root_key;
            slot.bookkeeping.binding_handles = binding_handles;
        }
    }

    /// Removes an action from the inactive region (mirrors `_removeInactiveAction`).
    fn remove_inactive_action(&mut self, handle: Handle) {
        let Some(slot) = self.action_arena.get_handle(handle) else {
            return;
        };
        let Some(cache_index) = slot.bookkeeping.cache_index else {
            return;
        };
        let clip_uuid = slot.bookkeeping.clip_uuid;
        let by_clip_cache_index = slot.bookkeeping.by_clip_cache_index;
        let root_key = slot.bookkeeping.root_key;

        // drop the bindings before the swap-remove changes what lives at `index`
        self.remove_inactive_bindings_for_action(handle);

        let last_index = self.actions.len() - 1;
        if cache_index != last_index {
            let Some(last_handle) = self.actions.get(last_index).copied() else {
                return;
            };
            self.actions.swap(cache_index, last_index);
            if let Some(slot) = self.action_arena.get_mut_handle(last_handle) {
                slot.bookkeeping.cache_index = Some(cache_index);
            }
        }
        self.actions.pop();

        let mut empty = false;
        if let Some(actions_for_clip) = self.actions_by_clip.get_mut(&clip_uuid) {
            if let Some(by_clip_cache_index) = by_clip_cache_index {
                let last_known_index = actions_for_clip.known_actions.len() - 1;
                if by_clip_cache_index != last_known_index {
                    let last_known_action = actions_for_clip.known_actions[last_known_index];
                    actions_for_clip.known_actions[by_clip_cache_index] = last_known_action;
                }
                actions_for_clip.known_actions.pop();
            }

            actions_for_clip.action_by_root.remove(&root_key);
            empty = actions_for_clip.known_actions.is_empty();
        }

        if empty {
            self.actions_by_clip.remove(&clip_uuid);
        }

        // Deallocate the action slot.
        drop(self.action_arena.remove_handle(handle));
    }

    /// Drops the bindings referenced by a removed action.
    fn remove_inactive_bindings_for_action(&mut self, handle: Handle) {
        let Some(binding_handles) = self
            .action_arena
            .get_handle(handle)
            .map(|slot| slot.bookkeeping.binding_handles.clone())
        else {
            return;
        };

        for binding in &binding_handles {
            let Some((remove, cache_index)) = self
                .binding_arena
                .get_mut_handle(*binding)
                .map(|binding| {
                    binding.reference_count = binding.reference_count.saturating_sub(1);
                    (binding.reference_count == 0, binding.cache_index)
                })
            else {
                continue;
            };
            if remove {
                self.remove_inactive_binding(*binding, cache_index);
            }
        }
    }

    /// Moves an action into the active region (mirrors `_lendAction`).
    fn lend_action(&mut self, handle: Handle) {
        let Some(prev_index) = self
            .action_arena
            .get_handle(handle)
            .and_then(|slot| slot.bookkeeping.cache_index)
        else {
            return;
        };

        let last_active_index = self.n_active_actions;
        self.n_active_actions += 1;

        let Some(first_inactive_action) = self.actions.get(last_active_index).copied() else {
            self.n_active_actions -= 1;
            return;
        };

        self.actions.swap(prev_index, last_active_index);

        if let Some(slot) = self.action_arena.get_mut_handle(handle) {
            slot.bookkeeping.cache_index = Some(last_active_index);
        }
        if let Some(slot) = self.action_arena.get_mut_handle(first_inactive_action) {
            slot.bookkeeping.cache_index = Some(prev_index);
        }
    }

    /// Moves an action into the inactive region (mirrors `_takeBackAction`).
    fn take_back_action(&mut self, handle: Handle) {
        let Some(prev_index) = self
            .action_arena
            .get_handle(handle)
            .and_then(|slot| slot.bookkeeping.cache_index)
        else {
            return;
        };

        let first_inactive_index = self.n_active_actions - 1;
        self.n_active_actions = first_inactive_index;

        let Some(last_active_action) = self.actions.get(first_inactive_index).copied() else {
            self.n_active_actions += 1;
            return;
        };

        self.actions.swap(prev_index, first_inactive_index);

        if let Some(slot) = self.action_arena.get_mut_handle(handle) {
            slot.bookkeeping.cache_index = Some(first_inactive_index);
        }
        if let Some(slot) = self.action_arena.get_mut_handle(last_active_action) {
            slot.bookkeeping.cache_index = Some(prev_index);
        }
    }

    // -- binding memory manager ----------------------------------------------

    /// Adds a binding to the inactive region (mirrors `_addInactiveBinding`).
    fn add_inactive_binding(&mut self, binding: Handle, root_key: u64, track_name: &str) {
        let cache_index = self.bindings.len();
        if let Some(slot) = self.binding_arena.get_mut_handle(binding) {
            slot.cache_index = Some(cache_index);
        }
        self.bindings.push(binding);

        self.bindings_by_root_and_name
            .entry(root_key)
            .or_default()
            .insert(track_name.to_string(), binding);
    }

    /// Removes a binding from the inactive region (mirrors `_removeInactiveBinding`).
    fn remove_inactive_binding(&mut self, binding: Handle, cache_index: Option<usize>) {
        let Some(cache_index) = cache_index else {
            return;
        };

        let last_index = self.bindings.len() - 1;
        let Some(last_inactive_binding) = self.bindings.get(last_index).copied() else {
            return;
        };
        if let Some(slot) = self.binding_arena.get_mut_handle(last_inactive_binding) {
            slot.cache_index = Some(cache_index);
        }
        self.bindings.swap(cache_index, last_index);
        self.bindings.pop();

        let Some((root_key, path)) = self
            .binding_arena
            .get_handle(binding)
            .map(|binding| (binding.root_key, binding.path.clone()))
        else {
            return;
        };

        let mut empty = false;
        if let Some(binding_by_name) = self.bindings_by_root_and_name.get_mut(&root_key) {
            binding_by_name.remove(&path);
            empty = binding_by_name.is_empty();
        }
        if empty {
            self.bindings_by_root_and_name.remove(&root_key);
        }

        // Deallocate the binding slot.
        drop(self.binding_arena.remove_handle(binding));
    }

    /// Moves a binding into the active region (mirrors `_lendBinding`).
    fn lend_binding(&mut self, binding: Handle) {
        let Some(prev_index) = self
            .binding_arena
            .get_handle(binding)
            .and_then(|binding| binding.cache_index)
        else {
            return;
        };

        let last_active_index = self.n_active_bindings;
        self.n_active_bindings += 1;

        let Some(first_inactive_binding) = self.bindings.get(last_active_index).copied() else {
            self.n_active_bindings -= 1;
            return;
        };

        if let Some(slot) = self.binding_arena.get_mut_handle(binding) {
            slot.cache_index = Some(last_active_index);
        }
        self.bindings[last_active_index] = binding;

        if let Some(slot) = self.binding_arena.get_mut_handle(first_inactive_binding) {
            slot.cache_index = Some(prev_index);
        }
        self.bindings[prev_index] = first_inactive_binding;
    }

    /// Moves a binding into the inactive region (mirrors `_takeBackBinding`).
    fn take_back_binding(&mut self, binding: Handle) {
        let Some(prev_index) = self
            .binding_arena
            .get_handle(binding)
            .and_then(|binding| binding.cache_index)
        else {
            return;
        };

        let first_inactive_index = self.n_active_bindings - 1;
        self.n_active_bindings = first_inactive_index;

        let Some(last_active_binding) = self.bindings.get(first_inactive_index).copied() else {
            self.n_active_bindings += 1;
            return;
        };

        if let Some(slot) = self.binding_arena.get_mut_handle(binding) {
            slot.cache_index = Some(first_inactive_index);
        }
        self.bindings[first_inactive_index] = binding;

        if let Some(slot) = self.binding_arena.get_mut_handle(last_active_binding) {
            slot.cache_index = Some(prev_index);
        }
        self.bindings[prev_index] = last_active_binding;
    }

    // -- control interpolant memory manager ----------------------------------

    /// Lends a control interpolant (mirrors `_lendControlInterpolant`).
    ///
    /// [`crate::animation_action::AnimationAction`] currently owns its control
    /// interpolants, so the mixer pool is reserved for future use.
    #[allow(
        dead_code,
        reason = "control interpolants are owned by AnimationAction"
    )]
    fn lend_control_interpolant(&mut self) -> Handle {
        let last_active_index = self.n_active_control_interpolants;
        self.n_active_control_interpolants += 1;

        if self.control_interpolants.len() <= last_active_index {
            let interpolant = ControlInterpolant::new();
            let handle = self.control_arena.insert_handle(interpolant);
            if let Some(slot) = self.control_arena.get_mut_handle(handle) {
                slot.cache_index = last_active_index;
            }
            self.control_interpolants.push(handle);
            handle
        } else {
            self.control_interpolants[last_active_index]
        }
    }

    /// Returns a control interpolant (mirrors `_takeBackControlInterpolant`).
    #[allow(
        dead_code,
        reason = "control interpolants are owned by AnimationAction"
    )]
    fn take_back_control_interpolant(&mut self, interpolant: Handle) {
        let Some(prev_index) = self
            .control_arena
            .get_handle(interpolant)
            .map(|interpolant| interpolant.cache_index)
        else {
            return;
        };

        let first_inactive_index = self.n_active_control_interpolants - 1;
        self.n_active_control_interpolants = first_inactive_index;

        let Some(last_active_interpolant) = self
            .control_interpolants
            .get(first_inactive_index)
            .copied()
        else {
            self.n_active_control_interpolants += 1;
            return;
        };

        if let Some(slot) = self.control_arena.get_mut_handle(interpolant) {
            slot.cache_index = first_inactive_index;
        }
        self.control_interpolants[first_inactive_index] = interpolant;

        if let Some(slot) = self.control_arena.get_mut_handle(last_active_interpolant) {
            slot.cache_index = prev_index;
        }
        self.control_interpolants[prev_index] = last_active_interpolant;
    }

    // -- public operations ----------------------------------------------------

    /// Returns an action for `clip`, creating and caching it when needed.
    fn clip_action(
        &mut self,
        clip: &AnimationClip,
        root_key: u64,
        clip_uuid: Uuid,
        blend_mode: AnimationBlendMode,
    ) -> AnimationAction {
        let mut prototype: Option<Handle> = None;

        if let Some(actions_for_clip) = self.actions_by_clip.get(&clip_uuid) {
            if let Some(existing_action) = actions_for_clip.action_by_root.get(&root_key) {
                let existing_blend_mode = self
                    .action_arena
                    .get_handle(*existing_action)
                    .map(|slot| slot.action.blend_mode);
                if existing_blend_mode == Some(blend_mode) {
                    return self
                        .action_arena
                        .get_handle(*existing_action)
                        .map_or_else(
                            || AnimationAction::new(clip.clone(), Some(self.root), blend_mode),
                            |slot| slot.action.clone(),
                        );
                }
            }

            // we know the clip, so we don't have to parse all the bindings
            // again but can just copy
            prototype = actions_for_clip.known_actions.first().copied();
        }

        let root = self.root;
        let action = AnimationAction::new(clip.clone(), Some(root), blend_mode);
        let handle = self.action_arena.insert_handle(ActionSlot {
            action,
            bookkeeping: ActionBookkeeping::default(),
        });

        // allocate all resources required to run it
        let binding_handles = self.bind_action(handle, prototype);

        // and make the action known to the memory manager
        self.add_inactive_action(handle, clip_uuid, root_key, binding_handles);

        // the contract returns an owned handle; activate eagerly so the common
        // `mixer.clip_action(&clip).play(); mixer.update(dt);` sequence works
        self.activate_action(handle);

        self.action_arena
            .get_handle(handle)
            .map_or_else(
                || AnimationAction::new(clip.clone(), Some(root), blend_mode),
                |slot| slot.action.clone(),
            )
    }

    /// Returns an existing action for `clip`, if any.
    fn existing_action(&self, clip_uuid: Uuid, root_key: u64) -> Option<AnimationAction> {
        let actions_for_clip = self.actions_by_clip.get(&clip_uuid)?;
        let handle = actions_for_clip.action_by_root.get(&root_key).copied()?;
        self.action_arena
            .get_handle(handle)
            .map(|slot| slot.action.clone())
    }

    /// Deactivates all previously scheduled actions on this mixer.
    fn stop_all_action(&mut self) {
        let n_actions = self.n_active_actions;
        for i in (0..n_actions).rev() {
            let Some(handle) = self.actions.get(i).copied() else {
                continue;
            };
            self.deactivate_action(handle);
            self.reset_action(handle);
        }
    }

    /// Resets an action's playback state.
    fn reset_action(&mut self, handle: Handle) {
        if let Some(slot) = self.action_arena.get_mut_handle(handle) {
            slot.action.reset();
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
            let Some(handle) = self.actions.get(i).copied() else {
                continue;
            };
            let binding_handles = self
                .action_arena
                .get_handle(handle)
                .map_or_else(Vec::new, |slot| slot.bookkeeping.binding_handles.clone());
            let (clip_time, weight) = self.action_arena.get_mut_handle(handle).map_or(
                (0.0, 0.0),
                |slot| slot.action.advance(time, delta_time, time_direction),
            );

            if weight > 0.0 {
                let blend_mode = self
                    .action_arena
                    .get_handle(handle)
                    .map_or(AnimationBlendMode::Normal, |slot| slot.action.blend_mode);
                self.accumulate_action(
                    handle,
                    &binding_handles,
                    clip_time,
                    weight,
                    accu_index,
                    blend_mode,
                );
            }

            let action_events = self.action_arena.get_mut_handle(handle).map_or_else(
                Vec::new,
                |slot| slot.action.take_events(),
            );
            let action = self
                .action_arena
                .get_handle(handle)
                .map(|slot| slot.action.clone());
            if let Some(action) = action {
                for action_event in action_events {
                    events.push(AnimationEvent::from_action_event(
                        action_event,
                        action.clone(),
                    ));
                }
            }
        }

        // update scene graph
        let n_bindings = self.n_active_bindings;
        for i in 0..n_bindings {
            let Some(binding) = self.bindings.get(i).copied() else {
                continue;
            };
            if let Some(slot) = self.binding_arena.get_mut_handle(binding) {
                slot.apply(accu_index);
            }
        }

        events
    }

    /// Evaluates the action's interpolants and accumulates them into the bindings.
    fn accumulate_action(
        &mut self,
        handle: Handle,
        binding_handles: &[Handle],
        clip_time: f32,
        weight: f32,
        accu_index: usize,
        blend_mode: AnimationBlendMode,
    ) {
        let additive = blend_mode == AnimationBlendMode::Additive;
        let Some(slot) = self.action_arena.get_mut_handle(handle) else {
            return;
        };
        let interpolants: &mut [KeyframeInterpolant] = slot.action.interpolants_mut();

        for (j, interpolant) in interpolants.iter_mut().enumerate() {
            let Some(binding_handle) = binding_handles.get(j).copied() else {
                continue;
            };
            let Some(binding) = self.binding_arena.get_mut_handle(binding_handle) else {
                continue;
            };

            if interpolant.is_numeric() {
                if let Some(result) = interpolant.evaluate(clip_time) {
                    if additive {
                        binding.accumulate_additive_from(weight, result);
                    } else {
                        binding.accumulate_from(accu_index, weight, result);
                    }
                }
            } else if interpolant.is_boolean() {
                if let Some(value) = interpolant.evaluate_bool(clip_time) {
                    binding.accumulate_discrete_from(
                        accu_index,
                        weight,
                        MixerValue::Boolean(value),
                    );
                }
            } else if interpolant.is_string() {
                if let Some(value) = interpolant.evaluate_string(clip_time) {
                    binding.accumulate_discrete_from(
                        accu_index,
                        weight,
                        MixerValue::Text(value.to_string()),
                    );
                }
            }
        }
    }

    /// Sets the global mixer to a specific time and updates accordingly.
    fn set_time(&mut self, time: f32) -> Vec<AnimationEvent> {
        self.time = 0.0; // zero out time attribute for AnimationMixer object
        for handle in &self.actions {
            // NOTE: upstream also resets `_loopCount = -1`. `AnimationAction`
            // keeps that field private and exposes no setter, so only the local
            // time is zeroed here. See the module documentation.
            if let Some(slot) = self.action_arena.get_mut_handle(*handle) {
                slot.action.set_time(0.0);
            }
        }
        self.update(time)
    }

    /// Deallocates all memory resources for a clip.
    fn uncache_clip(&mut self, clip_uuid: Uuid) {
        let actions_to_remove: Vec<Handle> = match self.actions_by_clip.get(&clip_uuid) {
            Some(actions_for_clip) => actions_for_clip.known_actions.clone(),
            None => return,
        };

        // note: just calling _removeInactiveAction would mess up the iteration
        // state and also require updating the state we can just throw away
        for handle in &actions_to_remove {
            self.deactivate_action(*handle);

            let Some(cache_index) = self
                .action_arena
                .get_handle(*handle)
                .and_then(|slot| slot.bookkeeping.cache_index)
            else {
                continue;
            };

            self.remove_inactive_bindings_for_action(*handle);

            if let Some(slot) = self.action_arena.get_mut_handle(*handle) {
                slot.bookkeeping.cache_index = None;
                slot.bookkeeping.by_clip_cache_index = None;
            }

            let last_index = self.actions.len() - 1;
            if cache_index != last_index {
                let Some(last_handle) = self.actions.get(last_index).copied() else {
                    continue;
                };
                self.actions.swap(cache_index, last_index);
                if let Some(slot) = self.action_arena.get_mut_handle(last_handle) {
                    slot.bookkeeping.cache_index = Some(cache_index);
                }
            }
            self.actions.pop();

            // Deallocate the action slot.
            drop(self.action_arena.remove_handle(*handle));
        }

        self.actions_by_clip.remove(&clip_uuid);
    }

    /// Deallocates all memory resources for a root object.
    fn uncache_root(&mut self, root: ObjectHandle) {
        let root_key = handle_key(root);

        let clip_uuids: Vec<Uuid> = self.actions_by_clip.keys().copied().collect();
        for clip_uuid in clip_uuids {
            let action = self
                .actions_by_clip
                .get(&clip_uuid)
                .and_then(|actions| actions.action_by_root.get(&root_key).copied());

            if let Some(action) = action {
                self.deactivate_action(action);
                self.remove_inactive_action(action);
            }
        }

        let bindings: Vec<Handle> = self
            .bindings_by_root_and_name
            .get(&root_key)
            .map_or_else(Vec::new, |by_name| by_name.values().copied().collect());

        for binding in bindings {
            if let Some(slot) = self.binding_arena.get_mut_handle(binding) {
                slot.restore_original_state();
            }
            let cache_index = self
                .binding_arena
                .get_handle(binding)
                .and_then(|binding| binding.cache_index);
            self.remove_inactive_binding(binding, cache_index);
        }
    }

    /// Deallocates all memory resources for an action.
    fn uncache_action(&mut self, clip_uuid: Uuid) {
        let root_key = self.root_key();
        let action = self
            .actions_by_clip
            .get(&clip_uuid)
            .and_then(|actions| actions.action_by_root.get(&root_key).copied());

        if let Some(action) = action {
            self.deactivate_action(action);
            self.remove_inactive_action(action);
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
/// The mixer is backed by generational arenas ([`Arena`]) and is `Send + Sync`,
/// so it can be used from rayon parallel iterators. See the [module
/// documentation](self) for the ownership model.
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
pub struct AnimationMixer {
    inner: MixerInner,
}

impl Default for AnimationMixer {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for AnimationMixer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AnimationMixer")
            .field("time", &self.inner.time)
            .field("time_scale", &self.inner.time_scale)
            .field("actions", &self.inner.actions.len())
            .field("bindings", &self.inner.bindings.len())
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
        Self {
            inner: MixerInner::new(root),
        }
    }

    /// Returns an instance of [`AnimationAction`] for the passed clip.
    ///
    /// If an action fitting the clip and root parameters doesn't yet exist, it
    /// will be created by this method. Calling this method several times with
    /// the same clip and root parameters always returns the same action.
    ///
    /// The returned value is a clone of the mixer's authoritative copy (see the
    /// module documentation); the action is activated eagerly.
    #[must_use]
    pub fn clip_action(&mut self, clip: &AnimationClip) -> AnimationAction {
        let root_key = self.inner.root_key();
        self.inner
            .clip_action(clip, root_key, clip.uuid, clip.blend_mode)
    }

    /// Returns an existing animation action for the passed clip.
    #[must_use]
    pub fn existing_action(&self, clip: &AnimationClip) -> Option<AnimationAction> {
        self.inner
            .existing_action(clip.uuid, self.inner.root_key())
    }

    /// Deactivates all previously scheduled actions on this mixer.
    pub fn stop_all_action(&mut self) -> &mut Self {
        self.inner.stop_all_action();
        self
    }

    /// Advances the global mixer time and updates the animation.
    ///
    /// This is usually done in the render loop by passing the delta time from a
    /// timer.
    pub fn update(&mut self, delta_time: f32) -> &mut Self {
        let events = self.inner.update(delta_time);
        self.dispatch_events(events);
        self
    }

    /// Sets the global mixer to a specific time and updates the animation accordingly.
    ///
    /// The input parameter is scaled by [`time_scale`](AnimationMixer::time_scale).
    pub fn set_time(&mut self, time: f32) -> &mut Self {
        let events = self.inner.set_time(time);
        self.dispatch_events(events);
        self
    }

    /// Advances the global mixer time and writes the active property bindings
    /// into `world`.
    ///
    /// This is the scene-graph write-back path: track paths are resolved
    /// against `world` and the animated values are written into the arena
    /// objects, so playing a clip actually moves the scene graph. Use
    /// [`update`](AnimationMixer::update) when no scene graph is available
    /// (the mixer then keeps its internal `bound_value` seam).
    pub fn update_with_world(&mut self, delta_time: f32, world: &mut World) -> &mut Self {
        self.inner.refresh_original_states(world);
        let events = self.inner.update(delta_time);
        self.inner.write_back(world);
        self.dispatch_events(events);
        self
    }

    /// Sets the global mixer to a specific time and writes the active
    /// property bindings into `world`.
    ///
    /// The input parameter is scaled by [`time_scale`](AnimationMixer::time_scale).
    pub fn set_time_with_world(&mut self, time: f32, world: &mut World) -> &mut Self {
        self.inner.refresh_original_states(world);
        let events = self.inner.set_time(time);
        self.inner.write_back(world);
        self.dispatch_events(events);
        self
    }

    /// Writes the active property bindings into `world` without advancing
    /// time.
    ///
    /// Call this after [`stop_all_action`](AnimationMixer::stop_all_action) to
    /// restore the original property values, or after mutating an action
    /// without advancing the mixer.
    pub fn write_back(&mut self, world: &mut World) -> &mut Self {
        self.inner.write_back(world);
        self
    }

    /// Returns this mixer's root object.
    #[must_use]
    pub fn get_root(&self) -> ObjectHandle {
        self.inner.root
    }

    /// Returns the global mixer time (in seconds).
    #[must_use]
    pub fn time(&self) -> f32 {
        self.inner.time
    }

    /// Returns the global time scale.
    #[must_use]
    pub fn time_scale(&self) -> f32 {
        self.inner.time_scale
    }

    /// Sets the global time scale.
    pub fn set_time_scale(&mut self, time_scale: f32) -> &mut Self {
        self.inner.time_scale = time_scale;
        self
    }

    /// Deallocates all memory resources for a clip.
    ///
    /// Before using this method make sure to call
    /// [`stop`](AnimationAction::stop) for all related actions.
    pub fn uncache_clip(&mut self, clip: &AnimationClip) -> &mut Self {
        self.inner.uncache_clip(clip.uuid);
        self
    }

    /// Deallocates all memory resources for a root object.
    ///
    /// Before using this method make sure to call
    /// [`stop`](AnimationAction::stop) for all related actions or alternatively
    /// [`stop_all_action`](AnimationMixer::stop_all_action).
    pub fn uncache_root(&mut self, root: ObjectHandle) -> &mut Self {
        self.inner.uncache_root(root);
        self
    }

    /// Deallocates all memory resources for an action.
    ///
    /// Before using this method make sure to call
    /// [`stop`](AnimationAction::stop) to deactivate the action.
    pub fn uncache_action(&mut self, clip: &AnimationClip) -> &mut Self {
        self.inner.uncache_action(clip.uuid);
        self
    }

    /// Total number of actions ever created (active + inactive).
    #[must_use]
    pub fn stats_actions_total(&self) -> usize {
        self.inner.actions.len()
    }

    /// Number of active actions.
    #[must_use]
    pub fn stats_actions_in_use(&self) -> usize {
        self.inner.n_active_actions
    }

    /// Total number of property bindings ever created.
    #[must_use]
    pub fn stats_bindings_total(&self) -> usize {
        self.inner.bindings.len()
    }

    /// Number of active property bindings.
    #[must_use]
    pub fn stats_bindings_in_use(&self) -> usize {
        self.inner.n_active_bindings
    }

    /// Total number of control interpolants ever lent.
    #[must_use]
    pub fn stats_control_interpolants_total(&self) -> usize {
        self.inner.control_interpolants.len()
    }

    /// Number of active control interpolants.
    #[must_use]
    pub fn stats_control_interpolants_in_use(&self) -> usize {
        self.inner.n_active_control_interpolants
    }

    /// Number of actions ever created.
    #[must_use]
    pub fn action_count(&self) -> usize {
        self.inner.actions.len()
    }

    /// Returns a clone of the action at region `index`, if it exists.
    #[must_use]
    pub fn action(&self, index: usize) -> Option<AnimationAction> {
        self.inner
            .actions
            .get(index)
            .copied()
            .and_then(|handle| {
                self.inner
                    .action_arena
                    .get_handle(handle)
                    .map(|slot| slot.action.clone())
            })
    }

    /// Calls `f` with the action at region `index`, if it exists.
    ///
    /// Returns `true` when the action existed.
    pub fn with_action(&mut self, index: usize, f: impl FnOnce(&mut AnimationAction)) -> bool {
        let Some(handle) = self.inner.actions.get(index).copied() else {
            return false;
        };
        let Some(slot) = self.inner.action_arena.get_mut_handle(handle) else {
            return false;
        };
        f(&mut slot.action);
        true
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
        self.inner.add_event_listener(event_type, listener)
    }

    /// Removes a previously registered event listener.
    ///
    /// Returns `true` when a listener was removed.
    pub fn remove_event_listener(&mut self, event_type: AnimationEventType, id: u64) -> bool {
        self.inner.remove_event_listener(event_type, id)
    }

    /// Returns `true` when a listener with `id` is registered.
    #[must_use]
    pub fn has_event_listener(&self, event_type: AnimationEventType, id: u64) -> bool {
        self.inner.has_event_listener(event_type, id)
    }

    /// Removes all event listeners.
    pub fn clear_event_listeners(&mut self) {
        self.inner.listeners.clear();
    }

    /// Dispatches events to the registered listeners.
    ///
    /// The listener map is taken out first so that callbacks may re-enter the
    /// mixer (mirroring JavaScript's synchronous dispatch).
    fn dispatch_events(&mut self, events: Vec<AnimationEvent>) {
        if events.is_empty() {
            return;
        }

        let mut listeners = std::mem::take(&mut self.inner.listeners);

        for event in &events {
            if let Some(listeners) = listeners.get_mut(&event.event_type) {
                for (_, listener) in listeners.iter_mut() {
                    listener(event);
                }
            }
        }

        self.inner.listeners = listeners;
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
///
/// Delegates to [`AnimationClip::subclip`].
#[must_use]
pub fn subclip(
    source_clip: &AnimationClip,
    name: &str,
    start_frame: f32,
    end_frame: f32,
    fps: f32,
) -> AnimationClip {
    AnimationClip::subclip(source_clip, name, start_frame, end_frame, fps)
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
/// check. The Rust port reports `true` for the smooth (Catmull-Rom) modes,
/// which is the r188 consolidation of the legacy cubic-spline modes.
fn is_gltf_cubic_spline(track: &KeyframeTrack) -> bool {
    track.get_interpolation().is_cubic()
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
        let reference_track_type = reference_track.value_type_name();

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
        let reference_value_size = reference_track.value_size();

        if is_gltf_cubic_spline(reference_track) {
            reference_offset = reference_value_size / 3;
        }

        let mut target_offset = 0;
        let target_value_size = target_clip.tracks[target_index].value_size();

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
            interpolant
                .evaluate(reference_time)
                .map_or_else(Vec::new, <[f32]>::to_vec)
        };

        // Conjugate the quaternion
        if reference_track_type == "quaternion" {
            let mut quaternion = Quaternion::from_array(&reference_value);
            quaternion.normalize();
            quaternion.conjugate();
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

    target_clip.blend_mode = AnimationBlendMode::Additive;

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
    use crate::animation_action::LoopMode;
    use crate::animation_clip::AnimationBlendMode;
    use crate::keyframe_track::{KeyframeTrack, NumberKeyframeTrack, QuaternionKeyframeTrack};
    use three_core::handle::Handle;

    fn obj(i: u32) -> ObjectHandle {
        ObjectHandle::from_handle(Handle::new(i, 0))
    }

    /// A minimal number track used by the tests.
    fn number_track(name: &str, times: Vec<f32>, values: Vec<f32>) -> KeyframeTrack {
        KeyframeTrack::Number(NumberKeyframeTrack::new(name, times, values))
    }

    /// A minimal quaternion track used by the tests.
    fn quaternion_track(name: &str, times: Vec<f32>, values: Vec<f32>) -> KeyframeTrack {
        KeyframeTrack::Quaternion(QuaternionKeyframeTrack::new(name, times, values))
    }

    /// A minimal number clip used by the tests.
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

    fn property_mixer(type_name: &str, value_size: usize) -> PropertyMixer {
        PropertyMixer::new(
            PropertyBinding::parse(".position[x]"),
            type_name,
            value_size,
            handle_key(obj(1)),
            ".position[x]",
        )
    }

    #[test]
    fn property_mixer_new_numeric_layout() {
        let mixer = property_mixer("number", 1);
        assert_eq!(mixer.value_size, 1);
        assert_eq!(mixer.buffer.len(), 5);
        assert!(!mixer.is_discrete);
        assert_eq!(mixer.cumulative_weight, 0.0);
        assert_eq!(mixer.use_count, 0);
        assert_eq!(mixer.reference_count, 0);
        assert_eq!(mixer.bound_value, vec![0.0]);
    }

    #[test]
    fn property_mixer_new_quaternion_layout() {
        let mixer = property_mixer("quaternion", 4);
        assert_eq!(mixer.buffer.len(), 4 * 6);
        assert_eq!(mixer.work_index, Some(5));
    }

    #[test]
    fn property_mixer_new_discrete_layout() {
        let mixer = property_mixer("bool", 1);
        assert!(mixer.is_discrete);
        assert_eq!(mixer.discrete_buffer.len(), 5);
        assert!(mixer.buffer.is_empty());
    }

    #[test]
    fn property_mixer_accumulate_first_weight_copies() {
        let mut mixer = property_mixer("number", 1);
        mixer.buffer[0] = 3.0;
        mixer.accumulate(0, 0.5);
        assert_eq!(mixer.buffer[1], 3.0);
        assert_eq!(mixer.cumulative_weight, 0.5);
    }

    #[test]
    fn property_mixer_accumulate_blends_weights() {
        let mut mixer = property_mixer("number", 1);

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
        let mut mixer = property_mixer("number", 1);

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
        let mut mixer = property_mixer("number", 1);
        mixer.buffer[1] = 5.0;
        mixer.buffer[2] = 5.0;
        // full weight: no blending against the original state
        mixer.cumulative_weight = 1.0;
        mixer.apply(0);
        assert_eq!(mixer.buffer[1], 5.0);
    }

    #[test]
    fn property_mixer_apply_writes_bound_value() {
        let mut mixer = property_mixer("number", 1);
        mixer.buffer[1] = 5.0;
        // accu1 differs from accu0 -> the change is detected and written back
        mixer.buffer[2] = 0.0;
        mixer.cumulative_weight = 1.0;
        mixer.apply(0);
        assert_eq!(mixer.bound_value, vec![5.0]);
    }

    #[test]
    fn property_mixer_accumulate_additive_numeric() {
        let mut mixer = property_mixer("number", 1);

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
        let mut mixer = property_mixer("quaternion", 4);
        mixer.buffer[0..4].copy_from_slice(&[0.0, 0.0, 0.0, 1.0]);
        mixer.accumulate_additive(1.0);
        // identity quaternion is (0,0,0,1)
        assert!((mixer.buffer[16] - 0.0).abs() < 1e-5);
        assert!((mixer.buffer[19] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn property_mixer_save_and_restore_original_state() {
        let mut mixer = property_mixer("number", 1);
        mixer.bound_value = vec![42.0];
        // `save_original_state` reads the bound property into the `orig` region
        // and then copies `orig` into both accus.
        mixer.save_original_state();
        assert_eq!(mixer.buffer[3], 42.0);
        assert_eq!(mixer.buffer[1], 42.0);
        assert_eq!(mixer.buffer[2], 42.0);
        assert_eq!(mixer.cumulative_weight, 0.0);
        assert_eq!(mixer.cumulative_weight_additive, 0.0);

        mixer.restore_original_state();
        assert_eq!(mixer.bound_value, vec![42.0]);
    }

    #[test]
    fn property_mixer_discrete_select() {
        let mut mixer = property_mixer("bool", 1);
        mixer.discrete_buffer[0] = MixerValue::Boolean(true);
        mixer.accumulate(0, 1.0);
        assert_eq!(mixer.discrete_buffer[1], MixerValue::Boolean(true));
    }

    #[test]
    fn property_mixer_slerp_in_place() {
        let mut mixer = property_mixer("quaternion", 4);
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
    fn mixer_with_root() {
        let mixer = AnimationMixer::with_root(obj(7));
        assert_eq!(mixer.get_root(), obj(7));
    }

    #[test]
    fn mixer_send_sync() {
        // v0.2.0 acceptance test: the arena-backed mixer must be shareable
        // across threads (rayon parallel iterators).
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<AnimationMixer>();
    }

    // Native-only (v0.4.0 wasm gate): rayon's global pool falls back to a
    // single thread on wasm32-unknown-unknown, so the parallel path is
    // exercised on native targets only.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn mixer_rayon_parallel() {
        use rayon::prelude::*;

        let clips: Vec<AnimationClip> = (0..8)
            .map(|i| number_clip(&format!("clip{i}"), &[0.0, 1.0], &[0.0, 1.0]))
            .collect();

        let times: Vec<f32> = clips
            .par_iter()
            .map(|clip| {
                let mut mixer = AnimationMixer::new();
                let _ = mixer.clip_action(clip);
                mixer.update(0.5);
                mixer.time()
            })
            .collect();

        assert_eq!(times.len(), 8);
        assert!(times.iter().all(|t| (*t - 0.5).abs() < 1e-6));
    }

    #[test]
    fn mixer_clip_action_caches_by_clip_uuid() {
        let mut mixer = AnimationMixer::new();
        let clip = number_clip("walk", &[0.0, 1.0], &[0.0, 1.0]);

        let a = mixer.clip_action(&clip);
        let b = mixer.clip_action(&clip);

        // `AnimationClip::clone` mints a fresh UUID (upstream parity), so the
        // cache identity is checked through the mixer, not the cloned clips.
        assert_eq!(a.get_clip().name, b.get_clip().name);
        assert_eq!(mixer.stats_actions_total(), 1);
        assert_eq!(mixer.stats_actions_in_use(), 1);

        let existing = mixer.existing_action(&clip).expect("action");
        assert_eq!(existing.get_clip().name, "walk");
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

        let _action_a = mixer.clip_action(&a);
        let _action_b = mixer.clip_action(&b);
        assert_eq!(mixer.stats_actions_total(), 2);
    }

    #[test]
    fn mixer_stop_all_action() {
        let mut mixer = AnimationMixer::new();
        let clip = number_clip("walk", &[0.0, 1.0], &[0.0, 1.0]);

        let _action = mixer.clip_action(&clip);
        assert_eq!(mixer.stats_actions_in_use(), 1);

        mixer.stop_all_action();
        assert_eq!(mixer.stats_actions_in_use(), 0);
        assert_eq!(mixer.stats_bindings_in_use(), 0);
    }

    #[test]
    fn mixer_update_advances_time() {
        let mut mixer = AnimationMixer::new();
        let clip = number_clip("walk", &[0.0, 1.0], &[0.0, 1.0]);
        let _action = mixer.clip_action(&clip);

        mixer.update(0.5);
        assert!((mixer.time() - 0.5).abs() < 1e-6);

        mixer.update(0.25);
        assert!((mixer.time() - 0.75).abs() < 1e-6);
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
        let _action = mixer.clip_action(&clip);

        mixer.set_time_scale(2.0);
        mixer.update(0.5);
        assert_eq!(mixer.time(), 1.0);

        // time_scale 0 pauses everything
        mixer.set_time_scale(0.0);
        mixer.update(1.0);
        assert_eq!(mixer.time(), 1.0);
    }

    #[test]
    fn mixer_set_time() {
        let mut mixer = AnimationMixer::new();
        let clip = number_clip("walk", &[0.0, 2.0], &[0.0, 1.0]);
        let _action = mixer.clip_action(&clip);

        mixer.update(0.5);
        assert!((mixer.time() - 0.5).abs() < 1e-6);

        mixer.set_time(0.25);
        assert!((mixer.time() - 0.25).abs() < 1e-6);
    }

    #[test]
    fn mixer_uncache_clip() {
        let mut mixer = AnimationMixer::new();
        let clip = number_clip("walk", &[0.0, 1.0], &[0.0, 1.0]);

        let _action = mixer.clip_action(&clip);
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

        let _action = mixer.clip_action(&clip);
        mixer.stop_all_action();

        mixer.uncache_action(&clip);
        assert_eq!(mixer.stats_actions_total(), 0);
        assert!(mixer.existing_action(&clip).is_none());
    }

    #[test]
    fn mixer_uncache_root() {
        let mut mixer = AnimationMixer::with_root(obj(3));
        let clip = number_clip("walk", &[0.0, 1.0], &[0.0, 1.0]);

        let _action = mixer.clip_action(&clip);
        mixer.stop_all_action();

        mixer.uncache_root(obj(3));
        assert_eq!(mixer.stats_actions_total(), 0);
        assert_eq!(mixer.stats_bindings_total(), 0);
    }

    #[test]
    fn mixer_multiple_actions_weight() {
        let mut mixer = AnimationMixer::new();
        let clip_a = number_clip("a", &[0.0, 2.0], &[0.0, 1.0]);
        let clip_b = number_clip("b", &[0.0, 2.0], &[0.0, 1.0]);

        let _action_a = mixer.clip_action(&clip_a);
        let _action_b = mixer.clip_action(&clip_b);

        assert_eq!(mixer.stats_actions_in_use(), 2);

        mixer.with_action(0, |action| {
            action.set_effective_weight(0.25);
        });
        mixer.with_action(1, |action| {
            action.set_effective_weight(0.75);
        });

        mixer.update(0.5);
        assert_eq!(mixer.stats_actions_in_use(), 2);

        let weight_a = mixer
            .action(0)
            .map_or(0.0, |action| action.get_effective_weight());
        let weight_b = mixer
            .action(1)
            .map_or(0.0, |action| action.get_effective_weight());
        assert!((weight_a - 0.25).abs() < 1e-6);
        assert!((weight_b - 0.75).abs() < 1e-6);
    }

    #[test]
    fn mixer_action_play_pause_stop_reset() {
        let mut mixer = AnimationMixer::new();
        let clip = number_clip("walk", &[0.0, 1.0], &[0.0, 1.0]);
        let _action = mixer.clip_action(&clip);

        mixer.with_action(0, |action| {
            assert!(action.is_running());
            action.set_paused(true);
        });
        assert!(!mixer.action(0).expect("action").is_running());

        mixer.with_action(0, |action| {
            action.set_paused(false);
        });
        assert!(mixer.action(0).expect("action").is_running());

        mixer.with_action(0, |action| {
            action.stop();
        });
        assert!(!mixer.action(0).expect("action").is_scheduled());
        assert_eq!(mixer.action(0).expect("action").time(), 0.0);
        assert!(mixer.action(0).expect("action").enabled());
    }

    #[test]
    fn mixer_action_set_loop_once() {
        let mut mixer = AnimationMixer::new();
        let clip = number_clip("walk", &[0.0, 1.0], &[0.0, 1.0]);
        let _action = mixer.clip_action(&clip);

        mixer.with_action(0, |action| {
            action.set_loop(LoopMode::Once, 1.0);
        });

        mixer.update(2.0);
        let action = mixer.action(0).expect("action");
        // LoopOnce clamps at the duration and disables the action
        assert!((action.time() - 1.0).abs() < 1e-6);
        assert!(!action.enabled());
    }

    #[test]
    fn mixer_action_clamp_when_finished() {
        let mut mixer = AnimationMixer::new();
        let clip = number_clip("walk", &[0.0, 1.0], &[0.0, 1.0]);
        let _action = mixer.clip_action(&clip);

        mixer.with_action(0, |action| {
            action.set_loop(LoopMode::Once, 1.0);
            action.set_clamp_when_finished(true);
        });

        mixer.update(2.0);
        let action = mixer.action(0).expect("action");
        assert!((action.time() - 1.0).abs() < 1e-6);
        assert!(action.paused());
        assert!(action.enabled());
    }

    #[test]
    fn mixer_action_set_duration() {
        let mut mixer = AnimationMixer::new();
        let clip = number_clip("walk", &[0.0, 1.0], &[0.0, 1.0]);
        let _action = mixer.clip_action(&clip);

        mixer.with_action(0, |action| {
            action.set_duration(2.0);
        });
        assert!((mixer.action(0).expect("action").time_scale() - 0.5).abs() < 1e-6);
    }

    #[test]
    fn mixer_action_sync_with() {
        let mut mixer = AnimationMixer::new();
        let clip_a = number_clip("a", &[0.0, 2.0], &[0.0, 1.0]);
        let clip_b = number_clip("b", &[0.0, 2.0], &[0.0, 1.0]);

        let _action_a = mixer.clip_action(&clip_a);
        let _action_b = mixer.clip_action(&clip_b);

        mixer.update(0.4);
        mixer.with_action(0, |action| {
            action.set_time_scale(2.0);
        });
        let source = mixer.action(0).expect("action");
        mixer.with_action(1, |action| {
            action.sync_with(&source);
        });
        let action_b = mixer.action(1).expect("action");
        assert!((action_b.time_scale() - 2.0).abs() < 1e-6);
    }

    #[test]
    fn mixer_action_fade_in_out() {
        let mut mixer = AnimationMixer::new();
        let clip = number_clip("walk", &[0.0, 2.0], &[0.0, 1.0]);
        let _action = mixer.clip_action(&clip);

        mixer.with_action(0, |action| {
            action.fade_in(1.0);
        });

        mixer.update(0.5);
        let weight = mixer
            .action(0)
            .map_or(0.0, |action| action.get_effective_weight());
        assert!((weight - 0.5).abs() < 1e-4);

        mixer.update(0.6);
        let weight = mixer
            .action(0)
            .map_or(0.0, |action| action.get_effective_weight());
        assert!((weight - 1.0).abs() < 1e-4);

        mixer.with_action(0, |action| {
            action.fade_out(1.0);
        });
        mixer.update(1.1);
        assert!(!mixer.action(0).expect("action").enabled());
    }

    #[test]
    fn mixer_action_warp_and_halt() {
        let mut mixer = AnimationMixer::new();
        let clip = number_clip("walk", &[0.0, 2.0], &[0.0, 1.0]);
        let _action = mixer.clip_action(&clip);

        mixer.with_action(0, |action| {
            action.warp(1.0, 0.0, 1.0);
        });
        mixer.update(1.5);
        assert!(mixer.action(0).expect("action").paused());
    }

    #[test]
    fn mixer_action_start_at() {
        let mut mixer = AnimationMixer::new();
        let clip = number_clip("walk", &[0.0, 2.0], &[0.0, 1.0]);
        let _action = mixer.clip_action(&clip);

        mixer.with_action(0, |action| {
            action.start_at(1.0);
        });

        mixer.update(0.5);
        assert_eq!(mixer.action(0).expect("action").time(), 0.0);

        mixer.update(0.5);
        assert!((mixer.action(0).expect("action").time() - 0.0).abs() < 1e-6);

        mixer.update(0.5);
        assert!((mixer.action(0).expect("action").time() - 0.5).abs() < 1e-6);
    }

    #[test]
    fn mixer_action_events() {
        let mut mixer = AnimationMixer::new();
        let clip = number_clip("walk", &[0.0, 1.0], &[0.0, 1.0]);
        let _action = mixer.clip_action(&clip);

        mixer.with_action(0, |action| {
            action.set_loop(LoopMode::Once, 1.0);
        });

        let (tx, rx) = std::sync::mpsc::channel();
        let id = mixer.add_event_listener(
            AnimationEventType::Finished,
            Box::new(move |event| {
                let _ = tx.send(event.direction);
            }),
        );
        assert!(mixer.has_event_listener(AnimationEventType::Finished, id));

        mixer.update(2.0);
        assert_eq!(rx.recv(), Ok(1.0));

        assert!(mixer.remove_event_listener(AnimationEventType::Finished, id));
        assert!(!mixer.has_event_listener(AnimationEventType::Finished, id));
    }

    #[test]
    fn mixer_loop_event() {
        let mut mixer = AnimationMixer::new();
        let clip = number_clip("walk", &[0.0, 1.0], &[0.0, 1.0]);
        let _action = mixer.clip_action(&clip);

        let (tx, rx) = std::sync::mpsc::channel();
        let _listener_id = mixer.add_event_listener(
            AnimationEventType::Loop,
            Box::new(move |event| {
                let _ = tx.send(event.loop_delta);
            }),
        );

        mixer.update(2.5);
        let observed: Vec<f32> = rx.try_iter().collect();
        assert!(!observed.is_empty());
        assert!(observed.iter().all(|d| *d > 0.0));
    }

    #[test]
    fn mixer_action_getters() {
        let mut mixer = AnimationMixer::new();
        let clip = number_clip("walk", &[0.0, 1.0], &[0.0, 1.0]);
        let _action = mixer.clip_action(&clip);

        let action = mixer.action(0).expect("action");
        assert_eq!(action.get_clip().name, "walk");
        assert_eq!(action.local_root(), Some(ObjectHandle::NULL));
        assert_eq!(action.loop_mode(), LoopMode::Repeat);
        assert_eq!(action.repetitions, f32::INFINITY);
        assert!(!action.clamp_when_finished());
        assert!(!action.zero_slerp());
        assert_eq!(action.weight(), 1.0);
        assert_eq!(action.time_scale(), 1.0);
        assert!(action.enabled());
        assert!(!action.paused());
        assert_eq!(action.interpolant_count(), 1);
    }

    #[test]
    fn mixer_action_debug() {
        let mut mixer = AnimationMixer::new();
        let clip = number_clip("walk", &[0.0, 1.0], &[0.0, 1.0]);
        let _action = mixer.clip_action(&clip);
        let debug = format!("{:?}", mixer.action(0).expect("action"));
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
    fn mixer_default() {
        let mixer = AnimationMixer::default();
        assert_eq!(mixer.time(), 0.0);
    }

    #[test]
    fn mixer_with_action_returns_false_for_missing_index() {
        let mut mixer = AnimationMixer::new();
        assert!(!mixer.with_action(0, |_| {}));
        assert!(mixer.action(0).is_none());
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
        assert_eq!(result.blend_mode, AnimationBlendMode::Additive);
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
        assert_eq!(result.blend_mode, AnimationBlendMode::Additive);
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
        assert_eq!(result.blend_mode, AnimationBlendMode::Additive);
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

    // -----------------------------------------------------------------------
    // Discrete accumulation / arena lifecycle
    // -----------------------------------------------------------------------

    #[test]
    fn property_mixer_discrete_accumulate_from() {
        let mut mixer = property_mixer("bool", 1);
        mixer.accumulate_discrete_from(0, 1.0, MixerValue::Boolean(true));
        assert_eq!(mixer.discrete_buffer[1], MixerValue::Boolean(true));
        assert_eq!(mixer.cumulative_weight, 1.0);

        mixer.accumulate_discrete_from(0, 0.25, MixerValue::Boolean(false));
        // select: mix = 0.25 / 1.25 = 0.2 < 0.5 -> keep the first value
        assert_eq!(mixer.discrete_buffer[1], MixerValue::Boolean(true));
    }

    #[test]
    fn mixer_arena_slots_are_recycled() {
        // Creating and uncaching clips reuses arena slots without leaking.
        let mut mixer = AnimationMixer::new();
        for i in 0..4 {
            let clip = number_clip(&format!("clip{i}"), &[0.0, 1.0], &[0.0, 1.0]);
            let _action = mixer.clip_action(&clip);
            mixer.stop_all_action();
            mixer.uncache_clip(&clip);
            assert_eq!(mixer.stats_actions_total(), 0);
            assert_eq!(mixer.stats_bindings_total(), 0);
        }
    }

    #[test]
    fn mixer_uncache_root_removes_bindings() {
        let mut mixer = AnimationMixer::with_root(obj(11));
        let clip = number_clip("walk", &[0.0, 1.0], &[0.0, 1.0]);
        let _action = mixer.clip_action(&clip);
        assert_eq!(mixer.stats_bindings_total(), 1);
        mixer.uncache_root(obj(11));
        assert_eq!(mixer.stats_bindings_total(), 0);
        assert_eq!(mixer.stats_actions_total(), 0);
    }
}
