//! `AnimationAction` — 1:1 port of Three.js r188
//! [`AnimationAction.js`](https://github.com/mrdoob/three.js/blob/dev/src/animation/AnimationAction.js).
//!
//! An action schedules the playback of an [`AnimationClip`]. The upstream class
//! holds a reference to its `AnimationMixer`; in Rust the mixer **owns** the
//! actions (no `Rc<RefCell<T>>`), so an action is a self-contained state
//! machine:
//!
//! * [`AnimationAction::new`] builds one interpolant per clip track via
//!   [`KeyframeTrack::create_interpolant`].
//! * [`AnimationAction::update`] advances time, computes the effective weight
//!   and evaluates every interpolant. [`AnimationAction::advance`] is the
//!   lower-level variant that returns `(clip_time, weight)` so the mixer can
//!   accumulate each interpolant result into its `PropertyMixer` itself.
//! * [`AnimationAction::play`] / [`AnimationAction::stop`] flip the local
//!   `active` flag; the mixer iterates its own action list, so the flag is
//!   advisory (upstream `_isActiveAction`).
//!
//! Fading and warping use two-keyframe linear control interpolants, exactly
//! like upstream's pooled `LinearInterpolant`s. Because `three-math`'s
//! interpolants are immutable after construction, each [`warp`](AnimationAction::warp) /
//! [`fade_in`](AnimationAction::fade_in) / [`fade_out`](AnimationAction::fade_out) call rebuilds the
//! control interpolant instead of mutating it in place (mathematically
//! equivalent for the two-keyframe case, and it also resets the cached
//! interval index).
//!
//! # Events
//!
//! [`AnimationAction::update`] queues [`AnimationActionEvent::Finished`] and
//! [`AnimationActionEvent::Loop`] events; the mixer drains them with
//! [`AnimationAction::take_events`] and forwards them to its
//! `EventDispatcher`.
//!
//! # Known limitation (parallel-agent integration)
//!
//! The crate's [`KeyframeInterpolant`] does not expose its interpolation
//! settings, so the cubic-spline ending modes (`zero_slope_at_start`,
//! `zero_slope_at_end`, ping-pong endings) are tracked in
//! [`AnimationAction::interpolant_settings`] but cannot yet be pushed into the
//! interpolants. This affects only smooth (Catmull-Rom) tracks; linear,
//! discrete and quaternion tracks are unaffected. Extending `KeyframeInterpolant`
//! with a settings accessor would make the internal `set_endings` step fully
//! functional.

//! JS-parity lint allowlist (the upstream algorithms rely on exact `==`
//! comparisons, float-to-int loop counts and six independent boolean flags):
#![allow(clippy::struct_excessive_bools)] // upstream has 6 independent bool fields
#![allow(clippy::cast_possible_truncation)] // Math.abs(loopDelta) is a float added to an int loop count
#![allow(clippy::cast_precision_loss)] // loopCount is a JS number
#![allow(clippy::float_cmp)] // exact `==` comparisons mirror the JS source

use crate::animation_clip::{AnimationBlendMode, AnimationClip};
use crate::interpolant::{Ending, InterpolantSettings, LinearInterpolant};
use crate::keyframe_track::{KeyframeInterpolant, KeyframeTrack};
use three_core::ObjectHandle;

/// Loop mode (upstream `LoopOnce` = 2200, `LoopRepeat` = 2201,
/// `LoopPingPong` = 2202).
///
/// The discriminants are the upstream numeric constants so that serialized
/// actions round-trip. The same constants live in `three_core::constants`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum LoopMode {
    /// Upstream `LoopOnce` (2200): play once and stop.
    Once = 2200,
    /// Upstream `LoopRepeat` (2201): loop forever (or `repetitions` times).
    /// Default.
    #[default]
    Repeat = 2201,
    /// Upstream `LoopPingPong` (2202): play forward then backward.
    PingPong = 2202,
}

impl LoopMode {
    /// Upstream `LoopOnce` (2200).
    pub const LOOP_ONCE: u32 = 2200;
    /// Upstream `LoopRepeat` (2201).
    pub const LOOP_REPEAT: u32 = 2201;
    /// Upstream `LoopPingPong` (2202).
    pub const LOOP_PING_PONG: u32 = 2202;

    /// Maps an upstream numeric constant to a mode, or `None` if unknown.
    #[must_use]
    pub const fn from_u32(value: u32) -> Option<Self> {
        match value {
            Self::LOOP_ONCE => Some(Self::Once),
            Self::LOOP_REPEAT => Some(Self::Repeat),
            Self::LOOP_PING_PONG => Some(Self::PingPong),
            _ => None,
        }
    }

    /// Returns the upstream numeric constant.
    #[must_use]
    pub const fn to_u32(self) -> u32 {
        self as u32
    }

    /// Returns the upstream constant name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Once => "LoopOnce",
            Self::Repeat => "LoopRepeat",
            Self::PingPong => "LoopPingPong",
        }
    }
}

impl From<u32> for LoopMode {
    /// Converts an upstream numeric constant into a mode.
    ///
    /// Unknown values fall back to [`LoopMode::Repeat`] (upstream would
    /// produce an invalid loop mode). Use [`LoopMode::from_u32`] for a
    /// fallible conversion.
    fn from(value: u32) -> Self {
        Self::from_u32(value).unwrap_or(Self::Repeat)
    }
}

/// An event emitted by [`AnimationAction::update`] (upstream
/// `mixer.dispatchEvent`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AnimationActionEvent {
    /// Upstream `{ type: 'finished', direction }`.
    Finished {
        /// Playback direction: `-1` when playing backwards, `1` otherwise.
        direction: f32,
    },
    /// Upstream `{ type: 'loop', loopDelta }`.
    Loop {
        /// Signed number of loops crossed.
        loop_delta: f32,
    },
}

/// An instance of `AnimationAction` schedules the playback of an animation
/// which is stored in [`AnimationClip`].
///
/// The struct is `Clone`: cloning copies the clip, the interpolants and all
/// playback state, so a mixer may hand out clones while keeping the
/// authoritative copy in its action list.
#[derive(Clone, Debug)]
pub struct AnimationAction {
    /// Defines how the animation is blended/combined when two or more
    /// animations are simultaneously played.
    pub blend_mode: AnimationBlendMode,
    /// The loop mode, set via [`AnimationAction::set_loop`].
    ///
    /// Named `loop_mode` because `loop` is a Rust keyword (upstream
    /// `action.loop`).
    pub loop_mode: LoopMode,
    /// The number of repetitions of the performed clip over the course of this
    /// action. Setting this has no effect when [`loop_mode`](Self::loop_mode)
    /// is [`LoopMode::Once`]. Default `Infinity`.
    pub repetitions: f32,
    /// The local time of this action (in seconds, starting with `0`).
    ///
    /// The value gets clamped or wrapped to `[0, clip.duration]` according to
    /// the loop state.
    pub time: f32,
    /// Scaling factor for [`time`](Self::time). A value of `0` pauses the
    /// animation; negative values play it backwards. Default `1`.
    pub time_scale: f32,
    /// The degree of influence of this action (in `[0, 1]`). Values between
    /// `0` (no impact) and `1` (full impact) blend several actions. Default `1`.
    pub weight: f32,
    /// If `true`, playback is paused. Default `false`.
    pub paused: bool,
    /// If `false`, the action is disabled and has no impact. Default `true`.
    pub enabled: bool,
    /// If `true`, the animation is automatically paused on its last frame.
    /// If `false`, [`enabled`](Self::enabled) is switched to `false` when the
    /// last loop finishes. Default `false`.
    pub clamp_when_finished: bool,
    /// Enables smooth interpolation at the start of the clip. Default `true`.
    pub zero_slope_at_start: bool,
    /// Enables smooth interpolation at the end of the clip. Default `true`.
    pub zero_slope_at_end: bool,
    /// Spec-mandated flag (CONTRACTS.md §8).
    ///
    /// **No upstream r188 equivalent exists** (`zeroSlerp` is not a member of
    /// Three.js `AnimationAction`). Reserved for quaternion zero-weight slerp
    /// behaviour; the update path currently ignores it.
    pub zero_slerp: bool,
    // --- private ---
    clip: AnimationClip,
    local_root: Option<ObjectHandle>,
    interpolants: Vec<KeyframeInterpolant>,
    interpolant_settings: InterpolantSettings,
    loop_count: i32,
    start_time: Option<f32>,
    effective_time_scale: f32,
    effective_weight: f32,
    time_scale_interpolant: Option<LinearInterpolant>,
    restore_time_scale: Option<f32>,
    weight_interpolant: Option<LinearInterpolant>,
    active: bool,
    mixer_time: f32,
    events: Vec<AnimationActionEvent>,
}

impl AnimationAction {
    /// Creates a new action for `clip`.
    ///
    /// The interpolants are built from the clip's tracks via
    /// [`KeyframeTrack::create_interpolant`]; `blend_mode` is normally
    /// [`AnimationClip::blend_mode`]. The mixer is not referenced: the
    /// `AnimationMixer` owns the actions and drives them with
    /// [`AnimationAction::update`].
    #[must_use]
    pub fn new(
        clip: AnimationClip,
        local_root: Option<ObjectHandle>,
        blend_mode: AnimationBlendMode,
    ) -> Self {
        let interpolants = clip
            .tracks
            .iter()
            .map(KeyframeTrack::create_interpolant)
            .collect();
        Self::with_interpolants(clip, interpolants, local_root, blend_mode)
    }

    /// Creates a new action for `clip` using the clip's own blend mode.
    #[must_use]
    pub fn from_clip(clip: AnimationClip, local_root: Option<ObjectHandle>) -> Self {
        let blend_mode = clip.blend_mode;
        Self::new(clip, local_root, blend_mode)
    }

    /// Creates an action with pre-built interpolants (one per track).
    ///
    /// This is the allocation-free path used by mixers that bind interpolants
    /// to property mixers themselves.
    #[must_use]
    pub fn with_interpolants(
        clip: AnimationClip,
        interpolants: Vec<KeyframeInterpolant>,
        local_root: Option<ObjectHandle>,
        blend_mode: AnimationBlendMode,
    ) -> Self {
        Self {
            blend_mode,
            loop_mode: LoopMode::Repeat,
            repetitions: f32::INFINITY,
            time: 0.0,
            time_scale: 1.0,
            weight: 1.0,
            paused: false,
            enabled: true,
            clamp_when_finished: false,
            zero_slope_at_start: true,
            zero_slope_at_end: true,
            zero_slerp: false,
            clip,
            local_root,
            interpolants,
            interpolant_settings: InterpolantSettings {
                ending_start: Ending::ZeroCurvature,
                ending_end: Ending::ZeroCurvature,
            },
            loop_count: -1,
            start_time: None,
            effective_time_scale: 1.0,
            effective_weight: 1.0,
            time_scale_interpolant: None,
            restore_time_scale: None,
            weight_interpolant: None,
            active: false,
            mixer_time: 0.0,
            events: Vec::new(),
        }
    }

    // ------------------------------------------------------------------
    // Playback control
    // ------------------------------------------------------------------

    /// Starts the playback of the animation.
    pub fn play(&mut self) -> &mut Self {
        self.active = true;
        self
    }

    /// Pauses the playback of the animation.
    pub fn pause(&mut self) -> &mut Self {
        self.paused = true;
        self
    }

    /// Stops the playback of the animation.
    pub fn stop(&mut self) -> &mut Self {
        self.active = false;
        self.reset()
    }

    /// Resets the playback of the animation.
    pub fn reset(&mut self) -> &mut Self {
        self.paused = false;
        self.enabled = true;
        self.time = 0.0; // restart clip
        self.loop_count = -1; // forget previous loops
        self.start_time = None; // forget scheduling
        self.stop_fading().stop_warping()
    }

    /// Returns `true` if the animation is running.
    #[must_use]
    pub fn is_running(&self) -> bool {
        self.enabled
            && !self.paused
            && self.time_scale != 0.0
            && self.start_time.is_none()
            && self.active
    }

    /// Returns `true` when [`play`](Self::play) has been called.
    #[must_use]
    pub fn is_scheduled(&self) -> bool {
        self.active
    }

    /// Returns `true` when the action is active in its mixer.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.active
    }

    /// Marks the action active/inactive (mixer bookkeeping).
    pub fn set_active(&mut self, active: bool) -> &mut Self {
        self.active = active;
        self
    }

    /// Defines the time when the animation should start.
    ///
    /// The time is compared against the global mixer time (see
    /// `AnimationMixer::time`), so to start after a delay pass
    /// `mixer.time() + delay`.
    pub fn start_at(&mut self, time: f32) -> &mut Self {
        self.start_time = Some(time);
        self
    }

    /// Configures the loop settings for this action.
    ///
    /// Accepts either a [`LoopMode`] or an upstream numeric constant
    /// (`2200` / `2201` / `2202`) through [`Into`].
    pub fn set_loop<M: Into<LoopMode>>(&mut self, mode: M, repetitions: f32) -> &mut Self {
        self.loop_mode = mode.into();
        self.repetitions = repetitions;
        self
    }

    /// Sets the effective weight of this action.
    ///
    /// An action has no effect and thus an effective weight of zero when the
    /// action is disabled.
    pub fn set_effective_weight(&mut self, weight: f32) -> &mut Self {
        self.weight = weight;
        // note: same logic as when updated at runtime
        self.effective_weight = if self.enabled { weight } else { 0.0 };
        self.stop_fading()
    }

    /// Returns the effective weight of this action.
    #[must_use]
    pub fn get_effective_weight(&self) -> f32 {
        self.effective_weight
    }

    /// Fades the animation in by increasing its weight gradually from `0` to
    /// `1`, within the passed time interval.
    pub fn fade_in(&mut self, duration: f32) -> &mut Self {
        self.schedule_fading(duration, 0.0, 1.0)
    }

    /// Fades the animation out by decreasing its weight gradually from `1` to
    /// `0`, within the passed time interval.
    ///
    /// When the fade completes, [`enabled`](Self::enabled) is set to `false`,
    /// so call [`reset`](Self::reset) before fading the action in again.
    pub fn fade_out(&mut self, duration: f32) -> &mut Self {
        self.schedule_fading(duration, 1.0, 0.0)
    }

    /// Causes this action to fade in and `fade_out_action` to fade out,
    /// within the passed time interval.
    pub fn cross_fade_from(
        &mut self,
        fade_out_action: &mut AnimationAction,
        duration: f32,
        warp: bool,
    ) -> &mut Self {
        fade_out_action.fade_out(duration);
        self.fade_in(duration);

        if warp {
            let fade_in_duration = self.clip.duration;
            let fade_out_duration = fade_out_action.clip.duration;

            let start_end_ratio = fade_out_duration / fade_in_duration;
            let end_start_ratio = fade_in_duration / fade_out_duration;

            fade_out_action.restore_time_scale = Some(fade_out_action.time_scale);
            self.restore_time_scale = Some(self.time_scale);

            fade_out_action.warp(1.0, start_end_ratio, duration);
            self.warp(end_start_ratio, 1.0, duration);
        }

        self
    }

    /// Causes this action to fade out and `fade_in_action` to fade in,
    /// within the passed time interval.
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
        self.weight_interpolant = None;
        self
    }

    /// Sets the effective time scale of this action.
    ///
    /// An action has no effect and thus an effective time scale of zero when
    /// the action is paused.
    pub fn set_effective_time_scale(&mut self, time_scale: f32) -> &mut Self {
        self.time_scale = time_scale;
        self.effective_time_scale = if self.paused { 0.0 } else { time_scale };
        self.stop_warping()
    }

    /// Returns the effective time scale of this action.
    #[must_use]
    pub fn get_effective_time_scale(&self) -> f32 {
        self.effective_time_scale
    }

    /// Sets the duration for a single loop of this action.
    pub fn set_duration(&mut self, duration: f32) -> &mut Self {
        self.time_scale = self.clip.duration / duration;
        self.stop_warping()
    }

    /// Synchronizes this action with the passed other action.
    pub fn sync_with(&mut self, action: &AnimationAction) -> &mut Self {
        self.time = action.time;
        self.time_scale = action.time_scale;
        self.stop_warping()
    }

    /// Decelerates this animation's speed to `0` within the passed time
    /// interval.
    pub fn halt(&mut self, duration: f32) -> &mut Self {
        self.warp(self.effective_time_scale, 0.0, duration)
    }

    /// Changes the playback speed, within the passed time interval, by
    /// modifying [`time_scale`](Self::time_scale) gradually from
    /// `start_time_scale` to `end_time_scale`.
    pub fn warp(&mut self, start_time_scale: f32, end_time_scale: f32, duration: f32) -> &mut Self {
        let now = self.mixer_time;
        let time_scale = self.time_scale;
        self.time_scale_interpolant = Some(LinearInterpolant::new(
            vec![now, now + duration],
            vec![start_time_scale / time_scale, end_time_scale / time_scale],
            1,
        ));
        self
    }

    /// Stops any scheduled warping which is applied to this action.
    pub fn stop_warping(&mut self) -> &mut Self {
        self.time_scale_interpolant = None;
        self.restore_time_scale = None;
        self
    }

    /// Sets [`clamp_when_finished`](Self::clamp_when_finished).
    pub fn set_clamp_when_finished(&mut self, clamp: bool) -> &mut Self {
        self.clamp_when_finished = clamp;
        self
    }

    // ------------------------------------------------------------------
    // Accessors
    // ------------------------------------------------------------------

    /// Returns the animation clip of this action (upstream `getClip`).
    ///
    /// Cloning an [`AnimationClip`] generates a fresh UUID (upstream
    /// `new this.constructor(...)`); borrow it with [`clip`](Self::clip) when
    /// identity matters.
    #[must_use]
    pub fn get_clip(&self) -> AnimationClip {
        self.clip.clone()
    }

    /// Borrows the animation clip of this action.
    #[must_use]
    pub fn clip(&self) -> &AnimationClip {
        &self.clip
    }

    /// Returns the root object of this action, if one was provided.
    #[must_use]
    pub fn local_root(&self) -> Option<ObjectHandle> {
        self.local_root
    }

    /// Alias of [`local_root`](Self::local_root) (upstream `getRoot`).
    #[must_use]
    pub fn get_root(&self) -> Option<ObjectHandle> {
        self.local_root
    }

    /// Returns the clip's duration in seconds.
    #[must_use]
    pub fn duration(&self) -> f32 {
        self.clip.duration
    }

    /// Returns the interpolants, one per clip track.
    #[must_use]
    pub fn interpolants(&self) -> &[KeyframeInterpolant] {
        &self.interpolants
    }

    /// Returns the interpolants mutably (mixer evaluation path).
    #[must_use]
    pub fn interpolants_mut(&mut self) -> &mut [KeyframeInterpolant] {
        &mut self.interpolants
    }

    /// Returns the number of interpolants (one per clip track).
    #[must_use]
    pub fn interpolant_count(&self) -> usize {
        self.interpolants.len()
    }

    /// Returns the ending settings shared by all interpolants of this action.
    #[must_use]
    pub fn interpolant_settings(&self) -> InterpolantSettings {
        self.interpolant_settings
    }

    /// Returns the global mixer time this action was last updated with.
    #[must_use]
    pub fn mixer_time(&self) -> f32 {
        self.mixer_time
    }

    /// Returns the `enabled` flag.
    #[must_use]
    pub fn enabled(&self) -> bool {
        self.enabled
    }

    /// Sets the `enabled` flag.
    pub fn set_enabled(&mut self, enabled: bool) -> &mut Self {
        self.enabled = enabled;
        self
    }

    /// Returns the `paused` flag.
    #[must_use]
    pub fn paused(&self) -> bool {
        self.paused
    }

    /// Sets the `paused` flag.
    pub fn set_paused(&mut self, paused: bool) -> &mut Self {
        self.paused = paused;
        self
    }

    /// Returns the weight.
    #[must_use]
    pub fn weight(&self) -> f32 {
        self.weight
    }

    /// Sets the weight.
    pub fn set_weight(&mut self, weight: f32) -> &mut Self {
        self.weight = weight;
        self
    }

    /// Returns the local time.
    #[must_use]
    pub fn time(&self) -> f32 {
        self.time
    }

    /// Sets the local time.
    pub fn set_time(&mut self, time: f32) -> &mut Self {
        self.time = time;
        self
    }

    /// Returns the time scale.
    #[must_use]
    pub fn time_scale(&self) -> f32 {
        self.time_scale
    }

    /// Sets the time scale.
    pub fn set_time_scale(&mut self, time_scale: f32) -> &mut Self {
        self.time_scale = time_scale;
        self
    }

    /// Returns the loop mode.
    #[must_use]
    pub fn loop_mode(&self) -> LoopMode {
        self.loop_mode
    }

    /// Returns the number of repetitions.
    #[must_use]
    pub fn repetitions(&self) -> f32 {
        self.repetitions
    }

    /// Returns the blend mode.
    #[must_use]
    pub fn blend_mode(&self) -> AnimationBlendMode {
        self.blend_mode
    }

    /// Returns the `clamp_when_finished` flag.
    #[must_use]
    pub fn clamp_when_finished(&self) -> bool {
        self.clamp_when_finished
    }

    /// Returns the `zero_slerp` flag.
    #[must_use]
    pub fn zero_slerp(&self) -> bool {
        self.zero_slerp
    }

    // ------------------------------------------------------------------
    // Update
    // ------------------------------------------------------------------

    /// Advances the action by `delta_time` seconds and returns the effective
    /// weight for this frame.
    ///
    /// `mixer_time` is the mixer's global time (used to evaluate fading /
    /// warping control interpolants); `time_direction` is `+1` for forward
    /// playback, `-1` for reverse and `0` when the mixer is paused.
    ///
    /// This is the upstream `_update(time, deltaTime, timeDirection,
    /// accuIndex)` minus property accumulation: every interpolant is
    /// evaluated at the computed clip time, and the mixer accumulates the
    /// results into its property mixers (see [`advance`](Self::advance)).
    pub fn update(&mut self, mixer_time: f32, delta_time: f32, time_direction: f32) -> f32 {
        let (clip_time, weight) = self.advance(mixer_time, delta_time, time_direction);
        if weight > 0.0 {
            for interpolant in &mut self.interpolants {
                let _ = interpolant.evaluate(clip_time);
            }
        }
        weight
    }

    /// Advances time and weight without evaluating the interpolants.
    ///
    /// Returns `(clip_time, weight)`. The mixer uses this to evaluate each
    /// interpolant and accumulate its result into the matching property mixer
    /// in one pass (normal vs. additive blend mode).
    pub fn advance(&mut self, mixer_time: f32, delta_time: f32, time_direction: f32) -> (f32, f32) {
        self.mixer_time = mixer_time;

        if !self.enabled {
            // call update_weight() to update effective_weight
            self.update_weight(mixer_time);
            return (self.time, 0.0);
        }

        let mut delta_time = delta_time;

        if let Some(start_time) = self.start_time {
            // check for scheduled start of action
            let time_running = (mixer_time - start_time) * time_direction;
            if time_running < 0.0 || time_direction == 0.0 {
                delta_time = 0.0;
            } else {
                self.start_time = None; // unschedule
                delta_time = time_direction * time_running;
            }
        }

        // apply time scale and advance time
        delta_time *= self.update_time_scale(mixer_time);
        let clip_time = self.update_time(delta_time);

        // note: update_time may disable the action resulting in an
        // effective weight of 0
        let weight = self.update_weight(mixer_time);

        (clip_time, weight)
    }

    /// Standalone convenience: advances the action using its own local clock.
    ///
    /// Equivalent to `update(mixer_time + delta_time, delta_time, sign)`.
    pub fn update_local(&mut self, delta_time: f32) -> f32 {
        let time_direction = if delta_time < 0.0 {
            -1.0
        } else if delta_time > 0.0 {
            1.0
        } else {
            0.0
        };
        let mixer_time = self.mixer_time + delta_time;
        self.update(mixer_time, delta_time, time_direction)
    }

    /// Drains the events queued by the last [`update`](Self::update) calls.
    pub fn take_events(&mut self) -> Vec<AnimationActionEvent> {
        std::mem::take(&mut self.events)
    }

    // ------------------------------------------------------------------
    // Internal (upstream private methods)
    // ------------------------------------------------------------------

    /// Updates the effective weight, honouring an active fade.
    fn update_weight(&mut self, time: f32) -> f32 {
        let mut weight = 0.0;
        if self.enabled {
            weight = self.weight;
            let mut has_interpolant = false;
            let mut interpolant_value = 1.0;
            let mut finished = false;
            if let Some(interpolant) = self.weight_interpolant.as_mut() {
                has_interpolant = true;
                interpolant_value = interpolant.evaluate(time).first().copied().unwrap_or(0.0);
                finished = time > interpolant.parameter_positions()[1];
            }
            if has_interpolant {
                weight *= interpolant_value;
                if finished {
                    self.stop_fading();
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
            let mut has_interpolant = false;
            let mut interpolant_value = 1.0;
            let mut finished = false;
            if let Some(interpolant) = self.time_scale_interpolant.as_mut() {
                has_interpolant = true;
                interpolant_value = interpolant.evaluate(time).first().copied().unwrap_or(0.0);
                finished = time > interpolant.parameter_positions()[1];
            }
            if has_interpolant {
                time_scale *= interpolant_value;
                if finished {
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
                    self.stop_warping();
                }
            }
        }
        self.effective_time_scale = time_scale;
        time_scale
    }

    /// Advances the local time according to the loop mode, returning the clip
    /// time to evaluate the interpolants at.
    #[allow(clippy::too_many_lines)]
    fn update_time(&mut self, delta_time: f32) -> f32 {
        let duration = self.clip.duration;
        let loop_mode = self.loop_mode;

        let mut time = self.time + delta_time;
        let mut loop_count = self.loop_count;

        let ping_pong = loop_mode == LoopMode::PingPong;

        if delta_time == 0.0 {
            if loop_count == -1 {
                return time;
            }
            return if ping_pong && (loop_count & 1) == 1 {
                duration - time
            } else {
                time
            };
        }

        if loop_mode == LoopMode::Once {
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
                return time;
            }

            if self.clamp_when_finished {
                self.paused = true;
            } else {
                self.enabled = false;
            }

            self.time = time;

            self.events.push(AnimationActionEvent::Finished {
                direction: if delta_time < 0.0 { -1.0 } else { 1.0 },
            });

            return time;
        }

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
            // A zero-duration clip has no finite loop delta (`time / 0` is
            // NaN at t == 0 and +/-Inf otherwise); clamp to t = 0 and count
            // one wrap per update in the travel direction.
            let loop_delta = if duration == 0.0 {
                time = 0.0;
                if delta_time > 0.0 {
                    1.0
                } else if delta_time < 0.0 {
                    -1.0
                } else {
                    0.0
                }
            } else {
                (time / duration).floor() // signed
            };
            if duration != 0.0 {
                time -= duration * loop_delta;
            }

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

                self.events.push(AnimationActionEvent::Finished {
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

                self.events.push(AnimationActionEvent::Loop { loop_delta });
            }
        } else {
            self.loop_count = loop_count;
            self.time = time;
        }

        if ping_pong && (loop_count & 1) == 1 {
            // invert time for the "pong round"
            return duration - time;
        }

        time
    }

    /// Updates the interpolant ending settings.
    ///
    /// See the module docs: `KeyframeInterpolant` does not yet expose its
    /// settings, so the computed settings are stored on the action (readable
    /// through [`interpolant_settings`](Self::interpolant_settings)) but not
    /// pushed into the interpolants.
    fn set_endings(&mut self, at_start: bool, at_end: bool, ping_pong: bool) {
        let settings = &mut self.interpolant_settings;

        if ping_pong {
            settings.ending_start = Ending::ZeroSlope;
            settings.ending_end = Ending::ZeroSlope;
        } else {
            // assuming for LoopOnce atStart == atEnd == true
            settings.ending_start = if at_start {
                if self.zero_slope_at_start {
                    Ending::ZeroSlope
                } else {
                    Ending::ZeroCurvature
                }
            } else {
                Ending::WrapAround
            };

            settings.ending_end = if at_end {
                if self.zero_slope_at_end {
                    Ending::ZeroSlope
                } else {
                    Ending::ZeroCurvature
                }
            } else {
                Ending::WrapAround
            };
        }
    }

    /// Schedules a weight fade.
    fn schedule_fading(&mut self, duration: f32, weight_now: f32, weight_then: f32) -> &mut Self {
        let now = self.mixer_time;
        self.weight_interpolant = Some(LinearInterpolant::new(
            vec![now, now + duration],
            vec![weight_now, weight_then],
            1,
        ));
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::animation_clip::AnimationClip;
    use crate::keyframe_track::{InterpolateMode, NumberKeyframeTrack};

    /// Builds a clip with one linear number track spanning `[0, duration]`.
    fn test_clip(duration: f32) -> AnimationClip {
        let track =
            NumberKeyframeTrack::new(".position[x]".into(), vec![0.0, duration], vec![0.0, 1.0]);
        let mut clip = AnimationClip::new("test").with_track(KeyframeTrack::Number(track));
        clip.reset_duration();
        clip
    }

    fn make_action(duration: f32) -> AnimationAction {
        AnimationAction::from_clip(test_clip(duration), None)
    }

    fn near(a: f32, b: f32) -> bool {
        (a - b).abs() <= 1e-6
    }

    #[test]
    fn action_defaults() {
        let mut action = make_action(1.0);
        assert_eq!(action.blend_mode, AnimationBlendMode::Normal);
        assert_eq!(action.loop_mode, LoopMode::Repeat);
        assert_eq!(action.repetitions, f32::INFINITY);
        assert_eq!(action.time, 0.0);
        assert_eq!(action.time_scale, 1.0);
        assert_eq!(action.weight, 1.0);
        assert!(!action.paused);
        assert!(action.enabled);
        assert!(!action.clamp_when_finished);
        assert!(action.zero_slope_at_start);
        assert!(action.zero_slope_at_end);
        assert!(!action.zero_slerp);
        assert_eq!(action.interpolant_count(), 1);
        assert_eq!(action.duration(), 1.0);
        assert!(!action.is_scheduled());
        assert!(!action.is_running());
        assert_eq!(action.get_effective_weight(), 1.0);
        assert_eq!(action.get_effective_time_scale(), 1.0);
        assert!(action.take_events().is_empty());
    }

    #[test]
    fn action_play_pause_stop_reset() {
        let mut action = make_action(1.0);
        action.play();
        assert!(action.is_scheduled());
        assert!(action.is_running());

        action.pause();
        assert!(action.paused);
        assert!(!action.is_running());

        action.reset();
        assert!(!action.paused);
        assert!(action.enabled);
        assert_eq!(action.time, 0.0);
        assert_eq!(action.loop_count, -1);
        assert!(action.is_scheduled());

        action.stop();
        assert!(!action.is_scheduled());
        assert_eq!(action.time, 0.0);
        assert!(action.enabled);
    }

    #[test]
    fn action_set_loop() {
        let mut action = make_action(1.0);
        action.set_loop(LoopMode::Once, 1.0);
        assert_eq!(action.loop_mode, LoopMode::Once);
        assert_eq!(action.repetitions, 1.0);

        action.set_loop(LoopMode::PingPong, 3.0);
        assert_eq!(action.loop_mode, LoopMode::PingPong);
        assert_eq!(action.repetitions, 3.0);

        // upstream numeric constants are accepted through Into
        action.set_loop(2200u32, 2.0);
        assert_eq!(action.loop_mode, LoopMode::Once);
        action.set_loop(LoopMode::LOOP_REPEAT, 4.0);
        assert_eq!(action.loop_mode, LoopMode::Repeat);
    }

    #[test]
    fn action_set_effective_weight_time_scale() {
        let mut action = make_action(1.0);
        action.set_effective_weight(0.5);
        assert_eq!(action.weight, 0.5);
        assert_eq!(action.get_effective_weight(), 0.5);

        // disabled -> effective weight 0
        action.set_enabled(false);
        action.set_effective_weight(0.5);
        assert_eq!(action.get_effective_weight(), 0.0);
        action.set_enabled(true);

        action.set_effective_time_scale(2.0);
        assert_eq!(action.time_scale, 2.0);
        assert_eq!(action.get_effective_time_scale(), 2.0);

        // paused -> effective time scale 0
        action.set_paused(true);
        action.set_effective_time_scale(2.0);
        assert_eq!(action.get_effective_time_scale(), 0.0);
        action.set_paused(false);
        action.update(0.0, 0.0, 1.0);
        assert_eq!(action.get_effective_time_scale(), 2.0);
    }

    #[test]
    fn action_set_duration() {
        let mut action = make_action(2.0);
        action.set_duration(1.0);
        assert_eq!(action.time_scale, 2.0);
        action.set_duration(4.0);
        assert_eq!(action.time_scale, 0.5);
        // set_duration also stops warping; the effective time scale is
        // recomputed on the next update (upstream parity)
        action.warp(1.0, 2.0, 1.0);
        action.set_duration(1.0);
        assert_eq!(action.time_scale, 2.0);
        action.update(0.0, 0.0, 1.0);
        assert_eq!(action.get_effective_time_scale(), 2.0);
    }

    #[test]
    fn action_clamp_when_finished() {
        let mut action = make_action(1.0);
        action.set_loop(LoopMode::Once, 1.0);
        action.set_clamp_when_finished(true);
        action.update(0.0, 2.0, 1.0);
        assert!(action.paused);
        assert!(action.enabled);
        assert_eq!(action.time, 1.0);
        assert_eq!(
            action.take_events(),
            vec![AnimationActionEvent::Finished { direction: 1.0 }]
        );

        let mut action = make_action(1.0);
        action.set_loop(LoopMode::Once, 1.0);
        action.set_clamp_when_finished(false);
        action.update(0.0, 2.0, 1.0);
        assert!(!action.paused);
        assert!(!action.enabled);
        assert_eq!(action.time, 1.0);
    }

    #[test]
    fn action_sync_with() {
        let mut a = make_action(1.0);
        let mut b = make_action(2.0);
        b.time = 0.75;
        b.time_scale = 2.0;
        a.sync_with(&b);
        assert_eq!(a.time, 0.75);
        assert_eq!(a.time_scale, 2.0);

        // sync_with stops warping; the effective time scale is recomputed on
        // the next update (upstream parity)
        a.warp(1.0, 2.0, 1.0);
        a.sync_with(&b);
        assert_eq!(a.time_scale, 2.0);
        a.update(0.0, 0.0, 1.0);
        assert_eq!(a.get_effective_time_scale(), 2.0);
    }

    #[test]
    fn action_warp() {
        let mut action = make_action(1.0);
        action.update(0.0, 0.0, 1.0); // synchronize mixer_time = 0
        action.warp(1.0, 0.5, 1.0);

        // mid-warp: effective time scale is the linear blend 1.0 -> 0.5
        action.update(0.5, 0.0, 1.0);
        assert!(near(action.get_effective_time_scale(), 0.75));

        // after the warp: the final time scale is applied and warping stops
        action.update(1.5, 0.0, 1.0);
        assert!(near(action.get_effective_time_scale(), 0.5));
        assert!(near(action.time_scale, 0.5));

        // halt decelerates to zero and pauses
        let mut action = make_action(1.0);
        action.update(0.0, 0.0, 1.0);
        action.halt(1.0);
        action.update(2.0, 0.0, 1.0);
        assert!(action.paused);
        assert!(near(action.get_effective_time_scale(), 0.0));
    }

    #[test]
    fn action_cross_fade_from_to() {
        let mut a = make_action(1.0);
        let mut b = make_action(2.0);

        // a fades out, b fades in
        a.cross_fade_to(&mut b, 1.0, false);

        a.update(0.0, 0.0, 1.0);
        b.update(0.0, 0.0, 1.0);
        assert!(near(a.get_effective_weight(), 1.0));
        assert!(near(b.get_effective_weight(), 0.0));

        a.update(0.5, 0.0, 1.0);
        b.update(0.5, 0.0, 1.0);
        assert!(near(a.get_effective_weight(), 0.5));
        assert!(near(b.get_effective_weight(), 0.5));

        a.update(1.5, 0.0, 1.0);
        b.update(1.5, 0.0, 1.0);
        assert!(near(a.get_effective_weight(), 0.0));
        assert!(near(b.get_effective_weight(), 1.0));
        assert!(!a.enabled); // faded out -> disabled
        assert!(b.enabled);

        // cross_fade_from is the mirror image
        let mut c = make_action(1.0);
        let mut d = make_action(1.0);
        c.cross_fade_from(&mut d, 1.0, false);
        c.update(1.5, 0.0, 1.0);
        d.update(1.5, 0.0, 1.0);
        assert!(near(c.get_effective_weight(), 1.0));
        assert!(near(d.get_effective_weight(), 0.0));
    }

    #[test]
    fn action_cross_fade_warp() {
        let mut a = make_action(1.0);
        let mut b = make_action(2.0);
        a.cross_fade_to(&mut b, 1.0, true);

        // warping scales time by duration ratios: a (1s clip, fading out)
        // slows to x0.5, b (2s clip, fading in) speeds up to x2
        a.update(0.0, 0.0, 1.0);
        b.update(0.0, 0.0, 1.0);
        assert!(near(a.get_effective_time_scale(), 1.0));
        assert!(near(b.get_effective_time_scale(), 2.0));

        // once the warp finishes, cross_fade restores the original time scales
        a.update(1.5, 0.0, 1.0);
        b.update(1.5, 0.0, 1.0);
        assert!(near(a.time_scale, 1.0));
        assert!(near(b.time_scale, 1.0));
    }

    #[test]
    fn action_fade_in_out() {
        let mut action = make_action(1.0);
        action.fade_in(1.0);
        action.update(0.0, 0.0, 1.0);
        assert!(near(action.get_effective_weight(), 0.0));
        action.update(0.5, 0.0, 1.0);
        assert!(near(action.get_effective_weight(), 0.5));
        action.update(1.5, 0.0, 1.0);
        assert!(near(action.get_effective_weight(), 1.0));
        assert!(action.enabled);

        action.fade_out(1.0); // scheduled at mixer_time = 1.5
        action.update(2.0, 0.0, 1.0);
        assert!(near(action.get_effective_weight(), 0.5));
        action.update(3.5, 0.0, 1.0);
        assert!(near(action.get_effective_weight(), 0.0));
        assert!(!action.enabled); // faded out

        // reset re-enables; the effective weight is recomputed on the next
        // update (upstream parity)
        action.reset();
        assert!(action.enabled);
        action.update(0.0, 0.0, 1.0);
        assert_eq!(action.get_effective_weight(), 1.0);
    }

    #[test]
    fn action_enabled_paused() {
        let mut action = make_action(1.0);
        action.set_enabled(false);
        let weight = action.update(0.0, 1.0, 1.0);
        assert_eq!(weight, 0.0);
        assert_eq!(action.get_effective_weight(), 0.0);
        assert_eq!(action.time, 0.0); // time did not advance

        action.set_enabled(true);
        action.set_paused(true);
        action.update(0.0, 1.0, 1.0);
        assert_eq!(action.time, 0.0); // paused -> zero effective time scale
        assert_eq!(action.get_effective_time_scale(), 0.0);

        action.set_paused(false);
        action.update(0.0, 0.5, 1.0);
        assert_eq!(action.time, 0.5);
    }

    #[test]
    fn loop_once_repeat_pingpong() {
        // LoopOnce: clamps at the end and disables.
        let mut action = make_action(1.0);
        action.set_loop(LoopMode::Once, 1.0);
        action.update(0.0, 0.5, 1.0);
        assert_eq!(action.time, 0.5);
        action.update(0.0, 0.5, 1.0);
        assert_eq!(action.time, 1.0);
        assert!(!action.enabled);

        // LoopRepeat: wraps around.
        let mut action = make_action(1.0);
        action.set_loop(LoopMode::Repeat, f32::INFINITY);
        action.update(0.0, 1.5, 1.0);
        assert_eq!(action.time, 0.5);
        assert!(action.enabled);
        action.update(0.0, 1.0, 1.0);
        assert_eq!(action.time, 0.5);
        assert_eq!(action.loop_count, 2);

        // LoopPingPong: forward then backward. `action.time` stores the
        // un-inverted ("forward") time; the inverted value is the clip time
        // returned for interpolant evaluation (upstream parity).
        let mut action = make_action(1.0);
        action.set_loop(LoopMode::PingPong, f32::INFINITY);
        action.update(0.0, 1.5, 1.0);
        assert_eq!(action.time, 0.5); // 1.5 wraps to 0.5 (loop 1, odd)
        action.update(0.0, 0.25, 1.0);
        assert_eq!(action.time, 0.75); // 0.75 (loop 1, odd) -> clip time 0.25
        action.update(0.0, 0.5, 1.0);
        assert_eq!(action.time, 0.25); // 1.25 wraps to 0.25 (loop 2, even)

        // finite repetitions stop at the boundary
        let mut action = make_action(1.0);
        action.set_loop(LoopMode::Repeat, 1.0);
        action.update(0.0, 2.5, 1.0);
        assert!(!action.enabled);
        assert_eq!(action.time, 1.0);
    }

    #[test]
    fn zero_duration_clip_stays_finite() {
        // Infinite Repeat with a zero-length clip must keep time at 0 without
        // producing NaN from `time / duration`.
        let mut repeat = make_action(0.0);
        repeat.set_loop(LoopMode::Repeat, f32::INFINITY);
        assert_eq!(repeat.clip.duration, 0.0);
        for _ in 0..3 {
            let weight = repeat.update(0.0, 0.016, 1.0);
            assert_eq!(weight, 1.0);
            assert_eq!(repeat.time, 0.0);
            assert!(repeat.enabled);
        }
        assert!(repeat.take_events().iter().all(|event| matches!(
            event,
            AnimationActionEvent::Loop { .. }
        )));

        // An update that lands exactly on t = 0 (delta cancels prior time)
        // must not turn into 0 / 0.
        let mut cancel = make_action(0.0);
        cancel.set_loop(LoopMode::Repeat, f32::INFINITY);
        cancel.time = -1.0;
        let _ = cancel.advance(0.0, 1.0, 1.0);
        assert!(cancel.time.is_finite());

        // PingPong returns a finite clip time.
        let mut ping_pong = make_action(0.0);
        ping_pong.set_loop(LoopMode::PingPong, f32::INFINITY);
        let (clip_time, _) = ping_pong.advance(0.0, 0.5, 1.0);
        assert!(clip_time.is_finite());
        assert_eq!(ping_pong.time, 0.0);

        // Finite repetitions still complete and emit Finished.
        let mut finite = make_action(0.0);
        finite.set_loop(LoopMode::Repeat, 1.0);
        finite.update(0.0, 0.5, 1.0);
        assert!(!finite.enabled);
        assert_eq!(finite.time, 0.0);
        assert!(finite
            .take_events()
            .iter()
            .any(|event| matches!(event, AnimationActionEvent::Finished { .. })));

        // Once already clamped safely; confirm it stays finite.
        let mut once = make_action(0.0);
        once.set_loop(LoopMode::Once, 1.0);
        let (clip_time, _) = once.advance(0.0, 0.5, 1.0);
        assert_eq!(clip_time, 0.0);
        assert!(!once.enabled);
    }

    #[test]
    fn duplicate_keyframe_times_evaluate_finite() {
        let linear = NumberKeyframeTrack::new(
            ".position[x]".into(),
            vec![0.0, 0.0, 1.0],
            vec![0.0, 10.0, 20.0],
        );
        let mut linear_i = linear.clone().create_interpolant();
        for (t, expected) in [0.0, 0.5, 1.0].into_iter().zip([10.0, 15.0, 20.0]) {
            let out = linear_i.evaluate(t).expect("numeric");
            assert!((out[0] - expected).abs() < 1e-4);
        }
        let mut cubic = linear
            .with_interpolation(InterpolateMode::Cubic)
            .create_interpolant();
        for t in [0.0, 0.5, 1.0] {
            let out = cubic.evaluate(t).expect("numeric");
            assert!(out[0].is_finite(), "Cubic at {t}: {}", out[0]);
            assert!((10.0..=20.0).contains(&out[0]), "Cubic at {t}: {}", out[0]);
        }
    }

    #[test]
    fn loop_events() {
        let mut action = make_action(1.0);
        action.set_loop(LoopMode::Repeat, f32::INFINITY);
        action.update(0.0, 1.5, 1.0);
        assert_eq!(
            action.take_events(),
            vec![AnimationActionEvent::Loop { loop_delta: 1.0 }]
        );

        let mut action = make_action(1.0);
        action.set_loop(LoopMode::Once, 1.0);
        action.update(0.0, 2.0, 1.0);
        assert_eq!(
            action.take_events(),
            vec![AnimationActionEvent::Finished { direction: 1.0 }]
        );
        assert!(action.take_events().is_empty());
    }

    #[test]
    fn action_start_at() {
        let mut action = make_action(1.0);
        action.play();
        action.start_at(1.0);
        assert!(!action.is_running());
        action.update(0.5, 1.0, 1.0); // before start: delta clamped to 0
        assert_eq!(action.time, 0.0);
        action.update(1.5, 1.0, 1.0); // start time reached: unschedule
        assert_eq!(action.time, 0.5); // delta is the time running since start
        assert!(action.is_running());
    }

    #[test]
    fn action_update_local_and_advance() {
        // default loop is Repeat: 10 * 0.1 = 1.0 wraps around to 0
        let mut action = make_action(1.0);
        action.play();
        for _ in 0..10 {
            action.update_local(0.1);
        }
        assert!(near(action.time, 0.0));
        assert!(action.enabled);

        // LoopOnce clamps at the end and disables
        let mut action = make_action(1.0);
        action.set_loop(LoopMode::Once, 1.0);
        action.play();
        for _ in 0..10 {
            action.update_local(0.1);
        }
        assert!(near(action.time, 1.0));
        assert!(!action.enabled);

        // advance returns (clip_time, weight) and does not evaluate
        let mut action = make_action(1.0);
        let (clip_time, weight) = action.advance(0.0, 0.5, 1.0);
        assert!(near(clip_time, 0.5));
        assert!(near(weight, 1.0));
        assert_eq!(action.time, 0.5);
    }

    #[test]
    fn action_interpolant_evaluation() {
        let mut action = make_action(1.0);
        let weight = action.update(0.0, 0.5, 1.0);
        assert!(near(weight, 1.0));
        let result = action.interpolants_mut()[0].evaluate(0.5).unwrap();
        assert!(near(result[0], 0.5));
    }

    #[test]
    fn action_clone_is_independent() {
        let mut action = make_action(1.0);
        action.set_loop(LoopMode::Once, 1.0);
        action.play();
        action.update(0.0, 0.5, 1.0);
        let mut cloned = action.clone();
        assert_eq!(cloned.time, action.time);
        cloned.update(0.0, 0.5, 1.0);
        assert!(near(cloned.time, 1.0));
        assert!(near(action.time, 0.5));
    }

    #[test]
    fn action_zero_duration_clip() {
        // A zero-duration clip must not panic (division by zero in the wrap
        // path is guarded by the `time >= duration || time < 0` branch only
        // when delta != 0; with duration 0 every positive delta wraps).
        let mut action = make_action(0.0);
        action.update(0.0, 0.0, 1.0);
        assert_eq!(action.time, 0.0);
    }

    #[test]
    fn loop_mode_numeric_parity() {
        assert_eq!(LoopMode::Once.to_u32(), 2200);
        assert_eq!(LoopMode::Repeat.to_u32(), 2201);
        assert_eq!(LoopMode::PingPong.to_u32(), 2202);
        assert_eq!(LoopMode::from_u32(2200), Some(LoopMode::Once));
        assert_eq!(LoopMode::from_u32(9999), None);
        assert_eq!(LoopMode::from(2202), LoopMode::PingPong);
        assert_eq!(LoopMode::from(9999), LoopMode::Repeat);
        assert_eq!(LoopMode::default(), LoopMode::Repeat);
        assert_eq!(LoopMode::Once.as_str(), "LoopOnce");
    }

    #[test]
    fn action_interpolation_modes() {
        // Cubic (smooth) tracks still evaluate through the action.
        let track = NumberKeyframeTrack::new(
            ".position[x]".into(),
            vec![0.0, 1.0, 2.0],
            vec![0.0, 10.0, 20.0],
        );
        let mut track = KeyframeTrack::Number(track);
        track.set_interpolation(InterpolateMode::Cubic);
        let mut clip = AnimationClip::new("cubic").with_track(track);
        clip.reset_duration();
        let mut action = AnimationAction::from_clip(clip, None);
        action.update(0.0, 0.5, 1.0);
        let result = action.interpolants_mut()[0].evaluate(0.5).unwrap();
        assert!(near(result[0], 5.0));
    }
}
