//! Animation clips: reusable sets of keyframe tracks.
//!
//! 1:1 Rust port of Three.js r188's
//! [`AnimationClip.js`](https://github.com/mrdoob/three.js/blob/dev/src/animation/AnimationClip.js)
//! plus the clip-level helpers from
//! [`AnimationUtils.js`](https://github.com/mrdoob/three.js/blob/dev/src/animation/AnimationUtils.js)
//! (`subclip`, `CreateFromMorphTargetSequence`,
//! `CreateClipsFromMorphTargetSequences`, `findByName`).
//!
//! # Design
//!
//! * [`AnimationClip`] owns a `Vec<KeyframeTrack>` and a duration in seconds.
//! * A negative duration means "compute from the tracks"; [`AnimationClip::new`]
//!   and the builders call [`AnimationClip::reset_duration`] in that case.
//! * [`AnimationClip::optimize`] removes unused (empty) tracks, sorts each
//!   track's keyframes by time and then removes equivalent sequential keys.
//!
//! # Extensions
//!
//! * [`AnimationBlendMode`] is a typed enum instead of the upstream numeric
//!   constants (`NormalAnimationBlendMode = 2500`,
//!   `AdditiveAnimationBlendMode = 2501`).
//! * [`AnimationClip::uuid`] is a [`uuid::Uuid`] (upstream `generateUUID()`),
//!   minted with [`uuid::Uuid::new_v4`] (RFC 4122 version 4).
//! * [`AnimationClip::clone`] generates a fresh UUID, matching upstream's
//!   `new this.constructor(...)` (which re-runs the constructor).
//! * JSON serialization (`parse` / `toJSON`) is not provided: `serde_json` is
//!   not a dependency of `three-animation`.

#![allow(clippy::trivially_copy_pass_by_ref)] // JS-style API: `&self` on Copy types is idiomatic.
#![allow(clippy::missing_const_for_fn)] // Most accessors could be `const`, but parity is the goal.
#![allow(clippy::float_cmp)] // 1:1 JS parity requires exact `== 0.0` comparisons.
#![allow(clippy::unnecessary_wraps)] // Some `Option` returns mirror upstream's `null`.
#![allow(unused_results)] // Builder-style `&mut self -> &mut Self` results are often discarded.

use std::cmp::Ordering;

use uuid::Uuid;

use crate::keyframe_track::{
    BooleanKeyframeTrack, ColorKeyframeTrack, KeyframeTrack, NumberKeyframeTrack,
    QuaternionKeyframeTrack, StringKeyframeTrack, VectorKeyframeTrack,
};

/// Defines how an animation is blended/combined when two or more animations
/// are simultaneously played (upstream `NormalAnimationBlendMode` /
/// `AdditiveAnimationBlendMode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub enum AnimationBlendMode {
    /// Normal blending (upstream `NormalAnimationBlendMode = 2500`).
    #[default]
    Normal,
    /// Additive blending (upstream `AdditiveAnimationBlendMode = 2501`).
    Additive,
}

impl AnimationBlendMode {
    /// Returns the upstream numeric constant for this blend mode.
    #[must_use]
    pub const fn as_upstream(self) -> i32 {
        match self {
            Self::Normal => 2500,
            Self::Additive => 2501,
        }
    }

    /// Parses an upstream numeric constant into a blend mode.
    #[must_use]
    pub const fn from_upstream(value: i32) -> Option<Self> {
        match value {
            2500 => Some(Self::Normal),
            2501 => Some(Self::Additive),
            _ => None,
        }
    }
}

/// A reusable set of keyframe tracks which represent an animation.
///
/// ```
/// use three_animation::{AnimationClip, NumberKeyframeTrack};
///
/// let clip = AnimationClip::new("spin")
///     .with_track(NumberKeyframeTrack::new(
///         ".rotation[y]".into(),
///         vec![0.0, 1.0],
///         vec![0.0, std::f32::consts::TAU],
///     ));
/// assert_eq!(clip.name, "spin");
/// assert_eq!(clip.duration, 1.0);
/// assert_eq!(clip.tracks.len(), 1);
/// ```
#[derive(Debug, PartialEq)]
pub struct AnimationClip {
    /// The clip's name.
    pub name: String,
    /// The clip's duration in seconds.
    pub duration: f32,
    /// An array of keyframe tracks.
    pub tracks: Vec<KeyframeTrack>,
    /// The UUID of the animation clip (upstream `generateUUID()`, a v4
    /// [`uuid::Uuid`]).
    pub uuid: Uuid,
    /// How the animation is blended with other animations.
    pub blend_mode: AnimationBlendMode,
}

impl AnimationClip {
    /// Constructs a new animation clip with no tracks.
    ///
    /// The duration is computed from the tracks (an empty clip has duration
    /// `0`), matching upstream's `duration = -1` sentinel.
    #[must_use]
    pub fn new(name: &str) -> Self {
        let mut clip = Self {
            name: name.to_string(),
            duration: -1.0,
            tracks: Vec::new(),
            uuid: Uuid::new_v4(),
            blend_mode: AnimationBlendMode::Normal,
        };
        clip.reset_duration();
        clip
    }

    /// Constructs a new animation clip with an explicit duration.
    ///
    /// A negative `duration` means "compute from the tracks".
    #[must_use]
    pub fn with_duration(mut self, duration: f32) -> Self {
        self.duration = duration;
        if duration < 0.0 {
            self.reset_duration();
        }
        self
    }

    /// Appends a keyframe track, extending the duration when the new track is
    /// longer than the current duration.
    ///
    /// The duration never shrinks, so an explicit [`with_duration`](Self::with_duration)
    /// larger than the tracks is preserved.
    #[must_use]
    pub fn with_track(mut self, track: impl Into<KeyframeTrack>) -> Self {
        self.tracks.push(track.into());
        self.extend_duration();
        self
    }

    /// Appends several keyframe tracks, extending the duration when the new
    /// tracks are longer than the current duration.
    #[must_use]
    pub fn with_tracks(mut self, tracks: Vec<KeyframeTrack>) -> Self {
        self.tracks.extend(tracks);
        self.extend_duration();
        self
    }

    /// Extends the duration to the longest track, never shrinking it.
    fn extend_duration(&mut self) {
        let computed = self
            .tracks
            .iter()
            .filter_map(|track| track.times().last().copied())
            .fold(0.0f32, f32::max);
        if computed > self.duration {
            self.duration = computed;
        }
    }

    /// Sets the blend mode.
    #[must_use]
    pub fn with_blend_mode(mut self, blend_mode: AnimationBlendMode) -> Self {
        self.blend_mode = blend_mode;
        self
    }

    /// Sets the clip's name.
    pub fn set_name(&mut self, name: &str) {
        self.name = name.to_string();
    }

    /// Returns the clip's name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the clip's duration in seconds.
    #[must_use]
    pub fn duration(&self) -> f32 {
        self.duration
    }

    /// Returns the clip's tracks.
    #[must_use]
    pub fn tracks(&self) -> &[KeyframeTrack] {
        &self.tracks
    }

    /// Returns the clip's UUID (a v4 [`uuid::Uuid`]).
    #[must_use]
    pub fn uuid(&self) -> Uuid {
        self.uuid
    }

    /// Returns the clip's blend mode.
    #[must_use]
    pub fn blend_mode(&self) -> AnimationBlendMode {
        self.blend_mode
    }

    /// Sets the duration of this clip to the duration of its longest keyframe
    /// track (upstream `AnimationClip.resetDuration`).
    ///
    /// Returns the new duration.
    pub fn reset_duration(&mut self) -> f32 {
        let mut duration = 0.0f32;
        for track in &self.tracks {
            if let Some(&last) = track.times().last() {
                duration = duration.max(last);
            }
        }
        self.duration = duration;
        duration
    }

    /// Trims all tracks to the clip's duration (upstream `AnimationClip.trim`).
    pub fn trim(&mut self) {
        let duration = self.duration;
        for track in &mut self.tracks {
            track.trim(0.0, duration);
        }
    }

    /// Performs minimal validation on each track (upstream `AnimationClip.validate`).
    ///
    /// Returns `true` if all tracks are valid.
    #[must_use]
    pub fn validate(&self) -> bool {
        self.tracks.iter().all(KeyframeTrack::validate)
    }

    /// Optimizes each track by removing equivalent sequential keys, removes
    /// unused (empty) tracks and sorts keyframes by time.
    ///
    /// Upstream only calls `track.optimize()`; the track removal and sorting
    /// are Rust extensions required by the frozen task contract.
    pub fn optimize(&mut self) {
        // Remove unused (empty) tracks.
        self.tracks.retain(|track| !track.is_empty());
        // Sort times within each track (upstream leaves this to the loaders).
        for track in &mut self.tracks {
            track.sort_keyframes();
        }
        // Remove equivalent sequential keys.
        for track in &mut self.tracks {
            track.optimize();
        }
    }

    /// Searches for an animation clip by name (upstream `AnimationClip.findByName`).
    #[must_use]
    pub fn find_by_name<'a>(clips: &'a [AnimationClip], name: &str) -> Option<&'a AnimationClip> {
        clips.iter().find(|clip| clip.name == name)
    }

    /// Returns a new animation clip from the passed morph-target names, taking
    /// a name and the number of frames per second (upstream
    /// `AnimationClip.CreateFromMorphTargetSequence`).
    ///
    /// Each morph target becomes a [`NumberKeyframeTrack`] named
    /// `".morphTargetInfluences[<name>]"` with a triangular weight envelope.
    pub fn create_from_morph_target_sequence<S: AsRef<str>>(
        name: &str,
        morph_target_names: &[S],
        fps: f32,
        no_loop: bool,
    ) -> Self {
        let num_morph_targets = morph_target_names.len();
        let mut tracks = Vec::with_capacity(num_morph_targets);

        for (i, morph_target_name) in morph_target_names.iter().enumerate() {
            let mut times = vec![
                ((i + num_morph_targets - 1) % num_morph_targets) as f32,
                i as f32,
                ((i + 1) % num_morph_targets) as f32,
            ];
            let mut values = vec![0.0f32, 1.0, 0.0];

            let order = get_keyframe_order(&times);
            times = sorted_array(&times, 1, &order);
            values = sorted_array(&values, 1, &order);

            // If there is a key at the first frame, duplicate it as the last
            // frame as well for a perfect loop.
            if !no_loop && times[0] == 0.0 {
                times.push(num_morph_targets as f32);
                values.push(values[0]);
            }

            let track_name = format!(".morphTargetInfluences[{}]", morph_target_name.as_ref());
            let mut track = NumberKeyframeTrack::new(&track_name, times, values);
            track.scale(1.0 / fps);
            tracks.push(KeyframeTrack::Number(track));
        }
        Self::new(name).with_tracks(tracks)
    }

    /// Returns an array of new animation clips created from the morph-target
    /// sequences, grouping names into animation-group-based patterns like
    /// `Walk_001, Walk_002, Run_001, Run_002` (upstream
    /// `AnimationClip.CreateClipsFromMorphTargetSequences`).
    pub fn create_clips_from_morph_target_sequences<S: AsRef<str>>(
        morph_target_names: &[S],
        fps: f32,
        no_loop: bool,
    ) -> Vec<AnimationClip> {
        // Group morph-target names by the pattern `^([\w-]*?)([\d]+)$`,
        // preserving first-seen order (like JS object key order).
        let mut groups: Vec<(String, Vec<usize>)> = Vec::new();
        for (index, name) in morph_target_names.iter().enumerate() {
            if let Some((prefix, _digits)) = split_morph_target_name(name.as_ref()) {
                if let Some(group) = groups
                    .iter_mut()
                    .find(|(group_name, _)| *group_name == prefix)
                {
                    group.1.push(index);
                } else {
                    groups.push((prefix, vec![index]));
                }
            }
        }

        groups
            .into_iter()
            .map(|(name, indices)| {
                let names: Vec<&str> = indices
                    .iter()
                    .map(|&index| morph_target_names[index].as_ref())
                    .collect();
                Self::create_from_morph_target_sequence(&name, &names, fps, no_loop)
            })
            .collect()
    }

    /// Creates a new clip containing only the segment of the original clip
    /// between the given frames (upstream `AnimationUtils.subclip`).
    ///
    /// The returned clip is shifted so that it begins at `t = 0`.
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
        for track in clip.tracks.drain(..) {
            if let Some(track) = track.subclip(start_frame, end_frame, fps) {
                tracks.push(track);
            }
        }
        clip.tracks = tracks;

        // Find the minimum start time across all tracks in the trimmed clip.
        let mut min_start_time = f32::INFINITY;
        for track in &clip.tracks {
            if let Some(&first) = track.times().first() {
                if min_start_time > first {
                    min_start_time = first;
                }
            }
        }

        // Shift all tracks such that the clip begins at t = 0.
        for track in &mut clip.tracks {
            track.shift(-min_start_time);
        }

        clip.reset_duration();
        clip
    }
}

impl Clone for AnimationClip {
    /// Returns a deep copy of this clip with a **fresh UUID**, matching
    /// upstream's `new this.constructor(...)` (which re-runs the constructor
    /// and therefore `generateUUID()`).
    fn clone(&self) -> Self {
        Self {
            name: self.name.clone(),
            duration: self.duration,
            tracks: self.tracks.clone(),
            uuid: Uuid::new_v4(),
            blend_mode: self.blend_mode,
        }
    }
}

impl From<BooleanKeyframeTrack> for KeyframeTrack {
    fn from(track: BooleanKeyframeTrack) -> Self {
        Self::Boolean(track)
    }
}

impl From<QuaternionKeyframeTrack> for KeyframeTrack {
    fn from(track: QuaternionKeyframeTrack) -> Self {
        Self::Quaternion(track)
    }
}

impl From<StringKeyframeTrack> for KeyframeTrack {
    fn from(track: StringKeyframeTrack) -> Self {
        Self::String(track)
    }
}

impl From<NumberKeyframeTrack> for KeyframeTrack {
    fn from(track: NumberKeyframeTrack) -> Self {
        Self::Number(track)
    }
}

impl From<VectorKeyframeTrack> for KeyframeTrack {
    fn from(track: VectorKeyframeTrack) -> Self {
        Self::Vector(track)
    }
}

impl From<ColorKeyframeTrack> for KeyframeTrack {
    fn from(track: ColorKeyframeTrack) -> Self {
        Self::Color(track)
    }
}

/// Upstream `AnimationUtils.getKeyframeOrder`: returns the indices that sort
/// `times` ascending (stable, like ES2019 `Array.prototype.sort`).
fn get_keyframe_order(times: &[f32]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..times.len()).collect();
    order.sort_by(|&i, &j| times[i].partial_cmp(&times[j]).unwrap_or(Ordering::Equal));
    order
}

/// Upstream `AnimationUtils.sortedArray`: reorders `values` by `order`.
fn sorted_array<T: Clone>(values: &[T], stride: usize, order: &[usize]) -> Vec<T> {
    let mut result = Vec::with_capacity(values.len());
    for &src_index in order {
        let src_offset = src_index * stride;
        result.extend_from_slice(&values[src_offset..src_offset + stride]);
    }
    result
}

/// Splits a morph-target name into `(prefix, digits)` using the upstream
/// pattern `^([\w-]*?)([\d]+)$`.
///
/// Returns `None` when the name does not end in a digit run or contains
/// characters outside `[\w-]`.
fn split_morph_target_name(name: &str) -> Option<(String, String)> {
    let chars: Vec<char> = name.chars().collect();
    if chars.is_empty() {
        return None;
    }

    // The non-greedy prefix means the digits are the trailing digit run.
    let mut digit_start = chars.len();
    while digit_start > 0 && chars[digit_start - 1].is_ascii_digit() {
        digit_start -= 1;
    }
    if digit_start == chars.len() {
        return None; // no trailing digits
    }

    // The prefix must consist only of `[\w-]` characters.
    let prefix: String = chars[..digit_start].iter().collect();
    if !prefix
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        return None;
    }

    let digits: String = chars[digit_start..].iter().collect();
    Some((prefix, digits))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::assert_is_empty)] // `assert!(x.is_empty())` reads better than an empty-slice comparison.

    use super::*;
    use crate::keyframe_track::InterpolateMode;

    const EPS: f32 = 1e-6;

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() <= EPS
    }

    fn number_track(times: &[f32], values: &[f32]) -> KeyframeTrack {
        KeyframeTrack::Number(NumberKeyframeTrack::new(
            "test",
            times.to_vec(),
            values.to_vec(),
        ))
    }

    // ------------------------------------------------------------------
    // Construction
    // ------------------------------------------------------------------

    #[test]
    fn clip_new_with_track() {
        let clip = AnimationClip::new("spin").with_track(number_track(&[0.0, 1.0], &[0.0, 1.0]));
        assert_eq!(clip.name, "spin");
        assert_eq!(clip.tracks.len(), 1);
        assert_eq!(clip.duration, 1.0);
        assert_eq!(clip.blend_mode, AnimationBlendMode::Normal);
        assert_eq!(clip.tracks[0].name(), "test");
    }

    #[test]
    fn clip_new_empty() {
        let clip = AnimationClip::new("empty");
        assert_eq!(clip.name, "empty");
        assert!(clip.tracks.is_empty());
        assert_eq!(clip.duration, 0.0);
        assert!(clip.validate());
    }

    #[test]
    fn clip_with_duration_and_tracks() {
        let clip = AnimationClip::new("c")
            .with_duration(5.0)
            .with_tracks(vec![
                number_track(&[0.0, 1.0], &[0.0, 1.0]),
                number_track(&[0.0, 2.0], &[0.0, 1.0]),
            ])
            .with_blend_mode(AnimationBlendMode::Additive);
        assert_eq!(clip.duration, 5.0);
        assert_eq!(clip.tracks.len(), 2);
        assert_eq!(clip.blend_mode, AnimationBlendMode::Additive);

        // A negative duration recomputes from the tracks.
        let clip = AnimationClip::new("c")
            .with_duration(-1.0)
            .with_track(number_track(&[0.0, 3.0], &[0.0, 1.0]));
        assert_eq!(clip.duration, 3.0);
    }

    #[test]
    fn clip_set_name_and_getters() {
        let mut clip = AnimationClip::new("old");
        clip.set_name("new");
        assert_eq!(clip.name(), "new");
        assert_eq!(clip.duration(), 0.0);
        assert_eq!(clip.uuid(), clip.uuid);
        assert_eq!(clip.blend_mode(), AnimationBlendMode::Normal);
        assert_eq!(clip.tracks(), &[]);
    }

    // ------------------------------------------------------------------
    // Duration
    // ------------------------------------------------------------------

    #[test]
    fn clip_duration() {
        let clip = AnimationClip::new("c")
            .with_track(number_track(&[0.0, 1.0, 2.0], &[0.0, 1.0, 2.0]))
            .with_track(number_track(&[0.0, 5.0], &[0.0, 1.0]));
        assert_eq!(clip.duration, 5.0);

        // Negative durations are computed from the longest track.
        let mut clip = AnimationClip::new("c");
        clip.tracks.push(number_track(&[0.0, 2.5], &[0.0, 1.0]));
        clip.duration = -1.0;
        assert_eq!(clip.reset_duration(), 2.5);
        assert_eq!(clip.duration, 2.5);
    }

    #[test]
    fn clip_reset_duration() {
        let mut clip = AnimationClip::new("c")
            .with_duration(100.0)
            .with_track(number_track(&[0.0, 1.0, 4.0], &[0.0, 1.0, 2.0]))
            .with_track(number_track(&[0.0, 3.0], &[0.0, 1.0]));
        assert_eq!(clip.duration, 100.0);
        assert_eq!(clip.reset_duration(), 4.0);
        assert_eq!(clip.duration, 4.0);

        // Empty clip resets to zero.
        let mut clip = AnimationClip::new("empty");
        clip.duration = 42.0;
        assert_eq!(clip.reset_duration(), 0.0);
    }

    // ------------------------------------------------------------------
    // UUID
    // ------------------------------------------------------------------

    #[test]
    fn clip_uuid() {
        let clip_a = AnimationClip::new("a");
        let clip_b = AnimationClip::new("b");
        assert_ne!(clip_a.uuid, clip_b.uuid);
        // UUID v4: version 4 (random) and RFC 4122 variant 10xx.
        assert_eq!(clip_a.uuid.get_version(), Some(uuid::Version::Random));
        // Canonical text form: 8-4-4-4-12 lowercase hex digits.
        let s = clip_a.uuid.to_string();
        assert_eq!(s.len(), 36);
        let parts: Vec<&str> = s.split('-').collect();
        assert_eq!(parts.len(), 5);
        assert_eq!(parts[0].len(), 8);
        assert_eq!(parts[1].len(), 4);
        assert_eq!(parts[2].len(), 4);
        assert_eq!(parts[3].len(), 4);
        assert_eq!(parts[4].len(), 12);
        assert!(s.chars().all(|c| c.is_ascii_hexdigit() || c == '-'));
        assert_eq!(parts[2].chars().next(), Some('4'));
        assert!(matches!(
            parts[3].chars().next(),
            Some('8' | '9' | 'a' | 'b')
        ));
    }

    #[test]
    fn clip_uuid_is_uuid() {
        // Acceptance: `AnimationClip::uuid` is a real `uuid::Uuid` (v4).
        let clip = AnimationClip::new("acceptance");
        let uuid: Uuid = clip.uuid;
        assert_eq!(uuid.get_version(), Some(uuid::Version::Random));
        assert!(!uuid.is_nil());
        // The canonical text form round-trips through the `uuid` parser.
        let s = uuid.to_string();
        assert_eq!(Uuid::parse_str(&s).expect("canonical uuid"), uuid);
        // Unique per instance; `clone` mints a fresh v4 UUID (upstream parity).
        let other = AnimationClip::new("acceptance");
        assert_ne!(uuid, other.uuid);
        let clone = clip.clone();
        assert_ne!(uuid, clone.uuid);
        assert_eq!(clone.uuid.get_version(), Some(uuid::Version::Random));
    }

    #[test]
    fn clip_clone_generates_new_uuid() {
        let clip = AnimationClip::new("c").with_track(number_track(&[0.0, 1.0], &[0.0, 1.0]));
        let clone = clip.clone();
        assert_eq!(clone.name, clip.name);
        assert_eq!(clone.duration, clip.duration);
        assert_eq!(clone.tracks, clip.tracks);
        assert_eq!(clone.blend_mode, clip.blend_mode);
        assert_ne!(clone.uuid, clip.uuid);
    }

    // ------------------------------------------------------------------
    // optimize / trim / validate
    // ------------------------------------------------------------------

    #[test]
    fn clip_optimize_trim() {
        // Redundant sequential keys are removed by optimize().
        let times: Vec<f32> = (0..14).map(|i| i as f32 * 0.1).collect();
        let values: Vec<f32> = vec![
            0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let mut clip = AnimationClip::new("c").with_track(number_track(&times, &values));
        clip.optimize();
        assert_eq!(clip.tracks.len(), 1);
        assert_eq!(clip.tracks[0].len(), 6);
        assert_eq!(
            clip.tracks[0].values_f32(),
            Some(&[0.0, 0.0, 1.0, 1.0, 0.0, 0.0][..])
        );

        // Unused (empty) tracks are removed.
        let mut clip = AnimationClip::new("c").with_track(number_track(&[0.0, 1.0], &[0.0, 1.0]));
        clip.tracks.push(KeyframeTrack::Number(NumberKeyframeTrack {
            name: "unused".to_string(),
            times: Vec::new(),
            values: Vec::new(),
            interpolation: InterpolateMode::Linear,
        }));
        assert_eq!(clip.tracks.len(), 2);
        clip.optimize();
        assert_eq!(clip.tracks.len(), 1);

        // optimize() sorts unsorted keyframes.
        let mut clip =
            AnimationClip::new("c").with_track(number_track(&[2.0, 0.0, 1.0], &[20.0, 0.0, 10.0]));
        clip.optimize();
        assert_eq!(clip.tracks[0].times(), &[0.0, 1.0, 2.0]);
        assert_eq!(clip.tracks[0].values_f32(), Some(&[0.0, 10.0, 20.0][..]));
    }

    #[test]
    fn clip_trim() {
        let mut clip = AnimationClip::new("c")
            .with_track(number_track(
                &[-1.0, 0.0, 1.0, 2.0, 3.0],
                &[-1.0, 0.0, 1.0, 2.0, 3.0],
            ))
            .with_duration(2.0);
        clip.trim();
        assert_eq!(clip.tracks[0].times(), &[0.0, 1.0, 2.0]);
        assert_eq!(clip.tracks[0].values_f32(), Some(&[0.0, 1.0, 2.0][..]));
    }

    #[test]
    fn clip_validate() {
        let mut clip = AnimationClip::new("c").with_track(number_track(&[0.0, 1.0], &[0.0, 1.0]));
        assert!(clip.validate());
        clip.tracks[0].times_mut()[1] = 0.0;
        clip.tracks[0].times_mut()[0] = 1.0;
        assert!(!clip.validate());
    }

    // ------------------------------------------------------------------
    // find_by_name
    // ------------------------------------------------------------------

    #[test]
    fn clip_find_by_name() {
        let clips = vec![
            AnimationClip::new("idle"),
            AnimationClip::new("walk"),
            AnimationClip::new("run"),
        ];
        assert_eq!(
            AnimationClip::find_by_name(&clips, "walk").map(|c| c.name.as_str()),
            Some("walk")
        );
        assert_eq!(AnimationClip::find_by_name(&clips, "missing"), None);
        assert_eq!(AnimationClip::find_by_name(&[], "walk"), None);
    }

    // ------------------------------------------------------------------
    // Morph-target sequences
    // ------------------------------------------------------------------

    #[test]
    fn clip_create_from_morph_target_sequence() {
        let names = ["a", "b", "c"];
        let clip = AnimationClip::create_from_morph_target_sequence("morph", &names, 30.0, false);
        assert_eq!(clip.name, "morph");
        assert_eq!(clip.tracks.len(), 3);
        assert!(approx(clip.duration, 3.0 / 30.0));
        for (i, track) in clip.tracks.iter().enumerate() {
            assert_eq!(
                track.name(),
                format!(".morphTargetInfluences[{}]", names[i])
            );
            // times [0, 1, 2, 3] scaled by 1/30.
            assert_eq!(track.len(), 4);
            assert!(approx(track.times()[0], 0.0));
            assert!(approx(track.times()[3], 3.0 / 30.0));
        }

        // noLoop skips the duplicated first key.
        let clip = AnimationClip::create_from_morph_target_sequence("morph", &names, 30.0, true);
        assert_eq!(clip.tracks[0].len(), 3);
        assert!(approx(clip.duration, 2.0 / 30.0));
    }

    #[test]
    fn clip_create_clips_from_morph_target_sequences() {
        let names = ["Walk_001", "Walk_002", "Run_001"];
        let clips = AnimationClip::create_clips_from_morph_target_sequences(&names, 30.0, false);
        assert_eq!(clips.len(), 2);
        // Upstream's `^([\w-]*?)([\d]+)$` keeps the underscore in the prefix.
        assert_eq!(clips[0].name, "Walk_");
        assert_eq!(clips[0].tracks.len(), 2);
        assert_eq!(clips[1].name, "Run_");
        assert_eq!(clips[1].tracks.len(), 1);

        // Names without a trailing digit run are ignored.
        let names = ["idle", "Walk_001"];
        let clips = AnimationClip::create_clips_from_morph_target_sequences(&names, 30.0, false);
        assert_eq!(clips.len(), 1);
        assert_eq!(clips[0].name, "Walk_");
    }

    #[test]
    fn clip_morph_target_grouping_edge_cases() {
        // All-digit names group under the empty prefix.
        let names = ["001", "002"];
        let clips = AnimationClip::create_clips_from_morph_target_sequences(&names, 30.0, false);
        assert_eq!(clips.len(), 1);
        assert_eq!(clips[0].name, "");

        // crdeath0059 -> prefix "crdeath".
        let names = ["crdeath0059"];
        let clips = AnimationClip::create_clips_from_morph_target_sequences(&names, 30.0, false);
        assert_eq!(clips[0].name, "crdeath");

        // flamingo_flyA_003 -> prefix "flamingo_flyA_".
        let names = ["flamingo_flyA_003"];
        let clips = AnimationClip::create_clips_from_morph_target_sequences(&names, 30.0, false);
        assert_eq!(clips[0].name, "flamingo_flyA_");

        // No trailing digits -> no clips.
        let names = ["abc", "abc_def"];
        let clips = AnimationClip::create_clips_from_morph_target_sequences(&names, 30.0, false);
        assert!(clips.is_empty());
    }

    // ------------------------------------------------------------------
    // subclip
    // ------------------------------------------------------------------

    #[test]
    fn clip_subclip() {
        let source = AnimationClip::new("source")
            .with_track(number_track(&[0.0, 1.0, 2.0, 3.0], &[0.0, 1.0, 2.0, 3.0]));
        let clip = AnimationClip::subclip(&source, "sub", 1.0, 3.0, 1.0);
        assert_eq!(clip.name, "sub");
        assert_eq!(clip.tracks.len(), 1);
        // Kept [1, 2] then shifted by -1 -> [0, 1].
        assert_eq!(clip.tracks[0].times(), &[0.0, 1.0]);
        assert_eq!(clip.tracks[0].values_f32(), Some(&[1.0, 2.0][..]));
        assert_eq!(clip.duration, 1.0);
        // The source is untouched.
        assert_eq!(source.tracks[0].times(), &[0.0, 1.0, 2.0, 3.0]);

        // A segment with no keyframes drops the track.
        let clip = AnimationClip::subclip(&source, "empty", 10.0, 20.0, 1.0);
        assert!(clip.tracks.is_empty());
        assert_eq!(clip.duration, 0.0);
    }

    #[test]
    fn clip_subclip_multiple_tracks() {
        let source = AnimationClip::new("source")
            .with_track(number_track(&[0.0, 1.0, 2.0], &[0.0, 1.0, 2.0]))
            .with_track(number_track(&[1.0, 2.0, 3.0], &[10.0, 20.0, 30.0]));
        let clip = AnimationClip::subclip(&source, "sub", 1.0, 3.0, 1.0);
        assert_eq!(clip.tracks.len(), 2);
        // Both tracks are shifted by the minimum start time (1.0).
        assert_eq!(clip.tracks[0].times(), &[0.0, 1.0]);
        assert_eq!(clip.tracks[1].times(), &[0.0, 1.0]);
        assert_eq!(clip.duration, 1.0);
    }

    // ------------------------------------------------------------------
    // Blend mode
    // ------------------------------------------------------------------

    #[test]
    fn animation_blend_mode() {
        assert_eq!(AnimationBlendMode::default(), AnimationBlendMode::Normal);
        assert_eq!(AnimationBlendMode::Normal.as_upstream(), 2500);
        assert_eq!(AnimationBlendMode::Additive.as_upstream(), 2501);
        assert_eq!(
            AnimationBlendMode::from_upstream(2500),
            Some(AnimationBlendMode::Normal)
        );
        assert_eq!(
            AnimationBlendMode::from_upstream(2501),
            Some(AnimationBlendMode::Additive)
        );
        assert_eq!(AnimationBlendMode::from_upstream(0), None);
    }

    // ------------------------------------------------------------------
    // All track types in a clip
    // ------------------------------------------------------------------

    #[test]
    fn clip_all_track_types() {
        let clip = AnimationClip::new("all")
            .with_track(number_track(&[0.0, 1.0], &[0.0, 1.0]))
            .with_track(KeyframeTrack::Quaternion(QuaternionKeyframeTrack::new(
                "q",
                vec![0.0, 1.0],
                vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            )))
            .with_track(KeyframeTrack::Vector(VectorKeyframeTrack::new(
                "v",
                vec![0.0, 1.0],
                vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            )))
            .with_track(KeyframeTrack::Color(ColorKeyframeTrack::new(
                "c",
                vec![0.0, 1.0],
                vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            )))
            .with_track(KeyframeTrack::Boolean(BooleanKeyframeTrack::new(
                "b",
                vec![0.0, 1.0],
                vec![true, false],
            )))
            .with_track(KeyframeTrack::String(StringKeyframeTrack::new(
                "s",
                vec![0.0, 1.0],
                vec!["a".to_string(), "b".to_string()],
            )));
        assert_eq!(clip.tracks.len(), 6);
        assert!(clip.validate());
        assert_eq!(clip.duration, 1.0);
        assert_eq!(
            clip.tracks
                .iter()
                .map(KeyframeTrack::value_type_name)
                .collect::<Vec<_>>(),
            vec!["number", "quaternion", "vector", "color", "bool", "string"]
        );
    }
}
