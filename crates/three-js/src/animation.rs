//! Animation wrappers: [`AnimationClip`], [`AnimationMixer`] and
//! [`AnimationAction`] over the `three-animation` crate.
//!
//! # Ownership model
//!
//! The engine mixer **owns** its actions (generational arena); the returned
//! `AnimationAction` is a clone. The bridge therefore keys actions by clip
//! UUID and drives the authoritative copy through `AnimationMixer::with_action`.
//!
//! # Scene-graph write-back
//!
//! A mixer created with [`AnimationMixer::with_root`] captures the scene link
//! of its root. [`AnimationMixer::update`] /
//! [`AnimationMixer::set_time`] then drive the engine's
//! `AnimationMixer::update_with_world` / `set_time_with_world`, which resolve
//! every track path against the scene graph and write the animated
//! position / rotation / scale / morph weights into the arena objects. A
//! mixer created with [`AnimationMixer::new`] (null root) keeps the engine's
//! `bound_value`-only behaviour.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use js_sys::Float32Array;
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsValue;

use three_animation::{
    AnimationAction as CoreAction, AnimationClip as CoreClip, AnimationMixer as CoreMixer,
    InterpolateMode, KeyframeTrack, LoopMode,
};

use crate::copy_float32_array;
use crate::{current_scene_link, Object3D, SceneLink};

/// A reusable set of keyframe tracks (Three.js `AnimationClip`).
#[wasm_bindgen]
pub struct AnimationClip {
    pub(crate) inner: RefCell<CoreClip>,
}

#[wasm_bindgen]
impl AnimationClip {
    /// Creates an empty clip with the given name.
    #[wasm_bindgen(constructor)]
    pub fn new(name: &str) -> AnimationClip {
        AnimationClip {
            inner: RefCell::new(CoreClip::new(name)),
        }
    }

    /// Appends a keyframe track. `value_size` is 1 (number), 3 (color/vector),
    /// 4 (quaternion) or any other vector width.
    pub fn add_track(
        &self,
        name: &str,
        times: &Float32Array,
        values: &Float32Array,
        value_size: u32,
    ) -> Result<(), JsValue> {
        let times = copy_float32_array(times, "track times")?;
        let values = copy_float32_array(values, "track values")?;
        let track = KeyframeTrack::try_new(
            name,
            times,
            values,
            value_size as usize,
            InterpolateMode::Linear,
        )
        .map_err(|error| JsValue::from_str(&format!("track '{name}': {error}")))?;
        let mut clip = self.inner.borrow_mut();
        clip.tracks.push(track);
        clip.reset_duration();
        Ok(())
    }

    /// The clip duration in seconds.
    pub fn duration(&self) -> f32 {
        self.inner.borrow().duration
    }

    /// The number of tracks.
    pub fn track_count(&self) -> u32 {
        self.inner.borrow().tracks.len() as u32
    }

    /// The clip name.
    pub fn name(&self) -> String {
        self.inner.borrow().name.clone()
    }

    /// The clip UUID (hex string).
    pub fn uuid(&self) -> String {
        self.inner.borrow().uuid.to_string()
    }

    /// Frees the clip.
    pub fn dispose(&self) {
        *self.inner.borrow_mut() = CoreClip::new("");
    }
}

/// A player for animations on a scene object (Three.js `AnimationMixer`).
///
/// When created with [`with_root`](AnimationMixer::with_root) the mixer
/// captures the scene that owns the root and writes the animated values back
/// into the scene graph on [`update`](AnimationMixer::update) /
/// [`set_time`](AnimationMixer::set_time).
#[wasm_bindgen]
pub struct AnimationMixer {
    pub(crate) inner: Rc<RefCell<CoreMixer>>,
    /// Clip UUID -> action arena index (the mixer owns the authoritative copy).
    action_index: RefCell<HashMap<u128, usize>>,
    /// The scene that owns the mixer root, when the mixer was created with a
    /// root. Property write-back resolves track paths against this scene.
    scene: RefCell<Option<SceneLink>>,
}

#[wasm_bindgen]
impl AnimationMixer {
    /// Creates a mixer with a null root.
    ///
    /// The mixer drives its actions but does not write to a scene graph (no
    /// root was supplied). Use [`with_root`](AnimationMixer::with_root) to
    /// animate scene objects.
    #[wasm_bindgen(constructor)]
    pub fn new() -> AnimationMixer {
        AnimationMixer {
            inner: Rc::new(RefCell::new(CoreMixer::new())),
            action_index: RefCell::new(HashMap::new()),
            scene: RefCell::new(None),
        }
    }

    /// Creates a mixer rooted at an attached node (the property binding root).
    ///
    /// The root's scene is captured so [`update`](AnimationMixer::update)
    /// writes the animated values into the scene graph.
    pub fn with_root(root: &Object3D) -> AnimationMixer {
        let scene = root.state.scene_link();
        let mixer = match (scene.is_some(), root.state.object_handle()) {
            (true, Some(handle)) => CoreMixer::with_root(handle),
            _ => CoreMixer::new(),
        };
        AnimationMixer {
            inner: Rc::new(RefCell::new(mixer)),
            action_index: RefCell::new(HashMap::new()),
            scene: RefCell::new(scene),
        }
    }

    /// Returns (or creates) the action for `clip`, activated eagerly.
    pub fn clip_action(&self, clip: &AnimationClip) -> AnimationAction {
        let uuid = clip.inner.borrow().uuid.as_u128();
        if let Some(&index) = self.action_index.borrow().get(&uuid) {
            return AnimationAction {
                mixer: self.inner.clone(),
                index,
            };
        }
        let mut mixer = self.inner.borrow_mut();
        let index = mixer.action_count();
        let _ = mixer.clip_action(&clip.inner.borrow());
        self.action_index.borrow_mut().insert(uuid, index);
        AnimationAction {
            mixer: self.inner.clone(),
            index,
        }
    }

    /// Advances the global mixer time and updates the animation.
    ///
    /// When the mixer was created with a root, the animated values are written
    /// into the scene graph (position / rotation / scale / morph weights).
    pub fn update(&self, delta_time: f32) {
        if let Some(link) = current_scene_link(&self.scene) {
            let mut scene = link.scene.borrow_mut();
            self.inner
                .borrow_mut()
                .update_with_world(delta_time, &mut scene.world);
        } else {
            self.inner.borrow_mut().update(delta_time);
        }
    }

    /// Sets the global mixer to a specific time.
    ///
    /// When the mixer was created with a root, the animated values are written
    /// into the scene graph (position / rotation / scale / morph weights).
    pub fn set_time(&self, time: f32) {
        if let Some(link) = current_scene_link(&self.scene) {
            let mut scene = link.scene.borrow_mut();
            self.inner
                .borrow_mut()
                .set_time_with_world(time, &mut scene.world);
        } else {
            self.inner.borrow_mut().set_time(time);
        }
    }

    /// The global mixer time in seconds.
    pub fn time(&self) -> f32 {
        self.inner.borrow().time()
    }

    /// The global time scale.
    pub fn time_scale(&self) -> f32 {
        self.inner.borrow().time_scale()
    }

    /// Sets the global time scale.
    pub fn set_time_scale(&self, time_scale: f32) {
        self.inner.borrow_mut().set_time_scale(time_scale);
    }

    /// Deactivates all scheduled actions.
    ///
    /// When the mixer was created with a root, the original property values
    /// are restored in the scene graph.
    pub fn stop_all_action(&self) {
        let mut mixer = self.inner.borrow_mut();
        mixer.stop_all_action();
        if let Some(link) = current_scene_link(&self.scene) {
            let mut scene = link.scene.borrow_mut();
            mixer.write_back(&mut scene.world);
        }
    }

    /// The number of actions ever created.
    pub fn action_count(&self) -> u32 {
        self.inner.borrow().action_count() as u32
    }

    /// Frees the mixer (actions are dropped with it).
    pub fn dispose(&self) {
        self.action_index.borrow_mut().clear();
        *self.scene.borrow_mut() = None;
        *self.inner.borrow_mut() = CoreMixer::new();
    }
}

/// A handle to one action inside an [`AnimationMixer`] (Three.js
/// `AnimationAction`). Mutations write through to the mixer's authoritative
/// copy.
#[wasm_bindgen]
pub struct AnimationAction {
    pub(crate) mixer: Rc<RefCell<CoreMixer>>,
    pub(crate) index: usize,
}

#[wasm_bindgen]
impl AnimationAction {
    /// Starts the action.
    pub fn play(&self) {
        self.write(|action| { action.play(); });
    }

    /// Stops the action.
    pub fn stop(&self) {
        self.write(|action| { action.stop(); });
    }

    /// Resets the action to its initial state.
    pub fn reset(&self) {
        self.write(|action| { action.reset(); });
    }

    /// Returns `true` when the action is running.
    pub fn is_running(&self) -> bool {
        self.action().is_some_and(|action| action.is_running())
    }

    /// Returns `true` when the action is scheduled on a mixer.
    pub fn is_scheduled(&self) -> bool {
        self.action().is_some_and(|action| action.is_scheduled())
    }

    /// Sets the loop mode (`2200` once, `2201` repeat, `2202` ping-pong).
    pub fn set_loop(&self, mode: u32, repetitions: f32) {
        let loop_mode = LoopMode::from_u32(mode).unwrap_or(LoopMode::Repeat);
        self.write(|action| { action.set_loop(loop_mode, repetitions); });
    }

    /// The loop mode as a numeric constant.
    pub fn loop_mode(&self) -> u32 {
        self.action()
            .map(|action| action.loop_mode().to_u32())
            .unwrap_or(LoopMode::Repeat.to_u32())
    }

    /// The number of repetitions.
    pub fn repetitions(&self) -> f32 {
        self.action().map(|action| action.repetitions()).unwrap_or(0.0)
    }

    /// Sets the effective weight in `[0, 1]`.
    pub fn set_effective_weight(&self, weight: f32) {
        self.write(|action| { action.set_effective_weight(weight); });
    }

    /// The effective weight.
    pub fn weight(&self) -> f32 {
        self.action().map(|action| action.weight()).unwrap_or(0.0)
    }

    /// Sets the effective time scale.
    pub fn set_effective_time_scale(&self, time_scale: f32) {
        self.write(|action| { action.set_effective_time_scale(time_scale); });
    }

    /// The effective time scale.
    pub fn time_scale(&self) -> f32 {
        self.action().map(|action| action.time_scale()).unwrap_or(0.0)
    }

    /// The local action time in seconds.
    pub fn time(&self) -> f32 {
        self.action().map(|action| action.time()).unwrap_or(0.0)
    }

    /// Sets the local action time.
    pub fn set_time(&self, time: f32) {
        self.write(|action| { action.set_time(time); });
    }

    /// Sets the paused flag.
    pub fn set_paused(&self, paused: bool) {
        self.write(|action| { action.set_paused(paused); });
    }

    /// Returns `true` when the action is paused.
    pub fn paused(&self) -> bool {
        self.action().is_some_and(|action| action.paused())
    }

    /// Sets the enabled flag.
    pub fn set_enabled(&self, enabled: bool) {
        self.write(|action| { action.set_enabled(enabled); });
    }

    /// Returns `true` when the action is enabled.
    pub fn enabled(&self) -> bool {
        self.action().is_some_and(|action| action.enabled())
    }

    /// Sets whether playback pauses on the last frame.
    pub fn set_clamp_when_finished(&self, clamp: bool) {
        self.write(|action| { action.set_clamp_when_finished(clamp); });
    }

    /// Returns `true` when playback clamps on the last frame.
    pub fn clamp_when_finished(&self) -> bool {
        self.action()
            .is_some_and(|action| action.clamp_when_finished())
    }

    /// Starts a fade-in over `duration` seconds.
    pub fn fade_in(&self, duration: f32) {
        self.write(|action| { action.fade_in(duration); });
    }

    /// Starts a fade-out over `duration` seconds.
    pub fn fade_out(&self, duration: f32) {
        self.write(|action| { action.fade_out(duration); });
    }

    /// Frees the action handle (the mixer keeps the authoritative copy until
    /// `dispose`).
    pub fn dispose(&self) {}
}

impl AnimationAction {
    /// Returns a clone of the authoritative action (read path).
    fn action(&self) -> Option<CoreAction> {
        self.mixer.borrow().action(self.index)
    }

    /// Mutates the authoritative action in place (write path).
    fn write<R>(&self, f: impl FnOnce(&mut CoreAction) -> R) {
        let ok = self.mixer.borrow_mut().with_action(self.index, |action| {
            f(action);
        });
        debug_assert!(ok, "animation action index");
    }
}
